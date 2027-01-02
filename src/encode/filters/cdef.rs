//! Chooses the strengths of the constrained directional enhancement filter.

use super::{square_error, FilterSearch};
use crate::filter::cdef::{self, can_filter, Settings, Surroundings, Texture};
use crate::filter::{Area, Context};
use crate::grid::Grid;
use crate::header::{Cdef, CdefStrength, FrameHeader};
use crate::tile::{Decoded, FilterChoices};

/// The primary and secondary strengths to try. The first one changes nothing.
const STRENGTHS: [(i32, i32); 8] = [(0, 0), (0, 1), (0, 2), (0, 4), (1, 1), (2, 1), (5, 1), (9, 0)];

/// The most strengths that a frame can have.
const MAX_CHOICES: usize = 8;

/// About how many bits each part of the frame needs for its choice, by the number of choices.
const CHOICE_BITS: [f32; MAX_CHOICES] = [0.0, 1.0, 1.5, 1.9, 2.2, 2.5, 2.7, 2.9];

/// The size of the squares with their own strength.
const UNIT: usize = 64;

/// What each strength costs in a square, for luma and for both color planes.
type Costs = [[f32; STRENGTHS.len()]; 2];

/// The numbers of a strength for luma and of one for color.
type Pair = (usize, usize);

impl FilterSearch<'_> {
    /// Finds the strengths that bring the frame closest to the source, and filters it. This does
    /// nothing if it would not help.
    pub(super) fn choose_cdef(
        &self,
        header: &mut FrameHeader,
        decoded: &mut Decoded,
        planes: &mut [Grid<u16>],
    ) {
        let damping = 3 + (header.quantization.base_index as u32 >> 6).min(3);
        let (rows, columns) =
            ((4 * header.size.rows).div_ceil(UNIT), (4 * header.size.columns).div_ceil(UNIT));
        let context = Context::new(self.sequence, header, decoded);
        let units: Vec<(usize, usize)> =
            (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column))).collect();
        let measure = |unit| self.measure(&context, planes, unit, damping);
        let costs = self.threads.in_parallel(units.clone(), measure);

        let pairs = choose_pairs(&costs, planes.len() > 1);
        if pairs == [(0, 0)] {
            return;
        }
        let strengths = pairs.iter().map(|&(luma, chroma)| CdefStrength {
            luma: STRENGTHS[luma],
            chroma: STRENGTHS[chroma],
        });
        let strengths = strengths.collect();
        header.filters.cdef = Some(Cdef { damping, strengths, filters_skipped: true });
        decoded.filters.cdef = FilterChoices::new(self.sequence, header, &[]).cdef;
        for (unit, costs) in units.into_iter().zip(&costs) {
            decoded.filters.cdef[unit] = Some(best_pair(costs, &pairs).0 as u8);
        }
        let source = planes.to_vec();
        let context = Context::new(self.sequence, header, decoded);
        let mut bands: Vec<_> = planes.iter_mut().map(Grid::band).collect();
        cdef::filter(&context, &source, &mut bands, &(0..4 * header.size.rows));
        // The costs come from just some of the blocks, and the lowest ones tend to be too low.
        let bits =
            if pairs.len() > 1 { CHOICE_BITS[pairs.len() - 1] * costs.len() as f32 } else { 0.0 };
        if self.gain(header, planes, &source) < bits {
            planes.iter_mut().zip(source).for_each(|(plane, source)| *plane = source);
            header.filters.cdef = None;
            decoded.filters.cdef = Grid::default();
        }
    }

    /// Finds out how much each strength costs in a part of the frame.
    fn measure(
        &self,
        context: &Context,
        planes: &[Grid<u16>],
        (row, column): (usize, usize),
        damping: u32,
    ) -> Costs {
        let depth_shift = u32::from(context.bit_depth) - 8;
        let region = &context.regions[0];
        let rows = UNIT * row..(UNIT * (row + 1)).min(region.y.end);
        let columns = UNIT * column..(UNIT * (column + 1)).min(region.x.end);
        let mut costs = Costs::default();
        for y in rows.step_by(8) {
            // Some of the blocks are enough, like the black fields of a chess board.
            let is_used = |x: &usize| match self.effort.cdef_blocks {
                1 => true,
                2 => (x + y) % 16 == 0,
                4 => x % 16 == 0 && (x + 2 * y) % 32 == 0,
                _ => y % 16 == 0 && x % 16 == 0 && (x + y) % 32 == 0,
            };
            for x in columns.clone().step_by(8).filter(is_used) {
                let texture = Texture::new(&planes[0], x, y, depth_shift);
                for (plane, samples) in planes.iter().enumerate() {
                    if !can_filter(context, plane, (x, y)) {
                        continue;
                    }
                    let shifts = context.shifts(plane);
                    let block = Area { x: x..x + 8, y: y..y + 8 }.shifted(shifts);
                    let surroundings = Surroundings::new(samples, &block, &region.shifted(shifts));
                    let mut source = [0; 64];
                    let width = block.x.len();
                    for (y, source) in block.y.clone().zip(source.chunks_exact_mut(width)) {
                        let samples = self.source[plane].row(y, block.x.clone());
                        source.iter_mut().zip(samples).for_each(|(a, &b)| *a = b as i16);
                    }
                    let count = width * block.y.len();
                    let weight = self.weights[plane] * self.visibility_at(plane, (x, y));
                    let weight = self.effort.cdef_blocks as f32 * weight;
                    let costs = &mut costs[plane.min(1)];
                    for (cost, &strength) in costs.iter_mut().zip(&STRENGTHS) {
                        let settings = if plane == 0 {
                            Settings::luma(strength, damping, texture, depth_shift)
                        } else {
                            Settings::chroma(strength, damping, texture, depth_shift, shifts)
                        };
                        let output = surroundings.filter(&settings);
                        let error = square_error(&output[..count], &source[..count]);
                        *cost += weight * error as f32;
                    }
                }
            }
        }
        costs
    }
}

/// The best of some strengths for a part of the frame: its place in the list, and the cost.
fn best_pair(costs: &Costs, pairs: &[Pair]) -> (usize, f32) {
    let costs = pairs.iter().map(|&(luma, chroma)| costs[0][luma] + costs[1][chroma]);
    costs.enumerate().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((0, f32::INFINITY))
}

/// Finds a list of strengths with low costs. The one that is used most is the first.
fn choose_pairs(costs: &[Costs], has_chroma: bool) -> Vec<Pair> {
    let count = if has_chroma { STRENGTHS.len() } else { 1 };
    let all = (0..STRENGTHS.len()).flat_map(|luma| (0..count).map(move |chroma| (luma, chroma)));
    // Adds the one that is best together with those from before.
    let extend = |pairs: &mut Vec<Pair>| {
        let known: Vec<f32> = costs.iter().map(|costs| best_pair(costs, pairs).1).collect();
        let total = |pair: Pair| {
            let least = |(costs, known): (&Costs, &f32)| best_pair(costs, &[pair]).1.min(*known);
            costs.iter().zip(&known).map(least).sum::<f32>() + bits_of(pair, has_chroma)
        };
        let totals = all.clone().map(|pair| (pair, total(pair)));
        pairs.extend(totals.min_by(|a, b| a.1.total_cmp(&b.1)).map(|best| best.0));
    };
    let total = |pairs: &[Pair]| {
        let bits: f32 = pairs.iter().map(|&pair| bits_of(pair, has_chroma)).sum();
        let parts = costs.iter().map(|costs| best_pair(costs, pairs).1).sum::<f32>();
        parts + bits + CHOICE_BITS[pairs.len() - 1] * costs.len() as f32
    };

    let mut best = (total(&[(0, 0)]), vec![(0, 0)]);
    let mut pairs = Vec::new();
    for count in 1..=MAX_CHOICES {
        extend(&mut pairs);
        // The ones from before may have better replacements now.
        for _ in 0..if count > 1 { 2 * count } else { 0 } {
            pairs.remove(0);
            extend(&mut pairs);
        }
        let total = total(&pairs);
        if total < best.0 {
            best = (total, pairs.clone());
        }
    }

    let pairs = best.1;
    let mut uses = vec![0; pairs.len()];
    costs.iter().for_each(|costs| uses[best_pair(costs, &pairs).0] += 1);
    let mut order: Vec<usize> = (0..pairs.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(uses[i]));
    order.into_iter().map(|i| pairs[i]).collect()
}

/// The bits for a strength in the frame header.
fn bits_of((luma, chroma): Pair, has_chroma: bool) -> f32 {
    let bits = |strength: usize| if STRENGTHS[strength].0 == 0 { 3.0 } else { 7.0 };
    bits(luma) + if has_chroma { bits(chroma) } else { 0.0 }
}
