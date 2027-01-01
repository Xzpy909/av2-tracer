//! Chooses how strong the guided detail filter is.

use super::FilterSearch;
use crate::filter::guided::{Corrections, Guided};
use crate::filter::restoration::{guided_unit_of, parts_of_stripe, PART};
use crate::filter::stripe::Stripe;
use crate::filter::{tiles, Area, Context};
use crate::grid::Grid;
use crate::header::{FrameHeader, GuidedFilter};
use crate::tile::Decoded;

/// The number of strengths, and that of the scales for each of them.
const STRENGTHS: usize = 4;
const SCALES: usize = 4;

/// How many samples get each correction before it is scaled, and the sum of their errors.
type Sums = [(f32, f32); 256];

/// The sums for all strengths.
type AllSums = [Sums; STRENGTHS];

impl FilterSearch<'_> {
    /// Finds the settings that bring luma closest to the source. Gives what the filter adds to
    /// each sample.
    pub(super) fn choose_guided(
        &self,
        header: &mut FrameHeader,
        decoded: &mut Decoded,
        deblocked: &Grid<u16>,
        luma: &Grid<u16>,
    ) -> Option<Grid<i8>> {
        let (unit_size, can_choose) =
            GuidedFilter::units(self.sequence, header.superblock_size, &header.tiles);
        let bit_depth = self.sequence.info.bit_depth;
        let guided = |strength, scale| {
            let settings = GuidedFilter { unit_size, has_choice: false, strength, scale };
            (settings, Guided::new(&settings, header, bit_depth))
        };
        let (rows, columns) = (4 * header.size.rows, 4 * header.size.columns);
        let (unit_rows, unit_columns) = (rows.div_ceil(unit_size), columns.div_ceil(unit_size));

        let filters: [Guided; STRENGTHS] = std::array::from_fn(|strength| guided(strength, 1).1);
        let mut sums: Grid<AllSums> =
            Grid::new(unit_rows, unit_columns, [[(0.0, 0.0); 256]; STRENGTHS]);
        let context = Context::new(self.sequence, header, decoded);
        let measure = |source: &Stripe, unit, part: &Area| {
            // Half of the parts are enough to choose.
            let is_used = (part.x.start + part.y.end) / PART % 2 == 0;
            is_used.then(|| {
                let count = |filter: &Guided| {
                    self.count_corrections(luma, part, &filter.corrections(source, part))
                };
                (unit, filters.each_ref().map(count))
            })
        };
        for (unit, part) in self.for_each_part(&context, deblocked, luma, measure).flatten() {
            let pairs = sums[unit].as_flattened_mut().iter_mut().zip(part.as_flattened());
            pairs.for_each(|(sum, part)| *sum = (sum.0 + part.0, sum.1 + part.1));
        }

        // It takes some bits to turn the filter on.
        let mut best = (-6.0, None);
        for strength in 0..STRENGTHS {
            for scale in 1..=SCALES as i32 {
                let (settings, filter) = guided(strength, scale);
                let gain = |sums: &AllSums| {
                    2.0 * self.weights[0] * change_of_error(&filter, scale as i16, &sums[strength])
                };
                let gains: Vec<f32> = sums.values().map(gain).collect();
                let total = gains.iter().sum();
                if total < best.0 {
                    best = (total, Some((settings, vec![true; gains.len()])));
                }
                // About one bit for each unit
                let total = gains.iter().map(|gain| gain.min(0.0) + 1.0).sum();
                if can_choose && total < best.0 {
                    let settings = GuidedFilter { has_choice: true, ..settings };
                    let choices = gains.iter().map(|&gain| gain < 0.0).collect();
                    best = (total, Some((settings, choices)));
                }
            }
        }

        let (settings, choices) = best.1?;
        let filter = Guided::new(&settings, header, bit_depth);
        let choices = Grid::from_data(unit_columns, choices);
        let mut output = Grid::new(rows, columns, 0);
        let correct = |source: &Stripe, unit, part: &Area| {
            choices[unit].then(|| {
                let mut corrections = filter.corrections(source, part);
                for correction in corrections.as_flattened_mut() {
                    *correction = filter.scaled(*correction, settings.scale as i16) as i8;
                }
                (part.clone(), corrections)
            })
        };
        let parts = self.for_each_part(&context, deblocked, luma, correct);
        for (part, corrections) in parts.flatten() {
            for (y, corrections) in part.y.zip(&corrections) {
                let row = output.row_mut(y, part.x.clone());
                row.copy_from_slice(&corrections[..row.len()]);
            }
        }
        header.filters.guided = Some(settings);
        decoded.filters.guided = choices;
        Some(output)
    }

    /// Calls a function for all parts of the frame that are filtered at once, with the samples
    /// around them and the unit that they belong to.
    fn for_each_part<R: Send>(
        &self,
        context: &Context,
        deblocked: &Grid<u16>,
        luma: &Grid<u16>,
        work: impl Fn(&Stripe, (usize, usize), &Area) -> R + Sync,
    ) -> impl Iterator<Item = R> {
        let header = context.header;
        let tiles = tiles(header);
        let (unit_size, _) =
            GuidedFilter::units(self.sequence, header.superblock_size, &header.tiles);
        let results = self.for_each_stripe(context, |region, rows| {
            let source = Stripe::new(deblocked, luma, region, rows.clone(), Stripe::default());
            let parts = parts_of_stripe(&tiles, region, rows);
            let results = parts.map(|(tile, part)| {
                work(&source, guided_unit_of(&part, &tiles[tile], unit_size), &part)
            });
            results.collect::<Vec<R>>()
        });
        results.into_iter().flatten()
    }

    /// Adds up the errors in a part of the frame.
    fn count_corrections(&self, luma: &Grid<u16>, part: &Area, corrections: &Corrections) -> Sums {
        let mut sums = [(0.0, 0.0); 256];
        for (y, corrections) in part.y.clone().zip(corrections) {
            let source = self.source[0].row(y, part.x.clone());
            let samples = source.iter().zip(luma.row(y, part.x.clone()));
            for (i, ((&source, &sample), &correction)) in samples.zip(corrections).enumerate() {
                let weight = self.visibility_at(0, (part.x.start + i, y));
                let sum: &mut (f32, f32) = &mut sums[usize::from(correction as u8)];
                sum.0 += weight;
                sum.1 += weight * f32::from(source as i16 - sample as i16);
            }
        }
        sums
    }
}

/// How much the squared error changes with a scale of the corrections.
fn change_of_error(filter: &Guided, scale: i16, sums: &Sums) -> f32 {
    let change = |(i, &(count, errors)): (usize, &(f32, f32))| {
        let correction = f32::from(filter.scaled(i as u8 as i8, scale));
        correction * (correction * count - 2.0 * errors)
    };
    sums.iter().enumerate().map(change).sum()
}
