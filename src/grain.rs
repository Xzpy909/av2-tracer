//! Adds film grain to the frames that are shown. References stay without it.

use crate::frame::Picture;
use crate::grid::Grid;
use crate::header::{Grain, GrainModel, PlaneGrain};
use crate::tables::grain::NORMAL_NUMBERS;

/// The random numbers of the specification: a shift register of 16 bits.
struct Random(u16);

impl Random {
    fn next(&mut self, bits: u32) -> usize {
        let register = self.0;
        let bit = (register ^ register >> 1 ^ register >> 3 ^ register >> 12) & 1;
        self.0 = register >> 1 | bit << 15;
        usize::from(self.0 >> (16 - bits))
    }
}

/// The changes to the random numbers for each plane.
const SEEDS: [u16; 3] = [0, 0xb524, 0x49d8];

/// The part around a pattern of grain that is not filtered.
const EDGE: usize = 3;

/// A picture with grain on the part to show.
pub(crate) fn add_grain(picture: &Picture, grain: &Grain) -> Picture {
    let mut result = picture.clone();
    let luma = make_pattern(grain, 0, (0, 0), picture.bit_depth, None);
    add_to_plane(picture, grain, 0, &luma, &mut result.planes[0]);
    for (plane, samples) in result.planes.iter_mut().enumerate().skip(1) {
        if grain.model.planes[plane].is_active {
            let shifts = picture.layout.shifts();
            let pattern = make_pattern(grain, plane, shifts, picture.bit_depth, Some(&luma));
            add_to_plane(picture, grain, plane, &pattern, samples);
        }
    }
    result
}

/// The lowest and highest value of grain.
fn limits(bit_depth: u8) -> (i32, i32) {
    (-1 << (bit_depth - 1), (1 << (bit_depth - 1)) - 1)
}

fn round(value: i32, bits: u32) -> i32 {
    (value + (1 << bits >> 1)) >> bits
}

/// Makes a square of grain that all blocks take a part of.
fn make_pattern(
    grain: &Grain,
    plane: usize,
    (shift_x, shift_y): (usize, usize),
    bit_depth: u8,
    luma: Option<&Grid<i32>>,
) -> Grid<i32> {
    let model = &grain.model;
    let rows = if shift_y == 1 { 38 } else { 73 };
    let columns = if shift_x == 1 { 44 } else { 82 };
    let mut pattern = Grid::new(rows, columns, 0);
    let PlaneGrain { is_active, coefficients, .. } = &model.planes[plane];
    if !is_active {
        return pattern;
    }
    let mut random = Random(grain.seed ^ SEEDS[plane]);
    let shift = 12 - u32::from(bit_depth) + model.weakening;
    for row in 0..rows {
        for sample in pattern.row_mut(row, 0..columns) {
            *sample = round(NORMAL_NUMBERS[random.next(11)].into(), shift);
        }
    }

    let (low, high) = limits(bit_depth);
    let (reach, width) = (model.reach, 2 * model.reach + 1);
    let (around, for_luma) = coefficients.split_at(2 * reach * (reach + 1));
    let luma = luma.zip(for_luma.first());
    for row in EDGE..rows {
        for column in EDGE..columns - EDGE {
            let mut sum = 0;
            for (above, coefficients) in (0..=reach).rev().zip(around.chunks(width)) {
                let start = column - reach;
                let samples = pattern.row(row - above, start..start + coefficients.len());
                sum += samples.iter().zip(coefficients).map(|(a, b)| a * b).sum::<i32>();
            }
            if let Some((luma, coefficient)) = luma {
                let y = ((row - EDGE) << shift_y) + EDGE;
                let x = ((column - EDGE) << shift_x) + EDGE;
                let rows = y..=y + shift_y;
                let total = rows.map(|y| luma.row(y, x..x + shift_x + 1).iter().sum::<i32>());
                sum += round(total.sum(), (shift_x + shift_y) as u32) * coefficient;
            }
            let value = pattern[(row, column)] + round(sum, model.coefficient_bits);
            pattern[(row, column)] = value.clamp(low, high);
        }
    }
    pattern
}

/// Cuts blocks out of a pattern at random places, and puts them next to each other.
struct Stripes<'a> {
    pattern: &'a Grid<i32>,
    model: &'a GrainModel,
    shift_x: usize,
    shift_y: usize,
    limits: (i32, i32),
}

impl Stripes<'_> {
    /// The size of a block, without the samples that are blended with the next one.
    fn block_size(&self) -> (usize, usize) {
        (self.model.block_size >> self.shift_x, self.model.block_size >> self.shift_y)
    }

    /// Blends the grain of the block before into the start of the next one. `position` is the
    /// distance from the edge.
    fn blend(&self, old: i32, new: i32, position: usize, shift: usize) -> i32 {
        let (old_weight, new_weight) = match (shift, position) {
            (0, 0) => (27, 17),
            (0, _) => (17, 27),
            _ => (23, 22),
        };
        let (low, high) = self.limits;
        round(old * old_weight + new * new_weight, 5).clamp(low, high)
    }

    /// Fills a stripe with a row of blocks, and a few samples below it for the next stripe.
    fn fill(&self, stripe: &mut Grid<i32>, number: usize, seed: u16) {
        let row = number * self.model.block_size / 16;
        let change = ((row * 37 + 178) & 255) << 8 | ((row * 173 + 105) & 255);
        let mut random = Random(seed ^ change as u16);
        let mut offset = || {
            let offset = (random.next(9) * (4 - self.model.block_size / 16)) >> 6;
            for _ in 0..3 {
                random.next(1);
            }
            offset
        };
        let place = |offset: usize, shift| if shift == 1 { 6 + offset } else { 9 + 2 * offset };

        let (width, height) = self.block_size();
        let overlap = 2 >> self.shift_x;
        let rows = height + (2 >> self.shift_y);
        for left in (0..stripe.stride() - overlap).step_by(width) {
            let (y, x) = (place(offset(), self.shift_y), place(offset(), self.shift_x));
            for row in 0..rows {
                let source = self.pattern.row(y + row, x..x + width + overlap);
                let target = stripe.row_mut(row, left..left + width + overlap);
                let blended = if self.model.overlaps && left > 0 { overlap } else { 0 };
                for i in 0..blended {
                    target[i] = self.blend(target[i], source[i], i, self.shift_x);
                }
                target[blended..].copy_from_slice(&source[blended..]);
            }
        }
    }
}

/// The strength of the grain for each value.
fn strength_table(points: &[(u8, u8)], bit_depth: u8) -> Vec<i32> {
    let (Some(first), Some(last)) = (points.first(), points.last()) else {
        return vec![0; 1 << bit_depth];
    };
    let mut table = vec![i32::from(first.1); 257];
    table[usize::from(last.0)..].fill(last.1.into());
    for pair in points.windows(2) {
        let [(start, from), (end, to)] = [pair[0], pair[1]].map(|(x, y)| (x, i32::from(y)));
        let distance = i32::from(end - start);
        let step = (to - from) * ((65536 + distance / 2) / distance);
        for (i, strength) in (0..).zip(&mut table[start.into()..end.into()]) {
            *strength = from + round(i * step, 16);
        }
    }
    // Values with more than 8 bits are between two of the table.
    let shift = bit_depth - 8;
    let between = |pair: &[i32]| {
        let (from, to) = (pair[0], pair[1]);
        (0..1 << shift).map(move |i| from + round((to - from) * i, shift.into()))
    };
    table.windows(2).flat_map(between).collect()
}

/// Adds grain to one plane.
fn add_to_plane(
    picture: &Picture,
    grain: &Grain,
    plane: usize,
    pattern: &Grid<i32>,
    result: &mut Grid<u16>,
) {
    let model = &*grain.model;
    let PlaneGrain { is_active, strengths, mix, .. } = &model.planes[plane];
    if !is_active {
        return;
    }
    let bit_depth = picture.bit_depth;
    let (shift_x, shift_y) = if plane > 0 { picture.layout.shifts() } else { (0, 0) };
    let stripes = Stripes { pattern, model, shift_x, shift_y, limits: limits(bit_depth) };
    let strengths = strength_table(strengths, bit_depth);
    let highest = (1 << bit_depth) - 1;
    let (low, high) = match (model.is_limited, plane > 0 && !model.same_limits) {
        (false, _) => (0, highest),
        (true, false) => (16 << (bit_depth - 8), 235 << (bit_depth - 8)),
        (true, true) => (16 << (bit_depth - 8), 240 << (bit_depth - 8)),
    };

    let size = &picture.size;
    let (left, top) = (size.left >> shift_x, size.top >> shift_y);
    let width = (size.shown_width + shift_x) >> shift_x;
    let height = (size.shown_height + shift_y) >> shift_y;
    let (block_width, block_height) = stripes.block_size();
    let columns = width.next_multiple_of(block_width) + (2 >> shift_x);
    let mut stripe = Grid::new(block_height + (2 >> shift_y), columns, 0);
    let mut previous = stripe.clone();
    for row in 0..height {
        let (number, inside) = (row / block_height, row % block_height);
        if inside == 0 {
            std::mem::swap(&mut stripe, &mut previous);
            stripes.fill(&mut stripe, number, grain.seed);
            for i in (0..2 >> shift_y).filter(|_| model.overlaps && number > 0) {
                let old = previous.row(block_height + i, 0..width);
                for (new, &old) in stripe.row_mut(i, 0..width).iter_mut().zip(old) {
                    *new = stripes.blend(old, *new, i, shift_y);
                }
            }
        }
        let y = size.top + (row << shift_y);
        let luma = picture.planes[0].row(y, size.left..size.left + size.shown_width);
        let samples = result.row_mut(top + row, left..left + width);
        for (x, (sample, noise)) in samples.iter_mut().zip(stripe.row(inside, 0..width)).enumerate()
        {
            let x = x << shift_x;
            let next = (x + shift_x).min(size.shown_width - 1);
            let luma = (i32::from(luma[x]) + i32::from(luma[next]) + 1) >> 1;
            let own = i32::from(*sample);
            let value = ((luma * mix.luma + own * mix.own) >> 6) + (mix.offset << (bit_depth - 8));
            let strength = strengths[value.clamp(0, highest) as usize];
            *sample = (own + round(strength * noise, model.strength_bits)).clamp(low, high) as u16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strengths_between_points() {
        let table = strength_table(&[(10, 40), (20, 60)], 8);
        assert_eq!(table.len(), 256);
        assert_eq!((table[0], table[10], table[15], table[20], table[255]), (40, 40, 50, 60, 60));
        let table = strength_table(&[(10, 40), (20, 60)], 10);
        assert_eq!(table.len(), 1024);
        assert_eq!((table[40], table[42], table[43], table[1023]), (40, 41, 42, 60));
        assert!(strength_table(&[], 8).iter().all(|&strength| strength == 0));
    }

    #[test]
    fn random_numbers() {
        let mut random = Random(1);
        assert_eq!([(); 3].map(|()| random.next(8)), [0x80, 0x40, 0x20]);
        assert_eq!(random.0, 0x2000);
    }
}
