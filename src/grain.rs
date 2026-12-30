//! Adds film grain to the frames that are shown. References stay without it.

use crate::frame::Picture;
use crate::grid::{Band, Grid};
use crate::header::{Grain, GrainModel, PlaneGrain};
use crate::simd::{dispatch, Ints, Shorts, Simd, LANES};
use crate::tables::grain::NORMAL_NUMBERS;
use crate::threads::Threads;
use std::ops::Range;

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

/// About how many luma rows one thread does at once.
const PART: usize = 128;

/// Some rows of a plane that get grain together.
struct Part<'a> {
    plane: usize,
    band: Band<'a, u16>,
    /// The rows to show that are in the band, counted from the first one to show.
    rows: Range<usize>,
}

/// A picture with grain on the part to show.
pub(crate) fn add_grain(picture: &Picture, grain: &Grain, threads: Threads) -> Picture {
    let luma = make_pattern(grain, 0, (0, 0), picture.bit_depth, None);
    let shifts = |plane: usize| if plane > 0 { picture.layout.shifts() } else { (0, 0) };
    let count = picture.planes.len();
    let layers = threads.in_parallel((0..count).collect(), |plane| {
        let known = (plane > 0).then_some(&luma);
        GrainLayer::new(
            picture,
            grain,
            plane,
            make_pattern(grain, plane, shifts(plane), picture.bit_depth, known),
        )
    });
    let mut planes: Vec<Grid<u16>> = picture.planes.iter().map(Grid::empty_like).collect();
    let mut parts = Vec::new();
    for (plane, samples) in planes.iter_mut().enumerate() {
        let (_, shift_y) = shifts(plane);
        let (top, step) = (picture.size.top >> shift_y, PART >> shift_y);
        let height = (picture.size.shown_height + shift_y) >> shift_y;
        let number = height.div_ceil(step).max(1);
        let all_rows = samples.rows();
        let ends = (1..=number).map(|i| if i == number { all_rows } else { top + i * step });
        for (i, band) in samples.bands(ends).into_iter().enumerate() {
            parts.push(Part { plane, band, rows: i * step..((i + 1) * step).min(height) });
        }
    }
    threads.in_parallel(parts, |mut part| {
        part.band.copy_from(&picture.planes[part.plane]);
        layers[part.plane].add_to(picture, &mut part.band, part.rows.clone());
    });
    Picture { planes, ..*picture }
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
    luma: Option<&Grid<i16>>,
) -> Grid<i16> {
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
            *sample = round(NORMAL_NUMBERS[random.next(11)].into(), shift) as i16;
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
                sum +=
                    samples.iter().zip(coefficients).map(|(&a, b)| i32::from(a) * b).sum::<i32>();
            }
            if let Some((luma, coefficient)) = luma {
                let y = ((row - EDGE) << shift_y) + EDGE;
                let x = ((column - EDGE) << shift_x) + EDGE;
                let rows = y..=y + shift_y;
                let total =
                    rows.flat_map(|y| luma.row(y, x..x + shift_x + 1)).copied().map(i32::from);
                sum += round(total.sum::<i32>(), (shift_x + shift_y) as u32) * coefficient;
            }
            let value = i32::from(pattern[(row, column)]) + round(sum, model.coefficient_bits);
            pattern[(row, column)] = value.clamp(low, high) as i16;
        }
    }
    pattern
}

/// Cuts blocks out of a pattern at random places, and puts them next to each other.
struct Stripes<'a> {
    pattern: Grid<i16>,
    model: &'a GrainModel,
    seed: u16,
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
    fn blend(&self, old: i16, new: i16, position: usize, shift: usize) -> i16 {
        let (old_weight, new_weight) = match (shift, position) {
            (0, 0) => (27, 17),
            (0, _) => (17, 27),
            _ => (23, 22),
        };
        let (low, high) = self.limits;
        let sum = i32::from(old) * old_weight + i32::from(new) * new_weight;
        round(sum, 5).clamp(low, high) as i16
    }

    /// Fills a stripe with a row of blocks, and a few samples below it for the next stripe.
    fn fill(&self, stripe: &mut Grid<i16>, number: usize) {
        let row = number * self.model.block_size / 16;
        let change = ((row * 37 + 178) & 255) << 8 | ((row * 173 + 105) & 255);
        let mut random = Random(self.seed ^ change as u16);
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
fn strength_table(points: &[(u8, u8)], bit_depth: u8) -> Vec<i16> {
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
        (0..1 << shift).map(move |i| (from + round((to - from) * i, shift.into())) as i16)
    };
    table.windows(2).flat_map(between).collect()
}

/// The grain of one plane.
struct GrainLayer<'a> {
    stripes: Stripes<'a>,
    settings: &'a PlaneGrain,
    /// The strength for each value.
    strengths: Vec<i16>,
    /// The lowest and highest values of samples with grain.
    range: (i16, i16),
}

impl<'a> GrainLayer<'a> {
    fn new(picture: &Picture, grain: &'a Grain, plane: usize, pattern: Grid<i16>) -> Self {
        let model = &*grain.model;
        let bit_depth = picture.bit_depth;
        let (shift_x, shift_y) = if plane > 0 { picture.layout.shifts() } else { (0, 0) };
        let settings = &model.planes[plane];
        GrainLayer {
            stripes: Stripes {
                pattern,
                model,
                seed: grain.seed,
                shift_x,
                shift_y,
                limits: limits(bit_depth),
            },
            settings,
            strengths: strength_table(&settings.strengths, bit_depth),
            range: match (model.is_limited, plane > 0 && !model.same_limits) {
                (false, _) => (0, (1 << bit_depth) - 1),
                (true, false) => (16 << (bit_depth - 8), 235 << (bit_depth - 8)),
                (true, true) => (16 << (bit_depth - 8), 240 << (bit_depth - 8)),
            },
        }
    }

    /// Adds grain to some rows, which start with a new stripe.
    fn add_to(&self, picture: &Picture, result: &mut Band<u16>, rows: Range<usize>) {
        if !self.settings.is_active {
            return;
        }
        let Stripes { shift_x, shift_y, model, .. } = self.stripes;
        let size = &picture.size;
        let (left, top) = (size.left >> shift_x, size.top >> shift_y);
        let width = (size.shown_width + shift_x) >> shift_x;
        let (block_width, block_height) = self.stripes.block_size();
        let columns = width.next_multiple_of(block_width) + (2 >> shift_x);
        let mut stripe = Grid::new(block_height + (2 >> shift_y), columns, 0);
        let mut previous = stripe.clone();
        let mut values = vec![0; width];
        if let Some(number) = (rows.start / block_height).checked_sub(1) {
            self.stripes.fill(&mut stripe, number);
        }
        for row in rows {
            let (number, inside) = (row / block_height, row % block_height);
            if inside == 0 {
                std::mem::swap(&mut stripe, &mut previous);
                self.stripes.fill(&mut stripe, number);
                for i in (0..2 >> shift_y).filter(|_| model.overlaps && number > 0) {
                    let old = previous.row(block_height + i, 0..width);
                    for (new, &old) in stripe.row_mut(i, 0..width).iter_mut().zip(old) {
                        *new = self.stripes.blend(old, *new, i, shift_y);
                    }
                }
            }
            let y = size.top + (row << shift_y);
            let luma = picture.planes[0].row(y, size.left..size.left + size.shown_width);
            let samples = result.row_mut(top + row, left..left + width);
            self.find_values(luma, samples, &mut values);
            let noise = stripe.row(inside, 0..width);
            add_noise(samples, noise, &values, &self.strengths, self.range, model.strength_bits);
        }
    }

    /// Finds the values that decide about the strength.
    fn find_values(&self, luma: &[u16], samples: &[u16], values: &mut [u16]) {
        let mix = &self.settings.mix;
        let bits = self.strengths.len().ilog2();
        let highest = (1 << bits) - 1;
        let offset = mix.offset << (bits - 8);
        let value = |luma: i32, own: u16| {
            let sum = luma * mix.luma + i32::from(own) * mix.own;
            ((sum >> 6) + offset).clamp(0, highest) as u16
        };
        let mut start = 0;
        if self.stripes.shift_x > 0 {
            let pairs = luma.chunks_exact(2);
            start = pairs.len();
            for ((output, &own), pair) in values.iter_mut().zip(samples).zip(pairs) {
                *output = value((i32::from(pair[0]) + i32::from(pair[1]) + 1) >> 1, own);
            }
        }
        // If the width is odd, the last sample has only one in luma.
        let rest = values[start..].iter_mut().zip(&samples[start..]);
        for ((output, &own), &luma) in rest.zip(&luma[start << self.stripes.shift_x..]) {
            *output = value(luma.into(), own);
        }
    }
}

dispatch! {
    /// Adds noise to samples, with the strength for each of the values.
    fn add_noise(
        samples: &mut [u16],
        noise: &[i16],
        values: &[u16],
        strengths: &[i16],
        range: (i16, i16),
        strength_bits: u32,
    ) = add_noise_with;
}

#[inline(always)]
fn add_noise_with<S: Simd>(
    simd: S,
    samples: &mut [u16],
    noise: &[i16],
    values: &[u16],
    strengths: &[i16],
    range: (i16, i16),
    strength_bits: u32,
) {
    let (lowest, highest) = (simd.shorts(range.0), simd.shorts(range.1));
    let (one, half) = (simd.shorts(1), simd.shorts((1 << strength_bits >> 1) as i16));
    let parts = samples.chunks_mut(LANES).zip(noise.chunks(LANES)).zip(values.chunks(LANES));
    for ((samples, noise), values) in parts {
        let (mut own, mut own_noise, mut factors) = ([0u16; LANES], [0i16; LANES], [0i16; LANES]);
        own[..samples.len()].copy_from_slice(samples);
        own_noise[..noise.len()].copy_from_slice(noise);
        for (factor, &value) in factors.iter_mut().zip(values) {
            *factor = strengths[usize::from(value)];
        }
        let [low, high] = simd.load(&own_noise).interleave(one);
        let [low_factors, high_factors] = simd.load(&factors).interleave(half);
        let low = low.multiply_pairs(low_factors).shift_right(strength_bits);
        let high = high.multiply_pairs(high_factors).shift_right(strength_bits);
        (simd.load(&own) + low.pack(high)).clamp(lowest, highest).store(&mut own);
        samples.copy_from_slice(&own[..samples.len()]);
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
