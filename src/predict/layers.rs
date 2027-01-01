//! Puts the predictions from one or two references into a frame.

use super::motion::{Layer, PAIR_BITS, PAIR_OFFSET};
use super::STRIDE;
use crate::simd::{dispatch, Ints, Shorts, Simd, LANES};

/// Part of a plane for a block: its samples from the first one on, and the distance of rows.
pub(crate) struct Output<'a> {
    pub samples: &'a mut [u16],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

dispatch! {
    /// Takes the samples of a single layer. `max` is the largest one for a frame.
    pub(crate) fn store_layer(layer: &Layer, max: i16, output: Output) = store_layer_with;

    /// The mean of two blocks of samples, whose rows are as far apart as those of the output.
    pub(crate) fn average_blocks(blocks: [&[u16]; 2], output: Output) = average_blocks_with;

    /// Mixes two layers with the same weights for all samples. Their sum is 16.
    pub(crate) fn mix_layers(
        layers: &[Layer; 2],
        weights: (i16, i16),
        max: i16,
        output: Output,
    ) = mix_layers_with;

    /// Mixes some samples of two layers with weights for each of them. The sum of both weights is a
    /// power of two, and `bits` its logarithm.
    pub(crate) fn mix_samples(
        layers: [&[i16; STRIDE]; 2],
        first_weights: &[i16; STRIDE],
        bits: u32,
        max: i16,
        output: &mut [u16],
    ) = mix_samples_with;

    /// The sum of the differences between two parts of layers, for some rows of a width and a
    /// number, and every row after `step` others. The numbers need less than 15 bits.
    pub(crate) fn compare(layers: [&[i16]; 2], size: (usize, usize), step: usize) -> u32
        = compare_with;
}

/// Numbers with all bits, and then some without any.
const MASK: [i16; 2 * LANES] = {
    let mut mask = [0; 2 * LANES];
    let mut i = 0;
    while i < LANES {
        mask[i] = -1;
        i += 1;
    }
    mask
};

/// Stores as many numbers as there is room for.
#[inline(always)]
fn store_some<V: Shorts>(values: V, output: &mut [u16]) {
    if output.len() >= LANES {
        values.store(output);
    } else {
        let mut all = [0u16; LANES];
        values.store(&mut all);
        // Copies of a known length are faster.
        if output.len() == 8 {
            output.copy_from_slice(&all[..8]);
        } else {
            output.copy_from_slice(&all[..output.len()]);
        }
    }
}

#[inline(always)]
fn store_layer_with<S: Simd>(simd: S, layer: &Layer, max: i16, output: Output) {
    let (zero, max) = (simd.shorts(0), simd.shorts(max));
    let rows = output.samples.chunks_mut(output.stride).zip(layer.chunks_exact(STRIDE));
    for (row, layer) in rows.take(output.height) {
        for x in (0..output.width).step_by(LANES) {
            let end = output.width.min(x + LANES);
            store_some(simd.load(&layer[x..]).clamp(zero, max), &mut row[x..end]);
        }
    }
}

#[inline(always)]
fn compare_with<S: Simd>(
    simd: S,
    [first, second]: [&[i16]; 2],
    (width, height): (usize, usize),
    step: usize,
) -> u32 {
    let (ones, distance) = (simd.shorts(1), step * STRIDE);
    let mut sums = simd.ints(0);
    if width == 8 && height % 2 == 0 {
        for y in (0..height).step_by(2) {
            let (first, second) = (&first[y * distance..], &second[y * distance..]);
            let first = simd.load_two(first, &first[distance..]);
            let second = simd.load_two(second, &second[distance..]);
            sums = sums + (first - second).abs().multiply_pairs(ones);
        }
        return sums.sum() as u32;
    }
    // For the columns after the last whole vector.
    let mask = simd.load(&MASK[LANES - width % LANES..]);
    for y in 0..height {
        let (first, second) = (&first[y * distance..], &second[y * distance..]);
        let whole = width / LANES * LANES;
        for x in (0..whole).step_by(LANES) {
            let difference = simd.load(&first[x..]) - simd.load(&second[x..]);
            sums = sums + difference.abs().multiply_pairs(ones);
        }
        if whole < width {
            let difference = simd.load(&first[whole..]) - simd.load(&second[whole..]);
            sums = sums + (difference.abs() & mask).multiply_pairs(ones);
        }
    }
    sums.sum() as u32
}

#[inline(always)]
fn average_blocks_with<S: Simd>(simd: S, [first, second]: [&[u16]; 2], output: Output) {
    let one = simd.shorts(1);
    let stride = output.stride;
    let rows = output.samples.chunks_mut(stride).zip(first.chunks(stride));
    for ((row, first), second) in rows.zip(second.chunks(stride)).take(output.height) {
        for x in (0..output.width).step_by(LANES) {
            let sum = simd.load(&first[x..]) + simd.load(&second[x..]) + one;
            let end = output.width.min(x + LANES);
            store_some(sum.shift_right_unsigned(1), &mut row[x..end]);
        }
    }
}

/// Mixes values with weights that are in turns. The sum of two weights has `bits` bits.
#[inline(always)]
fn mix<S: Simd>(
    simd: S,
    [first, second]: [S::Shorts; 2],
    weights: [S::Shorts; 2],
    bits: u32,
) -> S::Shorts {
    let shift = bits + PAIR_BITS;
    let add = simd.ints((1 << (shift - 1)) + (PAIR_OFFSET << bits));
    let [low, high] = first.interleave(second);
    let low = (low.multiply_pairs(weights[0]) + add).shift_right(shift);
    let high = (high.multiply_pairs(weights[1]) + add).shift_right(shift);
    low.pack(high)
}

#[inline(always)]
fn mix_layers_with<S: Simd>(
    simd: S,
    layers: &[Layer; 2],
    weights: (i16, i16),
    max: i16,
    output: Output,
) {
    let weights = [simd.pairs(weights.0, weights.1); 2];
    let (zero, max) = (simd.shorts(0), simd.shorts(max));
    let layers = layers[0].chunks_exact(STRIDE).zip(layers[1].chunks_exact(STRIDE));
    let rows = output.samples.chunks_mut(output.stride).zip(layers);
    for (row, (first, second)) in rows.take(output.height) {
        for x in (0..output.width).step_by(LANES) {
            let values = [simd.load(&first[x..]), simd.load(&second[x..])];
            let end = output.width.min(x + LANES);
            store_some(mix(simd, values, weights, 4).clamp(zero, max), &mut row[x..end]);
        }
    }
}

#[inline(always)]
fn mix_samples_with<S: Simd>(
    simd: S,
    [first, second]: [&[i16; STRIDE]; 2],
    first_weights: &[i16; STRIDE],
    bits: u32,
    max: i16,
    output: &mut [u16],
) {
    let all = simd.shorts(1 << bits);
    let (zero, max) = (simd.shorts(0), simd.shorts(max));
    let width = output.len();
    for x in (0..width).step_by(LANES) {
        let values = [simd.load(&first[x..]), simd.load(&second[x..])];
        let weights = simd.load(&first_weights[x..]);
        let weights = weights.interleave(all - weights);
        let end = width.min(x + LANES);
        store_some(mix(simd, values, weights, bits).clamp(zero, max), &mut output[x..end]);
    }
}
