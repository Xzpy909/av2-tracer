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
}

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
