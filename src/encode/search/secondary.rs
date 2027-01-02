//! Secondary transforms mix the coefficients with the lowest frequencies once more, so that fewer
//! of them are needed. There are many kernels to choose from.

use crate::simd::{dispatch, Floats, Simd};
use crate::transform::Kernel;
use std::sync::OnceLock;

/// The most coefficients in the stream that a secondary transform allows.
pub const MAX_COUNT: usize = 32;

/// The most values that a secondary transform mixes.
const MAX_LENGTH: usize = 48;

/// The factors of the kernels as they are needed here, for those with 48 and 16 values.
static LARGE: [OnceLock<Vec<f32>>; 33] = [const { OnceLock::new() }; 33];
static SMALL: [OnceLock<Vec<f32>>; 42] = [const { OnceLock::new() }; 42];

/// Changes the rows of a matrix a bit so that they are orthonormal. Those of the kernels are only
/// rounded to whole numbers. This matters because sums of squares have to stay the same.
fn make_orthonormal(rows: &mut [f32], length: usize) {
    // Each round squares the error, which is small from the start.
    for _ in 0..2 {
        let old = rows.to_vec();
        for (row, a) in rows.chunks_exact_mut(length).zip(old.chunks_exact(length)) {
            row.iter_mut().for_each(|value| *value *= 1.5);
            for b in old.chunks_exact(length) {
                let factor = 0.5 * product(a, b);
                row.iter_mut().zip(b).for_each(|(value, b)| *value -= factor * b);
            }
        }
    }
}

fn factors(kernel: &Kernel) -> &'static [f32] {
    let list: &[OnceLock<Vec<f32>>] = if kernel.length == MAX_LENGTH { &LARGE } else { &SMALL };
    list[kernel.index].get_or_init(|| {
        let mut rows: Vec<f32> =
            kernel.factors.iter().map(|&factor| f32::from(factor) / 128.0).collect();
        make_orthonormal(&mut rows, kernel.length);
        rows
    })
}

/// Adds up the products of two lists.
fn product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

dispatch! {
    /// Multiplies each row of a matrix with a list, whose length is a multiple of 8.
    fn multiply(rows: &[f32], values: &[f32], output: &mut [f32]) = multiply_with;
}

#[inline(always)]
fn multiply_with<S: Simd>(simd: S, rows: &[f32], values: &[f32], output: &mut [f32]) {
    for (output, row) in output.iter_mut().zip(rows.chunks_exact(values.len())) {
        let mut sums = simd.floats(0.0);
        for (factors, values) in row.chunks_exact(8).zip(values.chunks_exact(8)) {
            sums = sums + simd.load_floats(factors) * simd.load_floats(values);
        }
        *output = sums.sum();
    }
}

/// Computes the coefficients in the stream for those of the first transform. Gives the sum of
/// their squares.
pub fn apply(kernel: &Kernel, input: &[f32], output: &mut [f32; MAX_COUNT]) -> f32 {
    let mut values = [0.0; MAX_LENGTH];
    for (value, &place) in values.iter_mut().zip(&kernel.places[..kernel.length]) {
        *value = input[usize::from(place)];
    }
    let output = &mut output[..kernel.count];
    multiply(factors(kernel), &values[..kernel.length], output);
    output.iter().map(|value| value * value).sum()
}

/// Like `apply`, but with the best coefficients for the kernel as decoders have it.
pub fn apply_exactly(kernel: &Kernel, input: &[f32], output: &mut [f32; MAX_COUNT]) {
    apply(kernel, input, output);
    // What decoders get from that is not exact.
    let mut rest = [0.0; 64];
    for (rest, &place) in rest.iter_mut().zip(&kernel.places[..kernel.length]) {
        *rest = input[usize::from(place)];
    }
    let rows = kernel.factors.chunks_exact(kernel.length);
    for (&value, row) in output.iter().zip(rows).take(kernel.count) {
        for (rest, &factor) in rest.iter_mut().zip(row) {
            *rest -= value * (1.0 / 128.0) * f32::from(factor);
        }
    }
    let mut corrections = [0.0; MAX_COUNT];
    multiply(factors(kernel), &rest[..kernel.length], &mut corrections[..kernel.count]);
    output.iter_mut().zip(corrections).for_each(|(value, correction)| *value += correction);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::{Mode, TxClass, TxSize, TxType};
    use crate::encode::tests::Random;
    use crate::tile::Order;
    use crate::transform::{invert_secondary, Secondary};

    /// All kernels undo what decoders do.
    #[test]
    fn there_and_back() {
        let mut random = Random::new(2);
        for size in [TxSize::new(2, 4), TxSize::new(3, 3), TxSize::new(5, 4)] {
            let order = Order::new(size, TxClass::TwoD);
            let scan: Vec<u16> =
                (0..size.width() * size.height()).map(|i| order.position(i) as u16).collect();
            for (kind, sets) in [(TxType::DctDct, 7), (TxType::AdstAdst, 4)] {
                for (set, number) in (0..sets * 3).map(|i| (i / 3, i % 3 + 1)) {
                    let secondary = Secondary { mode: Mode::D45, set, number, kind };
                    let kernel = secondary.kernel(size);
                    let mut values = vec![0; scan.len()];
                    let expected: Vec<i32> =
                        (0..kernel.count).map(|_| random.below(20001) as i32 - 10000).collect();
                    for (&place, &value) in scan.iter().zip(&expected) {
                        values[usize::from(place)] = value;
                    }
                    invert_secondary(size, &secondary, &scan, 10, &mut values);

                    let input: Vec<f32> = values.iter().map(|&value| value as f32).collect();
                    let mut output = [0.0; MAX_COUNT];
                    let energy = apply(&kernel, &input, &mut output);
                    let expected_energy: f32 = input.iter().map(|value| value * value).sum();
                    assert!((energy / expected_energy - 1.0).abs() < 1e-3);
                    apply_exactly(&kernel, &input, &mut output);
                    for (value, &expected) in output.iter().zip(&expected) {
                        let error = value - expected as f32;
                        assert!(error.abs() < 4.0, "{size:?} {kind:?} {set} {number}: {error}");
                    }
                }
            }
        }
    }
}
