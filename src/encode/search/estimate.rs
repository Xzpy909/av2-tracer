//! Quick estimates of how much it takes to encode differences.

use crate::simd::{dispatch, Floats, Ints, Simd};

/// The factor for `cost_of_coefficients`, compared to one divided by the step.
pub const LOG_FACTOR: f32 = 3.6;

/// How many digits of the logarithms count.
const DIGITS: u32 = 13;

dispatch! {
    /// Puts the differences between samples and their prediction into rows of `width`, which is a
    /// multiple of four. The samples come with the distance between their rows.
    pub fn subtract(
        samples: (&[u16], usize),
        prediction: (&[u16], usize),
        width: usize,
        output: &mut [f32],
    ) = subtract_with;
    /// The sum of the squares. The number of values is a multiple of four.
    pub fn energy(values: &[f32]) -> f32 = energy_with;
    /// Adds the squares in rows of values to sums. Each sum is for a part with the same width, which
    /// is 4 or 8.
    pub fn add_energies(values: &[f32], stride: usize, width: usize, sums: &mut [f32])
        = add_energies_with;
    /// The sum of the squares, as far as people see them. The matrix has a factor for each value.
    fn energy_with_factors(values: &[f32], factors: &[f32]) -> f32 = energy_with_factors_with;
    /// Estimates how many bits coefficients cost, where lost detail also counts as bits. This is the
    /// sum of `log2(1 + (factor * coefficient)^2)`, which is close to the cost both for coefficients
    /// that become zero and for others. Their number is a multiple of eight.
    pub fn cost_of_coefficients(coefficients: &[f32], factor: f32) -> f32
        = cost_of_coefficients_with;
    fn cost_with_factors(coefficients: &[f32], factors: &[f32], factor: f32) -> f32
        = cost_with_factors_with;
}

/// The sum of the squares, as far as people see them. The matrix has a factor for each value.
pub fn visible_energy(values: &[f32], matrix: Option<&[f32]>) -> f32 {
    match matrix {
        Some(matrix) => energy_with_factors(values, matrix),
        None => energy(values),
    }
}

/// Like `cost_of_coefficients`, but multiplies them with a matrix first, if there is one.
pub fn cost_of_visible(coefficients: &[f32], matrix: Option<&[f32]>, factor: f32) -> f32 {
    match matrix {
        Some(matrix) => cost_with_factors(coefficients, matrix, factor),
        None => cost_of_coefficients(coefficients, factor),
    }
}

#[inline(always)]
fn subtract_with<S: Simd>(
    simd: S,
    (samples, stride): (&[u16], usize),
    (prediction, other_stride): (&[u16], usize),
    width: usize,
    output: &mut [f32],
) {
    /// The same for a row with less than 16 samples.
    #[inline(always)]
    fn subtract_few<const WIDTH: usize>(samples: &[u16], predicted: &[u16], output: &mut [f32]) {
        let (samples, predicted) = (&samples[..WIDTH], &predicted[..WIDTH]);
        let output = &mut output[..WIDTH];
        for i in 0..WIDTH {
            output[i] = f32::from(samples[i] as i16 - predicted[i] as i16);
        }
    }

    let rows = samples.chunks(stride).zip(prediction.chunks(other_stride));
    for (output, (samples, predicted)) in output.chunks_exact_mut(width).zip(rows) {
        match width {
            4 => subtract_few::<4>(samples, predicted, output),
            8 => subtract_few::<8>(samples, predicted, output),
            _ => {
                let rows = samples.chunks_exact(16).zip(predicted.chunks_exact(16));
                for (output, (samples, predicted)) in output.chunks_exact_mut(16).zip(rows) {
                    let differences = simd.load(samples) - simd.load(predicted);
                    let [first, second] = simd.to_floats(differences);
                    first.store(output);
                    second.store(&mut output[8..]);
                }
            }
        }
    }
}

#[inline(always)]
fn energy_with<S: Simd>(simd: S, values: &[f32]) -> f32 {
    let mut sums = simd.floats(0.0);
    let all = values.chunks_exact(8);
    let mut rest = 0.0;
    for &value in all.remainder() {
        rest += value * value;
    }
    for values in all {
        let values = simd.load_floats(values);
        sums = sums + values * values;
    }
    sums.sum() + rest
}

#[inline(always)]
fn add_energies_with<S: Simd>(
    simd: S,
    values: &[f32],
    stride: usize,
    width: usize,
    sums: &mut [f32],
) {
    for (x, sums) in (0..stride).step_by(8).zip(sums.chunks_mut(8 / width)) {
        if stride - x < 8 {
            for row in values.chunks_exact(stride) {
                for &value in &row[x..x + 4] {
                    sums[0] += value * value;
                }
            }
            continue;
        }
        let mut squares = simd.floats(0.0);
        for row in values.chunks_exact(stride) {
            let values = simd.load_floats(&row[x..]);
            squares = squares + values * values;
        }
        if width == 8 {
            sums[0] += squares.sum();
        } else {
            let mut output = [0.0; 8];
            squares.store(&mut output);
            for (sum, squares) in sums.iter_mut().zip(output.chunks_exact(4)) {
                *sum += squares[0] + squares[1] + squares[2] + squares[3];
            }
        }
    }
}

#[inline(always)]
fn energy_with_factors_with<S: Simd>(simd: S, values: &[f32], factors: &[f32]) -> f32 {
    let mut sums = simd.floats(0.0);
    for (values, factors) in values.chunks_exact(8).zip(factors.chunks_exact(8)) {
        let values = simd.load_floats(values) * simd.load_floats(factors);
        sums = sums + values * values;
    }
    sums.sum()
}

/// Turns numbers from 1 on into their logarithms, as whole numbers.
#[inline(always)]
fn logarithms<S: Simd>(simd: S, numbers: S::Floats) -> S::Ints {
    // The bits of a number are close to its logarithm, in units of 1 / 2^23. Those of the number
    // 1.0 are not zero.
    (simd.bits_of(numbers) - simd.ints(0x3F80_0000)).shift_right(23 - DIGITS)
}

#[inline(always)]
fn cost_of_coefficients_with<S: Simd>(simd: S, coefficients: &[f32], factor: f32) -> f32 {
    let (mut sums, one) = (simd.ints(0), simd.floats(1.0));
    for values in coefficients.chunks_exact(8) {
        let scaled = simd.load_floats(values).times(factor);
        sums = sums + logarithms(simd, one + scaled * scaled);
    }
    sums.sum() as f32 * (1.0 / (1 << DIGITS) as f32)
}

#[inline(always)]
fn cost_with_factors_with<S: Simd>(
    simd: S,
    coefficients: &[f32],
    factors: &[f32],
    factor: f32,
) -> f32 {
    let (mut sums, one) = (simd.ints(0), simd.floats(1.0));
    for (values, factors) in coefficients.chunks_exact(8).zip(factors.chunks_exact(8)) {
        let scaled = (simd.load_floats(values) * simd.load_floats(factors)).times(factor);
        sums = sums + logarithms(simd, one + scaled * scaled);
    }
    sums.sum() as f32 * (1.0 / (1 << DIGITS) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logarithms() {
        let exact = |values: &[f32]| values.iter().map(|v| (1.0 + v * v).log2()).sum::<f32>();
        let values = [0.0, 0.5, -1.0, 3.0, -100.0, 7.0, 0.1, 20.0];
        let result = cost_of_coefficients(&values, 1.0);
        assert!((result - exact(&values)).abs() < 0.09 * 8.0);
    }
}
