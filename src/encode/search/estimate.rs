//! Quick estimates of how much it takes to encode differences.

/// The factor for `cost_of_coefficients`, compared to one divided by the step.
pub const LOG_FACTOR: f32 = 3.6;

/// The sum of the squares.
pub fn energy(values: &[f32]) -> f32 {
    let mut sums = [0.0; 4];
    for values in values.chunks_exact(4) {
        for (sum, &value) in sums.iter_mut().zip(values) {
            *sum += value * value;
        }
    }
    sums.iter().sum()
}

/// The sum of the squares, as far as people see them. The matrix has a factor for each value.
pub fn visible_energy(values: &[f32], matrix: Option<&[f32]>) -> f32 {
    let Some(matrix) = matrix else { return energy(values) };
    let mut sums = [0.0; 4];
    for (values, factors) in values.chunks_exact(4).zip(matrix.chunks_exact(4)) {
        for i in 0..4 {
            let value = values[i] * factors[i];
            sums[i] += value * value;
        }
    }
    sums.iter().sum()
}

/// Estimates how many bits coefficients cost, where lost detail also counts as bits. This is the
/// sum of `log2(1 + (factor * coefficient)^2)`, which is close to the cost both for coefficients
/// that become zero and for others.
#[inline]
pub fn cost_of_coefficients(coefficients: &[f32], factor: f32) -> f32 {
    /// How many digits of the logarithms count.
    const DIGITS: u32 = 13;
    let mut sums = [0i32; 4];
    for values in coefficients.chunks_exact(4) {
        for (sum, &value) in sums.iter_mut().zip(values) {
            let scaled = value * factor;
            // The bits of a number are close to its logarithm, in units of 1 / 2^23. Those of the
            // number 1.0 are not zero.
            let bits = (1.0 + scaled * scaled).to_bits() as i32 - 0x3F80_0000;
            *sum += bits >> (23 - DIGITS);
        }
    }
    sums.iter().sum::<i32>() as f32 * (1.0 / (1 << DIGITS) as f32)
}

/// The same for coefficients that are multiplied with a matrix first, if there is one.
#[inline]
pub fn cost_of_visible(coefficients: &[f32], matrix: Option<&[f32]>, factor: f32) -> f32 {
    let Some(matrix) = matrix else { return cost_of_coefficients(coefficients, factor) };
    const DIGITS: u32 = 13;
    let mut sums = [0i32; 4];
    for (values, factors) in coefficients.chunks_exact(4).zip(matrix.chunks_exact(4)) {
        for i in 0..4 {
            let scaled = values[i] * factors[i] * factor;
            let bits = (1.0 + scaled * scaled).to_bits() as i32 - 0x3F80_0000;
            sums[i] += bits >> (23 - DIGITS);
        }
    }
    sums.iter().sum::<i32>() as f32 * (1.0 / (1 << DIGITS) as f32)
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
