//! Turns differences between samples into coefficients.

use crate::block::{TxSize, TxType};
use crate::transform::Line;
use std::ops::{Add, Mul, Sub};
use std::sync::LazyLock;

/// The most samples that a transform works with. Those of 64 samples in a direction only have
/// coefficients for the averages of two samples each.
pub(super) const MAX_AREA: usize = 32 * 32;

/// Four values that are computed together. Compilers turn this into vector instructions.
#[derive(Clone, Copy)]
#[repr(align(16))]
struct Lanes([f32; 4]);

impl Lanes {
    const ZERO: Lanes = Lanes([0.0; 4]);
}

impl Add for Lanes {
    type Output = Lanes;

    #[inline(always)]
    fn add(self, other: Lanes) -> Lanes {
        let (a, b) = (self.0, other.0);
        Lanes([a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]])
    }
}

impl Sub for Lanes {
    type Output = Lanes;

    #[inline(always)]
    fn sub(self, other: Lanes) -> Lanes {
        let (a, b) = (self.0, other.0);
        Lanes([a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]])
    }
}

impl Mul for Lanes {
    type Output = Lanes;

    #[inline(always)]
    fn mul(self, other: Lanes) -> Lanes {
        let (a, b) = (self.0, other.0);
        Lanes([a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]])
    }
}

/// A square matrix with one row for each coefficient.
type Matrix<const N: usize> = [[Lanes; N]; N];

/// Takes over the rows of a matrix. They do not change the size of a signal.
fn scaled<const N: usize>(length: usize, factor: impl Fn(usize, usize) -> i8) -> Matrix<N> {
    let scale = 1.0 / (64.0 * (length as f32).sqrt());
    std::array::from_fn(|i| std::array::from_fn(|j| Lanes([f32::from(factor(i, j)) * scale; 4])))
}

/// The factors of a cosine transform.
///
/// Cosine transforms are the same from both ends, except for the sign. So half of the coefficients
/// only need the sums of samples at the same distance from both ends, and the other half their
/// differences. This works again for the sums, down to four of them.
struct Cosine {
    four: [Lanes; 3],
    eight: Matrix<4>,
    sixteen: Matrix<8>,
    thirty_two: Matrix<16>,
}

impl Cosine {
    fn new(length: usize) -> Self {
        let matrix = Line::Dct.matrix(length);
        let factor =
            |row: usize, column: usize| matrix.get(row * length + column).map_or(0, |&f| f);
        // The rows for the differences, if this is a part for `count` samples.
        let rows = |count: usize| {
            move |i: usize, j: usize| {
                if count > length {
                    0
                } else {
                    factor((2 * i + 1) * length / count, j)
                }
            }
        };
        let first: Matrix<1> = scaled(length, |_, _| factor(0, 0));
        let second: Matrix<2> = scaled(length, |_, j| factor(length / 4, j));
        Cosine {
            four: [first[0][0], second[0][0], second[0][1]],
            eight: scaled(length, rows(8)),
            sixteen: scaled(length, rows(16)),
            thirty_two: scaled(length, rows(32)),
        }
    }
}

/// All factors, by the base two logarithm of the length minus two for cosine transforms.
struct Factors {
    cosine: [Cosine; 4],
    sine_4: [Matrix<4>; 2],
    sine_8: [Matrix<8>; 2],
    sine_16: [Matrix<16>; 2],
}

static FACTORS: LazyLock<Factors> = LazyLock::new(|| {
    fn sines<const N: usize>() -> [Matrix<N>; 2] {
        [Line::Adst, Line::Flip].map(|line| {
            let matrix = line.matrix(N);
            scaled(N, |i, j| matrix[i * N + j])
        })
    }
    Factors {
        cosine: [4, 8, 16, 32].map(Cosine::new),
        sine_4: sines(),
        sine_8: sines(),
        sine_16: sines(),
    }
});

/// Each output is a sum of all rows, with the factors in a row of the matrix. The outputs start at
/// `first` and have the distance `step`.
#[inline(always)]
fn multiply<const N: usize>(
    matrix: &Matrix<N>,
    rows: &[Lanes; N],
    output: &mut [Lanes],
    (first, step): (usize, usize),
) {
    for (factors, output) in matrix.iter().zip(output.iter_mut().skip(first).step_by(step)) {
        let mut sum = Lanes::ZERO;
        for i in 0..N {
            sum = sum + rows[i] * factors[i];
        }
        *output = sum;
    }
}

/// The sums and differences of samples at the same distance from both ends.
#[inline(always)]
fn fold<const N: usize, const HALF: usize>(rows: &[Lanes; N]) -> ([Lanes; HALF], [Lanes; HALF]) {
    let (mut sums, mut differences) = ([Lanes::ZERO; HALF], [Lanes::ZERO; HALF]);
    for i in 0..HALF {
        sums[i] = rows[i] + rows[N - 1 - i];
        differences[i] = rows[i] - rows[N - 1 - i];
    }
    (sums, differences)
}

#[inline(always)]
fn cosine_4(cosine: &Cosine, rows: &[Lanes; 4], output: &mut [Lanes], step: usize) {
    let [first, second, third] = cosine.four;
    let ([a, b], [c, d]) = fold::<4, 2>(rows);
    output[0] = (a + b) * first;
    output[step] = c * second + d * third;
    output[2 * step] = (a - b) * first;
    output[3 * step] = c * third - d * second;
}

#[inline(always)]
fn cosine_8(cosine: &Cosine, rows: &[Lanes; 8], output: &mut [Lanes], step: usize) {
    let (sums, differences) = fold::<8, 4>(rows);
    cosine_4(cosine, &sums, output, 2 * step);
    multiply(&cosine.eight, &differences, output, (step, 2 * step));
}

/// Turns the coefficients of `cosine_8` back into samples.
#[inline(always)]
fn inverse_cosine_8(cosine: &Cosine, rows: &[Lanes; 8]) -> [Lanes; 8] {
    let [first, second, third] = cosine.four;
    let (a, b) = ((rows[0] + rows[4]) * first, (rows[0] - rows[4]) * first);
    let (c, d) = (rows[2] * second + rows[6] * third, rows[2] * third - rows[6] * second);
    let sums = [a + c, b + d, b - d, a - c];
    let mut differences = [Lanes::ZERO; 4];
    for (factors, row) in cosine.eight.iter().zip(rows.iter().skip(1).step_by(2)) {
        for i in 0..4 {
            differences[i] = differences[i] + *row * factors[i];
        }
    }
    let mut output = [Lanes::ZERO; 8];
    for i in 0..4 {
        output[i] = sums[i] + differences[i];
        output[7 - i] = sums[i] - differences[i];
    }
    output
}

#[inline(always)]
fn cosine_16(cosine: &Cosine, rows: &[Lanes; 16], output: &mut [Lanes], step: usize) {
    let (sums, differences) = fold::<16, 8>(rows);
    cosine_8(cosine, &sums, output, 2 * step);
    multiply(&cosine.sixteen, &differences, output, (step, 2 * step));
}

/// A transform of columns with `N` samples, four columns at a time. These functions are not
/// inlined because compilers only find good instructions for them alone.
trait Columns: Sized {
    fn cosine(&self, output: &mut Self);
    fn sine(&self, is_flipped: bool, output: &mut Self);
}

impl Columns for [Lanes; 4] {
    #[inline(never)]
    fn cosine(&self, output: &mut Self) {
        cosine_4(&FACTORS.cosine[0], self, output, 1);
    }

    #[inline(never)]
    fn sine(&self, is_flipped: bool, output: &mut Self) {
        multiply(&FACTORS.sine_4[usize::from(is_flipped)], self, output, (0, 1));
    }
}

impl Columns for [Lanes; 8] {
    #[inline(never)]
    fn cosine(&self, output: &mut Self) {
        cosine_8(&FACTORS.cosine[1], self, output, 1);
    }

    #[inline(never)]
    fn sine(&self, is_flipped: bool, output: &mut Self) {
        multiply(&FACTORS.sine_8[usize::from(is_flipped)], self, output, (0, 1));
    }
}

impl Columns for [Lanes; 16] {
    #[inline(never)]
    fn cosine(&self, output: &mut Self) {
        cosine_16(&FACTORS.cosine[2], self, output, 1);
    }

    #[inline(never)]
    fn sine(&self, is_flipped: bool, output: &mut Self) {
        multiply(&FACTORS.sine_16[usize::from(is_flipped)], self, output, (0, 1));
    }
}

impl Columns for [Lanes; 32] {
    #[inline(never)]
    fn cosine(&self, output: &mut Self) {
        let cosine = &FACTORS.cosine[3];
        let (sums, differences) = fold::<32, 16>(self);
        cosine_16(cosine, &sums, output, 2);
        multiply(&cosine.thirty_two, &differences, output, (1, 2));
    }

    fn sine(&self, _: bool, output: &mut Self) {
        // There are no sine transforms of this length.
        *output = *self;
    }
}

/// Transforms the columns, and then swaps rows and columns. The input has rows of `width`, and the
/// output has rows of `N`.
fn transform_columns<const N: usize>(line: Line, width: usize, input: &[f32], output: &mut [f32])
where
    [Lanes; N]: Columns,
{
    let (mut columns, mut result) = ([Lanes::ZERO; N], [Lanes::ZERO; N]);
    for (x, output) in output.chunks_exact_mut(4 * N).enumerate().take(width / 4) {
        for (column, row) in columns.iter_mut().zip(input.chunks_exact(width)) {
            column.0.copy_from_slice(&row[4 * x..4 * x + 4]);
        }
        match line {
            Line::Dct => columns.cosine(&mut result),
            Line::Adst => columns.sine(false, &mut result),
            Line::Flip => columns.sine(true, &mut result),
            _ => result = columns,
        }
        for (y, rows) in result.chunks_exact(4).enumerate() {
            for i in 0..4 {
                let row = [rows[0].0[i], rows[1].0[i], rows[2].0[i], rows[3].0[i]];
                output[i * N + 4 * y..][..4].copy_from_slice(&row);
            }
        }
    }
}

/// Room for the steps of a transform.
pub(super) struct Buffers([f32; MAX_AREA]);

impl Default for Buffers {
    fn default() -> Self {
        Buffers([0.0; MAX_AREA])
    }
}

/// Transforms the differences between samples and their prediction. Both are in rows of
/// `size.coded().width()`. The coefficients have the same size as the differences: the sum of all
/// squares stays the same.
pub(super) fn transform(
    size: TxSize,
    kind: TxType,
    differences: &[f32],
    output: &mut [f32],
    buffers: &mut Buffers,
) {
    let coded = size.coded();
    let (width, height) = (coded.width(), coded.height());
    let area = width * height;
    let middle = &mut buffers.0[..area];
    let transform_columns = |length: usize| match length {
        4 => transform_columns::<4>,
        8 => transform_columns::<8>,
        16 => transform_columns::<16>,
        _ => transform_columns::<32>,
    };
    let (columns, rows) = kind.lines();
    transform_columns(height)(columns, width, &differences[..area], middle);
    transform_columns(width)(rows, height, middle, &mut output[..area]);
}

/// Turns the coefficients of a cosine transform of 8x8 samples back into samples.
pub(super) fn invert_square(values: &mut [f32; 64]) {
    let cosine = &FACTORS.cosine[1];
    for _ in 0..2 {
        // The first time gives the columns, and the second time the rows.
        let input = *values;
        for (x, output) in values.chunks_exact_mut(32).enumerate() {
            let mut rows = [Lanes::ZERO; 8];
            for (row, input) in rows.iter_mut().zip(input.chunks_exact(8)) {
                row.0.copy_from_slice(&input[4 * x..4 * x + 4]);
            }
            let result = inverse_cosine_8(cosine, &rows);
            for (i, output) in output.chunks_exact_mut(8).enumerate() {
                for (output, row) in output.iter_mut().zip(&result) {
                    *output = row.0[i];
                }
            }
        }
    }
}

/// Sums up the samples that a transform repeats, so that `differences` has rows of
/// `size.coded().width()`. The input has rows of `size.width()`.
pub(super) fn shrink(size: TxSize, input: &[f32], differences: &mut [f32]) {
    let coded = size.coded();
    let (width, height) = (size.width(), size.height());
    let (repeat_x, repeat_y) = (width / coded.width(), height / coded.height());
    let output = &mut differences[..coded.width() * coded.height()];
    if repeat_x * repeat_y == 1 {
        output.copy_from_slice(&input[..width * height]);
        return;
    }
    let scale = 1.0 / ((repeat_x * repeat_y) as f32).sqrt();
    let rows = input.chunks_exact(repeat_y * width).zip(output.chunks_exact_mut(coded.width()));
    for (rows, output) in rows {
        output.fill(0.0);
        for row in rows.chunks_exact(width) {
            for (sum, samples) in output.iter_mut().zip(row.chunks_exact(repeat_x)) {
                *sum += samples.iter().sum::<f32>() * scale;
            }
        }
    }
}

/// Turns four differences into coefficients without any loss.
#[inline(always)]
fn walsh_line([mut a, mut b, mut c, mut d]: [i32; 4]) -> [i32; 4] {
    a += b;
    d -= c;
    let e = (a - d) >> 1;
    b = e - b;
    c = e - c;
    a -= c;
    d += b;
    [a, c, d, b]
}

/// The Walsh-Hadamard transform for 4x4 samples, which loses nothing.
pub(super) fn transform_lossless(differences: &[i32; 16]) -> [i32; 16] {
    let mut values = *differences;
    for column in 0..4 {
        let line = walsh_line(std::array::from_fn(|i| values[4 * i + column]));
        line.iter().enumerate().for_each(|(i, &value)| values[4 * i + column] = value);
    }
    for row in values.chunks_exact_mut(4) {
        row.copy_from_slice(&walsh_line([row[0], row[1], row[2], row[3]]));
    }
    values
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::transform::invert;

    fn sizes() -> impl Iterator<Item = TxSize> {
        (2..=6).flat_map(|width| (2..=6).map(move |height| TxSize::new(width, height)))
    }

    fn can_have(size: TxSize, kind: TxType) -> bool {
        let (columns, rows) = kind.lines();
        let fits = |line, length| length <= 16 || matches!(line, Line::Dct | Line::Identity);
        fits(columns, size.height())
            && fits(rows, size.width())
            && (kind == TxType::DctDct || size.outer_square() < 4)
    }

    /// Transforms can be undone, for all sizes and types.
    #[test]
    fn there_and_back() {
        let mut random = Random::new(3);
        for size in sizes() {
            for kind in TxType::ALL.into_iter().filter(|&kind| can_have(size, kind)) {
                let coded = size.coded();
                let area = coded.width() * coded.height();
                let (repeat_x, repeat_y) =
                    (size.width() / coded.width(), size.height() / coded.height());
                let small: Vec<f32> = (0..area).map(|_| random.below(256) as f32 - 128.0).collect();
                let differences: Vec<f32> = (0..size.width() * size.height())
                    .map(|i| {
                        let (x, y) = (i % size.width(), i / size.width());
                        small[y / repeat_y * coded.width() + x / repeat_x]
                    })
                    .collect();
                let mut shrunk = [0.0; MAX_AREA];
                shrink(size, &differences, &mut shrunk);
                let mut output = [0.0; MAX_AREA];
                transform(size, kind, &shrunk, &mut output, &mut Buffers::default());

                let energy = |values: &[f32]| values.iter().map(|value| value * value).sum::<f32>();
                let ratio = energy(&output[..area]) / energy(&differences);
                assert!((ratio - 1.0).abs() < 0.02, "{size:?} {kind:?}: {ratio}");

                // The scale for the decoder, see `shift` in `scale_coefficients`.
                let whole = size.width() * size.height();
                let scale = 8 >> (u32::from(whole > 256) + u32::from(whole > 1024));
                let values: Vec<i32> =
                    output.iter().map(|value| (value * scale as f32).round() as i32).collect();
                let mut inverted = [0; MAX_AREA];
                invert(size, kind, false, false, 10, &values, &mut inverted);
                for (&value, &expected) in inverted.iter().zip(&small) {
                    let error = (value as f32 - expected).abs();
                    assert!(error <= 4.0, "{size:?} {kind:?}: {value} instead of {expected}");
                }
            }
        }
    }

    #[test]
    fn squares_there_and_back() {
        let mut random = Random::new(5);
        let samples: [f32; 64] = std::array::from_fn(|_| random.below(256) as f32);
        let mut output = [0.0; 64];
        let size = TxSize::new(3, 3);
        transform(size, TxType::DctDct, &samples, &mut output, &mut Buffers::default());
        invert_square(&mut output);
        for (value, expected) in output.iter().zip(&samples) {
            // The factors are rounded.
            assert!((value - expected).abs() < 2.0, "{value} instead of {expected}");
        }
    }

    #[test]
    fn lossless() {
        let mut random = Random::new(4);
        for _ in 0..1000 {
            let differences = std::array::from_fn(|_| random.below(2047) as i32 - 1023);
            let values = transform_lossless(&differences).map(|value| value << 3);
            let mut output = [0; 16];
            invert(TxSize::T4X4, TxType::DctDct, false, true, 10, &values, &mut output);
            assert_eq!(output, differences);
        }
    }
}
