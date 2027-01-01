//! Turns differences between samples into coefficients.

use crate::block::{TxSize, TxType};
use crate::simd::{dispatch, FloatSimd, Floats, Quads, Simd};
use crate::transform::Line;
use std::sync::LazyLock;

/// The most samples that a transform works with. Those of 64 samples in a direction only have
/// coefficients for the averages of two samples each.
pub(super) const MAX_AREA: usize = 32 * 32;

/// A square matrix with one row for each coefficient.
type Matrix<const N: usize> = [[f32; N]; N];

/// Takes over the rows of a matrix. They do not change the size of a signal.
fn scaled<const N: usize>(length: usize, factor: impl Fn(usize, usize) -> i8) -> Matrix<N> {
    let scale = 1.0 / (64.0 * (length as f32).sqrt());
    std::array::from_fn(|i| std::array::from_fn(|j| f32::from(factor(i, j)) * scale))
}

/// The factors of a cosine transform.
///
/// Cosine transforms are the same from both ends, except for the sign. So half of the coefficients
/// only need the sums of samples at the same distance from both ends, and the other half their
/// differences. This works again for the sums, down to four of them.
struct Cosine {
    four: [f32; 3],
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
fn multiply<V: Floats, const N: usize>(
    matrix: &Matrix<N>,
    rows: &[V; N],
    output: &mut [V],
    (first, step): (usize, usize),
) {
    // Four outputs at once, so that the processor does not have to wait for each sum.
    for (i, factors) in matrix.chunks_exact(4).enumerate() {
        let factors: &[[f32; N]; 4] = factors.try_into().expect("there are four rows");
        let mut sums = [rows[0]; 4];
        for k in 0..4 {
            sums[k] = rows[0].times(factors[k][0]);
        }
        for j in 1..N {
            for k in 0..4 {
                sums[k] = sums[k] + rows[j].times(factors[k][j]);
            }
        }
        for k in 0..4 {
            output[first + (4 * i + k) * step] = sums[k];
        }
    }
}

/// The sums and differences of samples at the same distance from both ends.
#[inline(always)]
fn fold<V: Floats, const N: usize, const HALF: usize>(rows: &[V; N]) -> ([V; HALF], [V; HALF]) {
    let (mut sums, mut differences) = ([rows[0]; HALF], [rows[0]; HALF]);
    for i in 0..HALF {
        sums[i] = rows[i] + rows[N - 1 - i];
        differences[i] = rows[i] - rows[N - 1 - i];
    }
    (sums, differences)
}

#[inline(always)]
fn cosine_4<V: Floats>(cosine: &Cosine, rows: &[V; 4], output: &mut [V], step: usize) {
    let [first, second, third] = cosine.four;
    let ([a, b], [c, d]) = fold::<V, 4, 2>(rows);
    output[0] = (a + b).times(first);
    output[step] = c.times(second) + d.times(third);
    output[2 * step] = (a - b).times(first);
    output[3 * step] = c.times(third) - d.times(second);
}

#[inline(always)]
fn cosine_8<V: Floats>(cosine: &Cosine, rows: &[V; 8], output: &mut [V], step: usize) {
    let (sums, differences) = fold::<V, 8, 4>(rows);
    cosine_4(cosine, &sums, output, 2 * step);
    multiply(&cosine.eight, &differences, output, (step, 2 * step));
}

/// Turns the coefficients of `cosine_8` back into samples.
#[inline(always)]
fn inverse_cosine_8<V: Floats>(cosine: &Cosine, rows: &[V; 8]) -> [V; 8] {
    let [first, second, third] = cosine.four;
    let (a, b) = ((rows[0] + rows[4]).times(first), (rows[0] - rows[4]).times(first));
    let c = rows[2].times(second) + rows[6].times(third);
    let d = rows[2].times(third) - rows[6].times(second);
    let sums = [a + c, b + d, b - d, a - c];
    let mut output = *rows;
    for i in 0..4 {
        let mut difference = rows[1].times(cosine.eight[0][i]);
        for j in 1..4 {
            difference = difference + rows[2 * j + 1].times(cosine.eight[j][i]);
        }
        output[i] = sums[i] + difference;
        output[7 - i] = sums[i] - difference;
    }
    output
}

#[inline(always)]
fn cosine_16<V: Floats>(cosine: &Cosine, rows: &[V; 16], output: &mut [V], step: usize) {
    let (sums, differences) = fold::<V, 16, 8>(rows);
    cosine_8(cosine, &sums, output, 2 * step);
    multiply(&cosine.sixteen, &differences, output, (step, 2 * step));
}

/// A transform of columns, as many at a time as a vector has numbers.
trait Columns: Sized {
    fn cosine(&self, output: &mut Self);
    fn sine(&self, is_flipped: bool, output: &mut Self);
}

impl<V: Floats> Columns for [V; 4] {
    #[inline(always)]
    fn cosine(&self, output: &mut Self) {
        cosine_4(&FACTORS.cosine[0], self, output, 1);
    }

    #[inline(always)]
    fn sine(&self, is_flipped: bool, output: &mut Self) {
        multiply(&FACTORS.sine_4[usize::from(is_flipped)], self, output, (0, 1));
    }
}

impl<V: Floats> Columns for [V; 8] {
    #[inline(always)]
    fn cosine(&self, output: &mut Self) {
        cosine_8(&FACTORS.cosine[1], self, output, 1);
    }

    #[inline(always)]
    fn sine(&self, is_flipped: bool, output: &mut Self) {
        multiply(&FACTORS.sine_8[usize::from(is_flipped)], self, output, (0, 1));
    }
}

impl<V: Floats> Columns for [V; 16] {
    #[inline(always)]
    fn cosine(&self, output: &mut Self) {
        cosine_16(&FACTORS.cosine[2], self, output, 1);
    }

    #[inline(always)]
    fn sine(&self, is_flipped: bool, output: &mut Self) {
        multiply(&FACTORS.sine_16[usize::from(is_flipped)], self, output, (0, 1));
    }
}

impl<V: Floats> Columns for [V; 32] {
    #[inline(always)]
    fn cosine(&self, output: &mut Self) {
        let cosine = &FACTORS.cosine[3];
        let (sums, differences) = fold::<V, 32, 16>(self);
        cosine_16(cosine, &sums, output, 2);
        multiply(&cosine.thirty_two, &differences, output, (1, 2));
    }

    #[inline(always)]
    fn sine(&self, _: bool, output: &mut Self) {
        // There are no sine transforms of this length.
        *output = *self;
    }
}

/// Transforms the columns, and then swaps rows and columns. The input has rows of `width`, and the
/// output has rows of `N`. Both are at least as long as a vector.
#[inline(always)]
fn transform_columns<S: FloatSimd, const N: usize>(
    simd: S,
    line: Line,
    width: usize,
    input: &[f32],
    output: &mut [f32],
) where
    [S::Floats; N]: Columns,
{
    let count = S::Floats::COUNT;
    let (input, output) = (&input[..N * width], &mut output[..N * width]);
    for x in (0..width).step_by(count) {
        let mut columns = [simd.floats(0.0); N];
        for (y, column) in columns.iter_mut().enumerate() {
            *column = simd.load_floats(&input[y * width + x..]);
        }
        let mut result = columns;
        match line {
            Line::Dct => columns.cosine(&mut result),
            Line::Adst => columns.sine(false, &mut result),
            Line::Flip => columns.sine(true, &mut result),
            _ => {}
        }
        for (y, rows) in result.chunks_exact_mut(count).enumerate() {
            S::Floats::transpose(rows);
            for (i, row) in rows.iter().enumerate() {
                row.store(&mut output[(x + i) * N + y * count..]);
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
    let (columns, rows) = kind.lines();
    transform_lines(columns, (width, height), differences, &mut buffers.0);
    transform_lines(rows, (height, width), &buffers.0, output);
}

dispatch! {
    /// Transforms the columns, and then swaps rows and columns. The size has a width and a height.
    fn transform_lines(line: Line, size: (usize, usize), input: &[f32], output: &mut [f32])
        = transform_lines_with;
    /// Turns the coefficients of a cosine transform of 8x8 samples back into samples.
    pub(super) fn invert_square(values: &mut [f32; 64]) = invert_square_with;
}

#[inline(always)]
fn transform_lines_with<S: Simd>(
    simd: S,
    line: Line,
    (width, height): (usize, usize),
    input: &[f32],
    output: &mut [f32],
) {
    match (height, width) {
        (4, _) => transform_columns::<_, 4>(Quads, line, width, input, output),
        (8, 4) => transform_columns::<_, 8>(Quads, line, width, input, output),
        (8, _) => transform_columns::<_, 8>(simd, line, width, input, output),
        (16, 4) => transform_columns::<_, 16>(Quads, line, width, input, output),
        (16, _) => transform_columns::<_, 16>(simd, line, width, input, output),
        (_, 4) => transform_columns::<_, 32>(Quads, line, width, input, output),
        _ => transform_columns::<_, 32>(simd, line, width, input, output),
    }
}

#[inline(always)]
fn invert_square_with<S: Simd>(simd: S, values: &mut [f32; 64]) {
    let cosine = &FACTORS.cosine[1];
    let count = S::Floats::COUNT;
    for _ in 0..2 {
        // The first time gives the columns, and the second time the rows.
        let mut rows = [simd.floats(0.0); 8];
        for (row, values) in rows.iter_mut().zip(values.chunks_exact(count)) {
            *row = simd.load_floats(values);
        }
        let mut result = inverse_cosine_8(cosine, &rows);
        S::Floats::transpose(&mut result);
        for (row, values) in result.iter().zip(values.chunks_exact_mut(count)) {
            row.store(values);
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
