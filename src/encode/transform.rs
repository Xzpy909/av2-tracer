//! Turns differences between samples into coefficients.

use crate::block::{TxSize, TxType};
use crate::transform::Line;
use std::sync::LazyLock;

/// The most samples that a transform works with. Those of 64 samples in a direction only have
/// coefficients for the averages of two samples each.
pub(super) const MAX_AREA: usize = 32 * 32;

/// The matrices of transforms in one direction, by the base two logarithm of the length minus two.
/// They have one row for each coefficient, and do not change the size of a signal.
struct Matrices {
    cosine: [Vec<f32>; 4],
    sine: [Vec<f32>; 3],
    flipped_sine: [Vec<f32>; 3],
}

static MATRICES: LazyLock<Matrices> = LazyLock::new(|| {
    let scaled = |line: Line, length_log2: usize| -> Vec<f32> {
        let length = 1 << length_log2;
        let scale = 1.0 / (64.0 * (length as f32).sqrt());
        let matrix = &line.matrix(length)[..length * length];
        matrix.iter().map(|&factor| f32::from(factor) * scale).collect()
    };
    Matrices {
        cosine: [2, 3, 4, 5].map(|log2| scaled(Line::Dct, log2)),
        sine: [2, 3, 4].map(|log2| scaled(Line::Adst, log2)),
        flipped_sine: [2, 3, 4].map(|log2| scaled(Line::Flip, log2)),
    }
});

/// Transforms the columns of `samples`, which are in rows of `width`. This changes `samples`.
#[inline(always)]
fn transform_columns(line: Line, width: usize, samples: &mut [f32], output: &mut [f32]) {
    let height = samples.len() / width;
    let size = height.ilog2() as usize - 2;
    let matrices = &*MATRICES;
    match line {
        Line::Adst => multiply(&matrices.sine[size], width, samples, output),
        Line::Flip => multiply(&matrices.flipped_sine[size], width, samples, output),
        Line::Dct => transform_cosine(&matrices.cosine[size], width, samples, output),
        _ => output.copy_from_slice(samples),
    }
}

/// Each row of the output is a sum of all rows of samples, with the factors in a row of the matrix.
#[inline(always)]
fn multiply(matrix: &[f32], width: usize, samples: &[f32], output: &mut [f32]) {
    let height = samples.len() / width;
    let rows = output.chunks_exact_mut(width).zip(matrix.chunks_exact(height));
    for (output, factors) in rows {
        add_rows(output, factors, samples.chunks_exact(width));
    }
}

/// Sums up rows of samples, each with a factor.
#[inline(always)]
fn add_rows<'a>(
    output: &mut [f32],
    factors: &[f32],
    rows: impl DoubleEndedIterator<Item = &'a [f32]>,
) {
    output.fill(0.0);
    for (&factor, row) in factors.iter().zip(rows) {
        output.iter_mut().zip(row).for_each(|(sum, &sample)| *sum += factor * sample);
    }
}

/// Cosine transforms are the same from both ends, except for the sign. So half of the coefficients
/// only need the sums of samples at the same distance from both ends, and the other half their
/// differences. This works again for the sums.
#[inline(always)]
fn transform_cosine(matrix: &[f32], width: usize, samples: &mut [f32], output: &mut [f32]) {
    let height = samples.len() / width;
    let mut count = height;
    let mut step = 1;
    while count > 1 {
        let half = count / 2;
        let (first, second) = samples[..count * width].split_at_mut(half * width);
        for (a, b) in first.chunks_exact_mut(width).zip(second.chunks_exact_mut(width).rev()) {
            for (a, b) in a.iter_mut().zip(b) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        for i in 0..half {
            let row = (2 * i + 1) * step;
            let factors = &matrix[row * height..][..half];
            let rows = second.chunks_exact(width).rev();
            add_rows(&mut output[row * width..][..width], factors, rows);
        }
        count = half;
        step *= 2;
    }
    add_rows(&mut output[..width], &matrix[..1], samples[..width].chunks_exact(width));
}

/// Swaps rows and columns. `input` has rows of `width`.
#[inline(always)]
fn transpose(width: usize, input: &[f32], output: &mut [f32]) {
    let height = input.len() / width;
    for (y, row) in input.chunks_exact(width).enumerate() {
        for (x, &value) in row.iter().enumerate() {
            output[x * height + y] = value;
        }
    }
}

/// Room for the steps of a transform.
pub(super) struct Buffers([[f32; MAX_AREA]; 2]);

impl Default for Buffers {
    fn default() -> Self {
        Buffers([[0.0; MAX_AREA]; 2])
    }
}

/// Transforms the differences between samples and their prediction. Both are in rows of
/// `size.coded().width()`. The coefficients have the same size as the differences: the sum of all
/// squares stays the same. This changes the differences.
pub(super) fn transform(
    size: TxSize,
    kind: TxType,
    differences: &mut [f32],
    output: &mut [f32],
    buffers: &mut Buffers,
) {
    let coded = size.coded();
    let (width, height) = (coded.width(), coded.height());
    let area = width * height;
    let [first, second] = &mut buffers.0;
    let (first, second) = (&mut first[..area], &mut second[..area]);
    let (columns, rows) = kind.lines();
    transform_columns(columns, width, &mut differences[..area], first);
    transpose(width, first, second);
    transform_columns(rows, height, second, first);
    transpose(height, first, &mut output[..area]);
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
                transform(size, kind, &mut shrunk, &mut output, &mut Buffers::default());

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
