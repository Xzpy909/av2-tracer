//! Turns coefficients into the difference between the samples and their prediction.

use crate::block::{Mode, TxSize, TxType};
use crate::simd::{dispatch, Simd};
use crate::tables::quantizer::MATRICES;
use crate::tables::transforms::*;

/// How to scale the coefficients of a transform.
pub(crate) struct Scale<'a> {
    /// For the first coefficient, and for the others.
    pub dc: u32,
    pub ac: u32,
    /// More exact scales for each coefficient, in units of 1/32.
    pub matrix: Option<&'a [u8]>,
    /// By how much to divide afterwards, as a shift.
    pub shift: u32,
}

/// The step between the levels of coefficients, for a quantizer index.
pub(crate) fn quantizer_step(index: usize, change: i32, max_index: usize) -> u32 {
    const STEPS: [u32; 25] = [
        64, 40, 41, 43, 44, 45, 47, 48, 49, 51, 52, 54, 55, 57, 59, 60, 62, 64, 66, 68, 70, 72, 74,
        76, 78,
    ];
    if index == 0 && change <= 0 {
        return STEPS[0];
    }
    let index = (index as i32 + change).clamp(1, max_index as i32) as usize - 1;
    STEPS[index % 24 + 1] << (index / 24)
}

/// The largest absolute value of coefficients, as a power of two.
fn coefficient_bits(bit_depth: u8) -> u32 {
    7 + u32::from(bit_depth)
}

#[inline(always)]
fn clamp_bits(value: i32, bits: u32) -> i32 {
    value.clamp(-(1 << bits), (1 << bits) - 1)
}

#[inline(always)]
pub(crate) fn round_shift(value: i32, shift: u32) -> i32 {
    (value + (1 << shift >> 1)) >> shift
}

/// Like `round_shift`, but the same for negative and positive values.
#[inline(always)]
pub(crate) fn round_shift_even(value: i32, shift: u32) -> i32 {
    let size = round_shift(value.abs(), shift);
    if value < 0 {
        -size
    } else {
        size
    }
}

/// Where the matrix for a transform of up to 32x32 samples starts.
pub(crate) fn matrix_offset(size: TxSize) -> usize {
    match (size.width(), size.height()) {
        (4, 4) => 0,
        (8, 8) => 16,
        (16, 16) => 80,
        (32, 32) => 336,
        (4, 8) => 1360,
        (8, 4) => 1392,
        (8, 16) => 1424,
        (16, 8) => 1552,
        (16, 32) => 1680,
        (32, 16) => 2192,
        (4, 16) => 2704,
        (16, 4) => 2768,
        (8, 32) => 2832,
        (32, 8) => 3088,
        (4, _) => 3344,
        _ => 3472,
    }
}

/// The matrices of the specification for a level, for transforms of all sizes.
pub(crate) fn all_matrices(level: u8, is_chroma: bool) -> &'static [u8] {
    &MATRICES[usize::from(level)][usize::from(is_chroma)]
}

/// The matrix of the specification for a level.
pub(crate) fn matrix(level: u8, is_chroma: bool, size: TxSize) -> &'static [u8] {
    &MATRICES[usize::from(level)][usize::from(is_chroma)][matrix_offset(size.coded())..]
}

/// Scales the coefficients of a transform.
pub(crate) fn scale(scale: &Scale, bit_depth: u8, values: &mut [i32]) {
    const STEP_BITS: u32 = 3;
    let bits = coefficient_bits(bit_depth);
    for (i, value) in values.iter_mut().enumerate() {
        if *value == 0 {
            continue;
        }
        let mut step = if i == 0 { scale.dc } else { scale.ac };
        if let Some(matrix) = scale.matrix {
            step = (step * u32::from(matrix[i]) + 16) >> 5;
        }
        let scaled = value.unsigned_abs().wrapping_mul(step) & 0xff_ffff;
        let scaled = (((scaled + (1 << STEP_BITS >> 1)) >> STEP_BITS) >> scale.shift) as i32;
        *value = clamp_bits(if *value < 0 { -scaled } else { scaled }, bits);
    }
}

/// Turns the plane between both chroma planes by one of a few angles. They start at 1.
pub(crate) fn rotate_chroma(rotation: usize, bit_depth: u8, u: &mut [i32], v: &mut [i32]) {
    const ANGLES: [(i32, i32); 6] =
        [(181, 181), (222, 128), (128, 222), (181, -181), (222, -128), (128, -222)];
    let (cosine, sine) = ANGLES[rotation - 1];
    let bits = coefficient_bits(bit_depth);
    for (u, v) in u.iter_mut().zip(v) {
        let turned = (*u * cosine - *v * sine, *u * sine + *v * cosine);
        *u = clamp_bits(round_shift_even(turned.0, 8), bits);
        *v = clamp_bits(round_shift_even(turned.1, 8), bits);
    }
}

/// A second transform for the coefficients with the lowest frequencies.
#[derive(Clone, Copy)]
pub(crate) struct Secondary {
    /// The kernel, for some modes the order of kernels, and a number that starts at 1.
    pub mode: Mode,
    pub set: usize,
    pub number: usize,
    pub kind: TxType,
}

/// What a second transform does with a transform of some size.
pub(crate) struct Kernel {
    /// In rows of `length`. There is one row for each coefficient in the stream.
    pub factors: &'static [i8],
    /// How many values there are after it is undone, and how many coefficients in the stream.
    pub length: usize,
    pub count: usize,
    /// The places of these values, in rows of the width of the transform.
    pub places: [u16; 48],
    /// A number for each list of factors.
    pub index: usize,
}

/// How many coefficients a transform can have at most before a second one.
pub(crate) fn secondary_limit(size: TxSize, kind: TxType) -> usize {
    let is_large = size.width().min(size.height()) >= 8;
    match is_large {
        false => 8,
        true if kind == TxType::AdstAdst || size == TxSize::new(3, 3) => 20,
        true => 32,
    }
}

impl Secondary {
    /// Finds the factors.
    pub fn kernel(&self, size: TxSize) -> Kernel {
        /// The best sets of kernels for each mode, starting with the most probable one.
        const SETS: [[u8; 7]; 12] = [
            [6, 1, 0, 5, 4, 3, 2],
            [1, 6, 0, 4, 2, 5, 3],
            [1, 6, 0, 4, 2, 5, 3],
            [2, 6, 0, 5, 1, 4, 3],
            [3, 4, 6, 1, 0, 2, 5],
            [4, 1, 3, 6, 0, 5, 2],
            [4, 1, 3, 6, 0, 5, 2],
            [5, 0, 6, 2, 1, 4, 3],
            [5, 0, 6, 2, 1, 4, 3],
            [6, 1, 0, 5, 4, 3, 2],
            [1, 6, 0, 4, 2, 5, 3],
            [1, 6, 0, 4, 2, 5, 3],
        ];
        const SINE_SETS: [[u8; 4]; 12] = [
            [3, 1, 0, 2],
            [1, 3, 0, 2],
            [1, 3, 0, 2],
            [1, 3, 0, 2],
            [0, 2, 3, 1],
            [2, 1, 0, 3],
            [2, 1, 0, 3],
            [1, 0, 3, 2],
            [1, 0, 3, 2],
            [3, 1, 0, 2],
            [1, 3, 0, 2],
            [1, 3, 0, 2],
        ];
        const ORDER_4X4: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
        const ORDER_8X8: [u8; 64] = [
            0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34,
            27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37,
            44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
        ];

        let is_sine = self.kind == TxType::AdstAdst;
        let is_large = size.width().min(size.height()) >= 8;
        let mode = self.mode as usize;
        let mut kernel = match is_large && is_sine {
            true => usize::from(SINE_SETS[mode][self.set]),
            false => usize::from(SETS[mode][self.set]),
        };
        if is_sine {
            kernel += 7;
        }
        let number = self.number - 1;
        let is_transposed =
            matches!(self.mode, Mode::Horizontal | Mode::D157 | Mode::D67 | Mode::SmoothHorizontal);
        let (factors, length) = match is_large {
            true => (SECONDARY_8X8[kernel][number].as_flattened(), 48),
            false => (SECONDARY_4X4[kernel][number].as_flattened(), 16),
        };

        let mut places = [0; 48];
        let width_log2 = size.coded().width_log2();
        let side_log2 = if is_large { 3 } else { 2 };
        for (i, place) in places[..length].iter_mut().enumerate() {
            let position = if is_large {
                ORDER_8X8[usize::from(SECONDARY_SCAN[kernel][number][i])]
            } else {
                ORDER_4X4[i]
            };
            let position = usize::from(position);
            let (mut row, mut column) = (position >> side_log2, position & ((1 << side_log2) - 1));
            if is_transposed {
                (row, column) = (column, row);
            }
            *place = ((row << width_log2) + column) as u16;
        }
        let index = 3 * kernel + number;
        Kernel { factors, length, count: secondary_limit(size, self.kind), places, index }
    }
}

/// Undoes the second transform of the first coefficients. The scan is the order in which the
/// coefficients are in the stream.
pub(crate) fn invert_secondary(
    size: TxSize,
    secondary: &Secondary,
    scan: &[u16],
    bit_depth: u8,
    values: &mut [i32],
) {
    let kernel = secondary.kernel(size);
    let length = kernel.length;
    let mut output = [0; 48];
    let rows = kernel.factors.chunks_exact(length);
    for (&position, row) in scan[..kernel.count].iter().zip(rows) {
        let value = std::mem::take(&mut values[usize::from(position)]);
        if value == 0 {
            continue;
        }
        for (sum, &factor) in output.iter_mut().zip(row) {
            *sum += value * i32::from(factor);
        }
    }
    let bits = coefficient_bits(bit_depth);
    for (&sum, &place) in output[..length].iter().zip(&kernel.places) {
        values[usize::from(place)] = clamp_bits(round_shift_even(sum, 7), bits);
    }
}

/// A transform in one direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Line {
    Identity,
    Dct,
    Adst,
    Flip,
    Motion,
    FlippedMotion,
}

impl TxType {
    /// The transforms of the columns and of the rows.
    pub fn lines(self) -> (Line, Line) {
        use Line::*;
        match self {
            TxType::DctDct => (Dct, Dct),
            TxType::AdstDct => (Adst, Dct),
            TxType::DctAdst => (Dct, Adst),
            TxType::AdstAdst => (Adst, Adst),
            TxType::FlipDct => (Flip, Dct),
            TxType::DctFlip => (Dct, Flip),
            TxType::FlipFlip => (Flip, Flip),
            TxType::AdstFlip => (Adst, Flip),
            TxType::FlipAdst => (Flip, Adst),
            TxType::Identity => (Identity, Identity),
            TxType::DctIdentity => (Dct, Identity),
            TxType::IdentityDct => (Identity, Dct),
            TxType::AdstIdentity => (Adst, Identity),
            TxType::IdentityAdst => (Identity, Adst),
            TxType::FlipIdentity => (Flip, Identity),
            TxType::IdentityFlip => (Identity, Flip),
        }
    }
}

impl Line {
    /// The matrix with one row for each coefficient. Only cosine transforms have 32 of them.
    pub fn matrix(self, length: usize) -> &'static [i8] {
        match (self, length) {
            (Line::Adst, 4) => ADST_4.as_flattened(),
            (Line::Adst, 8) => ADST_8.as_flattened(),
            (Line::Adst, 16) => ADST_16.as_flattened(),
            (Line::Flip, 4) => FLIPPED_ADST_4.as_flattened(),
            (Line::Flip, 8) => FLIPPED_ADST_8.as_flattened(),
            (Line::Flip, 16) => FLIPPED_ADST_16.as_flattened(),
            (Line::Motion, 8) => MOTION_SINES_8.as_flattened(),
            (Line::Motion, 16) => MOTION_SINES_16.as_flattened(),
            (Line::FlippedMotion, 8) => FLIPPED_MOTION_SINES_8.as_flattened(),
            (Line::FlippedMotion, 16) => FLIPPED_MOTION_SINES_16.as_flattened(),
            (_, 4) => DCT_4.as_flattened(),
            (_, 8) => DCT_8.as_flattened(),
            (_, 16) => DCT_16.as_flattened(),
            _ => DCT_32.as_flattened(),
        }
    }

    /// What replaces a sine transform when a video has special ones for inter blocks.
    fn for_motion(self, length: usize) -> Line {
        match self {
            Line::Adst if length > 4 => Line::Motion,
            Line::Flip if length > 4 => Line::FlippedMotion,
            _ => self,
        }
    }

    /// How much to scale if there is no transform, by the base two logarithm of the length.
    fn identity_scale(length_log2: usize) -> i32 {
        [128, 181, 256, 362][length_log2 - 2]
    }
}

/// By how much to divide the results of the rows and columns, as shifts.
fn shifts(size: TxSize) -> (u32, u32) {
    let (width, height) = (size.width_log2(), size.height_log2());
    match (width.min(height), width.max(height)) {
        (2, 2 | 3) => (7, 10),
        (3, 3 | 4) | (2, 5) => (7, 11),
        (4, 5) | (5, 6) | (2, 4) | (3, 6) => (6, 12),
        _ => (6, 13),
    }
}

dispatch! {
    /// Turns coefficients into differences between samples, in rows of `size.coded().width()`.
    /// Larger transforms repeat each value. `has_motion_sines` is for the blocks that use the
    /// special sine transforms of inter frames.
    pub(crate) fn invert(
        size: TxSize,
        kind: TxType,
        has_motion_sines: bool,
        lossless: bool,
        bit_depth: u8,
        values: &[i32],
        output: &mut [i32],
    ) = invert_with;

    /// Adds differences to a row of samples.
    pub(crate) fn add_differences(differences: &[i32], max: i32, samples: &mut [u16])
        = add_differences_with;
}

#[inline(always)]
fn add_differences_with<S: Simd>(_: S, differences: &[i32], max: i32, samples: &mut [u16]) {
    for (sample, &difference) in samples.iter_mut().zip(differences) {
        *sample = (i32::from(*sample) + difference).clamp(0, max) as u16;
    }
}

/// This is for the compiler, which makes good vectors from such simple loops if it may use all
/// instructions.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn invert_with<S: Simd>(
    _: S,
    size: TxSize,
    kind: TxType,
    has_motion_sines: bool,
    lossless: bool,
    bit_depth: u8,
    values: &[i32],
    output: &mut [i32],
) {
    let coded = size.coded();
    let (width, height) = (coded.width(), coded.height());
    let area = width * height;
    let output = &mut output[..area];
    if lossless && kind == TxType::Identity {
        let shift = 3 - u32::from(area > 256) - u32::from(area > 1024);
        output.iter_mut().zip(values).for_each(|(output, &value)| *output = value >> shift);
        return;
    }
    if lossless {
        invert_lossless(values, output);
        return;
    }

    match width {
        4 => invert_rows::<4>(size, kind, has_motion_sines, bit_depth, values, output),
        8 => invert_rows::<8>(size, kind, has_motion_sines, bit_depth, values, output),
        16 => invert_rows::<16>(size, kind, has_motion_sines, bit_depth, values, output),
        _ => invert_rows::<32>(size, kind, has_motion_sines, bit_depth, values, output),
    }
}

/// Does this for rows of `N` coefficients.
#[inline(always)]
fn invert_rows<const N: usize>(
    size: TxSize,
    kind: TxType,
    has_motion_sines: bool,
    bit_depth: u8,
    values: &[i32],
    output: &mut [i32],
) {
    let height = size.coded().height();
    let (mut column_line, mut row_line) = kind.lines();
    if has_motion_sines {
        (column_line, row_line) = (column_line.for_motion(height), row_line.for_motion(N));
    }
    let (row_shift, column_shift) = shifts(size);
    let is_uneven = (size.width_log2() + size.height_log2()) % 2 == 1;
    let bits = coefficient_bits(bit_depth);
    let matrix = row_line.matrix(N);
    let mut rows = [[0; N]; 32];
    let mut used_rows = 0;
    for (i, (row, sums)) in values.chunks_exact(N).zip(&mut rows[..height]).enumerate() {
        let mut all = 0;
        for &value in row {
            all |= value;
        }
        if all == 0 {
            continue;
        }
        used_rows = i + 1;
        for (&value, factors) in row.iter().zip(matrix.chunks_exact(N)) {
            if value == 0 {
                continue;
            }
            let value = if is_uneven { round_shift(value * 181, 8) } else { value };
            if row_line != Line::Identity {
                let factors: &[i8; N] = factors.try_into().expect("this is the length");
                for x in 0..N {
                    sums[x] += value * i32::from(factors[x]);
                }
            }
        }
        if row_line == Line::Identity {
            let factor = Line::identity_scale(N.ilog2() as usize);
            for x in 0..N {
                let value = row[x];
                let value = if is_uneven { round_shift(value * 181, 8) } else { value };
                sums[x] = value * factor;
            }
        }
        for value in sums {
            *value = clamp_bits(round_shift(*value, row_shift), bits);
        }
    }

    let bits = u32::from(bit_depth);
    let matrix = column_line.matrix(height);
    let identity = Line::identity_scale(height.ilog2() as usize);
    for (i, output) in output.chunks_exact_mut(N).enumerate() {
        let output: &mut [i32; N] = output.try_into().expect("this is the length");
        // All columns go at once.
        let mut sums = [0; N];
        if column_line == Line::Identity {
            for x in 0..N {
                sums[x] = rows[i][x] * identity;
            }
        } else {
            for (row, factors) in rows[..used_rows].iter().zip(matrix.chunks_exact(height)) {
                let factor = i32::from(factors[i]);
                for x in 0..N {
                    sums[x] += row[x] * factor;
                }
            }
        }
        for x in 0..N {
            output[x] = clamp_bits(round_shift(sums[x], column_shift), bits);
        }
    }
}

/// Undoes the Walsh-Hadamard transform, which loses nothing.
fn invert_lossless(values: &[i32], output: &mut [i32]) {
    let line = |values: [i32; 4]| {
        let [mut a, mut c, mut d, mut b] = values;
        a += c;
        d -= b;
        let e = (a - d) >> 1;
        b = e - b;
        c = e - c;
        a -= b;
        d += c;
        [a, b, c, d]
    };
    for row in 0..4 {
        let values = std::array::from_fn(|i| values[4 * row + i] >> 3);
        output[4 * row..][..4].copy_from_slice(&line(values));
    }
    for column in 0..4 {
        let values = line(std::array::from_fn(|i| output[4 * i + column]));
        values.iter().enumerate().for_each(|(i, &value)| output[4 * i + column] = value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps() {
        assert_eq!(quantizer_step(0, 0, 255), 64);
        assert_eq!(quantizer_step(0, 2, 255), 41);
        assert_eq!(quantizer_step(24, 0, 255), 78);
        assert_eq!(quantizer_step(25, 0, 255), 80);
        assert_eq!(quantizer_step(250, 20, 255), 60 << 10);
    }

    #[test]
    fn first_coefficient_is_flat() {
        let sides = [2, 3, 4, 5, 6];
        for (width, height) in sides.iter().flat_map(|w| sides.map(|h| (*w, h))) {
            let size = TxSize::new(width, height);
            let mut values = [0; 1024];
            values[0] = 1000;
            let mut output = [1; 1024];
            invert(size, TxType::DctDct, false, false, 8, &values, &mut output);
            let area = size.coded().width() * size.coded().height();
            assert!(output[0] > 0);
            assert!(output[..area].iter().all(|&value| value == output[0]));
        }
    }

    #[test]
    fn lossless_transform() {
        let mut output = [0; 16];
        invert_lossless(&[8 * 16; 16].map(|v| v), &mut output);
        assert_ne!(output, [0; 16]);
        let mut values = [0; 16];
        values[0] = 8 * 16;
        invert_lossless(&values, &mut output);
        assert_eq!(output, [4; 16]);
    }
}
