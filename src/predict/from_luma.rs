//! Predicts chroma samples from the luma samples at the same place.

use super::{divide, divisor, Around, Prediction, STRIDE};
use crate::grid::Grid;

/// Luma is averaged in steps of this many samples, so that blocks do not depend on others.
const PIPELINE_SIZE: usize = 64;

/// How to get chroma samples from the luma samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FromLuma {
    /// Add the difference from the average luma sample with this factor, in eighths.
    Scaled(i32),
    /// Like `Scaled`, but the samples around the block give the factor.
    Derived,
    /// Three factors, which the samples around the block give. The number says which luma sample
    /// to use: the one at the same place, the one above it or the one to its left.
    Filtered(usize),
}

/// The luma samples of a frame, reduced to the size of the chroma planes.
#[derive(Clone, Copy)]
pub(crate) struct LumaReference<'a> {
    pub plane: &'a Grid<u16>,
    pub shifts: (usize, usize),
    /// One of a few filters.
    pub filter: usize,
    /// The first row of the superblock. Only one line above it can be used.
    pub first_row: usize,
    /// The end of the tile.
    pub end: (usize, usize),
}

impl LumaReference<'_> {
    /// Eight times the luma sample at a chroma position. Clamping leaves out the luma samples to
    /// the left or above.
    #[inline]
    fn sample(&self, x: usize, y: usize, clamp_x: bool, clamp_y: bool) -> i32 {
        const FILTERS: [[[i32; 3]; 3]; 3] = [
            [[0, 0, 0], [0, 2, 2], [0, 2, 2]],
            [[0, 0, 0], [1, 2, 1], [1, 2, 1]],
            [[0, 1, 0], [1, 4, 1], [0, 1, 0]],
        ];
        const ROW_FILTERS: [[i32; 3]; 3] = [[0, 4, 4], [2, 4, 2], [0, 8, 0]];
        let (x, y) = (x << self.shifts.0, y << self.shifts.1);
        let get = |x: usize, y: usize| {
            let y = (y + 1).max(self.first_row) - 1;
            i32::from(self.plane[(y, x)])
        };
        let columns = [if clamp_x { x } else { x.saturating_sub(1) }, x, x + 1];
        match self.shifts {
            (0, _) => 8 * get(x, y),
            (_, 0) => {
                let filter = ROW_FILTERS[self.filter];
                columns.iter().zip(filter).map(|(&x, factor)| factor * get(x, y)).sum()
            }
            _ => {
                let rows = [if clamp_y { y } else { y.saturating_sub(1) }, y, y + 1];
                let mut sum = 0;
                for (&y, factors) in rows.iter().zip(FILTERS[self.filter]) {
                    for (&x, factor) in columns.iter().zip(factors) {
                        if factor != 0 {
                            sum += factor * get(x, y);
                        }
                    }
                }
                sum
            }
        }
    }
}

/// Changes a block of a chroma plane that was predicted from its edges.
pub(crate) fn predict_from_luma(
    plane: &mut Grid<u16>,
    luma: &LumaReference,
    around: &Around,
    method: FromLuma,
    bit_depth: u8,
    buffer: &mut Prediction,
) {
    match method {
        FromLuma::Filtered(neighbor) => {
            Filter::new(plane, luma, around, neighbor, bit_depth).predict(plane, around, buffer);
        }
        FromLuma::Scaled(factor) => scale(plane, luma, around, Some(factor * 32), bit_depth),
        FromLuma::Derived => scale(plane, luma, around, None, bit_depth),
    }
}

/// Adds the scaled difference between luma samples and their average.
fn scale(
    plane: &mut Grid<u16>,
    luma: &LumaReference,
    around: &Around,
    factor: Option<i32>,
    bit_depth: u8,
) {
    let &Around { x, y, width, height, has_above, has_left, .. } = around;
    let middle = 1 << (bit_depth - 1);
    let (mut above, mut left) = ([0; STRIDE], [0; STRIDE]);
    let mut sum = 0;
    let mut count = 0;
    let mut collect = |samples: &mut [i32], visible: usize, sample: &dyn Fn(usize) -> i32| {
        let step = if samples.len() > 32 { 2 } else { 1 };
        let mut last = middle;
        for (i, output) in samples.iter_mut().enumerate() {
            if i < visible {
                last = sample(i);
            }
            if i % step == 0 {
                sum += last as u64;
                count += 1;
                *output = last >> 3;
            }
        }
    };
    let visible = (around.plane_size.0 - x, around.plane_size.1 - y);
    if has_above {
        collect(&mut above[..width], visible.0, &|i| luma.sample(x + i, y - 1, i == 0, false));
    }
    if has_left {
        collect(&mut left[..height], visible.1, &|i| luma.sample(x - 1, y + i, false, i == 0));
    }
    let average = match count {
        0 => 8 * middle,
        _ => divide(sum, count).min((8 << bit_depth) - 1) as i32,
    };
    let factor = factor
        .unwrap_or_else(|| derive_factor(plane, around, &above[..width], &left[..height], middle));

    let max = (1 << bit_depth) - 1;
    let (mask_x, mask_y) =
        ((PIPELINE_SIZE >> luma.shifts.0) - 1, (PIPELINE_SIZE >> luma.shifts.1) - 1);
    for i in 0..height {
        let clamp_y = i == 0 || (y + i) & mask_y == 0;
        let row = plane.row_mut(y + i, x..x + width);
        for (j, sample) in row.iter_mut().enumerate() {
            let clamp_x = j == 0 || (x + j) & mask_x == 0;
            let product = factor * (luma.sample(x + j, y + i, clamp_x, clamp_y) - average);
            let change = (product.abs() + (1 << 10)) >> 11;
            let change = if product < 0 { -change } else { change };
            *sample = (i32::from(*sample) + change).clamp(0, max) as u16;
        }
    }
}

/// Finds the factor between luma and chroma from some samples around a block.
fn derive_factor(
    plane: &Grid<u16>,
    around: &Around,
    above: &[i32],
    left: &[i32],
    middle: i32,
) -> i32 {
    const SAMPLES: usize = 8;
    let &Around { x, y, width, height, has_above, has_left, .. } = around;
    let (above_count, left_count) = match (has_above, has_left) {
        (true, true) if width > 2 * height => (SAMPLES, 0),
        (true, true) if height > 2 * width => (0, SAMPLES),
        (true, true) => (SAMPLES / 2, SAMPLES / 2),
        (has_above, has_left) => {
            (SAMPLES * usize::from(has_above), SAMPLES * usize::from(has_left))
        }
    };
    let (mut sum_x, mut sum_y, mut sum_xy, mut sum_xx, mut count) = (0, 0, 0, 0, 0);
    let mut add = |luma: &[i32], wanted: usize, visible: usize, get: &dyn Fn(usize) -> u16| {
        if wanted == 0 {
            return;
        }
        let step = luma.len() / wanted.min(luma.len());
        for i in (step / 2..luma.len()).step_by(step) {
            let chroma = match visible {
                0 => i64::from(middle),
                _ => i64::from(get(i.min(visible - 1))),
            };
            let luma = i64::from(luma[i]);
            sum_x += luma;
            sum_y += chroma;
            sum_xy += luma * chroma;
            sum_xx += luma * luma;
            count += 1;
        }
    };
    add(above, above_count, around.plane_size.0 - x, &|i| plane[(y - 1, x + i)]);
    add(left, left_count, around.plane_size.1 - y, &|i| plane[(y + i, x - 1)]);
    if count == 0 {
        return 0;
    }
    let divided = sum_xx - sum_x * sum_x / count;
    let shared = sum_xy - sum_x * sum_y / count;
    if divided == 0 || shared == 0 {
        return 0;
    }
    divide_signed(shared, divided)
}

/// About 256 times one number divided by another one, which must be positive.
fn divide_signed(value: i64, by: i64) -> i32 {
    const SHIFT: i32 = 8;
    const LIMIT: u64 = (2 << SHIFT) - 1;
    let size = value.unsigned_abs();
    let size_log2 = size.ilog2() as i32;
    let rounded = if size_log2 > 7 {
        let shift = size_log2 - 7;
        (size + (1 << shift >> 1)) >> shift
    } else {
        size << (7 - size_log2)
    };
    let (factor, by_shift) = divisor(by.unsigned_abs());
    let extra = by_shift as i32 - 9 - size_log2 - SHIFT;
    let result = match extra {
        2.. => 0,
        -16..=1 => (factor * rounded) >> (16 + extra),
        _ => LIMIT,
    };
    let result = result.min(LIMIT) as i32;
    if value < 0 {
        -result
    } else {
        result
    }
}

/// The largest part of the planes that a filter looks at, in chroma samples.
const FILTER_STRIDE: usize = 128;

/// Three factors for each luma sample, its square and a constant.
struct Filter {
    factors: [i64; 3],
    /// Luma samples, with up to two rows above the block and two columns to its left.
    luma: Vec<u16>,
    neighbor: usize,
    bit_depth: u8,
}

/// The precision of the factors.
const FILTER_BITS: u32 = 16;

impl Filter {
    fn new(
        plane: &Grid<u16>,
        luma: &LumaReference,
        around: &Around,
        neighbor: usize,
        bit_depth: u8,
    ) -> Self {
        let &Around { x, y, width, height, has_above, has_left, .. } = around;
        let (shift_x, shift_y) = luma.shifts;
        let above = if has_above { 2 } else { 0 };
        let left = if has_left { 2 } else { 0 };
        let has_right = width << shift_x > 4 && has_above;
        let has_bottom = height << shift_y > 4 && has_left;
        let right = x + width + if has_right { around.top_right } else { 0 };
        let bottom = y + height + if has_bottom { around.bottom_left } else { 0 };
        // The size of everything, in luma samples.
        let right = luma.end.0.min(right << shift_x);
        let bottom = luma.end.1.min(bottom << shift_y);
        let columns = ((left << shift_x) + right - (x << shift_x)).min(FILTER_STRIDE);
        let rows = ((above << shift_y) + bottom - (y << shift_y)).min(FILTER_STRIDE);

        let mut filter = Filter {
            factors: [0, 0, 1 << FILTER_BITS],
            luma: vec![0; FILTER_STRIDE * FILTER_STRIDE],
            neighbor,
            bit_depth,
        };
        for i in 0..(rows + shift_y) >> shift_y {
            for j in 0..(columns + shift_x) >> shift_x {
                let is_known =
                    (i < above || j < left + width) && (i < above + height || j < left);
                if is_known {
                    let sample = luma.sample(x + j - left, y + i - above, j == 0, i == 0);
                    filter.luma[i * FILTER_STRIDE + j] = (sample >> 3) as u16;
                }
            }
        }

        // Collects what is needed to find the factors with the least square error.
        let first_row = luma.first_row >> shift_y;
        let mut matrix = [[0i64; 4]; 3];
        let mut count = 0u64;
        for i in 1..(rows >> shift_y).saturating_sub(1) {
            for j in 1..(columns >> shift_x).saturating_sub(1) {
                if i >= above && j >= left {
                    continue;
                }
                let inputs = filter.inputs(i, j);
                let row = (y + i - above + 1).max(first_row) - 1;
                let target = i64::from(plane[(row, x + j - left)]);
                for (k, row) in matrix.iter_mut().enumerate() {
                    for l in k..3 {
                        row[l] += inputs[k] * inputs[l];
                    }
                    row[3] += inputs[k] * target;
                }
                count += 1;
            }
        }
        if count == 0 {
            return filter;
        }
        let shift = FILTER_BITS as i32 + 6
            - 2 * i32::from(bit_depth)
            - count.next_power_of_two().ilog2() as i32;
        for value in matrix.iter_mut().flatten() {
            *value = if shift > 0 { *value << shift } else { *value >> -shift };
        }
        filter.factors = solve(matrix, bit_depth);
        filter
    }

    /// The numbers that are multiplied with the factors.
    #[inline]
    fn inputs(&self, row: usize, column: usize) -> [i64; 3] {
        let get = |row, column| i64::from(self.luma[row * FILTER_STRIDE + column]);
        let sample = get(row, column);
        let first = match self.neighbor {
            0 => sample,
            1 => get(row.saturating_sub(1), column),
            _ => get(row, column.saturating_sub(1)),
        };
        let square = (sample * sample + (1 << (self.bit_depth - 1))) >> self.bit_depth;
        [first, square, 1 << (self.bit_depth - 1)]
    }

    fn predict(&self, plane: &mut Grid<u16>, around: &Around, buffer: &mut Prediction) {
        let above = if around.has_above { 2 } else { 0 };
        let left = if around.has_left { 2 } else { 0 };
        let max = (1 << self.bit_depth) - 1;
        for i in 0..around.height {
            let row = &mut buffer[..around.width];
            for (j, sample) in row.iter_mut().enumerate() {
                let inputs = self.inputs(above + i, left + j);
                let products = self.factors.iter().zip(inputs);
                let sum: i64 =
                    products.map(|(&factor, input)| multiply(factor, input, FILTER_BITS)).sum();
                *sample = sum.clamp(0, max) as u16;
            }
            plane.row_mut(around.y + i, around.x..around.x + around.width).copy_from_slice(row);
        }
    }
}

/// Multiplies and divides by a power of two, with less precision for large numbers.
#[inline]
fn multiply(a: i64, b: i64, shift: u32) -> i64 {
    let bits = |value: i64| value.unsigned_abs().checked_ilog2().unwrap_or(0) as i32 + 1;
    let extra = (bits(a) + bits(b) - 29).max(0);
    let first = extra >> 1;
    let second = extra - first;
    let rest = shift as i32 - extra;
    let product = (a >> first).wrapping_mul(b >> second);
    match rest {
        ..=0 => product,
        1..=29 => {
            let size = (product.abs() + (1 << rest >> 1)) >> rest;
            if product < 0 {
                -size
            } else {
                size
            }
        }
        _ => 0,
    }
}

/// Solves three equations. The last column is the right side.
fn solve(mut matrix: [[i64; 4]; 3], bit_depth: u8) -> [i64; 3] {
    for i in 0..3 {
        for j in 0..i {
            matrix[i][j] = matrix[j][i];
        }
        // This keeps the factors small if there is more than one good solution.
        matrix[i][i] += 2 << (bit_depth - 8);
    }
    for i in 0..3 {
        let (scale, shift) = inverse(matrix[i][i].abs().max(1));
        for value in &mut matrix[i][i + 1..] {
            *value = multiply(*value, scale, shift);
        }
        let pivot = matrix[i];
        for row in &mut matrix[i + 1..] {
            let factor = row[i];
            for (value, &pivot) in row.iter_mut().zip(&pivot).skip(i + 1) {
                *value -= multiply(factor, pivot, FILTER_BITS);
            }
        }
    }
    let mut result = [0; 3];
    for i in (0..3).rev() {
        result[i] = matrix[i][3];
        for j in i + 1..3 {
            result[i] -= multiply(matrix[i][j], result[j], FILTER_BITS);
        }
    }
    result
}

/// A factor and a shift that together are about the same as a division.
fn inverse(value: i64) -> (i64, u32) {
    const BITS: u32 = 14;
    // The curve is made of eight parts.
    const SQUARES: [i64; 8] = [214, 153, 113, 86, 67, 53, 43, 35];
    const STARTS: [i64; 8] = [4822, 5952, 6624, 6792, 6408, 5424, 3792, 1466];
    const BASES: [i64; 8] = [12784, 12054, 11670, 11583, 11764, 12195, 12870, 13782];
    let shift = value.ilog2();
    let rounded = ((value << BITS) + (1 << shift >> 1)) >> shift;
    let rest = rounded.clamp(1, 32767) & ((1 << BITS) - 1);
    let part = (rest >> (BITS - 3)) as usize;
    let rest = rest - STARTS[part];
    let curve = (SQUARES[part] * ((rest * rest) >> BITS)) >> 8;
    let scale = curve - (rest >> 1) + BASES[part];
    (scale << (FILTER_BITS - BITS), shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_division() {
        assert_eq!(divide_signed(100, 200), 128);
        assert_eq!(divide_signed(-100, 200), -128);
        assert_eq!(divide_signed(1000, 1), 511);
        assert_eq!(divide_signed(1, 100_000), 0);
    }

    #[test]
    fn inverses() {
        for value in [1, 3, 100, 12345, 1 << 20] {
            let (scale, shift) = inverse(value);
            let result = (value * scale) as f64 / (1u64 << (shift + FILTER_BITS)) as f64;
            assert!((result - 1.0).abs() < 0.01, "{value} gives {result}");
        }
    }
}
