//! Prediction that continues the samples around a block in a direction.

use super::edges::{Around, Edge, Edges, LENGTH, ORIGIN};
use super::{divisor, Prediction, STRIDE};
use crate::grid::Grid;
use crate::tables::intra::ANGLE_STEPS;
use std::sync::LazyLock;

/// How to predict in a direction.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Direction {
    /// In degrees, between 0 and 270. Up is 90 and left is 180.
    pub angle: i32,
    pub is_luma: bool,
    /// Whether samples from the opposite direction are used too.
    pub bidirectional: bool,
    /// Whether the angle is one for which that gives good results.
    pub is_even: bool,
    /// Whether to smooth the samples around the block.
    pub smooth_edges: bool,
    /// Whether the blocks above and to the left are smooth.
    pub is_smooth_above: bool,
    pub is_smooth_left: bool,
    /// Whether to use the line next to the block too.
    pub second_line: bool,
}

/// Weights for the samples around a position between two samples, in steps of 1/32.
#[rustfmt::skip]
const FILTERS: [[i16; 4]; 32] = [
    [0, 128, 0, 0],     [-2, 127, 4, -1],   [-3, 125, 8, -2],
    [-5, 123, 13, -3],  [-6, 121, 17, -4],  [-7, 118, 22, -5],
    [-9, 116, 27, -6],  [-9, 112, 32, -7],  [-10, 109, 37, -8],
    [-11, 106, 41, -8], [-11, 102, 46, -9], [-12, 98, 52, -10],
    [-12, 94, 56, -10], [-12, 90, 61, -11], [-12, 85, 66, -11],
    [-12, 81, 71, -12], [-12, 76, 76, -12], [-12, 71, 81, -12],
    [-11, 66, 85, -12], [-11, 61, 90, -12], [-10, 56, 94, -12],
    [-10, 52, 98, -12], [-9, 46, 102, -11], [-8, 41, 106, -11],
    [-8, 37, 109, -10], [-7, 32, 112, -9],  [-6, 27, 116, -9],
    [-5, 22, 118, -7],  [-4, 17, 121, -6],  [-3, 13, 123, -5],
    [-2, 8, 125, -3],   [-1, 4, 127, -2],
];

/// Room for the steps of a prediction.
pub(super) struct Work {
    sources: Sources,
    /// A prediction to blend with the first one.
    second: Prediction,
}

impl Default for Work {
    fn default() -> Self {
        Work { sources: Sources::default(), second: [0; STRIDE * STRIDE] }
    }
}

/// The samples around a block, after changes for a direction.
struct Sources {
    edges: Edges,
    /// The same samples for the filters.
    above: Line,
    left: Line,
    /// The samples that are predicted from the left, column by column.
    columns: [[u16; STRIDE]; STRIDE],
}

impl Default for Sources {
    fn default() -> Self {
        let columns = [[0; STRIDE]; STRIDE];
        Sources { edges: Edges::default(), above: Line::default(), left: Line::default(), columns }
    }
}

/// The samples of an edge in two parts: the highest eight bits and the rest. The products of each
/// part with a factor fit into 16 bits, which allows to compute many at once.
struct Line {
    high: [i16; LENGTH],
    low: [i16; LENGTH],
}

impl Default for Line {
    fn default() -> Self {
        Line { high: [0; LENGTH], low: [0; LENGTH] }
    }
}

impl Line {
    /// Takes over the samples from before the first one to `end`.
    #[inline]
    fn split(&mut self, edge: &Edge, end: usize, bit_depth: u8) {
        let (shift, mask) = (bit_depth - 8, (1 << (bit_depth - 8)) - 1);
        let end = ORIGIN + end;
        let parts = self.high[..end].iter_mut().zip(&mut self.low[..end]);
        for ((high, low), &sample) in parts.zip(&edge.0[..end]) {
            *high = (sample >> shift) as i16;
            *low = (sample & mask) as i16;
        }
    }
}

/// Predicts a block from the samples around it. The plane is only for the case that a prediction
/// uses two lines of samples on each side.
pub(super) fn predict(
    edges: &Edges,
    plane: &Grid<u16>,
    around: &Around,
    direction: &Direction,
    bit_depth: u8,
    work: &mut Work,
    buffer: &mut Prediction,
) {
    let angle = direction.angle;
    let (width, height) = (around.width, around.height);
    let is_smallest = width == 4 && height == 4;
    let can_blend = direction.bidirectional && !is_smallest;
    let is_between = (90..=180).contains(&angle);
    let has_opposite =
        can_blend && direction.is_even && direction.is_luma && !is_between && around.line == 0;
    let length = if is_between { width.max(height) } else { width + height + 2 * around.line };
    let Work { sources, second } = work;
    if angle < 180 || has_opposite {
        sources.edges.above.copy_from(&edges.above, length);
    }
    if angle > 90 || has_opposite {
        sources.edges.left.copy_from(&edges.left, length);
    }
    if direction.smooth_edges && around.line == 0 && angle != 90 && angle != 180 {
        smooth_edges(edges, around, &mut sources.edges, direction, can_blend, has_opposite);
    }
    let shape = Shape { width, height, line: around.line, bit_depth, is_luma: direction.is_luma };
    predict_one(sources, angle, &shape, buffer);

    if has_opposite {
        let opposite = if angle < 90 { angle + 180 } else { angle - 180 };
        predict_one(sources, opposite, &shape, second);
        blend(angle, &shape, second, buffer);
    } else if around.line > 0 && direction.second_line && !is_smallest {
        let around = Around { line: 0, line_above: 0, ..*around };
        sources.edges.collect(plane, &around, width + height, bit_depth);
        predict_one(sources, angle, &Shape { line: 0, ..shape }, second);
        let rows = buffer.chunks_exact_mut(STRIDE).zip(second.chunks_exact(STRIDE));
        for (row, second) in rows.take(height) {
            let samples = row[..width].iter_mut().zip(second);
            samples.for_each(|(sample, second)| *sample = (*sample + second + 1) >> 1);
        }
    }
}

/// Mixes the predictions from both directions.
fn blend(angle: i32, shape: &Shape, second: &Prediction, buffer: &mut Prediction) {
    let weights =
        &BLEND_WEIGHTS[90 - if angle < 90 { angle } else { 270 - angle }.max(39) as usize];
    let weights = &weights[usize::from(angle > 90)];
    let (width, height) = (shape.width, shape.height);
    let (shift_x, shift_y) = (width >> 5, height >> 5);
    // The highest 16 bits of a product are what remains after a division by 65536. With these
    // factors, that is twice the result, which leaves one bit for rounding.
    let (scale, scale_weight) = (15 - shape.bit_depth, shape.bit_depth - 5);
    let row_length = width.max(8);
    let mut line = [0; STRIDE];
    let rows = buffer.chunks_exact_mut(STRIDE).zip(second.chunks_exact(STRIDE));
    for (i, (row, second)) in rows.enumerate().take(height) {
        if i & ((1 << shift_y) - 1) == 0 {
            let weights = &weights[i >> shift_y];
            for (j, weight) in line[..row_length].iter_mut().enumerate() {
                *weight = weights[j >> shift_x & 15] << scale_weight;
            }
        }
        let samples = row[..row_length].iter_mut().zip(&second[..row_length]);
        for ((sample, &second), &weight) in samples.zip(&line[..row_length]) {
            let difference = (*sample as i16).wrapping_sub(second as i16) << scale;
            let part = ((i32::from(difference) * i32::from(weight)) >> 16) as i16;
            *sample = second.wrapping_add((part.wrapping_add(1) >> 1) as u16);
        }
    }
}

/// How much of the first prediction to use: more near the edge that it comes from. There is one
/// table for each difference from 90 degrees, and a second one with rows and columns swapped.
static BLEND_WEIGHTS: LazyLock<Vec<[[[i16; 16]; 16]; 2]>> = LazyLock::new(|| {
    (0..=90 - 39)
        .map(|difference| {
            let step = u64::from(ANGLE_STEPS[difference].unsigned_abs());
            let weight = |row: usize, column: usize| {
                let y = step * (column as u64 + 1);
                let (factor, shift) = divisor(((row as u64 + 1) << 6) + y);
                let shift = shift - 7;
                ((y * factor + (1 << shift >> 1)) >> shift) as i16
            };
            [
                std::array::from_fn(|row| std::array::from_fn(|column| weight(row, column))),
                std::array::from_fn(|row| std::array::from_fn(|column| weight(column, row))),
            ]
        })
        .collect()
});

/// Smooths the samples around the block. Those that the prediction does not need are left out.
fn smooth_edges(
    old: &Edges,
    around: &Around,
    edges: &mut Edges,
    direction: &Direction,
    can_blend: bool,
    has_opposite: bool,
) {
    let angle = direction.angle;
    let (width, height) = (around.width, around.height);
    let mut needs_right = angle < 90;
    let mut needs_bottom = angle > 180;
    let (mut above, mut left) = (angle - 90, angle - 180);
    let (mut smooth_above, mut smooth_left) = (direction.is_smooth_above, direction.is_smooth_left);
    if can_blend {
        needs_right |= angle > 180;
        needs_bottom |= angle < 90;
        if above > 90 {
            above -= 180;
        }
        if left < -90 {
            left += 180;
        }
    } else {
        smooth_above |= smooth_left;
        smooth_left = smooth_above;
    }
    if (can_blend || (91..180).contains(&angle)) && width + height >= 24 {
        let corner = old.smooth_corner();
        edges.above.set(-1, corner);
        edges.left.set(-1, corner);
    }
    let sum = width + height;
    if around.has_above && (angle < 180 || has_opposite) {
        let count = width.min(around.plane_size.0 - around.x);
        let count = count + if needs_right { height } else { 0 } + 1;
        edges.above.smooth(count, smoothing_strength(sum, smooth_above, above.abs()));
    }
    if around.has_left && (angle > 90 || has_opposite) {
        let count = height.min(around.plane_size.1 - around.y);
        let count = count + if needs_bottom { width } else { 0 } + 1;
        edges.left.smooth(count, smoothing_strength(sum, smooth_left, left.abs()));
    }
}

/// How much to smooth an edge, by the sum of the sides of the block and by the difference
/// between the directions of the prediction and of the edge.
fn smoothing_strength(sum: usize, is_smooth: bool, difference: i32) -> usize {
    // The smallest differences for the strengths 1, 2 and 3.
    const NEVER: i32 = 1000;
    let limits = match (is_smooth, sum) {
        (false, ..=8) => [56, NEVER, NEVER],
        (false, 9..=16) => [40, NEVER, NEVER],
        (false, 17..=24) => [8, 16, 32],
        (false, 25..=32) => [0, 4, 32],
        (true, ..=8) => [40, 64, NEVER],
        (true, 9..=16) => [20, 48, NEVER],
        (true, 17..=24) => [4, 4, 4],
        _ => [0, 0, 0],
    };
    limits.iter().filter(|&&limit| difference >= limit).count()
}

#[derive(Clone, Copy)]
struct Shape {
    width: usize,
    height: usize,
    line: usize,
    bit_depth: u8,
    is_luma: bool,
}

/// Predicts from the edge or edges in one direction.
fn predict_one(sources: &mut Sources, angle: i32, shape: &Shape, buffer: &mut Prediction) {
    let (width, height) = (shape.width, shape.height);
    let edges = &sources.edges;
    match angle {
        90 => {
            for row in buffer.chunks_exact_mut(STRIDE).take(height) {
                row[..width].copy_from_slice(&edges.above.samples()[..width]);
            }
        }
        180 => {
            let rows = buffer.chunks_exact_mut(STRIDE).zip(edges.left.samples());
            rows.take(height).for_each(|(row, &left)| row[..width].fill(left));
        }
        _ => predict_between(sources, angle, shape, buffer),
    }
}

/// Predicts in one direction that is not horizontal or vertical. This always computes at least
/// eight samples in a row, because that is as fast as four.
fn predict_between(sources: &mut Sources, angle: i32, shape: &Shape, buffer: &mut Prediction) {
    let Sources { edges, above, left, columns } = sources;
    let &Shape { width, height, line, .. } = shape;
    let (row_length, column_length) = (width.max(8), height.max(8));
    let first = -(1 + line as isize);
    let step = |angle: i32| isize::from(ANGLE_STEPS[angle as usize]);
    // The last sample continues after the end of both edges.
    let last = width + height + 2 * line - 1;
    if angle < 90 {
        edges.above.extend(first, last as isize, row_length);
        above.split(&edges.above, last + row_length + 4, shape.bit_depth);
        let step = step(angle);
        for (i, row) in buffer.chunks_exact_mut(STRIDE).enumerate().take(height) {
            let position = (i + 1 + line) as isize * step;
            let index = (position >> 6).min(last as isize + 1);
            fill(above, index, position, shape, &mut row[..row_length]);
        }
        return;
    }
    if angle > 180 {
        edges.left.extend(first, last as isize, column_length);
        left.split(&edges.left, last + column_length + 4, shape.bit_depth);
        let step = step(270 - angle);
        for (j, column) in columns.iter_mut().enumerate().take(width) {
            let position = (j + 1 + line) as isize * step;
            let index = (position >> 6).min(last as isize + 1);
            fill(left, index, position, shape, &mut column[..column_length]);
        }
        for (i, row) in buffer.chunks_exact_mut(STRIDE).enumerate().take(height) {
            for (row, columns) in row[..width].chunks_exact_mut(4).zip(columns.chunks_exact(4)) {
                for (sample, column) in row.iter_mut().zip(columns) {
                    *sample = column[i];
                }
            }
        }
        return;
    }
    edges.above.extend(first, width as isize - 1, row_length - width);
    edges.left.extend(first, height as isize - 1, column_length - height);
    above.split(&edges.above, row_length + 3, shape.bit_depth);
    left.split(&edges.left, column_length + 3, shape.bit_depth);
    let (step_x, step_y) = (step(180 - angle), step(angle - 90));
    // Each row starts with samples from the left. This is how many.
    let mut counts = [0; STRIDE];
    for (i, row) in buffer.chunks_exact_mut(STRIDE).enumerate().take(height) {
        let position = -((i + 1 + line) as isize) * step_x;
        let index = position >> 6;
        counts[i] = (first - index).clamp(0, width as isize) as usize;
        let start = counts[i] / 8 * 8;
        fill(above, index + start as isize, position, shape, &mut row[start..row_length]);
    }
    let mut start = 0;
    for (j, column) in columns.iter_mut().enumerate().take(counts[height - 1]) {
        while counts[start] <= j {
            start += 1;
        }
        let start = start / 8 * 8;
        let position = -((j + 1 + line) as isize) * step_y;
        let index = (position >> 6) + start as isize;
        fill(left, index, position, shape, &mut column[start..column_length]);
    }
    for (i, row) in buffer.chunks_exact_mut(STRIDE).enumerate().take(height) {
        for (sample, column) in row[..counts[i]].iter_mut().zip(&*columns) {
            *sample = column[i];
        }
    }
}

/// Computes samples between those of an edge. The lowest six bits of the position are the part
/// between two samples of the edge.
#[inline(always)]
fn fill(line: &Line, index: isize, position: isize, shape: &Shape, output: &mut [u16]) {
    /// Added to the sum so that it does not become negative.
    const OFFSET: i16 = 1 << 13;
    let part = (position >> 1 & 31) as i16;
    let [a, b, c, d] = if shape.is_luma {
        FILTERS[part as usize]
    } else {
        // This is a straight line.
        [0, 4 * (32 - part), 4 * part, 0]
    };
    let start = (ORIGIN as isize + index - 1).max(0) as usize;
    let end = start + output.len() + 3;
    let sum = |samples: &[i16]| {
        (a.wrapping_mul(samples[0]))
            .wrapping_add(b.wrapping_mul(samples[1]))
            .wrapping_add(c.wrapping_mul(samples[2]))
            .wrapping_add(d.wrapping_mul(samples[3]))
    };
    let low_bits = shape.bit_depth - 8;
    let (shift, max) = (7 - low_bits, (1 << shape.bit_depth) - 1);
    let samples = line.high[start..end].windows(4).zip(line.low[start..end].windows(4));
    for (output, (high, low)) in output.iter_mut().zip(samples) {
        let rest = sum(low).wrapping_add(64) >> low_bits;
        let sum = sum(high).wrapping_add(rest).wrapping_add(OFFSET) as u16;
        let value = ((sum >> shift) as i16).wrapping_sub(OFFSET >> shift);
        *output = value.max(0).min(max) as u16;
    }
}
