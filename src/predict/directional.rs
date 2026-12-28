//! Prediction that continues the samples around a block in a direction.

use super::edges::{Around, Edge, Edges};
use super::{divisor, Prediction, STRIDE};
use crate::grid::Grid;
use crate::tables::intra::ANGLE_STEPS;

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

pub(super) fn predict(
    plane: &Grid<u16>,
    around: &Around,
    mut edges: Edges,
    direction: &Direction,
    bit_depth: u8,
    buffer: &mut Prediction,
) {
    let angle = direction.angle;
    let (width, height) = (around.width, around.height);
    let is_smallest = width == 4 && height == 4;
    let blends = direction.bidirectional && !is_smallest;
    if direction.smooth_edges && around.line == 0 && angle != 90 && angle != 180 {
        smooth_edges(around, &mut edges, direction, blends);
    }
    let shape =
        Shape { width, height, line: around.line, is_luma: direction.is_luma, bit_depth };
    predict_one(&mut edges, angle, &shape, buffer);

    let mut second = [0; STRIDE * STRIDE];
    if around.line > 0 {
        if direction.second_line && !is_smallest {
            let around = Around { line: 0, line_above: 0, ..*around };
            let mut edges = Edges::new(plane, &around, width + height, bit_depth);
            predict_one(&mut edges, angle, &Shape { line: 0, ..shape }, &mut second);
            let rows = buffer.chunks_exact_mut(STRIDE).zip(second.chunks_exact(STRIDE));
            for (row, second) in rows.take(height) {
                let samples = row[..width].iter_mut().zip(second);
                samples.for_each(|(sample, second)| *sample = (*sample + second + 1) >> 1);
            }
        }
        return;
    }
    if !blends || !direction.is_even || !direction.is_luma || (90..=180).contains(&angle) {
        return;
    }

    let opposite = if angle < 90 { angle + 180 } else { angle - 180 };
    predict_one(&mut edges, opposite, &shape, &mut second);
    let weights = blend_weights(if angle < 90 { angle } else { 270 - angle });
    let (shift_x, shift_y) = (width >> 5, height >> 5);
    for i in 0..height {
        for j in 0..width {
            let (row, column) = (i >> shift_y, j >> shift_x);
            let weight = if angle < 90 { weights[row][column] } else { weights[column][row] };
            let sample = &mut buffer[i * STRIDE + j];
            let sum = u32::from(*sample) * weight
                + u32::from(second[i * STRIDE + j]) * (128 - weight);
            *sample = ((sum + 64) >> 7) as u16;
        }
    }
}

/// How much of the first prediction to use: more near the edge that it comes from.
fn blend_weights(angle: i32) -> [[u32; 16]; 16] {
    let step = u64::from(ANGLE_STEPS[90 - angle.max(39) as usize].unsigned_abs());
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            let y = step * (column as u64 + 1);
            let (factor, shift) = divisor(((row as u64 + 1) << 6) + y);
            let shift = shift - 7;
            ((y * factor + (1 << shift >> 1)) >> shift) as u32
        })
    })
}

fn smooth_edges(around: &Around, edges: &mut Edges, direction: &Direction, blends: bool) {
    let angle = direction.angle;
    let (width, height) = (around.width, around.height);
    let mut needs_right = angle < 90;
    let mut needs_bottom = angle > 180;
    let (mut above, mut left) = (angle - 90, angle - 180);
    let (mut smooth_above, mut smooth_left) = (direction.is_smooth_above, direction.is_smooth_left);
    if blends {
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
    if (blends || (91..180).contains(&angle)) && width + height >= 24 {
        edges.smooth_corner();
    }
    let sum = width + height;
    if around.has_above {
        let count = width.min(around.plane_size.0 - around.x);
        let count = count + if needs_right { height } else { 0 } + 1;
        edges.above.smooth(count, smoothing_strength(sum, smooth_above, above.abs()));
    }
    if around.has_left {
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
    is_luma: bool,
    bit_depth: u8,
}

/// Predicts from the edge or edges in one direction.
fn predict_one(edges: &mut Edges, angle: i32, shape: &Shape, buffer: &mut Prediction) {
    let &Shape { width, height, line, .. } = shape;
    let Edges { above, left } = edges;
    let last = (width + height + 2 * line - 1) as isize;
    let first = -(1 + line as isize);
    if shape.is_luma {
        // Filters need a few more samples.
        let is_between = (91..180).contains(&angle);
        for (edge, length) in [(&mut *left, height), (&mut *above, width)] {
            let last = if is_between { length as isize - 1 } else { last };
            edge.set(last + 1, edge.get(last));
            edge.set(last + 2, edge.get(last));
            edge.set(first - 1, edge.get(first));
        }
    }
    let step = |angle: i32| isize::from(ANGLE_STEPS[angle as usize]);
    let rows = buffer.chunks_exact_mut(STRIDE).take(height);
    match angle {
        90 => rows.for_each(|row| row[..width].copy_from_slice(&above.samples()[..width])),
        180 => {
            for (row, &left) in rows.zip(left.samples()) {
                row[..width].fill(left);
            }
        }
        ..=89 => {
            let step = step(angle);
            for (i, row) in rows.enumerate() {
                let position = (i + 1 + line) as isize * step;
                for (j, sample) in row[..width].iter_mut().enumerate() {
                    *sample = shape.after(above, (position >> 6) + j as isize, position, last);
                }
            }
        }
        181.. => {
            let step = step(270 - angle);
            for j in 0..width {
                let position = (j + 1 + line) as isize * step;
                for i in 0..height {
                    buffer[i * STRIDE + j] =
                        shape.after(left, (position >> 6) + i as isize, position, last);
                }
            }
        }
        _ => {
            let (step_x, step_y) = (step(180 - angle), step(angle - 90));
            for (i, row) in rows.enumerate() {
                for (j, sample) in row[..width].iter_mut().enumerate() {
                    let position = 64 * j as isize - (i + 1 + line) as isize * step_x;
                    *sample = if position >> 6 >= first {
                        shape.sample(above, position >> 6, position)
                    } else {
                        let position = 64 * i as isize - (j + 1 + line) as isize * step_y;
                        shape.sample(left, position >> 6, position)
                    };
                }
            }
        }
    }
}

impl Shape {
    /// The value at a position on an edge. The lowest six bits are the part between samples.
    #[inline(always)]
    fn sample(&self, edge: &Edge, index: isize, position: isize) -> u16 {
        let part = (position >> 1 & 31) as usize;
        if self.is_luma {
            let samples: [u16; 4] = edge.window(index - 1);
            let products = samples.iter().zip(FILTERS[part]);
            let sum: i32 = products.map(|(&s, factor)| i32::from(s) * i32::from(factor)).sum();
            ((sum + 64) >> 7).clamp(0, (1 << self.bit_depth) - 1) as u16
        } else {
            let [first, second] = edge.window(index).map(u32::from);
            let part = part as u32;
            ((first * (32 - part) + second * part + 16) >> 5) as u16
        }
    }

    /// Like `sample`, but the last sample continues after the end.
    #[inline(always)]
    fn after(&self, edge: &Edge, index: isize, position: isize, last: isize) -> u16 {
        if index < last + isize::from(self.is_luma) {
            self.sample(edge, index, position)
        } else {
            edge.get(last)
        }
    }
}
