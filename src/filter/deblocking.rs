//! The deblocking filter, which makes the edges of transforms less visible.

use super::Context;
use crate::block::{BlockQuantizer, PartInfo, TxEdge, TxInfo};
use crate::grid::Grid;
use crate::header::max_index;
use crate::tables::filters::{EDGE_LIMITS, EDGE_SCALES, SIDE_THRESHOLDS, WIDTH_THRESHOLDS};
use crate::threads::Threads;
use crate::transform::quantizer_step;

/// The edges in one direction.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Edges {
    Vertical,
    Horizontal,
}

/// How strong the filter is.
#[derive(Clone, Copy, Debug, Default)]
struct Strength {
    /// How large the step at the edge can be.
    step: i32,
    /// How uneven the samples on the sides of the edge can be.
    side: i32,
}

impl Strength {
    /// The strength for a quantizer index.
    fn new(level: i32, bit_depth: u8, max_index: usize) -> Self {
        let bit_depth = i32::from(bit_depth);
        let last = SIDE_THRESHOLDS.len() as i32 - 1;
        let side = SIDE_THRESHOLDS[(level - 24 * (bit_depth - 8)).clamp(0, last) as usize];
        Strength {
            step: (quantizer_step(0, level, max_index) as i32 + 4) >> 9,
            side: (i32::from(side) + (1 << (12 - bit_depth))).max(0) >> (13 - bit_depth),
        }
    }
}

pub(crate) fn filter(context: &Context, planes: &mut [Grid<u16>], threads: Threads) {
    let changes = &context.header.filters.deblocking;
    threads.in_parallel(planes.iter_mut().enumerate().collect(), |(plane, samples)| {
        let changes = if plane == 0 { [changes[0], changes[1]] } else { [changes[plane + 1]; 2] };
        filter_plane(context, samples, plane, changes);
    });
}

/// Filters a plane, with a change of the strength for vertical and one for horizontal edges.
pub(crate) fn filter_plane(
    context: &Context,
    samples: &mut Grid<u16>,
    plane: usize,
    changes: [Option<i32>; 2],
) {
    for (edges, change) in [Edges::Vertical, Edges::Horizontal].into_iter().zip(changes) {
        if let Some(change) = change {
            filter_edges(context, samples, plane, edges, &strengths(context, plane, change));
        }
    }
}

/// The strength for each quantizer index.
fn strengths(context: &Context, plane: usize, change: i32) -> Vec<Strength> {
    let max = max_index(context.bit_depth);
    let plane_change = if plane > 0 { context.header.quantization.ac_change[plane] } else { 0 };
    let strength = |index: i32| {
        let index = if index == 0 && plane_change <= 0 {
            0
        } else {
            (index + plane_change).clamp(1, max as i32)
        };
        Strength::new(index + 8 * change, context.bit_depth, max)
    };
    (0..=max as i32).map(strength).collect()
}

/// The mean of two values, unless one of them is zero.
fn combine(first: i32, second: i32) -> i32 {
    if first != 0 && second != 0 {
        (first + second + 1) >> 1
    } else {
        first.max(second)
    }
}

/// How long a transform is across an edge. `inner` is the length of the part of a block that starts
/// or ends there. There is none if parts do not count, or if the edge is inside of it.
fn length_with_part(length: u8, inner: u8, is_transform_edge: bool) -> u8 {
    match (length, inner) {
        _ if length < inner => length,
        (8, _) if !is_transform_edge => 4,
        (16, 16) if !is_transform_edge => 8,
        _ => inner,
    }
}

fn filter_edges(
    context: &Context,
    samples: &mut Grid<u16>,
    plane: usize,
    edges: Edges,
    strengths: &[Strength],
) {
    let is_vertical = edges == Edges::Vertical;
    let is_chroma = plane > 0;
    let (shift_x, shift_y) = context.shifts(plane);
    let size = &context.header.size;
    let (rows, columns) = (size.rows >> shift_y, size.columns >> shift_x);
    let transforms = &context.decoded.transforms[usize::from(is_chroma)];
    let parts = &context.decoded.parts[usize::from(is_chroma)];
    let has_parts = context.header.filters.deblocks_parts;
    let tx_edge = |info: &TxInfo| if is_vertical { info.column_edge } else { info.row_edge };
    let tx_length = |info: &TxInfo| if is_vertical { info.width } else { info.height };
    let starts_part =
        |info: &PartInfo| if is_vertical { info.is_first_column } else { info.is_first_row };
    let part_length = |info: &PartInfo| if is_vertical { info.width } else { info.height };
    let quantizer = |row: usize, column: usize| -> BlockQuantizer {
        let place = (row << shift_y, column << shift_x);
        if is_chroma {
            context.decoded.chroma[place].quantizer
        } else {
            context.decoded.blocks[place].quantizer
        }
    };
    let tiles = &context.header.tiles;
    let starts = if is_vertical { &tiles.column_starts } else { &tiles.row_starts };
    let shift = if is_vertical { shift_x } else { shift_y };
    let across_tiles = context.sequence.filters.across_tiles;
    let line = EdgeLine { is_vertical, is_chroma, max: (1 << context.bit_depth) - 1 };

    for row in usize::from(!is_vertical)..rows {
        for column in usize::from(is_vertical)..columns {
            let info = &transforms[(row, column)];
            if !context.decoded.is_active(context.header, (row << shift_y, column << shift_x)) {
                continue;
            }
            let edge = tx_edge(info);
            let is_part_edge = has_parts && starts_part(&parts[(row, column)]);
            if edge == TxEdge::None && !is_part_edge {
                continue;
            }
            let (place, count) = if is_vertical { (column, columns) } else { (row, rows) };
            let is_tile_edge = starts.contains(&(place << shift));
            if is_tile_edge && !across_tiles {
                continue;
            }
            let before = if is_vertical { (row, column - 1) } else { (row - 1, column) };
            let after = quantizer(row, column);
            let is_transform_edge = edge != TxEdge::None;
            let (mut length, mut length_before) = (tx_length(info), tx_length(&transforms[before]));
            let mut is_inside = false;
            if is_part_edge {
                let part = part_length(&parts[(row, column)]);
                is_inside = edge != TxEdge::Block && length >= part;
                length = length_with_part(length, part, is_transform_edge);
                let part_before = part_length(&parts[before]);
                length_before = length_with_part(length_before, part_before, is_transform_edge);
            }
            if !matches!(edge, TxEdge::Transform | TxEdge::Block) && !is_inside {
                continue;
            }
            let before = quantizer(before.0, before.1);
            if before.lossless && after.lossless {
                continue;
            }
            let (first, second) =
                (strengths[usize::from(before.index)], strengths[usize::from(after.index)]);
            let is_used = |strength: Strength| strength.step != 0 && strength.side != 0;
            if !is_used(first) && !is_used(second) {
                continue;
            }
            let mut strength = Strength {
                step: combine(first.step, second.step),
                side: combine(first.side, second.side),
            };
            if !is_transform_edge {
                strength = Strength { step: strength.step >> 3, side: strength.side >> 3 };
            }

            let mut length = length.min(length_before);
            // Do not use samples behind the end of the frame.
            let limit = if is_chroma { 8 } else { 16 };
            if 4 * place + usize::from(limit) > 4 * count {
                length = length.min(limit);
            }
            // Less memory is needed if few rows before an edge change.
            let is_narrow = if is_vertical { is_tile_edge } else { (4 * row) << shift_y & 63 == 0 };
            let place = (4 * row, 4 * column);
            let kept = [before.lossless, after.lossless];
            line.filter(samples, place, length, is_narrow, strength, kept);
        }
    }
}

/// Filters a frame that is made from others in squares of the same size.
pub(super) fn filter_interpolated(context: &Context, planes: &mut [Grid<u16>]) {
    let header = context.header;
    let Some(inter) = &header.inter else { return };
    let part = inter.interpolated_part_size(&context.sequence.motion);
    let max_index = max_index(context.bit_depth);
    for (plane, samples) in planes.iter_mut().enumerate() {
        let (shift_x, shift_y) = context.shifts(plane);
        let change = header.quantization.ac_change[plane];
        let level = header.quantization.base_index as i32 + if plane > 0 { change } else { 0 };
        let strength = Strength::new(level, context.bit_depth, max_index);
        for edges in [Edges::Vertical, Edges::Horizontal] {
            let is_vertical = edges == Edges::Vertical;
            let line =
                EdgeLine { is_vertical, is_chroma: plane > 0, max: (1 << context.bit_depth) - 1 };
            let (starts, shift) = match edges {
                Edges::Vertical => (&header.tiles.column_starts, shift_x),
                Edges::Horizontal => (&header.tiles.row_starts, shift_y),
            };
            let (width, height) = (part >> shift_x, part >> shift_y);
            let (length, step) = match edges {
                Edges::Vertical => (width, (4, width)),
                Edges::Horizontal => (height, (height, 4)),
            };
            let (rows, columns) = (4 * header.size.rows, 4 * header.size.columns);
            for y in (0..rows >> shift_y).step_by(step.0) {
                for x in (0..columns >> shift_x).step_by(step.1) {
                    let place = if is_vertical { x } else { y };
                    if place == 0 {
                        continue;
                    }
                    let is_tile_edge = starts.contains(&((place << shift) / 4));
                    if is_tile_edge && !context.sequence.filters.across_tiles {
                        continue;
                    }
                    let is_narrow =
                        if is_vertical { is_tile_edge } else { (y << shift_y) & 63 == 0 };
                    line.filter(samples, (y, x), length as u8, is_narrow, strength, [false; 2]);
                }
            }
        }
    }
}

/// The edges in one direction of a plane.
#[derive(Clone, Copy)]
struct EdgeLine {
    is_vertical: bool,
    is_chroma: bool,
    /// The largest sample.
    max: i32,
}

impl EdgeLine {
    /// Filters four lines of samples across an edge. `length` is that of the shorter transform,
    /// and `kept` says on which sides the samples stay the same.
    fn filter(
        &self,
        samples: &mut Grid<u16>,
        (y, x): (usize, usize),
        length: u8,
        is_narrow: bool,
        strength: Strength,
        kept: [bool; 2],
    ) {
        let after = match length {
            ..=4 => 1,
            8 => 3,
            _ if self.is_chroma => 4,
            16 => 6,
            _ => 8,
        };
        let before = match is_narrow {
            true if self.is_chroma => 2.min(after),
            true => 6.min(after),
            false => after,
        };
        let stride = samples.stride();
        let (step, along) = if self.is_vertical { (1, stride) } else { (stride, 1) };
        let reach = (before + 1).clamp(3, 8);
        let line = if self.is_vertical {
            samples.tail_mut(y, x - reach)
        } else {
            samples.tail_mut(y - reach, x)
        };
        let edge = Edge { at: reach * step, step, before, after };
        let width = edge.choose_width(line, 3 * along, strength);
        if width == 0 {
            return;
        }
        let edge = Edge { before: before.min(width), after: after.min(width), ..edge };
        for i in 0..4 {
            edge.smooth(&mut line[i * along..], strength.step, kept, self.max);
        }
    }
}

/// The samples across an edge.
#[derive(Clone, Copy)]
struct Edge {
    /// The index of the first sample after the edge.
    at: usize,
    /// The distance of the samples.
    step: usize,
    /// How many samples can change on both sides.
    before: usize,
    after: usize,
}

impl Edge {
    /// Finds out how many samples to change, from the first and the last line. More of them change
    /// where the picture is smooth.
    fn choose_width(&self, samples: &[u16], last: usize, strength: Strength) -> usize {
        let Strength { step, side } = strength;
        if step == 0 || side == 0 {
            return 0;
        }
        let sample = |line: usize, distance: isize| {
            i32::from(samples[line + self.at.wrapping_add_signed(distance * self.step as isize)])
        };
        // The mean over both lines
        let mean = |value: &dyn Fn(usize) -> i32| (value(0).abs() + value(last).abs() + 1) >> 1;
        let bend = |distance: isize| {
            mean(&|line| {
                sample(line, distance - 1) - 2 * sample(line, distance) + sample(line, distance + 1)
            })
        };
        let outer = bend(-2).max(bend(1));
        if outer > side {
            return 0;
        }
        if self.after == 1 || outer > side >> 2 {
            return 1;
        }
        let inner = bend(-1) + bend(0);
        if inner > 4 * step {
            return 1;
        }
        if outer > side >> 3 || inner > 3 * step {
            return 2;
        }
        // How far a sample is from the line through the two samples next to the edge.
        let slope_before = |distance: isize| {
            mean(&|line| {
                let first = sample(line, -1);
                first - sample(line, -1 - distance) - distance as i32 * (first - sample(line, -2))
            })
        };
        let slope_after = |distance: isize| {
            mean(&|line| {
                let first = sample(line, 0);
                first - sample(line, distance) - distance as i32 * (first - sample(line, 1))
            })
        };
        let limit = (3 * side) >> 4;
        if self.before > 2 && slope_before(3) > limit || slope_after(3) > limit {
            return 2;
        }
        if self.after == 3 {
            return 3;
        }
        let mut width = 3;
        for next in (4..=self.after).step_by(2) {
            let limit = (side * next as i32) >> 4;
            let distance = next.min(7);
            if inner << 4 > step * i32::from(WIDTH_THRESHOLDS[next - 4])
                || self.before >= distance && slope_before(distance as isize) > limit
                || slope_after(distance as isize) > limit
            {
                return width;
            }
            width = next;
        }
        self.after
    }

    /// Spreads the step at the edge over the samples around it.
    fn smooth(&self, samples: &mut [u16], step: i32, kept: [bool; 2], max: i32) {
        let sample = |index: usize| i32::from(samples[index]);
        let (at, distance) = (self.at, self.step);
        let width = self.before.max(self.after);
        let limit = step * i32::from(EDGE_LIMITS[width - 1]);
        let change = sample(at - 2 * distance) - sample(at + distance)
            + 3 * (sample(at) - sample(at - distance));
        let change = (4 * change).clamp(-limit, limit);
        let part = |width: usize, i: usize| {
            let scale = i32::from(EDGE_SCALES[width - 1]);
            (change * scale * (width - i) as i32 + (1 << 10)) >> 11
        };
        if !kept[1] {
            for i in 0..self.after {
                let sample = &mut samples[at + i * distance];
                *sample = (i32::from(*sample) - part(self.after, i)).clamp(0, max) as u16;
            }
        }
        if !kept[0] {
            for i in 0..self.before {
                let sample = &mut samples[at - (i + 1) * distance];
                *sample = (i32::from(*sample) + part(self.before, i)).clamp(0, max) as u16;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_become_ramps() {
        let mut samples: Vec<u16> = [100; 8].into_iter().chain([108; 8]).collect();
        let edge = Edge { at: 8, step: 1, before: 8, after: 8 };
        let strength = Strength { step: 8, side: 100 };
        assert_eq!(edge.choose_width(&samples, 0, strength), 8);
        edge.smooth(&mut samples, 8, [false; 2], 255);
        assert!(samples.windows(2).all(|pair| pair[0] <= pair[1] && pair[1] - pair[0] <= 1));

        // Weak filters leave strong edges alone.
        assert_eq!(edge.choose_width(&samples, 0, Strength { step: 0, side: 0 }), 0);
    }
}
