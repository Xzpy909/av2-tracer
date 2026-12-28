//! Copies blocks from another place.

use super::from_luma::divide_signed;
use super::{Prediction, STRIDE};
use crate::grid::Grid;

/// Where a block is in its plane, and where it is copied from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Copy {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    /// The distance to the source, in sixteenths of a sample.
    pub distance: (i32, i32),
    /// The size of the plane. Samples outside are the same as those at its edges.
    pub plane_size: (usize, usize),
}

/// Copies a block from the same plane.
pub(crate) fn copy_block(plane: &mut Grid<u16>, copy: &Copy, buffer: &mut Prediction) {
    let &Copy { x, y, width, height, distance, plane_size } = copy;
    let start = |place: usize, distance: i32| place as i32 + (distance >> 4);
    let (left, top) = (start(x, distance.0), start(y, distance.1));
    let (part_x, part_y) = (distance.0 & 15, distance.1 & 15);
    // One more row and column for vectors between samples.
    let (columns, rows) = (width + 1, height + 1);
    let limit = |place: i32, size: usize| place.clamp(0, size as i32 - 1) as usize;
    let is_inside = left >= 0 && left as usize + columns <= plane_size.0;

    let mut rows_above = [0u16; STRIDE + 1];
    for i in 0..rows {
        let mut samples = [0u16; STRIDE + 1];
        let samples = &mut samples[..columns];
        let row = limit(top + i as i32, plane_size.1);
        if is_inside {
            samples.copy_from_slice(plane.row(row, left as usize..left as usize + columns));
        } else {
            for (j, sample) in samples.iter_mut().enumerate() {
                *sample = plane[(row, limit(left + j as i32, plane_size.0))];
            }
        }
        if part_x != 0 {
            for j in 0..width {
                // The result has four more bits.
                samples[j] = mix(samples[j], samples[j + 1], part_x);
            }
        } else {
            samples.iter_mut().for_each(|sample| *sample <<= 4);
        }
        if i > 0 {
            let output = &mut buffer[(i - 1) * STRIDE..][..width];
            for ((output, &above), &below) in output.iter_mut().zip(&rows_above).zip(&*samples) {
                let sum =
                    u32::from(above) * (16 - part_y) as u32 + u32::from(below) * part_y as u32;
                *output = ((sum + 128) >> 8) as u16;
            }
        }
        rows_above[..columns].copy_from_slice(samples);
    }
    for (i, row) in buffer.chunks_exact(STRIDE).take(height).enumerate() {
        plane.row_mut(y + i, x..x + width).copy_from_slice(&row[..width]);
    }
}

/// The value between two samples, times 16.
fn mix(first: u16, second: u16, part: i32) -> u16 {
    (i32::from(first) * (16 - part) + i32::from(second) * part) as u16
}

/// Where a block is, and what it can be compared with to adapt its brightness.
pub(crate) struct Surroundings<'a> {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    /// The plane that the block was copied from, if it is another one.
    pub source: Option<&'a Grid<u16>>,
    /// Where the block starts there.
    pub start: (i32, i32),
    /// The size of the plane, and of the one with the source.
    pub plane_size: (usize, usize),
    pub source_size: (usize, usize),
    pub has_above: bool,
    pub has_left: bool,
    pub is_luma: bool,
}

/// How many fractional bits the factor for the brightness has.
const FACTOR_BITS: u32 = 8;

/// Adapts a block to the samples around it. They are compared with those around the source to
/// find a factor, if there is none yet. This gives the factor.
pub(crate) fn adapt_brightness(
    plane: &mut Grid<u16>,
    around: &Surroundings,
    known_factor: Option<i64>,
    bit_depth: u8,
) -> i64 {
    const SHIFT: u32 = FACTOR_BITS;
    let &Surroundings { x, y, width, height, plane_size, source_size, .. } = around;
    let most = if around.is_luma { 16 } else { 8 };
    // Only powers of two are possible.
    let usable = |place: usize, length: usize, size: usize| match length.min(size - place).min(most)
    {
        12 => 8,
        length => length,
    };
    let columns = usable(x, width, plane_size.0);
    let rows = usable(y, height, plane_size.1);
    let (above, left) = match (around.has_above, around.has_left) {
        (true, true) => match (columns, rows) {
            (16, 16) => (16, 16),
            (5.., 5..) => (8, 8),
            (..16, ..16) => (4, 4),
            (16, _) => (16, 0),
            _ => (0, 16),
        },
        (true, false) => (columns, 0),
        (false, true) => (0, rows),
        (false, false) => (0, 0),
    };

    let source_plane = around.source.unwrap_or(plane);
    let source = |i: i32, j: i32| {
        let row = (around.start.1 + i).clamp(0, source_size.1 as i32 - 1);
        let column = (around.start.0 + j).clamp(0, source_size.0 as i32 - 1);
        i64::from(source_plane[(row as usize, column as usize)])
    };
    let (mut sum_x, mut sum_y, mut sum_xy, mut sum_xx) = (0, 0, 0, 0);
    let mut add = |source: i64, sample: u16| {
        let sample = i64::from(sample);
        sum_x += source;
        sum_y += sample;
        sum_xy += source * sample;
        sum_xx += source * source;
    };
    let places = |length: usize, count: usize| {
        let step = length / count.max(1);
        (0..count).map(move |i| i * step + step / 2)
    };
    for i in places(columns, above) {
        add(source(-1, i as i32), plane[(y - 1, x + i)]);
    }
    for i in places(rows, left) {
        add(source(i as i32, -1), plane[(y + i, x - 1)]);
    }

    let mut factor = known_factor.unwrap_or(1 << SHIFT);
    let mut offset = -(1 << (SHIFT - 1));
    let count = (above + left) as i64;
    if count > 0 {
        let shared = sum_xy - sum_x * sum_y / count;
        let divided = sum_xx - sum_x * sum_x / count;
        if known_factor.is_none() && shared != 0 && divided != 0 {
            factor = match divide_signed(shared, divided) {
                0 => factor,
                factor => i64::from(factor),
            };
        }
        offset = ((sum_y << SHIFT) - sum_x * factor) / count;
    } else if !around.is_luma {
        factor = 1 << SHIFT;
    }
    let max = (1 << bit_depth) - 1;
    for i in 0..height {
        for sample in plane.row_mut(y + i, x..x + width) {
            let value = (i64::from(*sample) * factor + offset) >> SHIFT;
            *sample = value.clamp(0, max) as u16;
        }
    }
    factor
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plane where the samples in a row go up in steps of ten.
    fn plane() -> Grid<u16> {
        let mut plane = Grid::new(16, 16, 0);
        for i in 0..256 {
            plane[(i / 16, i % 16)] = 10 * (i % 16) as u16;
        }
        plane
    }

    fn copy(distance: (i32, i32)) -> Copy {
        Copy { x: 8, y: 8, width: 4, height: 4, distance, plane_size: (16, 16) }
    }

    #[test]
    fn between_samples() {
        let mut plane = plane();
        copy_block(&mut plane, &copy((-8 * 16 + 4, -8 * 16)), &mut [0; 64 * 64]);
        // The first one is 2.5.
        assert_eq!(plane.row(8, 7..13), [70, 3, 13, 23, 33, 120]);
    }

    #[test]
    fn outside_the_plane() {
        let mut plane = plane();
        copy_block(&mut plane, &copy((-10 * 16, -100 * 16)), &mut [0; 64 * 64]);
        assert_eq!(plane.row(8, 8..12), [0, 0, 0, 10]);
    }

    #[test]
    fn brightness_around_the_block() {
        let mut plane = plane();
        plane.fill(7..12, 7..12, 50);
        let copy = copy((-4 * 16, -4 * 16));
        copy_block(&mut plane, &copy, &mut [0; 64 * 64]);
        let around = Surroundings {
            x: 8,
            y: 8,
            width: 4,
            height: 4,
            source: None,
            start: (4, 4),
            plane_size: (16, 16),
            source_size: (16, 16),
            has_above: true,
            has_left: true,
            is_luma: true,
        };
        adapt_brightness(&mut plane, &around, None, 8);
        // The samples around the block are 50, and those around the source 42.5 on average.
        assert_eq!(plane.row(8, 8..12), [47, 57, 67, 77]);
    }
}
