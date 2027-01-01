//! Copies of the luma plane with 8 bits per sample, for finding motion quickly.

use super::threads::Threads;
use crate::grid::Grid;

/// How far the samples at the edges are repeated outside of a plane. Whole superblocks are compared,
/// and only a few of their samples have to be in the frame.
pub(super) const BORDER: usize = 160;

/// Each thread makes so many rows at once.
const ROWS: usize = 64;

/// How many more samples on each side the filter for places between samples needs.
const MARGIN: usize = 3;

/// A plane with a border around it.
#[derive(Clone)]
pub(super) struct SmallPlane {
    data: Vec<u8>,
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

/// The luma plane of a frame, and copies that are 2, 4, 8 and 16 times smaller.
pub(super) struct Pyramid {
    pub planes: [SmallPlane; 5],
}

/// The luma plane of a frame that others are predicted from.
pub(super) struct Reference {
    pub pyramid: Pyramid,
    /// The samples halfway to the next one on the right, to the one below, and to the one at the
    /// bottom right.
    pub halves: [SmallPlane; 3],
}

impl SmallPlane {
    /// Makes a plane. `fill` writes the samples of a row.
    fn new(
        (width, height): (usize, usize),
        threads: &Threads,
        fill: impl Fn(usize, &mut [u8]) + Sync,
    ) -> Self {
        let stride = width + 2 * BORDER;
        let mut data = vec![0; stride * (height + 2 * BORDER)];
        let inside = BORDER * stride..(BORDER + height) * stride;
        let parts = data[inside.clone()].chunks_mut(ROWS * stride).enumerate().collect();
        threads.in_parallel(parts, |(i, rows): (usize, &mut [u8])| {
            for (y, row) in (i * ROWS..).zip(rows.chunks_exact_mut(stride)) {
                fill(y, &mut row[BORDER..BORDER + width]);
                let (first, last) = (row[BORDER], row[BORDER + width - 1]);
                row[..BORDER].fill(first);
                row[BORDER + width..].fill(last);
            }
        });
        for y in 0..BORDER {
            data.copy_within(inside.start..inside.start + stride, y * stride);
            data.copy_within(inside.end - stride..inside.end, inside.end + y * stride);
        }
        SmallPlane { data, stride, width, height }
    }

    /// The samples from a position on, which may lie in the border.
    #[inline]
    pub fn tail(&self, row: i32, column: i32) -> &[u8] {
        let border = BORDER as i32;
        &self.data[(row + border) as usize * self.stride + (column + border) as usize..]
    }

    /// Whether a square is inside of the plane and its border. It has a position and a size, and
    /// needs some more samples on each side.
    #[inline]
    pub fn has_square(&self, place: (i32, i32), size: usize, more: usize) -> bool {
        self.has_block(place, (size, size), more)
    }

    /// The same for a block with a width and a height.
    #[inline]
    pub fn has_block(
        &self,
        (row, column): (i32, i32),
        (width, height): (usize, usize),
        more: usize,
    ) -> bool {
        let is_inside = |start: i32, length: usize, end: usize| {
            start >= more as i32 - BORDER as i32
                && start + (length + more) as i32 <= (end + BORDER) as i32
        };
        is_inside(row, height, self.height) && is_inside(column, width, self.width)
    }

    /// The same plane in half of the size. Each sample is the average of four.
    fn half(&self, threads: &Threads) -> Self {
        let size = (self.width.div_ceil(2), self.height.div_ceil(2));
        SmallPlane::new(size, threads, |y, output| {
            let [above, below] = [0, 1].map(|i| self.tail((2 * y) as i32 + i, 0));
            let pairs = above.chunks_exact(2).zip(below.chunks_exact(2));
            for (output, (above, below)) in output.iter_mut().zip(pairs) {
                let sum = u16::from(above[0]) + u16::from(above[1]);
                *output = ((sum + u16::from(below[0]) + u16::from(below[1]) + 2) >> 2) as u8;
            }
        })
    }

    /// The samples halfway between those of this plane, to the right or below. The border gets the
    /// samples at the edges again.
    fn between(&self, is_right: bool, threads: &Threads) -> Self {
        let step = if is_right { 1 } else { self.stride };
        SmallPlane::new((self.width, self.height), threads, |y, output| {
            let first = (y + BORDER) * self.stride + BORDER - 2 * step;
            let lines: [&[u8]; 6] =
                std::array::from_fn(|i| &self.data[first + i * step..][..output.len()]);
            fill_between(lines, output);
        })
    }
}

/// The samples between the third and the fourth of six lines. This is close to what decoders do with
/// the usual filter.
fn fill_between([a, b, c, d, e, f]: [&[u8]; 6], output: &mut [u8]) {
    let outer = a.iter().zip(f);
    let middle = b.iter().zip(e);
    let inner = c.iter().zip(d);
    let add = |(&first, &second): (&u8, &u8)| i16::from(first) + i16::from(second);
    for (((output, outer), middle), inner) in output.iter_mut().zip(outer).zip(middle).zip(inner) {
        let sum = add(outer) - 7 * add(middle) + 38 * add(inner);
        *output = ((sum + 32) >> 6).clamp(0, 255) as u8;
    }
}

impl Pyramid {
    /// Takes the luma plane of a frame and the size of the part that counts.
    pub fn new(luma: &Grid<u16>, size: (usize, usize), bit_depth: u8, threads: &Threads) -> Self {
        let shift = bit_depth - 8;
        let full = SmallPlane::new(size, threads, |y, output| {
            for (output, &sample) in output.iter_mut().zip(luma.row(y, 0..size.0)) {
                *output = (sample >> shift) as u8;
            }
        });
        let half = full.half(threads);
        let quarter = half.half(threads);
        let eighth = quarter.half(threads);
        let sixteenth = eighth.half(threads);
        Pyramid { planes: [full, half, quarter, eighth, sixteenth] }
    }
}

impl Reference {
    /// Takes the same as `Pyramid::new`, for a frame that was decoded.
    pub fn new(luma: &Grid<u16>, size: (usize, usize), bit_depth: u8, threads: &Threads) -> Self {
        let pyramid = Pyramid::new(luma, size, bit_depth, threads);
        let full = &pyramid.planes[0];
        let right = full.between(true, threads);
        let below = full.between(false, threads);
        let both = right.between(false, threads);
        Reference { pyramid, halves: [right, below, both] }
    }

    /// Whether a square of samples is inside of the frame and its border, also if it lies between
    /// samples.
    pub fn has_square(&self, place: (i32, i32), size: usize) -> bool {
        self.pyramid.planes[0].has_square(place, size, MARGIN)
    }

    /// One or two planes that have the samples at a place, and where it is in them. The samples are
    /// the average of both. The place is in units of a quarter of a sample.
    pub fn at(&self, (y, x): (i32, i32)) -> (&[u8], Option<&[u8]>) {
        /// Which planes are needed for the quarters of a sample down and to the right.
        const PLANES: [[(usize, usize); 4]; 4] = [
            [(0, 0), (1, 0), (1, 1), (1, 0)],
            [(0, 2), (1, 2), (1, 3), (1, 2)],
            [(2, 2), (3, 2), (3, 3), (3, 2)],
            [(0, 2), (1, 2), (1, 3), (1, 2)],
        ];
        let (row, column) = (y >> 2, x >> 2);
        let (part_y, part_x) = ((y & 3) as usize, (x & 3) as usize);
        let plane = |number: usize| match number {
            0 => &self.pyramid.planes[0],
            _ => &self.halves[number - 1],
        };
        let (first, second) = PLANES[part_y][part_x];
        let a = plane(first).tail(row + i32::from(part_y == 3), column);
        let has_two = part_y % 2 > 0 || part_x % 2 > 0;
        (a, has_two.then(|| plane(second).tail(row, column + i32::from(part_x == 3))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edges_are_repeated() {
        let samples = (0..16 * 24).map(|i| 4 * (10 * (i / 24) + i % 24) as u16).collect();
        let samples = Grid::from_data(24, samples);
        for threads in [1, 3] {
            let pyramid = Pyramid::new(&samples, (21, 13), 10, &Threads::new(threads));
            let plane = &pyramid.planes[0];
            assert_eq!((plane.width, plane.height), (21, 13));
            assert_eq!(plane.tail(3, 5)[..2], [35, 36]);
            assert_eq!(plane.tail(-7, -9)[0], 0);
            assert_eq!(plane.tail(5, 20)[..3], [70; 3]);
            assert_eq!(plane.tail(12 + BORDER as i32, 2)[0], 122);
            // Squares in the corners, and those that are one sample further outside
            let border = BORDER as i32;
            let last = (13 + border - 8, 21 + border - 8);
            for (place, is_inside) in [
                ((-border, -border), true),
                ((-border - 1, 0), false),
                ((0, -border - 1), false),
                (last, true),
                ((last.0 + 1, 0), false),
                ((0, last.1 + 1), false),
            ] {
                assert_eq!(plane.has_square(place, 8, 0), is_inside, "{place:?}");
            }
            assert!(!plane.has_square(last, 8, 1) && plane.has_square((0, 0), 8, 1));
            let half = &pyramid.planes[1];
            assert_eq!((half.width, half.height), (11, 7));
            // The averages of 0, 1, 10, 11 and of 120, 121 and the row below, which repeats them
            assert_eq!((half.tail(0, 0)[0], half.tail(6, 0)[0]), (6, 121));
        }
    }

    /// In a plane where the samples grow evenly, everything between them is known.
    #[test]
    fn places_between_samples() {
        let samples = (0..48 * 48).map(|i| (8 * (i / 48) + 12 * (i % 48) / 4) as u16).collect();
        let samples = Grid::from_data(48, samples);
        let reference = Reference::new(&samples, (24, 24), 8, &Threads::new(1));
        for (y, x) in (20..60).flat_map(|y| (20..60).map(move |x| (y, x))) {
            let (first, second) = reference.at((y, x));
            let second = second.unwrap_or(first);
            let found = f32::from(first[0]) / 2.0 + f32::from(second[0]) / 2.0;
            let expected = 2.0 * y as f32 + 0.75 * x as f32;
            assert!((found - expected).abs() <= 1.0, "{found} at {y}, {x} instead of {expected}");
        }
        assert!(reference.has_square((-157, 117), 64) && !reference.has_square((-158, 0), 64));
    }
}
