//! The constrained directional enhancement filter. It smooths blocks of 8x8 samples along the
//! direction of what they show.

use super::{Area, Context};
use crate::grid::{Band, Grid};
use std::ops::Range;

/// The first two steps along each of eight directions, as rows and columns.
const DIRECTIONS: [[(isize, isize); 2]; 8] = [
    [(-1, 1), (-2, 2)],
    [(0, 1), (-1, 2)],
    [(0, 1), (0, 2)],
    [(0, 1), (1, 2)],
    [(1, 1), (2, 2)],
    [(1, 0), (2, 1)],
    [(1, 0), (2, 0)],
    [(1, 0), (2, -1)],
];

/// The directions in chroma planes with half the columns or half the rows.
const NARROW_DIRECTIONS: [usize; 8] = [7, 0, 2, 4, 5, 6, 6, 6];
const LOW_DIRECTIONS: [usize; 8] = [1, 2, 2, 2, 3, 4, 6, 0];

/// Stands for samples that must not be used.
const MISSING: i16 = -1;

/// Columns in a block together with two samples on each side.
const STRIDE: usize = 12;

/// How to filter a block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Settings {
    primary: i32,
    secondary: i32,
    damping: u32,
    direction: usize,
    /// How many bits samples have more than eight.
    depth_shift: u32,
}

/// What 8x8 luma samples look like.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Texture {
    /// The direction in which they change the least.
    direction: usize,
    /// How much more they change across it.
    contrast: i32,
}

/// Filters some rows of luma samples, and the color samples at the same places. The first row and
/// the one after the last are multiples of eight.
pub(crate) fn filter(
    context: &Context,
    source: &[Grid<u16>],
    output: &mut [Band<u16>],
    rows: &Range<usize>,
) {
    let Some(cdef) = &context.header.filters.cdef else { return };
    let shifts = context.shifts(1);
    let depth_shift = u32::from(context.bit_depth) - 8;
    for region in &context.regions {
        for y in (region.y.start.max(rows.start)..region.y.end.min(rows.end)).step_by(8) {
            for x in region.x.clone().step_by(8) {
                let Some(choice) = context.decoded.filters.cdef[(y / 64, x / 64)] else { continue };
                if !can_filter(context, 0, (x, y)) {
                    continue;
                }
                let strength = &cdef.strengths[usize::from(choice)];
                let texture = Texture::new(&source[0], x, y, depth_shift);
                let block = Area { x: x..x + 8, y: y..y + 8 };
                let settings = Settings::luma(strength.luma, cdef.damping, texture, depth_shift);
                filter_block(&source[0], &mut output[0], &block, region, &settings);

                if output.len() == 1 || !can_filter(context, 1, (x, y)) {
                    continue;
                }
                let settings =
                    Settings::chroma(strength.chroma, cdef.damping, texture, depth_shift, shifts);
                let (block, region) = (block.shifted(shifts), region.shifted(shifts));
                for plane in 1..3 {
                    filter_block(&source[plane], &mut output[plane], &block, &region, &settings);
                }
            }
        }
    }
}

/// Whether the 8x8 luma samples at a position can change, or the chroma samples there.
pub(crate) fn can_filter(context: &Context, plane: usize, (x, y): (usize, usize)) -> bool {
    let (row, column) = (y / 4, x / 4);
    let places = [(0, 0), (0, 1), (1, 0), (1, 1)];
    let is_lossless = |(i, j)| context.is_lossless(plane, row + i, column + j);
    let filters_skipped =
        context.header.filters.cdef.as_ref().map_or(true, |cdef| cdef.filters_skipped);
    let is_skipped = |(i, j)| context.decoded.blocks[(row + i, column + j)].skip;
    !places.into_iter().any(is_lossless) && (filters_skipped || !places.into_iter().all(is_skipped))
}

impl Settings {
    pub fn luma(
        (primary, secondary): (i32, i32),
        damping: u32,
        texture: Texture,
        depth_shift: u32,
    ) -> Self {
        let primary = primary << depth_shift;
        Settings {
            // Blocks with much contrast need more.
            primary: if texture.contrast == 0 {
                0
            } else {
                let level = (texture.contrast >> 6).checked_ilog2().unwrap_or(0).min(12) as i32;
                (primary * (4 + level) + 8) >> 4
            },
            secondary: secondary << depth_shift,
            damping: damping + depth_shift,
            direction: if primary == 0 { 0 } else { texture.direction },
            depth_shift,
        }
    }

    pub fn chroma(
        (primary, secondary): (i32, i32),
        damping: u32,
        texture: Texture,
        depth_shift: u32,
        shifts: (usize, usize),
    ) -> Self {
        Settings {
            primary: primary << depth_shift,
            secondary: secondary << depth_shift,
            damping: damping + depth_shift - 1,
            direction: match shifts {
                _ if primary == 0 => 0,
                (1, 0) => NARROW_DIRECTIONS[texture.direction],
                (0, 1) => LOW_DIRECTIONS[texture.direction],
                _ => texture.direction,
            },
            depth_shift,
        }
    }
}

impl Texture {
    pub fn new(plane: &Grid<u16>, x: usize, y: usize, depth_shift: u32) -> Self {
        // The sums over the lines of the block in each direction.
        let mut sums = [[0i32; 15]; 8];
        for i in 0..8 {
            for (j, &sample) in plane.row(y + i, x..x + 8).iter().enumerate() {
                let value = i32::from(sample >> depth_shift) - 128;
                sums[0][i + j] += value;
                sums[1][i + j / 2] += value;
                sums[2][i] += value;
                sums[3][3 + i - j / 2] += value;
                sums[4][7 + i - j] += value;
                sums[5][3 - i / 2 + j] += value;
                sums[6][j] += value;
                sums[7][i / 2 + j] += value;
            }
        }
        // The squares are divided by the number of samples in the line, as a part of 840.
        let square = |value: i32, samples: i32| value * value * (840 / samples);
        let mut scores = [0; 8];
        for (direction, (score, sums)) in scores.iter_mut().zip(&sums).enumerate() {
            *score = match direction {
                2 | 6 => sums[..8].iter().map(|&sum| square(sum, 8)).sum(),
                0 | 4 => (0..15).map(|i| square(sums[i], 8 - (i as i32 - 7).abs())).sum(),
                _ => (0..11)
                    .map(|i| square(sums[i], (2 * (i as i32).min(10 - i as i32) + 2).min(8)))
                    .sum(),
            };
        }
        let mut best = 0;
        for direction in 1..8 {
            if scores[direction] > scores[best] {
                best = direction;
            }
        }
        let contrast = (scores[best] - scores[(best + 4) % 8]) >> 10;
        Texture { direction: best, contrast }
    }
}

/// Limits a difference. Large ones are likely to be real edges, so they count less.
#[inline(always)]
fn constrain(difference: i16, strength: i16, shift: u32) -> i16 {
    let size = difference.abs();
    let limited = size.min((strength - (size >> shift)).max(0));
    if difference < 0 {
        -limited
    } else {
        limited
    }
}

/// Filters a block with samples from its region.
fn filter_block(
    source: &Grid<u16>,
    output: &mut Band<u16>,
    block: &Area,
    region: &Area,
    settings: &Settings,
) {
    if settings.primary == 0 && settings.secondary == 0 {
        return;
    }
    let samples = Surroundings::new(source, block, region).filter(settings);
    let width = block.x.len();
    for (y, samples) in block.y.clone().zip(samples.chunks_exact(width)) {
        for (output, &sample) in output.row_mut(y, block.x.clone()).iter_mut().zip(samples) {
            *output = sample as u16;
        }
    }
}

/// The samples of a block and two more on each side.
pub(crate) struct Surroundings {
    samples: [i16; STRIDE * STRIDE],
    width: usize,
    height: usize,
}

impl Surroundings {
    pub fn new(source: &Grid<u16>, block: &Area, region: &Area) -> Self {
        let mut samples = [MISSING; STRIDE * STRIDE];
        let (x, y) = (block.x.start, block.y.start);
        let columns = x.saturating_sub(2).max(region.x.start)..(block.x.end + 2).min(region.x.end);
        let rows = y.saturating_sub(2).max(region.y.start)..(block.y.end + 2).min(region.y.end);
        for row in rows {
            let at = (row + 2 - y) * STRIDE + columns.start + 2 - x;
            let columns = columns.clone();
            let samples = &mut samples[at..at + columns.len()];
            for (sample, &source) in samples.iter_mut().zip(source.row(row, columns)) {
                *sample = source as i16;
            }
        }
        Surroundings { samples, width: block.x.len(), height: block.y.len() }
    }

    /// Gives the filtered samples of the block, row after row.
    pub fn filter(&self, settings: &Settings) -> [i16; 64] {
        let &Settings { primary, secondary, damping, direction, depth_shift } = settings;
        let shift = |strength: i32| damping.saturating_sub(strength.max(1).ilog2());
        let offset = |(row, column): (isize, isize)| row * STRIDE as isize + column;
        let is_odd = primary >> depth_shift & 1 == 1;
        let weights = if is_odd { [3, 3] } else { [4, 2] };
        // The distance of each pair of neighbors, their weight, and the strength.
        let mut steps = [(0, 0i16, 0i16, 0); 6];
        for i in 0..2 {
            let step = |turn: usize| offset(DIRECTIONS[(direction + turn) % 8][i]);
            let weight = 2 - i as i16;
            steps[3 * i] = (step(0), weights[i], primary as i16, shift(primary));
            steps[3 * i + 1] = (step(2), weight, secondary as i16, shift(secondary));
            steps[3 * i + 2] = (step(6), weight, secondary as i16, shift(secondary));
        }

        // All samples of the block at once, with room for the largest one. Compilers can turn
        // loops over them into fast instructions.
        let width = self.width;
        let count = width * self.height;
        let line = |step: isize| {
            let mut values = [0i16; 64];
            for (i, values) in values[..count].chunks_exact_mut(width).enumerate() {
                let at = ((i + 2) * STRIDE + 2).wrapping_add_signed(step);
                values.copy_from_slice(&self.samples[at..at + width]);
            }
            values
        };
        let middle = line(0);
        let (mut sums, mut min, mut max) = ([0i16; 64], middle, middle);
        for (step, weight, strength, shift) in steps {
            for step in [step, -step] {
                let neighbors = line(step);
                for i in 0..64 {
                    let is_missing = neighbors[i] == MISSING;
                    let neighbor = if is_missing { middle[i] } else { neighbors[i] };
                    min[i] = min[i].min(neighbor);
                    max[i] = max[i].max(neighbor);
                    sums[i] += weight * constrain(neighbor - middle[i], strength, shift);
                }
            }
        }
        std::array::from_fn(|i| {
            let change = (8 + sums[i] - i16::from(sums[i] < 0)) >> 4;
            (middle[i] + change).clamp(min[i], max[i])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directions() {
        let find = |value: fn(usize, usize) -> u16| {
            let mut plane = Grid::new(8, 8, 0);
            for y in 0..8 {
                for x in 0..8 {
                    plane[(y, x)] = value(x, y);
                }
            }
            Texture::new(&plane, 0, 0, 0)
        };
        assert_eq!(find(|_, _| 100), Texture { direction: 0, contrast: 0 });
        assert_eq!(find(|_, y| 100 + 10 * y as u16).direction, 2);
        assert_eq!(find(|x, _| 100 + 10 * x as u16).direction, 6);
        assert_eq!(find(|x, y| 100 + 5 * (x + y) as u16).direction, 0);
    }

    #[test]
    fn large_differences_count_less() {
        let results = [0, 2, -4, 8, 40].map(|difference| constrain(difference, 4, 2));
        assert_eq!(results, [0, 2, -3, 2, 0]);
    }
}
