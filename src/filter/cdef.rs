//! The constrained directional enhancement filter. It smooths blocks of 8x8 samples along the
//! direction of what they show.

use super::{Area, Context};
use crate::grid::{Band, Grid};
use crate::simd::{dispatch, Ints, Shorts, Simd, LANES};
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

/// Stands for samples that must not be used. As a number with a sign it is lower than all samples,
/// and without one it is higher. The difference is so large that it does not count.
const MISSING: u16 = 0x8001;

/// Columns in a block together with two samples on each side, and a few more to load vectors.
const STRIDE: usize = 16;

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
                // Only the primary filter has a direction.
                let texture = if strength.luma.0 == 0 && strength.chroma.0 == 0 {
                    Texture { direction: 0, contrast: 0 }
                } else {
                    Texture::new(&source[0], x, y, depth_shift)
                };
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
        let mut samples = [[0; 8]; 8];
        for (i, samples) in samples.iter_mut().enumerate() {
            *samples = *plane.tail(y + i, x).first_chunk().expect("blocks are inside of the plane");
        }
        find_texture(&samples, depth_shift)
    }
}

/// Zeros, a part of a block, and more zeros, to load it from any place.
type Padded = [i16; 32];

dispatch! {
    fn find_texture(samples: &[[u16; 8]; 8], depth_shift: u32) -> Texture = find_texture_with;
}

#[inline(always)]
fn find_texture_with<S: Simd>(simd: S, samples: &[[u16; 8]; 8], depth_shift: u32) -> Texture {
    // The squares are divided by the number of samples in the line, as a part of 840.
    const DIAGONAL: [i16; 16] =
        [840, 420, 280, 210, 168, 140, 120, 105, 120, 140, 168, 210, 280, 420, 840, 0];
    const STEEP: [i16; 16] = [420, 210, 140, 105, 105, 105, 105, 105, 140, 210, 420, 0, 0, 0, 0, 0];
    const STRAIGHT: [i16; 16] = [105, 105, 105, 105, 105, 105, 105, 105, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut rows: [Padded; 8] = [[0; 32]; 8];
    // The sums of two samples next to each other, of two in a column, and of whole rows.
    let mut pairs: [Padded; 8] = [[0; 32]; 8];
    let mut row_pairs: [Padded; 4] = [[0; 32]; 4];
    let mut row_sums = [0i16; 16];
    for i in 0..8 {
        for j in 0..8 {
            let value = (samples[i][j] >> depth_shift) as i16 - 128;
            rows[i][8 + j] = value;
        }
        for j in 0..4 {
            pairs[i][8 + j] = rows[i][8 + 2 * j] + rows[i][9 + 2 * j];
        }
        row_sums[i] = pairs[i][8] + pairs[i][9] + pairs[i][10] + pairs[i][11];
    }
    for i in 0..4 {
        for j in 0..8 {
            row_pairs[i][8 + j] = rows[2 * i][8 + j] + rows[2 * i + 1][8 + j];
        }
    }
    // The sums over the lines of the block in each direction. Some are in the opposite order, which
    // changes nothing.
    let mut sums = [simd.shorts(0); 8];
    for i in 0..8 {
        sums[0] = sums[0] + simd.load(&rows[i][8 - i..]);
        sums[4] = sums[4] + simd.load(&rows[i][1 + i..]);
        sums[1] = sums[1] + simd.load(&pairs[i][8 - i..]);
        sums[3] = sums[3] + simd.load(&pairs[i][1 + i..]);
    }
    for i in 0..4 {
        sums[5] = sums[5] + simd.load(&row_pairs[i][5 + i..]);
        sums[6] = sums[6] + simd.load(&row_pairs[i][8..]);
        sums[7] = sums[7] + simd.load(&row_pairs[i][8 - i..]);
    }
    sums[2] = simd.load(&row_sums);

    let (zero, first) = (simd.shorts(0), simd.pairs(1, 0));
    let mut scores = [0; 8];
    for direction in 0..8 {
        let factors = match direction {
            2 | 6 => &STRAIGHT,
            0 | 4 => &DIAGONAL,
            _ => &STEEP,
        };
        let sums = sums[direction].interleave(zero);
        let factors = simd.load(factors).interleave(zero);
        let mut score = simd.ints(0);
        for i in 0..2 {
            let squares = sums[i].multiply_pairs(sums[i]);
            score = score + squares.multiply(factors[i].multiply_pairs(first));
        }
        scores[direction] = score.sum();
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

/// Limits differences. Large ones are likely to be real edges, so they count less.
#[inline(always)]
fn constrain<V: Shorts>(differences: V, strength: V, shift: u32) -> V {
    let sizes = differences.abs();
    let limits = strength.reduce(sizes.shift_right_unsigned(shift));
    sizes.min_unsigned(limits).with_sign_of(differences)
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
    let (x, y) = (block.x.start, block.y.start);
    let is_inside = x >= region.x.start + 2
        && y >= region.y.start + 2
        && block.x.end + 2 <= region.x.end
        && block.y.end + 2 <= region.y.end
        // There is always this much memory after the last sample.
        && y + block.y.len() + 3 <= source.rows();
    let size = (block.x.len(), block.y.len());
    let samples = if is_inside {
        filter_samples(source.tail(y - 2, x - 2), source.stride(), size, settings)
    } else {
        Surroundings::new(source, block, region).filter(settings)
    };
    let width = block.x.len();
    for (y, samples) in block.y.clone().zip(samples.chunks_exact(width)) {
        for (output, &sample) in output.row_mut(y, block.x.clone()).iter_mut().zip(samples) {
            *output = sample as u16;
        }
    }
}

/// The samples of a block and two more on each side.
pub(crate) struct Surroundings {
    samples: [u16; STRIDE * (STRIDE - 3)],
    width: usize,
    height: usize,
}

impl Surroundings {
    pub fn new(source: &Grid<u16>, block: &Area, region: &Area) -> Self {
        let mut samples = [MISSING; STRIDE * (STRIDE - 3)];
        let (x, y) = (block.x.start, block.y.start);
        let columns = x.saturating_sub(2).max(region.x.start)..(block.x.end + 2).min(region.x.end);
        let rows = y.saturating_sub(2).max(region.y.start)..(block.y.end + 2).min(region.y.end);
        for row in rows {
            let at = (row + 2 - y) * STRIDE + columns.start + 2 - x;
            samples[at..at + columns.len()].copy_from_slice(source.row(row, columns.clone()));
        }
        Surroundings { samples, width: block.x.len(), height: block.y.len() }
    }

    /// Gives the filtered samples of the block, row after row.
    pub fn filter(&self, settings: &Settings) -> [i16; 64] {
        filter_samples(&self.samples, STRIDE, (self.width, self.height), settings)
    }
}

dispatch! {
    /// Filters a block that starts in the third row and column of `samples`. There have to be eight
    /// samples from each place on that the filter uses. Gives the results row after row.
    fn filter_samples(
        samples: &[u16],
        stride: usize,
        size: (usize, usize),
        settings: &Settings,
    ) -> [i16; 64] = filter_samples_with;
}

#[inline(always)]
fn filter_samples_with<S: Simd>(
    simd: S,
    samples: &[u16],
    stride: usize,
    (width, height): (usize, usize),
    settings: &Settings,
) -> [i16; 64] {
    let &Settings { primary, secondary, damping, direction, depth_shift } = settings;
    let is_odd = primary >> depth_shift & 1 == 1;
    let weights = if is_odd { [3, 3] } else { [4, 2] };
    // The offset of each pair of neighbors, and their weight: first for the primary filter.
    let mut steps = [(0isize, 0i16); 6];
    for i in 0..2 {
        for (j, turn) in [0, 2, 6].into_iter().enumerate() {
            let (row, column) = DIRECTIONS[(direction + turn) % 8][i];
            let weight = if j == 0 { weights[i] } else { 2 - i as i16 };
            steps[2 * j + i] = (row * stride as isize + column, weight);
        }
    }
    let mut output = [0; 64];
    let count = width * height;
    // A single filter never leaves the range of the samples.
    let has_both = primary != 0 && secondary != 0;
    let used = if primary == 0 {
        2..6
    } else if secondary == 0 {
        0..2
    } else {
        0..6
    };
    let strengths = [primary, secondary]
        .map(|strength| (strength as i16, damping.saturating_sub(strength.max(1).ilog2())));
    let start = 2 * stride + 2;
    let mut i = 0;
    while i < count {
        // The first of the 16 samples
        let at = start + i / width * stride;
        let middle = load_rows(simd, samples, at, stride, width);
        let mut sums = simd.shorts(0);
        let (mut min, mut max) = (middle, middle);
        for k in used.clone() {
            let (step, weight) = steps[k];
            let (strength, shift) = strengths[usize::from(k >= 2)];
            let strength = simd.shorts(strength);
            let mut both = simd.shorts(0);
            for step in [step, -step] {
                let neighbors =
                    load_rows(simd, samples, at.wrapping_add_signed(step), stride, width);
                both = both + constrain(neighbors - middle, strength, shift);
                if has_both {
                    min = min.min_unsigned(neighbors);
                    max = max.max(neighbors);
                }
            }
            sums = sums + both.multiply(simd.shorts(weight));
        }
        let change = (sums + simd.shorts(8) + sums.shift_right(15)).shift_right(4);
        let mut result = middle + change;
        if has_both {
            result = result.clamp(min, max);
        }
        result.store(&mut output[i..]);
        i += LANES;
    }
    output
}

/// Loads 16 samples of a block: two rows, or four if they are short.
#[inline(always)]
fn load_rows<S: Simd>(
    simd: S,
    samples: &[u16],
    at: usize,
    stride: usize,
    width: usize,
) -> S::Shorts {
    if width == 8 {
        return simd.load_two(&samples[at..], &samples[at + stride..]);
    }
    let mut rows = [0; LANES];
    for (i, row) in rows.chunks_exact_mut(4).enumerate() {
        row.copy_from_slice(&samples[at + i * stride..][..4]);
    }
    simd.load(&rows)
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
        let simd = crate::simd::Portable;
        let results = [0, 2, -4, 8, 40, MISSING as i16].map(|difference| {
            let mut results = [0i16; LANES];
            constrain(simd.shorts(difference), simd.shorts(4), 2).store(&mut results);
            results[0]
        });
        assert_eq!(results, [0, 2, -3, 2, 0, 0]);
    }
}
