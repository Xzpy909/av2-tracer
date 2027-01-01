//! Removes noise from frames that many others depend on.
//!
//! The noise is different in each frame. If it stays in a frame that others are predicted from, it
//! costs bits there, and then again in the others, where it is wrong. The average of several
//! frames, after following the motion, has much less of it.
//!
//! Videos that have been encoded before often repeat their noise for some frames, and then have
//! other noise for the next ones. So frames that are further away help too, where nothing moves, not
//! even by a fraction of a sample.
//!
//! The frame is also shown, so nothing else may get lost. In dark scenes, thin lines and the colors
//! of faces can be as weak as strong noise. So this first measures how much noise there is, and only
//! mixes what does not differ much more. Then [`keep_differences`] brings back what would be visible.

mod follow;
mod keep;
mod places;
mod shifts;

use super::frame::Original;
use super::threads::Threads;
use crate::block::Vector;
use crate::frame::Picture;
use crate::grid::Grid;
use crate::predict::{
    interpolate, store_layer, Area, Buffers, Filter, Layer, Output, Precision, Source,
};
use crate::simd::{dispatch, Ints, Shorts, Simd, LANES};
use crate::tables::motion::MOTION_FILTERS;
use follow::follow;
use keep::{keep_differences, PRECISION};
use shifts::find_still_blocks;

/// Blocks have so many luma samples on each side.
const SIZE: usize = 16;

/// The number of luma samples in a block.
const AREA: usize = SIZE * SIZE;

/// The largest blocks that are followed have so many samples on each side. Frames are filled up to
/// a multiple of this.
const LARGEST_SIZE: usize = 64;

/// The largest tolerance for squared differences between samples with 8 bits. The second one is for
/// frames that are far away. They only help where nothing moves, so it is safe to have more of it.
const MAX_TOLERANCES: [f32; 2] = [5.0, 10.0];

/// The tolerances are at most so many times as large as the squared differences from noise.
const ABOVE_NOISE: [f32; 2] = [16.0, 32.0];

/// Blocks with a smaller mean squared difference between samples with 8 bits are the same in both
/// frames, so they tell nothing about the noise.
const SAME: f32 = 0.004;

/// So many of the blocks that are not the same have nothing but noise.
const NOISY_PART: f32 = 0.25;

/// Frames that are far away are compared in cells with so many samples on each side.
const CELL: usize = 4;

/// The number of cells in each row and column of a block.
const CELLS: usize = SIZE / CELL;

/// If the squared differences in a block are more than this many times as large as the tolerance,
/// the other frame shows something else there.
const LIMIT: f32 = 4.0;

/// The other frames that help to clean one. They come from the same scene.
pub(super) struct Others<'a> {
    /// Those right before and after it.
    pub close: Vec<&'a Original>,
    /// Some of those further away, before and after it. The closest ones come first.
    pub far: [Vec<&'a Original>; 2],
    /// See `Cleaning`.
    pub rings: &'static [i32],
}

/// A frame to clean.
struct Cleaner<'a> {
    picture: &'a Picture,
    /// Other frames, and where the blocks of the frame are in them.
    close: Vec<(&'a Picture, Grid<Vector>)>,
    /// Frames that are further away, before and after this one, and how much their blocks count. Those
    /// that move do not help.
    far: [Vec<(&'a Picture, Grid<f32>)>; 2],
    /// Another frame counts much less if the squared differences between the samples in a plane are
    /// larger. The second ones are for frames that are far away.
    tolerances: [[f32; 3]; 2],
}

/// The samples of a block from the first one on, and the distance between its rows.
type Samples<'a> = (&'a [u16], usize);

/// Sums of the samples at each place of a block over several frames, and how much they count. The
/// rows are as wide as the block in the plane.
struct Sums {
    totals: [f32; AREA],
    weights: [f32; AREA],
}

/// Mixes a frame with others that show almost the same. `step` is the size of the steps between
/// levels, in the scale of the samples.
pub(super) fn clean(
    original: &Original,
    others: &Others,
    step: f32,
    threads: &Threads,
) -> Original {
    let picture = &original.picture;
    // How much larger samples and their squares are than with 8 bits
    let unit = f32::from(1u16 << (picture.bit_depth - 8));
    let close = threads.in_parallel(others.close.clone(), |other| {
        (&other.picture, follow(original, other, others.rings))
    });
    let largest = MAX_TOLERANCES.map(|largest| (step / unit).powi(2).min(largest));
    let far = others.far.each_ref().map(|frames| {
        threads.in_parallel(frames.clone(), |other| {
            (&other.picture, find_still_blocks(original, other, LIMIT * largest[1]))
        })
    });
    let mut cleaner = Cleaner { picture, close, far, tolerances: [[0.0; 3]; 2] };
    let same = SAME * unit.powi(2);
    let noise = cleaner.measure_noise(same, threads);
    cleaner.tolerances = [0, 1].map(|i| {
        noise.map(|noise| (ABOVE_NOISE[i] * noise).clamp(same, largest[i] * unit.powi(2)))
    });
    let planes = cleaner.run(step, threads);
    original.with_planes(planes, threads)
}

/// How many blocks a picture has, as rows and columns. Some of them can be outside of the frame,
/// where its planes are filled up.
fn count_blocks(picture: &Picture) -> (usize, usize) {
    let count = |units: usize| (4 * units).next_multiple_of(LARGEST_SIZE) / SIZE;
    (count(picture.size.rows), count(picture.size.columns))
}

impl Cleaner<'_> {
    /// Finds out how large the mean squared differences between frames are in each plane where only
    /// the noise is different. Those up to `same` do not count.
    fn measure_noise(&self, same: f32, threads: &Threads) -> [f32; 3] {
        let (rows, columns) = count_blocks(self.picture);
        // One fourth of the blocks is enough.
        let found = threads.in_parallel((0..rows).step_by(2).collect(), |row| {
            let mut mover = Mover::default();
            let mut found = [const { Vec::new() }; 3];
            for column in (row / 2 % 2..columns).step_by(2) {
                for (i, found) in found.iter_mut().enumerate().take(self.picture.planes.len()) {
                    found.extend(self.least_error(i, (row, column), same, &mut mover));
                }
            }
            found
        });
        [0, 1, 2].map(|i| {
            let mut errors: Vec<f32> = found.iter().flat_map(|found| &found[i]).copied().collect();
            errors.sort_by(f32::total_cmp);
            errors.get((NOISY_PART * errors.len() as f32) as usize).copied().unwrap_or_default()
        })
    }

    /// The mean squared difference between a block in one of the planes and that in the most similar
    /// frame, if it is above `same`. Those that are far away only count if there is no other one.
    fn least_error(
        &self,
        plane: usize,
        block: (usize, usize),
        same: f32,
        mover: &mut Mover,
    ) -> Option<f32> {
        let part = Part::new(self.picture, plane, block);
        let area = (part.size.0 * part.size.1) as f32;
        let error = |others: Samples| squared_error(part.samples, others, part.size) / area;
        let close = self.close.iter().map(|(other, motion)| {
            let moved = mover.take(other, plane, part.place, part.size, motion[block]);
            // The filters between samples also remove some noise.
            error(moved) * 2.0 / (1.0 + Mover::noise_left(motion[block]))
        });
        let least = |errors: &mut dyn Iterator<Item = f32>| {
            errors.filter(|&error| error > same).min_by(f32::total_cmp)
        };
        least(&mut { close }).or_else(|| {
            let far = self.far.iter().flatten().filter(|(_, factors)| factors[block] > 0.0);
            least(&mut far.map(|(other, _)| error(Part::new(other, plane, block).samples)))
        })
    }

    /// Gives the planes of the frame without the noise.
    fn run(&self, step: f32, threads: &Threads) -> Vec<Grid<u16>> {
        let Picture { bit_depth, ref planes, .. } = *self.picture;
        let (rows, columns) = count_blocks(self.picture);
        let mut cleaned: Vec<Grid<u16>> = (0..planes.len())
            .map(|plane| {
                let (shift_x, shift_y) = shifts_of(self.picture, plane);
                Grid::new((rows * SIZE) >> shift_y, (columns * SIZE) >> shift_x, 0)
            })
            .collect();
        let mut parts: Vec<(usize, Vec<&mut [u16]>)> = (0..rows).map(|i| (i, Vec::new())).collect();
        for plane in &mut cleaned {
            let length = plane.rows() / rows * plane.stride();
            for (part, samples) in parts.iter_mut().zip(plane.tail_mut(0, 0).chunks_mut(length)) {
                part.1.push(samples);
            }
        }
        threads.in_parallel(parts, |(row, mut outputs)| self.clean_row(row, &mut outputs));
        let largest = (1 << bit_depth) - 1;
        let pairs = planes.iter().zip(&mut cleaned);
        pairs
            .map(|(original, cleaned)| {
                keep_differences(original, cleaned, step, largest, threads);
                let mut output = original.clone();
                for row in 0..cleaned.rows() {
                    let columns = 0..cleaned.stride();
                    let samples = cleaned.row(row, columns.clone());
                    output.row_mut(row, columns).copy_from_slice(samples);
                }
                output
            })
            .collect()
    }

    /// Cleans a row of blocks. `outputs` are its samples in each plane.
    fn clean_row(&self, row: usize, outputs: &mut [&mut [u16]]) {
        let mut mover = Mover::default();
        let (_, columns) = count_blocks(self.picture);
        for column in 0..columns {
            let block = (row, column);
            let mut sums = [const { Sums { totals: [0.0; AREA], weights: [1.0; AREA] } }; 3];
            for (i, sums) in sums.iter_mut().enumerate().take(outputs.len()) {
                let Part { samples, size, .. } = Part::new(self.picture, i, block);
                start_sums(samples, size, &mut sums.totals);
            }
            for (other, motion) in &self.close {
                self.add(block, other, motion[block], &mut mover, &mut sums);
            }
            for frames in &self.far {
                for (other, factors) in frames {
                    let factor = factors[block];
                    if factor == 0.0 {
                        // Later it can be back in its place.
                        continue;
                    }
                    if !self.add_far(block, other, factor, &mut sums) {
                        // Those that are even further away do not help either.
                        break;
                    }
                }
            }
            for (i, (sums, output)) in sums.iter().zip(&mut *outputs).enumerate() {
                let (width, height) = Part::new(self.picture, i, block).size;
                store_averages(
                    sums,
                    (width, height),
                    &mut output[column * width..],
                    columns * width,
                );
            }
        }
    }

    /// Adds the samples of a block from another frame. They count less where they are different.
    fn add(
        &self,
        block: (usize, usize),
        other: &Picture,
        vector: Vector,
        mover: &mut Mover,
        sums: &mut [Sums; 3],
    ) {
        let mut luma = Errors { values: [0.0; AREA], average: 0.0, scale: 0.0 };
        for (i, sums) in sums.iter_mut().enumerate().take(other.planes.len()) {
            luma.scale = 1.0 / self.tolerances[0][i];
            let Part { samples, place, size } = Part::new(self.picture, i, block);
            let moved = mover.take(other, i, place, size, vector);
            if !add_plane(samples, moved, size, i > 0, &mut luma, sums) {
                return;
            }
        }
    }

    /// Adds the samples at the same place in a frame that is far away. They count by a factor. If
    /// something moves there, nothing is added, and the result is `false`.
    fn add_far(
        &self,
        block: (usize, usize),
        other: &Picture,
        factor: f32,
        sums: &mut [Sums; 3],
    ) -> bool {
        let mut luma =
            CellErrors { cells: [[0.0; CELLS]; CELLS], average: 0.0, scale: 0.0, factor };
        sums.iter_mut().enumerate().take(other.planes.len()).all(|(i, sums)| {
            luma.scale = 1.0 / self.tolerances[1][i];
            let Part { samples, size, .. } = Part::new(self.picture, i, block);
            let found = Part::new(other, i, block).samples;
            add_far_plane(samples, found, size, i > 0, &mut luma, sums)
        })
    }
}

/// How much smaller a plane is than luma, as powers of two.
fn shifts_of(picture: &Picture, plane: usize) -> (usize, usize) {
    if plane > 0 {
        picture.layout.shifts()
    } else {
        (0, 0)
    }
}

/// A block of a frame in one of the planes.
struct Part<'a> {
    samples: Samples<'a>,
    /// The row and column of the first sample.
    place: (usize, usize),
    /// The width and the height.
    size: (usize, usize),
}

impl<'a> Part<'a> {
    fn new(picture: &'a Picture, plane: usize, (row, column): (usize, usize)) -> Self {
        let (shift_x, shift_y) = shifts_of(picture, plane);
        let size = (SIZE >> shift_x, SIZE >> shift_y);
        let place = (row * size.1, column * size.0);
        let plane = &picture.planes[plane];
        Part { samples: (plane.tail(place.0, place.1), plane.stride()), place, size }
    }
}

/// Takes blocks from places between the samples of a frame.
struct Mover {
    buffers: Buffers,
    layer: Layer,
    samples: [u16; LARGEST_SIZE * LARGEST_SIZE],
}

impl Default for Mover {
    fn default() -> Self {
        const LENGTH: usize = LARGEST_SIZE * LARGEST_SIZE;
        Mover { buffers: Buffers::default(), layer: [0; LENGTH], samples: [0; LENGTH] }
    }
}

impl Mover {
    /// The number of the filter that keeps the most detail.
    const SHARP: usize = 2;

    /// The samples of a block in another frame, whose place differs by a vector. The place and the
    /// size are those in the plane.
    fn take(
        &mut self,
        picture: &Picture,
        plane: usize,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
        vector: Vector,
    ) -> Samples<'_> {
        let samples = &picture.planes[plane];
        let (shift_x, shift_y) = shifts_of(picture, plane);
        let area = Area {
            columns: (0, samples.stride() as i32 - 1),
            rows: (0, samples.rows() as i32 - 1),
        };
        let source = Source { plane: samples, area, bit_depth: picture.bit_depth };
        // There are 1024 places for each sample, and vectors have eighths of luma samples.
        let place = |start: usize, distance: i32, shift: usize| {
            ((start as i32) << 10) + (distance << (7 - shift))
        };
        let start = (place(column, vector.x, shift_x), place(row, vector.y, shift_y));
        let filter = Filter { number: Self::SHARP, lengths: (width, height) };
        interpolate(
            &source,
            start,
            (1 << 10, 1 << 10),
            (width, height),
            filter,
            Precision::Single,
            (&mut self.buffers, &mut self.layer),
        );
        let max = ((1i32 << picture.bit_depth) - 1) as i16;
        let output = Output { samples: &mut self.samples, stride: LARGEST_SIZE, width, height };
        store_layer(&self.layer, max, output);
        (&self.samples, LARGEST_SIZE)
    }

    /// How much of the variance of noise is left in luma after the filters have moved samples like
    /// this.
    fn noise_left(vector: Vector) -> f32 {
        let [y, x] = [vector.y, vector.x].map(|distance| {
            let filter = MOTION_FILTERS[Self::SHARP][2 * (distance & 7) as usize];
            filter.iter().map(|&factor| (f32::from(factor) / 128.0).powi(2)).sum::<f32>()
        });
        y * x
    }
}

/// The squared differences between the luma samples of a block and those from another frame. One
/// stands for the tolerance.
struct Errors {
    values: [f32; AREA],
    average: f32,
    /// This makes them from squared differences in the plane that is added.
    scale: f32,
}

/// The errors of cells in the luma plane, for a frame that is far away. One stands for the
/// tolerance.
struct CellErrors {
    cells: [[f32; CELLS]; CELLS],
    average: f32,
    /// This makes them from the average of the squared differences in a cell of the plane that is
    /// added.
    scale: f32,
    /// How much the frame counts here if there are no errors.
    factor: f32,
}

dispatch! {
    /// The sum of the squared differences between two blocks. The width is a multiple of eight.
    fn squared_error(a: Samples, b: Samples, size: (usize, usize)) -> f32 = squared_error_with;

    /// Starts with the samples of a block, which has a width and a height.
    fn start_sums(samples: Samples, size: (usize, usize), totals: &mut [f32; AREA]) = start_with;

    /// Adds a plane of a block. Luma comes first, and gives its errors. If the block is too
    /// different, nothing is added, and the result is `false`.
    fn add_plane(
        samples: Samples,
        moved: Samples,
        size: (usize, usize),
        is_color: bool,
        luma: &mut Errors,
        sums: &mut Sums,
    ) -> bool = add_plane_with;

    /// Does the same for a frame that is far away. This is simpler, because there can be many of
    /// them: all samples in a cell count the same.
    fn add_far_plane(
        samples: Samples,
        found: Samples,
        size: (usize, usize),
        is_color: bool,
        luma: &mut CellErrors,
        sums: &mut Sums,
    ) -> bool = add_far_plane_with;

    /// Stores the averages of all frames, `PRECISION` times as large.
    fn store_averages(sums: &Sums, size: (usize, usize), output: &mut [u16], stride: usize)
        = store_with;
}

#[inline(always)]
fn squared_error_with(
    simd: impl Simd,
    a: Samples,
    b: Samples,
    (width, height): (usize, usize),
) -> f32 {
    let mut error = 0.0;
    for y in 0..height {
        let (a, b) = (&a.0[y * a.1..][..width], &b.0[y * b.1..][..width]);
        let mut sums = simd.ints(0);
        if width < LANES {
            let difference = simd.load_two(a, &[0; 8]) - simd.load_two(b, &[0; 8]);
            sums = sums + difference.multiply_pairs(difference);
        } else {
            for x in (0..width).step_by(LANES) {
                let difference = simd.load(&a[x..]) - simd.load(&b[x..]);
                sums = sums + difference.multiply_pairs(difference);
            }
        }
        // Samples with 12 bits can have large sums, so this is for each row.
        error += sums.sum() as f32;
    }
    error
}

/// A row of a block with `W` values in each row.
#[inline(always)]
fn row_of<T, const W: usize>((values, stride): (&[T], usize), y: usize) -> &[T; W] {
    values[y * stride..].first_chunk().expect("blocks have all of their rows")
}

/// The same for values that change. They have nothing between the rows.
#[inline(always)]
fn row_to_change<const W: usize>(values: &mut [f32; AREA], y: usize) -> &mut [f32; W] {
    values[y * W..].first_chunk_mut().expect("blocks have all of their rows")
}

#[inline(always)]
fn start_with(
    _: impl Simd,
    samples: Samples,
    (width, height): (usize, usize),
    totals: &mut [f32; AREA],
) {
    #[inline(always)]
    fn start<const W: usize>(samples: Samples, height: usize, totals: &mut [f32; AREA]) {
        for y in 0..height {
            let (samples, totals) = (row_of::<_, W>(samples, y), row_to_change::<W>(totals, y));
            for x in 0..W {
                totals[x] = f32::from(samples[x]);
            }
        }
    }
    match width {
        SIZE => start::<SIZE>(samples, height, totals),
        _ => start::<{ SIZE / 2 }>(samples, height, totals),
    }
}

#[inline(always)]
fn store_with(
    _: impl Simd,
    sums: &Sums,
    (width, height): (usize, usize),
    output: &mut [u16],
    stride: usize,
) {
    #[inline(always)]
    fn store<const W: usize>(sums: &Sums, height: usize, output: &mut [u16], stride: usize) {
        for y in 0..height {
            let totals = row_of::<_, W>((&sums.totals, W), y);
            let weights = row_of::<_, W>((&sums.weights, W), y);
            let output = &mut output[y * stride..][..W];
            for x in 0..W {
                output[x] = (f32::from(PRECISION) * totals[x] / weights[x] + 0.5) as u16;
            }
        }
    }
    match width {
        SIZE => store::<SIZE>(sums, height, output, stride),
        _ => store::<{ SIZE / 2 }>(sums, height, output, stride),
    }
}

#[inline(always)]
fn add_plane_with(
    _: impl Simd,
    samples: Samples,
    moved: Samples,
    (width, height): (usize, usize),
    is_color: bool,
    luma: &mut Errors,
    sums: &mut Sums,
) -> bool {
    match width {
        SIZE => add_columns::<SIZE>(samples, moved, height, is_color, luma, sums),
        _ => add_columns::<{ SIZE / 2 }>(samples, moved, height, is_color, luma, sums),
    }
}

/// Does the work for a plane whose blocks are `W` samples wide.
#[inline(always)]
fn add_columns<const W: usize>(
    samples: Samples,
    moved: Samples,
    height: usize,
    is_color: bool,
    luma: &mut Errors,
    sums: &mut Sums,
) -> bool {
    let mut errors = [0.0; AREA];
    let mut columns = [0.0; W];
    for y in 0..height {
        let (a, b) = (row_of::<_, W>(samples, y), row_of::<_, W>(moved, y));
        let errors = row_to_change::<W>(&mut errors, y);
        for x in 0..W {
            let difference = f32::from(a[x]) - f32::from(b[x]);
            errors[x] = difference * difference * luma.scale;
            columns[x] += errors[x];
        }
    }
    if !is_color {
        luma.values = errors;
        let mut sum = 0.0;
        for column in columns {
            sum += column;
        }
        luma.average = sum / AREA as f32;
        if luma.average > LIMIT {
            return false;
        }
    }
    blur::<W>(&mut errors, height);
    for y in 0..height {
        let errors = row_to_change::<W>(&mut errors, y);
        if is_color {
            // Color follows luma.
            let luma = row_of::<_, SIZE>((&luma.values, SIZE), y * SIZE / height);
            for x in 0..W {
                errors[x] = 25.0 / 29.0 * errors[x] + 4.0 / 29.0 * luma[(x * (SIZE / W)) % SIZE];
            }
        }
        let moved = row_of::<_, W>(moved, y);
        let totals = row_to_change::<W>(&mut sums.totals, y);
        let weights = row_to_change::<W>(&mut sums.weights, y);
        for x in 0..W {
            let weight = weight(errors[x], luma.average);
            totals[x] += weight * f32::from(moved[x]);
            weights[x] += weight;
        }
    }
    true
}

/// How much a sample counts, given the error around it and the average of its block.
#[inline(always)]
fn weight(error: f32, average: f32) -> f32 {
    let error = 5.0 / 6.0 * error + 1.0 / 6.0 * average;
    // Close to exp(-error), but without a tail
    let root = (1.0 - error / 4.0).max(0.0);
    (root * root) * (root * root)
}

#[inline(always)]
fn add_far_plane_with(
    _: impl Simd,
    samples: Samples,
    found: Samples,
    (width, height): (usize, usize),
    is_color: bool,
    luma: &mut CellErrors,
    sums: &mut Sums,
) -> bool {
    match width {
        SIZE => add_cells::<SIZE>(samples, found, height, is_color, luma, sums),
        _ => add_cells::<{ SIZE / 2 }>(samples, found, height, is_color, luma, sums),
    }
}

/// Does the work for a plane whose blocks are `W` samples wide.
#[inline(always)]
fn add_cells<const W: usize>(
    samples: Samples,
    found: Samples,
    height: usize,
    is_color: bool,
    luma: &mut CellErrors,
    sums: &mut Sums,
) -> bool {
    let (rows, columns) = (height / CELL, W / CELL);
    let mut errors = [[0.0; CELLS]; CELLS];
    let mut total = 0.0;
    for (i, errors) in errors.iter_mut().enumerate().take(rows) {
        let mut squares = [0; W];
        for y in CELL * i..CELL * (i + 1) {
            let (a, b) = (row_of::<_, W>(samples, y), row_of::<_, W>(found, y));
            for x in 0..W {
                let difference = i32::from(a[x]) - i32::from(b[x]);
                squares[x] += difference * difference;
            }
        }
        for (j, error) in errors.iter_mut().enumerate().take(columns) {
            let mut sum = 0;
            for &square in &squares[CELL * j..CELL * (j + 1)] {
                sum += square;
            }
            *error = luma.scale / (CELL * CELL) as f32 * sum as f32;
            total += *error;
        }
    }
    if !is_color {
        luma.average = total / (CELLS * CELLS) as f32;
        if luma.average > LIMIT {
            return false;
        }
    }
    smooth(&mut errors, rows, columns);
    if !is_color {
        luma.cells = errors;
    }
    for (i, errors) in errors.iter().enumerate().take(rows) {
        let mut factors = [0.0; W];
        for (j, &error) in errors.iter().enumerate().take(columns) {
            let mut error = error;
            if is_color {
                // Color follows luma.
                let luma = luma.cells[i * CELLS / rows][j * CELLS / columns];
                error = 25.0 / 29.0 * error + 4.0 / 29.0 * luma;
            }
            let weight = luma.factor * weight(error, luma.average);
            factors[CELL * j..CELL * (j + 1)].fill(weight);
        }
        for y in CELL * i..CELL * (i + 1) {
            let found = row_of::<_, W>(found, y);
            let totals = row_to_change::<W>(&mut sums.totals, y);
            let weights = row_to_change::<W>(&mut sums.weights, y);
            for x in 0..W {
                totals[x] += factors[x] * f32::from(found[x]);
                weights[x] += factors[x];
            }
        }
    }
    true
}

/// Mixes each cell with those next to it. At the edges, the outermost ones count several times.
#[inline(always)]
fn smooth(cells: &mut [[f32; CELLS]; CELLS], rows: usize, columns: usize) {
    let old = *cells;
    for i in 0..rows {
        for j in 0..columns {
            let (left, right) = (j.saturating_sub(1), (j + 1).min(columns - 1));
            cells[i][j] = 0.5 * old[i][j] + 0.25 * (old[i][left] + old[i][right]);
        }
    }
    let old = *cells;
    for i in 0..rows {
        let (above, below) = (i.saturating_sub(1), (i + 1).min(rows - 1));
        for j in 0..columns {
            cells[i][j] = 0.5 * old[i][j] + 0.25 * (old[above][j] + old[below][j]);
        }
    }
}

/// Replaces each value by the average of the 5x5 around it. The rows have `W` values. At the edges,
/// the outermost ones count several times.
#[inline(always)]
fn blur<const W: usize>(values: &mut [f32; AREA], height: usize) {
    for y in 0..height {
        let row = row_to_change::<W>(values, y);
        let mut around = [0.0; SIZE + 4];
        around[2..W + 2].copy_from_slice(row);
        for x in 0..2 {
            around[x] = row[0];
            around[W + 2 + x] = row[W - 1];
        }
        for x in 0..W {
            let sum = around[x] + around[x + 1] + around[x + 2] + around[x + 3] + around[x + 4];
            row[x] = 1.0 / 25.0 * sum;
        }
    }
    let old = *values;
    let old = (&old[..], W);
    for y in 0..height {
        let last = height - 1;
        let (a, b) = (row_of::<_, W>(old, y.saturating_sub(2)), row_of(old, y.saturating_sub(1)));
        let (c, d, e) =
            (row_of(old, y), row_of(old, (y + 1).min(last)), row_of(old, (y + 2).min(last)));
        let (b, c, d, e): (&[f32; W], &[f32; W], &[f32; W], &[f32; W]) = (b, c, d, e);
        let row = row_to_change::<W>(values, y);
        for x in 0..W {
            row[x] = a[x] + b[x] + c[x] + d[x] + e[x];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, rectangles, Random};

    const SIDE: usize = 128;

    /// Changes the samples of a frame.
    fn change(frame: &Original, mut new: impl FnMut(u16) -> u16) -> Original {
        let mut planes = frame.picture.planes.clone();
        planes[0].values_mut().for_each(|sample| *sample = new(*sample));
        frame.with_planes(planes, &Threads::new(1))
    }

    /// The samples of a frame without those outside of it.
    fn samples(frame: &Original) -> impl Iterator<Item = u16> + '_ {
        (0..SIDE).flat_map(|row| frame.picture.planes[0].row(row, 0..SIDE)).copied()
    }

    /// Cleans a frame that has samples with 8 bits.
    fn clean_simply(
        frame: &Original,
        close: Vec<&Original>,
        far: [Vec<&Original>; 2],
        step: f32,
    ) -> Original {
        clean(frame, &Others { close, far, rings: &[4, 1] }, step, &Threads::new(2))
    }

    /// Several frames show the same that moves, and each has its own noise.
    #[test]
    fn noise_is_removed() {
        let mut random = Random::new(1);
        let mut picture = rectangles(2 * SIDE, &mut random);
        picture.values_mut().for_each(|sample| *sample = 10 + *sample / 2);
        let clear = part(&picture, 50, 50, SIDE);
        let frames: Vec<Original> = (0..5)
            .map(|i| {
                let moved = part(&picture, 44 + 3 * i, 54 - 2 * i, SIDE);
                change(&moved, |sample| sample + random.below(5) as u16 - 2)
            })
            .collect();
        // Without the parts that can move out of the frames
        let error = |frame: &Original| {
            let inside = 16..SIDE - 16;
            let rows = inside.clone().map(|row| {
                let [a, b] = [frame, &clear]
                    .map(|frame| frame.picture.planes[0].row(row, inside.clone()).iter());
                a.zip(b).map(|(&a, &b)| i32::from(a.abs_diff(b)).pow(2)).sum::<i32>()
            });
            rows.sum::<i32>() as f32
        };
        let others = vec![&frames[1], &frames[0], &frames[3], &frames[4]];
        let result = clean_simply(&frames[2], others, [vec![], vec![]], 20.0);
        let (before, after) = (error(&frames[2]), error(&result));
        assert!(after < 0.45 * before, "the error is {after} instead of {before}");
    }

    /// The closest frames have the same noise, and those far away have other noise.
    #[test]
    fn far_frames_help_where_nothing_moves() {
        let mut random = Random::new(1);
        let clear = part(&rectangles(SIDE, &mut random), 0, 0, SIDE);
        let mut noisy =
            |light: u16| change(&clear, |sample| sample + 8 + light + random.below(5) as u16);
        let (frame, far) = (noisy(0), [0; 8].map(&mut noisy));
        let clean = |before: &[Original], after: &[Original]| {
            let far = [before, after].map(|frames| frames.iter().collect());
            clean_simply(&frame, vec![&frame, &frame], far, 20.0)
        };
        let [before, after] = [&frame, &clean(&far[..3], &far[3..])].map(|frame| {
            let differences = samples(&clear).zip(samples(frame));
            differences.map(|(a, b)| u32::from((a + 10).abs_diff(b)).pow(2)).sum::<u32>()
        });
        assert!(2 * after < before, "the error is {after} instead of {before}");
        // If everything has become a bit brighter, this is no noise.
        assert!(samples(&clean(&[], &[noisy(3)])).eq(samples(&frame)));
    }

    /// There is not much noise, but a part of the picture gets brighter, and a weak line moves. The
    /// first frame should stay like it is in both places.
    #[test]
    fn weak_changes_are_not_noise() {
        let mut random = Random::new(1);
        let picture = rectangles(SIDE, &mut random);
        let (area, line) = (64..112, 40);
        let frames: Vec<Original> = (0..4)
            .map(|i| {
                let mut frame = picture.clone();
                frame.fill(0..56, 0..SIDE, 60);
                for sample in frame.values_mut() {
                    *sample = 20 + *sample / 2 + u16::from(random.below(16) == 0);
                }
                for row in area.clone() {
                    let samples = frame.row_mut(row, area.clone());
                    samples.iter_mut().for_each(|sample| *sample += 2 * i);
                }
                let samples = frame.row_mut(line - 7 * usize::from(i), 0..SIDE);
                samples.iter_mut().for_each(|sample| *sample -= 4);
                part(&frame, 0, 0, SIDE)
            })
            .collect();
        let others: Vec<&Original> = frames[1..].iter().collect();
        let result = clean_simply(&frames[0], others, [vec![], vec![]], 8.0);
        for (rows, columns, limit) in [(area.clone(), area, 0.2), (line..line + 1, 8..120, 1.2)] {
            let [before, after] = [&frames[0], &result].map(|frame| {
                let plane = &frame.picture.planes[0];
                let samples = rows.clone().flat_map(|row| plane.row(row, columns.clone()));
                let sum: u32 = samples.map(|&sample| u32::from(sample)).sum();
                sum as f32 / (rows.len() * columns.len()) as f32
            });
            assert!((after - before).abs() < limit, "{after} instead of {before} in rows {rows:?}");
        }
    }

    #[test]
    fn other_pictures_are_ignored() {
        let mut random = Random::new(1);
        let frame = part(&rectangles(SIDE, &mut random), 0, 0, SIDE);
        let noise = [0; 2].map(|_| change(&frame, |_| random.below(256) as u16));
        let far = [vec![&noise[1]], vec![]];
        let result = clean_simply(&frame, vec![&noise[0]], far, 20.0);
        // Only a block with a single color can look like the space outside of a frame.
        let largest = samples(&result).zip(samples(&frame)).map(|(a, b)| a.abs_diff(b)).max();
        assert!(largest <= Some(2), "{largest:?}");
    }
}
