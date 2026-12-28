//! Takes the samples of a block from another frame.

use super::STRIDE;
use crate::grid::Grid;
use crate::tables::motion::{MOTION_FILTERS, SMALL_WARP_FILTERS, WARP_FILTERS};
use crate::warp::{self, Shear, Warp};

/// The samples from one reference, in rows of 64. If two of them are put together, they have more
/// bits than the samples of a frame.
pub(crate) type Layer = [i32; STRIDE * STRIDE];

/// How many bits are removed after the first of two filters.
const FIRST_SHIFT: u32 = 3;

/// The number of the bilinear filter.
const BILINEAR: usize = 3;

/// Places in a reference have this many fractional bits.
const PLACE_BITS: u32 = 10;

/// The part of a plane that can be used. Samples outside are the same as those at its edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Area {
    /// The first and the last column.
    pub columns: (i32, i32),
    pub rows: (i32, i32),
}

impl Area {
    /// A smaller area around the samples of a block that starts at a place in the reference.
    pub fn around(self, start: (i32, i32), step: (i32, i32), size: (usize, usize)) -> Self {
        // Short filters are used for small blocks.
        let more = [size.0, size.1].map(|length| if length == 4 { 1 } else { 3 });
        self.within(start, step, size, more)
    }

    /// Like `around`, but for warps. They always use long filters.
    pub fn around_square(self, start: (i32, i32), step: (i32, i32), size: (usize, usize)) -> Self {
        self.within(start, step, size, [3; 2])
    }

    fn within(
        self,
        start: (i32, i32),
        step: (i32, i32),
        size: (usize, usize),
        more: [i32; 2],
    ) -> Self {
        let limit = |(first, last): (i32, i32), start: i32, step: i32, length: usize, more: i32| {
            let end = start + step * (length as i32 - 1);
            (
                ((start >> PLACE_BITS) - more).clamp(first, last),
                ((end >> PLACE_BITS) + more + 1).clamp(first, last),
            )
        };
        Area {
            columns: limit(self.columns, start.0, step.0, size.0, more[0]),
            rows: limit(self.rows, start.1, step.1, size.1, more[1]),
        }
    }
}

/// A plane of another frame.
#[derive(Clone, Copy)]
pub(crate) struct Source<'a> {
    pub plane: &'a Grid<u16>,
    pub area: Area,
}

impl Source<'_> {
    /// Copies samples of a row.
    #[inline]
    fn read(&self, row: i32, column: i32, samples: &mut [u16]) {
        let (first, last) = self.area.columns;
        let row = row.clamp(self.area.rows.0, self.area.rows.1) as usize;
        let end = column + samples.len() as i32;
        if column >= first && end <= last + 1 {
            samples.copy_from_slice(self.plane.row(row, column as usize..end as usize));
        } else {
            let line = self.plane.tail(row, 0);
            for (at, sample) in (column..).zip(samples) {
                *sample = line[at.clamp(first, last) as usize];
            }
        }
    }
}

/// How large a reference is compared to the current frame, with 14 fractional bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Scale {
    x: i64,
    y: i64,
}

impl Scale {
    const BITS: u32 = 14;

    pub fn new(reference: (usize, usize), frame: (usize, usize)) -> Self {
        let factor = |from: usize, to: usize| (((from << Self::BITS) + to / 2) / to) as i64;
        Scale { x: factor(reference.0, frame.0), y: factor(reference.1, frame.1) }
    }

    pub fn is_same(self) -> bool {
        (self.x, self.y) == (1 << Self::BITS, 1 << Self::BITS)
    }

    /// The place of a sample in the reference, with 10 fractional bits. The distance is in
    /// sixteenths of a sample.
    pub fn start(self, (x, y): (usize, usize), distance: (i32, i32)) -> (i32, i32) {
        const HALF: i64 = 8;
        const OFFSET: i64 = 32;
        let start = |place: usize, distance: i32, scale: i64| {
            let place = ((place as i64) << 4) + i64::from(distance) + HALF;
            (warp::round(place * scale - (HALF << Self::BITS), 8) + OFFSET) as i32
        };
        (start(x, distance.0, self.x), start(y, distance.1, self.y))
    }

    /// How far samples next to each other are apart in the reference.
    pub fn step(self) -> (i32, i32) {
        let step = |scale: i64| warp::round(scale, Self::BITS - PLACE_BITS) as i32;
        (step(self.x), step(self.y))
    }
}

/// The filter for one direction of a block.
fn filters(filter: usize, length: usize) -> &'static [[i16; 8]; 16] {
    let number = match filter {
        BILINEAR => BILINEAR,
        1 if length <= 4 => 5,
        _ if length <= 4 => 4,
        _ => filter,
    };
    &MOTION_FILTERS[number]
}

#[inline]
fn weigh<const N: usize>(filter: &[i16; N], samples: &[u16]) -> i32 {
    let Some(samples) = samples.first_chunk::<N>() else { return 0 };
    filter.iter().zip(samples).map(|(&factor, &sample)| i32::from(factor) * i32::from(sample)).sum()
}

#[inline]
fn round_off(value: i32, shift: u32) -> i32 {
    (value + (1 << (shift - 1))) >> shift
}

/// The most rows that are needed for a block. References can be twice as large.
pub(crate) const MAX_ROWS: usize = 2 * STRIDE + 8;

/// Room for the rows between both filters. Clearing it takes longer than filtering a small block,
/// so it is kept for the next one.
pub(crate) type Rows = [[i32; STRIDE]; MAX_ROWS];

/// Gets a block from any place in a reference. `shift` is the number of bits to remove at the
/// end: 11 for samples as in a frame. What was in `rows` before does not matter.
pub(crate) fn interpolate(
    source: &Source,
    start: (i32, i32),
    step: (i32, i32),
    (width, height): (usize, usize),
    filter: usize,
    shift: u32,
    (rows, output): (&mut Rows, &mut Layer),
) {
    const ONE: i32 = 1 << PLACE_BITS;
    let phase = |place: i32| (place >> 6 & 15) as usize;
    let whole = |place: i32| place >> PLACE_BITS;
    let (column, row) = (whole(start.0) - 3, whole(start.1) - 3);
    let last_row = whole((start.1 & (ONE - 1)) + (height as i32 - 1) * step.1) as usize;
    let count = whole((start.0 & (ONE - 1)) + (width as i32 - 1) * step.0) as usize + 8;

    let mut samples = [0u16; 2 * STRIDE + 8];
    let horizontal = filters(filter, width);
    for (i, output) in rows.iter_mut().enumerate().take(last_row + 8) {
        source.read(row + i as i32, column, &mut samples[..count]);
        if step.0 != ONE {
            for (j, output) in output[..width].iter_mut().enumerate() {
                let place = (start.0 & (ONE - 1)) + j as i32 * step.0;
                let filter = &horizontal[phase(place)];
                let sum = weigh(filter, &samples[whole(place) as usize..]);
                *output = round_off(sum, FIRST_SHIFT);
            }
        } else if phase(start.0) == 0 {
            for (output, &sample) in output[..width].iter_mut().zip(&samples[3..]) {
                *output = i32::from(sample) << (7 - FIRST_SHIFT);
            }
        } else {
            let filter = &horizontal[phase(start.0)];
            for (output, samples) in output[..width].iter_mut().zip(samples.windows(8)) {
                *output = round_off(weigh(filter, samples), FIRST_SHIFT);
            }
        }
    }
    let vertical = filters(filter, height);
    for (i, output) in output.chunks_exact_mut(STRIDE).enumerate().take(height) {
        let place = (start.1 & (ONE - 1)) + i as i32 * step.1;
        let filter = &vertical[phase(place)];
        let rows = &rows[whole(place) as usize..][..8];
        let output = &mut output[..width];
        if phase(place) == 0 {
            for (output, &value) in output.iter_mut().zip(&rows[3]) {
                *output = round_off(value << 7, shift);
            }
            continue;
        }
        output.fill(1 << (shift - 1));
        for (row, &factor) in rows.iter().zip(filter).filter(|(_, &factor)| factor != 0) {
            for (output, &value) in output.iter_mut().zip(row) {
                *output += value * i32::from(factor);
            }
        }
        output.iter_mut().for_each(|value| *value >>= shift);
    }
}

/// Gets a square of 8x8 samples through a warp. `place` is where the block starts in the plane,
/// and `inner` where the square is in the block.
pub(crate) fn warp_square(
    source: &Source,
    (warp, shear): (&Warp, &Shear),
    place: (usize, usize),
    shifts: (usize, usize),
    shift: u32,
    output: &mut [i32],
) {
    const MASK: i64 = (1 << warp::BITS) - 1;
    let center = |place: usize, shift: usize| ((place + 4) << shift) as i64;
    let (x, y) = warp.source(center(place.0, shifts.0), center(place.1, shifts.1));
    let (x, y) = (x >> shifts.0, y >> shifts.1);
    let (column, row) = ((x >> warp::BITS) as i32, (y >> warp::BITS) as i32);
    let (part_x, part_y) = ((x & MASK) as i32, (y & MASK) as i32);
    let filter = |place: i32| &WARP_FILTERS[(round_off(place, 10) + 3 * 64) as usize];

    let mut rows = [[0i32; 8]; 15];
    let mut samples = [0u16; 15];
    for (i, output) in (-7..8).zip(&mut rows) {
        source.read(row + i, column - 7, &mut samples);
        for (j, output) in output.iter_mut().enumerate() {
            let place = part_x + shear.horizontal[0] * (j as i32 - 4) + shear.horizontal[1] * i;
            *output = round_off(weigh(filter(place), &samples[j..]), FIRST_SHIFT);
        }
    }
    for (i, output) in output.chunks_mut(STRIDE).enumerate().take(8) {
        for (j, output) in output[..8].iter_mut().enumerate() {
            let place =
                part_y + shear.vertical[0] * (j as i32 - 4) + shear.vertical[1] * (i as i32 - 4);
            let sum = filter(place).iter().zip(&rows[i..]);
            let sum = sum.map(|(&factor, row)| i32::from(factor) * row[j]).sum();
            *output = round_off(sum, shift);
        }
    }
}

/// Gets a square of 4x4 samples through a warp, which only moves it.
pub(crate) fn warp_small_square(
    source: &Source,
    warp: &Warp,
    scale: Scale,
    place: (usize, usize),
    shifts: (usize, usize),
    shift: u32,
    output: &mut [i32],
) {
    const ONE: i64 = 1 << warp::BITS;
    let center = |place: usize, shift: usize| ((place + 2) << shift) as i64;
    let (x, y) = warp.source(center(place.0, shifts.0), center(place.1, shifts.1));
    let (mut x, mut y) = ((x >> shifts.0) - 2 * ONE, (y >> shifts.1) - 2 * ONE);
    let (mut step_x, mut step_y) = (ONE, ONE);
    if !scale.is_same() {
        (x, y) = (warp::round(x * scale.x, Scale::BITS), warp::round(y * scale.y, Scale::BITS));
        let step = scale.step();
        (step_x, step_y) = (i64::from(step.0) << 6, i64::from(step.1) << 6);
    }
    let filter =
        |place: i64| &SMALL_WARP_FILTERS[round_off((place & (ONE - 1)) as i32, 10) as usize];
    let whole = |place: i64| (place >> warp::BITS) as i32;
    let mut rows = [[0i32; 4]; 14];
    let first = whole(y);
    let count = (whole(y + 3 * step_y) - first) as usize + 6;
    for (i, output) in (0..count).zip(&mut rows) {
        for (j, output) in (0..).zip(output) {
            let mut samples = [0u16; 6];
            let place = x + j * step_x;
            source.read(first + i as i32 - 2, whole(place) - 2, &mut samples);
            *output = round_off(weigh(filter(place), &samples), FIRST_SHIFT);
        }
    }
    for (i, output) in (0..4).zip(output.chunks_mut(STRIDE)) {
        let place = y + i * step_y;
        let rows = &rows[(whole(place) - first) as usize..];
        for (j, output) in output[..4].iter_mut().enumerate() {
            let sum = filter(place).iter().zip(rows);
            let sum = sum.map(|(&factor, row)| i32::from(factor) * row[j]).sum();
            *output = round_off(sum, shift);
        }
    }
}
