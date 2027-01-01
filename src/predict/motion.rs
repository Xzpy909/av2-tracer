//! Takes the samples of a block from another frame.

use super::STRIDE;
use crate::grid::Grid;
use crate::simd::{dispatch, Ints, Shorts, Simd, LANES};
use crate::tables::motion::{MOTION_FILTERS, SMALL_WARP_FILTERS, WARP_FILTERS};
use crate::warp::{self, Shear, Warp};

/// The samples from one reference, in rows of 64, see [`Precision`].
pub(crate) type Layer = [i16; STRIDE * STRIDE];

/// What the values of a layer are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Precision {
    /// Samples as in a frame, but they can be outside of its range.
    Single,
    /// If two layers are put together, their values have [`PAIR_BITS`] more bits. [`PAIR_OFFSET`]
    /// is subtracted, so that all of them fit.
    Pair,
}

pub(crate) const PAIR_BITS: u32 = 4;
pub(crate) const PAIR_OFFSET: i32 = 1 << 13;

impl Precision {
    /// How many bits are removed after the second filter.
    fn shift(self) -> u32 {
        match self {
            Precision::Single => 14 - FIRST_SHIFT,
            Precision::Pair => 14 - FIRST_SHIFT - PAIR_BITS,
        }
    }
}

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
    pub bit_depth: u8,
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
            let line = self.plane.row(row, 0..last as usize + 1);
            // The samples that are before the first column, and those up to the last one.
            let before = (first - column).clamp(0, samples.len() as i32) as usize;
            let inside = (last + 1 - column).clamp(before as i32, samples.len() as i32) as usize;
            samples[..before].fill(line[first as usize]);
            if before < inside {
                let start = (column + before as i32) as usize;
                samples[before..inside].copy_from_slice(&line[start..start + inside - before]);
            }
            samples[inside..].fill(line[last as usize]);
        }
    }
}

impl<'a> Source<'a> {
    /// The samples from a place on, row after row, if a block there needs nothing but its own
    /// samples. At least 16 follow after the start of each row.
    pub fn block(&self, start: (i32, i32), size: (usize, usize)) -> Option<&'a [u16]> {
        const FRACTION: i32 = 15 << 6;
        if (start.0 | start.1) & FRACTION != 0 {
            return None;
        }
        let (column, row) = (start.0 >> PLACE_BITS, start.1 >> PLACE_BITS);
        let Area { columns, rows } = self.area;
        let is_inside = column >= columns.0
            && column + size.0 as i32 <= columns.1 + 1
            && row >= rows.0
            && row + size.1 as i32 <= rows.1 + 1
            && self.plane.stride() >= LANES
            && row as usize + size.1 < self.plane.rows();
        is_inside.then(|| self.plane.tail(row as usize, column as usize))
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
const MAX_ROWS: usize = 2 * STRIDE + 8;

/// The rows between both filters.
type Rows = [[i16; STRIDE]; MAX_ROWS];

/// How to turn the sums after the second filter into the values of a layer.
#[derive(Clone, Copy)]
struct Rounding {
    shift: u32,
    /// What to add before the shift.
    add: i32,
}

impl Rounding {
    fn new(precision: Precision) -> Self {
        let shift = precision.shift();
        let offset = if precision == Precision::Pair { PAIR_OFFSET << shift } else { 0 };
        Rounding { shift, add: (1 << (shift - 1)) - offset }
    }

    /// One step that does the same as this one and then another one.
    #[inline(always)]
    fn before(self, next: Self) -> Self {
        Rounding { shift: self.shift + next.shift, add: self.add + (next.add << self.shift) }
    }

    #[inline(always)]
    fn round(self, sum: i32) -> i16 {
        ((sum + self.add) >> self.shift) as i16
    }
}

/// A filter without the factors that are zero on both ends.
#[derive(Clone, Copy)]
struct Factors {
    all: &'static [i16; 8],
    /// The place of the first factor, and how many pairs there are. There are none if the filter
    /// changes nothing.
    first: usize,
    pairs: usize,
}

impl Factors {
    #[inline]
    fn new(all: &'static [i16; 8]) -> Self {
        let is_used = |&i: &usize| all[i] != 0;
        let first = (0..8).find(is_used).unwrap_or(0);
        let last = (0..8).rev().find(is_used).unwrap_or(0);
        if first == last {
            return Factors { all, first, pairs: 0 };
        }
        let pairs = (last - first) / 2 + 1;
        Factors { all, first: first.min(8 - 2 * pairs), pairs }
    }

    /// The factors of `N` pairs.
    #[inline(always)]
    fn used<const N: usize>(self) -> [[i16; 2]; N] {
        let mut used = [[0; 2]; N];
        for (i, pair) in used.iter_mut().enumerate() {
            // Compilers do not know that these are at most 6.
            let place = (self.first + 2 * i).min(6);
            *pair = [self.all[place], self.all[place + 1]];
        }
        used
    }
}

/// Samples around a block, with those next to each other in memory for each row.
struct Lines<'a> {
    samples: &'a [u16],
    /// Where the samples start that are three rows above the block and three columns before it. For
    /// blocks at the edges, that can be before the first sample, and then it is a huge number.
    start: usize,
    stride: usize,
    /// Whether samples have 8 bits.
    has_bytes: bool,
}

impl Lines<'_> {
    /// The samples from a place on. There are at least as many as large vectors need.
    #[inline(always)]
    fn from(&self, row: usize, column: usize) -> &[u16] {
        &self.samples[self.start.wrapping_add(row * self.stride + column)..]
    }
}

/// Samples for blocks at the edges of a reference, in rows of this length: three before the block,
/// five after it, and as many more as large vectors read.
const PADDED: usize = STRIDE + 8 + LANES;

/// Room for them, and for the rows between both filters. Clearing it takes longer than filtering a
/// small block, so it is kept for the next one.
pub(crate) struct Buffers {
    padded: [[u16; PADDED]; STRIDE + 8],
    rows: Rows,
}

impl Default for Buffers {
    fn default() -> Self {
        Buffers { padded: [[0; PADDED]; STRIDE + 8], rows: [[0; STRIDE]; MAX_ROWS] }
    }
}

/// How to get samples between those of a reference.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Filter {
    pub number: usize,
    /// The width and the height of the parts that a block consists of. There are shorter filters for
    /// small ones.
    pub lengths: (usize, usize),
}

/// Gets a block from any place in a reference. What was in the buffers before does not matter.
/// More columns than those of the block can change in the output, up to a multiple of 16.
pub(crate) fn interpolate(
    source: &Source,
    start: (i32, i32),
    step: (i32, i32),
    (width, height): (usize, usize),
    filter: Filter,
    precision: Precision,
    (buffers, output): (&mut Buffers, &mut Layer),
) {
    let rounding = Rounding::new(precision);
    if step != (1 << PLACE_BITS, 1 << PLACE_BITS) {
        let size = (width, height);
        interpolate_scaled(
            source,
            start,
            step,
            size,
            filter.number,
            rounding,
            &mut buffers.rows,
            output,
        );
        return;
    }
    let phase = |place: i32| (place >> 6 & 15) as usize;
    let whole = |place: i32| place >> PLACE_BITS;
    let (column, row) = (whole(start.0) - 3, whole(start.1) - 3);
    let filters = [
        Factors::new(&filters(filter.number, filter.lengths.0)[phase(start.0)]),
        Factors::new(&filters(filter.number, filter.lengths.1)[phase(start.1)]),
    ];

    let Area { columns, rows } = source.area;
    let stride = source.plane.stride();
    // The samples that count, for a dimension of the block.
    let needed = |start: i32, factors: &Factors, length: usize| {
        let end = start + (factors.first + 2 * factors.pairs + length) as i32 - 2;
        // Without a filter, only the block itself.
        match factors.pairs {
            0 => (start + 3, start + 2 + length as i32),
            _ => (start + factors.first as i32, end),
        }
    };
    let needed_columns = needed(column, &filters[0], width);
    let needed_rows = needed(row, &filters[1], height);
    let is_inside = needed_columns.0 >= columns.0
        && needed_columns.1 <= columns.1
        && needed_rows.0 >= rows.0
        && needed_rows.1 <= rows.1
        // Vectors also load samples that do not count, but they have to be in memory.
        && PADDED <= stride
        && needed_rows.1 as usize + 1 < source.plane.rows();
    let has_bytes = source.bit_depth == 8;
    let lines = if is_inside {
        let start = (row as isize * stride as isize + column as isize) as usize;
        Lines { samples: source.plane.tail(0, 0), start, stride, has_bytes }
    } else {
        for i in needed_rows.0..=needed_rows.1 {
            source.read(i, column, &mut buffers.padded[(i - row) as usize][..width + 8]);
        }
        Lines { samples: buffers.padded.as_flattened(), start: 0, stride: PADDED, has_bytes }
    };
    filter_block(&lines, (width, height), filters, rounding, &mut buffers.rows, output);
}

dispatch! {
    /// Filters a block that starts in the fourth row and column of `lines`.
    fn filter_block(
        lines: &Lines,
        size: (usize, usize),
        filters: [Factors; 2],
        rounding: Rounding,
        rows: &mut Rows,
        output: &mut Layer,
    ) = filter_block_with;
}

/// The bits that samples have more after the first filter.
const FIRST_BITS: u32 = 7 - FIRST_SHIFT;

/// Calls a function with the number of pairs that a filter has.
macro_rules! with_pairs {
    ($pairs:expr, $function:ident($($argument:expr),* $(,)?)) => {
        match $pairs {
            1 => $function::<S, 1>($($argument),*),
            2 => $function::<S, 2>($($argument),*),
            3 => $function::<S, 3>($($argument),*),
            _ => $function::<S, 4>($($argument),*),
        }
    };
}

#[inline(always)]
fn filter_block_with<S: Simd>(
    simd: S,
    lines: &Lines,
    size: (usize, usize),
    [horizontal, vertical]: [Factors; 2],
    rounding: Rounding,
    rows: &mut Rows,
    output: &mut Layer,
) {
    let first = Rounding { shift: FIRST_SHIFT, add: 1 << (FIRST_SHIFT - 1) };
    let (width, height) = size;
    let has_bytes = lines.has_bytes;
    if vertical.pairs == 0 {
        // Without a second filter, there is only something to round.
        let last = Rounding { shift: rounding.shift - 7, add: rounding.add >> 7 };
        let place = (3, horizontal.first);
        if horizontal.pairs == 0 {
            widen(simd, lines, 3, size, last, output);
        } else if has_bytes {
            let rounding = first.before(last);
            let work = Work { lines, place, step: 1, size, factors: horizontal, rounding };
            with_pairs!(horizontal.pairs, filter_bytes(simd, work, output));
        } else {
            let work = Work { lines, place, step: 1, size, factors: horizontal, rounding: first };
            with_pairs!(horizontal.pairs, filter_rows(simd, work, last, output));
        }
        return;
    }
    if horizontal.pairs == 0 && has_bytes {
        let place = (vertical.first, 3);
        // The samples are not made larger first, which has no effect on the result.
        let rounding =
            Rounding { shift: rounding.shift - FIRST_BITS, add: rounding.add >> FIRST_BITS };
        let step = lines.stride;
        let work = Work { lines, place, step, size, factors: vertical, rounding };
        with_pairs!(vertical.pairs, filter_bytes(simd, work, output));
        return;
    }
    let size = (width, height + 2 * vertical.pairs - 1);
    let place = (vertical.first, horizontal.first);
    let rows = rows.as_flattened_mut();
    let nothing = Rounding { shift: 0, add: 0 };
    let work = Work { lines, place, step: 1, size, factors: horizontal, rounding: first };
    if horizontal.pairs == 0 {
        widen(simd, lines, vertical.first, size, nothing, rows);
    } else if has_bytes {
        with_pairs!(horizontal.pairs, filter_bytes(simd, work, rows));
    } else {
        with_pairs!(horizontal.pairs, filter_rows(simd, work, nothing, rows));
    }
    let size = (width, height);
    with_pairs!(vertical.pairs, filter_columns(simd, rows, size, vertical, rounding, output));
}

/// What to filter, and how.
#[derive(Clone, Copy)]
struct Work<'a> {
    lines: &'a Lines<'a>,
    /// The row and column of the first sample that counts.
    place: (usize, usize),
    /// How far samples for the same result are apart in memory.
    step: usize,
    size: (usize, usize),
    factors: Factors,
    rounding: Rounding,
}

/// The same length as that of each row in a [`Layer`].
#[inline(always)]
fn rows_of(values: &mut [i16]) -> impl Iterator<Item = &mut [i16; STRIDE]> {
    values.chunks_exact_mut(STRIDE).map(|row| row.try_into().expect("this is the length"))
}

/// Gets samples without a filter. They become as large as after the first one.
#[inline(always)]
fn widen<S: Simd>(
    simd: S,
    lines: &Lines,
    first_row: usize,
    (width, height): (usize, usize),
    rounding: Rounding,
    output: &mut [i16],
) {
    let add = simd.shorts(rounding.add as i16);
    for (y, output) in rows_of(output).enumerate().take(height) {
        for x in (0..width).step_by(LANES) {
            let values = simd.load(lines.from(first_row + y, x + 3)).shift_left(FIRST_BITS);
            (values + add).shift_right(rounding.shift).store(&mut output[x..]);
        }
    }
}

/// Filters samples with 8 bits in one direction. The sums fit in 16 bits, because all factors are
/// even and only half of each is used.
#[inline(always)]
fn filter_bytes<S: Simd, const N: usize>(simd: S, work: Work, output: &mut [i16]) {
    let Work { lines, place, step, size: (width, height), factors, rounding } = work;
    let mut all = [[simd.shorts(0); 2]; N];
    for (all, pair) in all.iter_mut().zip(factors.used::<N>()) {
        *all = [simd.shorts(pair[0] / 2), simd.shorts(pair[1] / 2)];
    }
    // What is added is divided into a part before the shift, and one after it that can be large.
    let shift = rounding.shift;
    let before = simd.shorts(((rounding.add & ((1 << shift) - 1)) / 2) as i16);
    let after = simd.shorts((rounding.add >> shift) as i16);
    for (y, output) in rows_of(output).enumerate().take(height) {
        for x in (0..width).step_by(LANES) {
            let samples = &lines.from(place.0 + y, place.1 + x)[..(2 * N - 1) * step + LANES];
            let mut sum = before;
            for (i, pair) in all.iter().enumerate() {
                sum = sum + simd.load::<u16>(&samples[2 * i * step..]).multiply(pair[0]);
                sum = sum + simd.load::<u16>(&samples[(2 * i + 1) * step..]).multiply(pair[1]);
            }
            (sum.shift_right(shift - 1) + after).store(&mut output[x..]);
        }
    }
}

/// Filters samples with any number of bits in each row, and rounds twice.
#[inline(always)]
fn filter_rows<S: Simd, const N: usize>(simd: S, work: Work, last: Rounding, output: &mut [i16]) {
    let Work { lines, place, size: (width, height), factors, rounding, .. } = work;
    let factors = factors.used::<N>();
    let add = simd.shorts(last.add as i16);
    for (y, output) in rows_of(output).enumerate().take(height) {
        for x in (0..width).step_by(LANES) {
            let samples = &lines.from(place.0 + y, place.1 + x)[..2 * N - 1 + LANES];
            let mut sums = [simd.ints(rounding.add); 2];
            for (i, pair) in factors.iter().enumerate() {
                let values = [simd.load(&samples[2 * i..]), simd.load(&samples[2 * i + 1..])];
                add_products(simd, &mut sums, values, *pair);
            }
            let [low, high] = sums;
            let values = low.shift_right(rounding.shift).pack(high.shift_right(rounding.shift));
            (values + add).shift_right(last.shift).store(&mut output[x..]);
        }
    }
}

/// The second filter, for the results of the first one.
#[inline(always)]
fn filter_columns<S: Simd, const N: usize>(
    simd: S,
    rows: &[i16],
    (width, height): (usize, usize),
    factors: Factors,
    rounding: Rounding,
    output: &mut [i16],
) {
    let mut all = [simd.shorts(0); N];
    for (all, pair) in all.iter_mut().zip(factors.used::<N>()) {
        *all = simd.pairs(pair[0], pair[1]);
    }
    let add = simd.ints(rounding.add);
    let rows = &rows[..(height + 2 * N - 1) * STRIDE];
    let output = &mut output[..height * STRIDE];
    for x in (0..width).step_by(LANES) {
        // Each row is next to the one below it. Most of these pairs are needed again two rows
        // later.
        let mut pairs = [[simd.shorts(0); 2]; 7];
        let mut above = simd.load(&rows[x..]);
        for i in 0..2 * N - 2 {
            let below = simd.load(&rows[(i + 1) * STRIDE + x..]);
            pairs[i] = above.interleave(below);
            above = below;
        }
        for y in 0..height {
            let below = simd.load(&rows[(y + 2 * N - 1) * STRIDE + x..]);
            pairs[2 * N - 2] = above.interleave(below);
            above = below;
            let mut sums = [add; 2];
            for (i, factors) in all.iter().enumerate() {
                sums[0] = sums[0] + pairs[2 * i][0].multiply_pairs(*factors);
                sums[1] = sums[1] + pairs[2 * i][1].multiply_pairs(*factors);
            }
            for i in 0..2 * N - 2 {
                pairs[i] = pairs[i + 1];
            }
            let [low, high] = sums;
            let values = low.shift_right(rounding.shift).pack(high.shift_right(rounding.shift));
            values.store(&mut output[y * STRIDE + x..]);
        }
    }
}

#[inline(always)]
fn add_products<S: Simd>(
    simd: S,
    sums: &mut [S::Ints; 2],
    [first, second]: [S::Shorts; 2],
    factors: [i16; 2],
) {
    let factors = simd.pairs(factors[0], factors[1]);
    let [first, second] = first.interleave(second);
    sums[0] = sums[0] + first.multiply_pairs(factors);
    sums[1] = sums[1] + second.multiply_pairs(factors);
}

/// Gets a block from a reference with another size.
#[allow(clippy::too_many_arguments)]
fn interpolate_scaled(
    source: &Source,
    start: (i32, i32),
    step: (i32, i32),
    (width, height): (usize, usize),
    filter: usize,
    rounding: Rounding,
    rows: &mut Rows,
    output: &mut Layer,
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
        for (j, output) in output[..width].iter_mut().enumerate() {
            let place = (start.0 & (ONE - 1)) + j as i32 * step.0;
            let sum = weigh(&horizontal[phase(place)], &samples[whole(place) as usize..]);
            *output = round_off(sum, FIRST_SHIFT) as i16;
        }
    }
    let vertical = filters(filter, height);
    for (i, output) in output.chunks_exact_mut(STRIDE).enumerate().take(height) {
        let place = (start.1 & (ONE - 1)) + i as i32 * step.1;
        let filter = &vertical[phase(place)];
        let rows = &rows[whole(place) as usize..][..8];
        for (j, output) in output[..width].iter_mut().enumerate() {
            let sum = filter.iter().zip(rows);
            let sum = sum.map(|(&factor, row)| i32::from(factor) * i32::from(row[j])).sum();
            *output = rounding.round(sum);
        }
    }
}

/// Gets a square of 8x8 samples through a warp. `place` is where the block starts in the plane,
/// and `inner` where the square is in the block.
pub(crate) fn warp_square(
    source: &Source,
    (warp, shear): (&Warp, &Shear),
    place: (usize, usize),
    shifts: (usize, usize),
    precision: Precision,
    output: &mut [i16],
) {
    const MASK: i64 = (1 << warp::BITS) - 1;
    let center = |place: usize, shift: usize| ((place + 4) << shift) as i64;
    let (x, y) = warp.source(center(place.0, shifts.0), center(place.1, shifts.1));
    let (x, y) = (x >> shifts.0, y >> shifts.1);
    let (column, row) = ((x >> warp::BITS) as i32, (y >> warp::BITS) as i32);
    let (part_x, part_y) = ((x & MASK) as i32, (y & MASK) as i32);
    let filter = |place: i32| &WARP_FILTERS[(round_off(place, 10) + 3 * 64) as usize];

    let rounding = Rounding::new(precision);
    let mut rows = [[0i16; 8]; 15];
    let mut samples = [0u16; 15];
    for (i, output) in (-7..8).zip(&mut rows) {
        source.read(row + i, column - 7, &mut samples);
        for (j, output) in output.iter_mut().enumerate() {
            let place = part_x + shear.horizontal[0] * (j as i32 - 4) + shear.horizontal[1] * i;
            *output = round_off(weigh(filter(place), &samples[j..]), FIRST_SHIFT) as i16;
        }
    }
    for (i, output) in output.chunks_mut(STRIDE).enumerate().take(8) {
        for (j, output) in output[..8].iter_mut().enumerate() {
            let place =
                part_y + shear.vertical[0] * (j as i32 - 4) + shear.vertical[1] * (i as i32 - 4);
            let sum = filter(place).iter().zip(&rows[i..]);
            let sum = sum.map(|(&factor, row)| i32::from(factor) * i32::from(row[j])).sum();
            *output = rounding.round(sum);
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
    precision: Precision,
    output: &mut [i16],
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
    let rounding = Rounding::new(precision);
    let mut rows = [[0i16; 4]; 14];
    let first = whole(y);
    let count = (whole(y + 3 * step_y) - first) as usize + 6;
    for (i, output) in (0..count).zip(&mut rows) {
        for (j, output) in (0..).zip(output) {
            let mut samples = [0u16; 6];
            let place = x + j * step_x;
            source.read(first + i as i32 - 2, whole(place) - 2, &mut samples);
            *output = round_off(weigh(filter(place), &samples), FIRST_SHIFT) as i16;
        }
    }
    for (i, output) in (0..4).zip(output.chunks_mut(STRIDE)) {
        let place = y + i * step_y;
        let rows = &rows[(whole(place) - first) as usize..];
        for (j, output) in output[..4].iter_mut().enumerate() {
            let sum = filter(place).iter().zip(rows);
            let sum = sum.map(|(&factor, row)| i32::from(factor) * i32::from(row[j])).sum();
            *output = rounding.round(sum);
        }
    }
}
