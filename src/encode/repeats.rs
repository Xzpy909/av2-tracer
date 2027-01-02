//! Finds parts of a picture that look like others before them, such as letters or patterns.

use super::copies::{end_of_known, Offset};
use super::headers::SUPERBLOCK;
use super::logarithm::{exp2, log2};
use super::search::estimate::{cost_of_coefficients, LOG_FACTOR};
use super::transform::{transform, Buffers};
use crate::block::{TxSize, TxType};
use crate::encode::threads::Threads;
use crate::grid::Grid;
use std::ops::Range;

/// The size of the squares that are compared.
pub(super) const SIZE: usize = 8;

/// How far away similar squares can be: up from the superblock, and to each side.
const RANGE: (usize, usize) = (64, 128);

/// Vectors have to be shorter than this in each direction.
const MAX_OFFSET: usize = 8000;

/// To find out how much of the data copies save, it is enough to look at one of so many rows and
/// columns of squares. Most pictures fail already with a few.
const STEPS: [usize; 2] = [8, 4];
/// There can be even fewer in large pictures, but not less than so many squares.
const MIN_COUNT: usize = 500;

/// Copies are only worth it if they save a certain share of the data, for both of these steps.
pub(super) type MinShares = [f32; 2];

pub(super) const PICTURE_SHARES: MinShares = [0.01, 0.02];
/// Drawings in videos have up to 0.15, but copies do not help there, because most frames are
/// predicted from others. Screens with text have more than 0.3.
pub(super) const VIDEO_SHARES: MinShares = [0.1, 0.2];

/// About how many bits it takes to write where a copy comes from.
const VECTOR_BITS: f32 = 20.0;

/// How much the weight of a square depends on how many others are copied from it.
const IMPORTANCE_POWER: f32 = 0.7;

/// The best place to copy each square from, if there is one.
type Places = Grid<Option<Offset>>;

/// Where the parts of a picture can be copied from.
pub(super) struct Repeats {
    /// The most similar squares that are not far away.
    similar: Places,
    /// Squares with exactly the same samples.
    equal: Places,
    /// The same for the left and the right half of each square. Letters are often next to others than
    /// before, so there are more of these.
    halves: Places,
}

/// The luma samples of a picture as if they had 8 bits.
pub(super) struct Luma {
    samples: Grid<i16>,
    /// The sum of the 4x4 samples that start at each place.
    quarters: Grid<i16>,
    /// The size of the picture. It is a multiple of `SIZE`.
    width: usize,
    height: usize,
    /// The factor for coefficients to estimate their cost.
    log_factor: f32,
}

/// The place of a square in units of its size.
type Place = (usize, usize);

impl Repeats {
    /// Looks for repeated parts.
    pub fn find(luma: &Luma, threads: &Threads) -> Self {
        Repeats {
            similar: find_similar(luma, 1, threads),
            equal: find_equal(luma, SIZE, 1, threads),
            halves: find_equal(luma, HALF, 1, threads),
        }
    }

    /// Whether there are enough of them, so that it is worth it to look for all.
    pub fn are_common(luma: &Luma, min_shares: MinShares, threads: &Threads) -> bool {
        let count = (luma.width / SIZE / STEPS[0]) * (luma.height / SIZE / STEPS[0]);
        let factor = 1 << ((count / MIN_COUNT).max(1).ilog2() / 2);
        STEPS.iter().zip(min_shares).all(|(step, min_share)| {
            let step = step * factor;
            let places = [find_similar(luma, step, threads), find_equal(luma, SIZE, step, threads)];
            share_of_repeats(luma, [&places[0], &places[1]], step) >= min_share
        })
    }

    /// Places that a block could be copied from. Its position and size are in luma samples.
    pub fn offsets(
        &self,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
    ) -> impl Iterator<Item = Offset> + '_ {
        let range = |start: usize, length: usize, size: usize, end: usize| {
            start / size..((start + length).div_ceil(size)).min(end)
        };
        let rows = range(row, height, SIZE, self.equal.values().len() / self.equal.stride());
        let count = if width <= SIZE { 3 } else { 2 };
        let lists = [(&self.similar, SIZE), (&self.equal, SIZE), (&self.halves, HALF)];
        lists.into_iter().take(count).flat_map(move |(places, size)| {
            let columns = range(column, width, size, places.stride());
            rows.clone().flat_map(move |row| places.row(row, columns.clone())).flatten().copied()
        })
    }

    /// Makes errors count more in the squares that others will be copied from.
    pub fn raise_weights(
        &self,
        luma: &Grid<u16>,
        size: (usize, usize),
        bit_depth: u8,
        step: f32,
        weights: &mut Grid<f32>,
        threads: &Threads,
    ) {
        let luma = &Luma::new(luma, size, bit_depth, step);
        let importance = self.importance(luma, threads);
        for row in 0..importance.values().len() / importance.stride() {
            let importance = importance.row(row, 0..importance.stride());
            for (weight, importance) in
                weights.row_mut(row, 0..importance.len()).iter_mut().zip(importance)
            {
                *weight *= exp2(IMPORTANCE_POWER * log2(*importance));
            }
        }
    }

    /// How much each square counts for itself and for those that will be copied from it. This is 1
    /// if there are none.
    fn importance(&self, luma: &Luma, threads: &Threads) -> Grid<f32> {
        let columns = self.equal.stride();
        let rows = self.equal.values().len() / columns;
        let place = |square: Place| self.equal[square].or(self.similar[square]);
        let shares = threads.in_parallel((0..rows).collect(), |row| {
            let mut buffers = Buffers::default();
            let mut share = |column: usize| {
                let (all, saved) = luma.compare((row, column), place((row, column)), &mut buffers);
                saved / all.max(1.0)
            };
            (0..columns).map(&mut share).collect::<Vec<f32>>()
        });
        let mut output = Grid::new(rows, columns, 1.0);
        // Copies come from earlier squares, so this starts at the end.
        for square in (0..rows).rev().flat_map(|row| (0..columns).rev().map(move |c| (row, c))) {
            // Errors stay in the copy, as far as it does not need new details.
            let amount = output[square] * shares[square.0][square.1];
            if let (Some(offset), true) = (place(square), amount > 0.0) {
                spread(&mut output, square, offset, amount);
            }
        }
        output
    }
}

/// Adds an amount to the squares that a copy comes from.
fn spread(output: &mut Grid<f32>, (row, column): Place, offset: Offset, amount: f32) {
    let columns = output.stride();
    let rows = output.values().len() / columns;
    let parts = |place: usize, offset: i32, end: usize| {
        let place = (place * SIZE).wrapping_add_signed(offset as isize);
        let part = (place % SIZE) as f32 / SIZE as f32;
        [(place / SIZE, 1.0 - part), ((place / SIZE + 1).min(end - 1), part)]
    };
    for (row, height) in parts(row, offset.0, rows) {
        for (column, width) in parts(column, offset.1, columns) {
            output[(row, column)] += amount * height * width;
        }
    }
}

/// How much of the data of a picture is not needed with copies. The places are for one of `step` rows
/// and columns.
fn share_of_repeats(luma: &Luma, [similar, equal]: [&Places; 2], step: usize) -> f32 {
    let columns = similar.stride();
    let rows = similar.values().len() / columns;
    let mut buffers = Buffers::default();
    let (mut all, mut copied) = (0.0, 0.0);
    for (row, column) in (0..rows).flat_map(|row| (0..columns).map(move |c| (row, c))) {
        let place = equal[(row, column)].or(similar[(row, column)]);
        let (usual, saved) = luma.compare((row * step, column * step), place, &mut buffers);
        all += usual;
        copied += (saved - VECTOR_BITS).max(0.0);
    }
    copied / all.max(1.0)
}

/// So many places are compared at once.
const PLACES: usize = 16;

/// The length of a quarter of a square.
const HALF: usize = SIZE / 2;

/// The samples of a square, and the sums of those in its quarters.
struct Square {
    lines: [[i16; SIZE]; SIZE],
    quarters: [i16; 4],
}

impl Luma {
    /// Prepares the samples to look for repeated parts. Estimates of their costs are for a certain
    /// step between the levels of coefficients.
    pub fn new(
        luma: &Grid<u16>,
        (width, height): (usize, usize),
        bit_depth: u8,
        step: f32,
    ) -> Self {
        let samples = luma.map(|&sample| (sample >> (bit_depth - 8)) as i16);
        let stride = samples.stride();
        let rows = samples.values().len() / stride;
        let mut quarters = Grid::new(rows, stride, 0);
        let mut sums = vec![0; stride];
        for row in 0..=rows - HALF {
            let lines: [&[i16]; HALF] = std::array::from_fn(|i| samples.row(row + i, 0..stride));
            for (x, sum) in sums.iter_mut().enumerate() {
                *sum = lines[0][x] + lines[1][x] + lines[2][x] + lines[3][x];
            }
            for (output, sums) in
                quarters.row_mut(row, 0..stride).iter_mut().zip(sums.windows(HALF))
            {
                *output = sums[0] + sums[1] + sums[2] + sums[3];
            }
        }
        let (width, height) = (width.next_multiple_of(SIZE), height.next_multiple_of(SIZE));
        let log_factor = LOG_FACTOR * f32::from(1u16 << (bit_depth - 8)) / step;
        Luma { samples, quarters, width, height, log_factor }
    }

    fn square(&self, (row, column): Place) -> Square {
        let (y, x) = (SIZE * row, SIZE * column);
        let line = |i: usize| self.samples.row(y + i, x..x + SIZE).try_into().expect("8 samples");
        let quarter = |i: usize| self.quarters[(y + i / 2 * HALF, x + i % 2 * HALF)];
        Square { lines: std::array::from_fn(line), quarters: std::array::from_fn(quarter) }
    }

    /// Estimates how many bits a square needs without a copy, and how many of these a copy saves.
    fn compare(
        &self,
        (row, column): Place,
        offset: Option<Offset>,
        buffers: &mut Buffers,
    ) -> (f32, f32) {
        let (y, x) = (SIZE * row, SIZE * column);
        let mut estimate = |predicted: &dyn Fn(usize, usize) -> i16| {
            let mut differences = [0.0; SIZE * SIZE];
            for (i, row) in differences.chunks_exact_mut(SIZE).enumerate() {
                let samples = self.samples.row(y + i, x..x + SIZE);
                for (j, (difference, &sample)) in row.iter_mut().zip(samples).enumerate() {
                    *difference = f32::from(sample - predicted(i, j));
                }
            }
            let mut coefficients = [0.0; SIZE * SIZE];
            let size = TxSize::new(SIZE.ilog2() as usize, SIZE.ilog2() as usize);
            transform(size, TxType::DctDct, &differences, &mut coefficients, buffers);
            cost_of_coefficients(&coefficients, self.log_factor)
        };
        // Without copies, it is a prediction from the average, or from the line above or on the left.
        let above: [i16; SIZE] = std::array::from_fn(|j| match y {
            0 => 128,
            _ => self.samples[(y - 1, x + j)],
        });
        let left: [i16; SIZE] = std::array::from_fn(|i| match x {
            0 => 128,
            _ => self.samples[(y + i, x - 1)],
        });
        let average = (above.iter().sum::<i16>() + left.iter().sum::<i16>()) / (2 * SIZE as i16);
        let usual = estimate(&|_, _| average)
            .min(estimate(&|_, j| above[j]))
            .min(estimate(&|i, _| left[i]));
        let saved = offset.map_or(0.0, |(down, right)| {
            let source_y = y.wrapping_add_signed(down as isize);
            let source_x = x.wrapping_add_signed(right as isize);
            let rest = estimate(&|i, j| self.samples[(source_y + i, source_x + j)]);
            // The encoder has more ways to do without copies than those above.
            (usual - 2.0 * rest).max(0.0)
        });
        (usual, saved)
    }

    /// The parts of a line, as ranges of columns, where a square can be copied from. `y` is the
    /// place of the first line there.
    fn known(&self, (row, column): Place, y: usize) -> [Range<usize>; 2] {
        let (own_y, own_x) = (SIZE * row, SIZE * column);
        let (superblock_row, superblock_column) = (own_y / SUPERBLOCK, own_x / SUPERBLOCK);
        let count = self.width.div_ceil(SUPERBLOCK);
        let bottom = y + SIZE - 1;
        let Some(distance) = superblock_row.checked_sub(bottom / SUPERBLOCK) else {
            return [0..0, 0..0];
        };
        let far =
            0..(end_of_known(distance, superblock_column, count) * SUPERBLOCK).min(self.width);
        if distance > 0 || y / SUPERBLOCK < superblock_row {
            return [far, 0..0];
        }
        // In the same row of superblocks, decoders also know the last three superblocks, and the
        // current one as far as it is finished.
        let first = superblock_column.saturating_sub(3) * SUPERBLOCK;
        let own = superblock_column * SUPERBLOCK;
        let units = SUPERBLOCK / SIZE;
        let place = z_order(row % units, column % units);
        let known = (0..units).take_while(|&c| z_order(bottom % SUPERBLOCK / SIZE, c) < place);
        [far, first..own + known.count() * SIZE]
    }
}

/// The place of a square in the order in which quarters of quarters are decoded.
fn z_order(row: usize, column: usize) -> usize {
    (0..3).map(|i| (column >> i & 1) << (2 * i) | (row >> i & 1) << (2 * i + 1)).sum()
}

/// Finds the most similar place that is not far away, for one of `step` squares in each direction.
fn find_similar(luma: &Luma, step: usize, threads: &Threads) -> Places {
    let size = SIZE * step;
    let (rows, columns) = (luma.height.div_ceil(size), luma.width.div_ceil(size));
    let found = threads.in_parallel((0..rows).collect(), |row| {
        let find = |column: usize| look_around(luma, (row * step, column * step));
        (0..columns).map(find).collect::<Vec<_>>()
    });
    Grid::from_data(columns, found.concat())
}

/// Finds the most similar place that is not far away from a square.
fn look_around(luma: &Luma, place: Place) -> Option<Offset> {
    let square = luma.square(place);
    let (y, x) = (SIZE * place.0, SIZE * place.1);
    // A copy is of no use if a line next to the square predicts it just as well.
    let mut lowest = difference_to_lines(luma, &square, (y, x));
    let mut best = None;
    let (up, reach) = RANGE;
    let top = y / SUPERBLOCK * SUPERBLOCK;
    let rows = top.saturating_sub(up)..(top + SUPERBLOCK).min(luma.height) + 1 - SIZE;
    for source_y in rows {
        if lowest == 0 {
            break;
        }
        for known in luma.known(place, source_y) {
            let first = known.start.max(x.saturating_sub(reach));
            let end = (known.end + 1).saturating_sub(SIZE).min(x + reach + 1);
            if first < end {
                if let Some(source_x) =
                    compare_line(luma, &square, source_y, first..end, &mut lowest)
                {
                    best = Some((source_y as i32 - y as i32, source_x as i32 - x as i32));
                }
            }
        }
    }
    best
}

/// The sum of the absolute differences between the samples and the line above the square, or the
/// one to its left if this is lower.
fn difference_to_lines(luma: &Luma, square: &Square, (y, x): (usize, usize)) -> i16 {
    let mut sums = [i16::MAX; 2];
    if y > 0 {
        let above = luma.samples.row(y - 1, x..x + SIZE);
        let difference = |line: &[i16; SIZE]| -> i16 {
            line.iter().zip(above).map(|(&sample, &above)| (sample - above).abs()).sum()
        };
        sums[0] = square.lines.iter().map(difference).sum();
    }
    if x > 0 {
        let difference = |(i, line): (usize, &[i16; SIZE])| -> i16 {
            let left = luma.samples[(y + i, x - 1)];
            line.iter().map(|&sample| (sample - left).abs()).sum()
        };
        sums[1] = square.lines.iter().enumerate().map(difference).sum();
    }
    sums[0].min(sums[1])
}

/// Compares a square with those that start at some places in a line. Gives the best one if the sum of
/// the absolute differences is lower than `lowest`.
fn compare_line(
    luma: &Luma,
    square: &Square,
    y: usize,
    columns: Range<usize>,
    lowest: &mut i16,
) -> Option<usize> {
    let stride = luma.samples.stride();
    let mut best = None;
    let mut first = columns.start;
    while first < columns.end {
        // The compiler turns these loops into vector instructions.
        let mut sums = [0i16; PLACES];
        let is_inside = first + PLACES + SIZE <= stride;
        if is_inside {
            // The differences between the sums are never larger than those between the samples. Most
            // often, they are enough to see that these are no good places.
            for (i, &own) in square.quarters.iter().enumerate() {
                let start = first + i % 2 * HALF;
                let others = luma.quarters.row(y + i / 2 * HALF, start..start + PLACES);
                for (sum, &other) in sums.iter_mut().zip(others) {
                    *sum += (other - own).abs();
                }
            }
        }
        if sums.iter().any(|sum| sum < lowest) {
            sums = [0; PLACES];
            for (count, line) in [0, 4, 2, 6, 1, 3, 5, 7].into_iter().enumerate() {
                if count % 2 == 0 && count > 0 && sums.iter().all(|sum| sum >= lowest) {
                    break;
                }
                let others = luma.samples.row(y + line, first..(first + PLACES + SIZE).min(stride));
                for (x, &own) in square.lines[line].iter().enumerate() {
                    for (sum, &other) in sums.iter_mut().zip(&others[x..]) {
                        *sum += (other - own).abs();
                    }
                }
            }
            for (i, &sum) in sums.iter().enumerate().take(columns.end - first) {
                if sum < *lowest {
                    (*lowest, best) = (sum, Some(first + i));
                }
            }
        }
        first += PLACES;
    }
    best
}

/// Finds a place with exactly the same samples, for one of `step` squares in each direction. Their
/// width can also be half of the usual one.
fn find_equal(luma: &Luma, width: usize, step: usize, threads: &Threads) -> Places {
    let size = SIZE * step;
    let (rows, columns) = (luma.height.div_ceil(size), luma.width.div_ceil(width * step));
    let mut lists = NeededLists::default();
    let squares = (0..rows).flat_map(|row| (0..columns).map(move |c| (row * step, c * step)));
    for (row, column) in squares {
        lists.add(hash(luma, (SIZE * row, width * column), width));
    }
    let bands: Vec<usize> = (0..luma.height.div_ceil(SUPERBLOCK)).collect();
    let candidates = threads.in_parallel(bands, |band| find_candidates(luma, width, band, &lists));
    let mut known = KnownSquares::new(luma, width);
    let mut found = Vec::with_capacity(rows * columns);
    let mut next = 0;
    for (band, candidates) in candidates.iter().enumerate() {
        known.add(candidates);
        while next < rows && next * size / SUPERBLOCK == band {
            let row = next * step;
            // Threads do not change the list of places.
            found.extend((0..columns).map(|column| known.find((row, column * step))));
            next += 1;
        }
    }
    Grid::from_data(columns, found)
}

/// The base 2 logarithm of how many lists of places there are.
const LISTS_LOG2: u32 = 17;
/// So many places are compared with a square, and so many are looked at.
const MAX_PLACES: usize = 64;
const MAX_LOOKS: usize = 256;

/// The lists of places that someone will look at. All others stay empty.
struct NeededLists(Vec<u64>);

impl Default for NeededLists {
    fn default() -> Self {
        NeededLists(vec![0; (1 << LISTS_LOG2) / u64::BITS as usize])
    }
}

impl NeededLists {
    /// Adds the list for squares with a hash.
    fn add(&mut self, hash: i32) {
        let list = list_of(hash);
        self.0[list / u64::BITS as usize] |= 1 << (list % u64::BITS as usize);
    }

    #[inline(always)]
    fn has(&self, list: usize) -> bool {
        self.0[list / u64::BITS as usize] >> (list % u64::BITS as usize) & 1 == 1
    }
}

/// A square that others could be copied from.
struct Candidate {
    y: u16,
    x: u16,
    list: u32,
}

/// Looks for the squares that end in a row of superblocks and belong into one of the lists.
fn find_candidates(luma: &Luma, width: usize, band: usize, lists: &NeededLists) -> Vec<Candidate> {
    let first = (band * SUPERBLOCK).saturating_sub(SIZE - 1);
    let end = ((band + 1) * SUPERBLOCK).min(luma.height) - (SIZE - 1);
    let line = |row: usize| luma.samples.row(row, 0..luma.width);
    // Room for `move_down`, and the hashes of the squares in a row and in the one above
    let mut room = [(); 2].map(|_| vec![0; luma.width]);
    let [mut hashes, mut above] = [(); 2].map(|_| vec![0; luma.width - width + 1]);
    let start = first.saturating_sub(1);
    let nothing = vec![0; luma.width];
    for row in start..start + SIZE {
        std::mem::swap(&mut hashes, &mut above);
        move_down(&above, [&nothing, line(row)], width, &mut room, &mut hashes);
    }
    if first == 0 {
        above.fill(0);
    }
    let mut candidates = Vec::new();
    for row in start..end {
        if row > start {
            std::mem::swap(&mut hashes, &mut above);
            move_down(&above, [line(row - 1), line(row + SIZE - 1)], width, &mut room, &mut hashes);
        }
        if row < first {
            continue;
        }
        for (x, &hash) in hashes.iter().enumerate() {
            let list = list_of(hash);
            // It is easy to predict straight lines from the samples next to them.
            if lists.has(list) && hash != above[x] && (x == 0 || hash != hashes[x - 1]) {
                candidates.push(Candidate { y: row as u16, x: x as u16, list: list as u32 });
            }
        }
    }
    candidates
}

/// Squares at different places of a picture, so that equal ones can be found quickly.
struct KnownSquares<'a> {
    luma: &'a Luma,
    width: usize,
    /// The number of places after the last one of each list was added, or zero.
    last: Vec<u32>,
    /// The row and column of each place, and what was in `last` before.
    places: Vec<([u16; 2], u32)>,
}

impl<'a> KnownSquares<'a> {
    fn new(luma: &'a Luma, width: usize) -> Self {
        KnownSquares { luma, width, last: vec![0; 1 << LISTS_LOG2], places: Vec::new() }
    }

    fn add(&mut self, candidates: &[Candidate]) {
        for &Candidate { y, x, list } in candidates {
            let last = &mut self.last[list as usize];
            self.places.push(([y, x], *last));
            *last = self.places.len() as u32;
        }
    }

    /// Finds an equal square. If there are several, it takes the one whose surroundings are the
    /// most similar.
    fn find(&self, (row, column): Place) -> Option<Offset> {
        let KnownSquares { luma, width, .. } = *self;
        let (own_y, own_x) = (SIZE * row, width * column);
        let value = hash(luma, (own_y, own_x), width);
        let is_line = own_y > 0 && value == hash(luma, (own_y - 1, own_x), width)
            || own_x > 0 && value == hash(luma, (own_y, own_x - 1), width);
        if is_line {
            return None;
        }
        let mut best = None;
        let mut lowest = u32::MAX;
        let mut next = self.last[list_of(value)];
        let mut compared = 0;
        for _ in 0..MAX_LOOKS {
            let Some(index) = next.checked_sub(1) else { break };
            let (place, before) = self.places[index as usize];
            let [y, x] = place.map(usize::from);
            next = before;
            let is_near = own_y.abs_diff(y).max(own_x.abs_diff(x)) < MAX_OFFSET;
            let is_known = |known: Range<usize>| known.start <= x && x + width <= known.end;
            if !is_near || !luma.known((row, own_x / SIZE), y).into_iter().any(is_known) {
                continue;
            }
            let is_same = (0..SIZE).all(|i| {
                luma.samples.row(y + i, x..x + width)
                    == luma.samples.row(own_y + i, own_x..own_x + width)
            });
            if !is_same {
                continue;
            }
            let difference = luma.compare_surroundings((own_y, own_x), (y, x), width);
            if difference < lowest {
                let offset = (y as i32 - own_y as i32, x as i32 - own_x as i32);
                (lowest, best) = (difference, Some(offset));
            }
            compared += 1;
            if compared == MAX_PLACES {
                break;
            }
        }
        best
    }
}

impl Luma {
    /// Adds up the absolute differences between what is around two squares.
    fn compare_surroundings(&self, a: (usize, usize), b: (usize, usize), width: usize) -> u32 {
        const MORE: usize = SIZE / 2;
        // Only as far as both are inside of the picture
        let left = a.1.min(b.1).min(MORE);
        let right = (self.width - a.1.max(b.1)).min(width + MORE);
        let up = a.0.min(b.0).min(MORE);
        let down = (self.height - a.0.max(b.0)).min(SIZE + MORE);
        let line =
            |(y, x): (usize, usize), i: usize| self.samples.row(y + i - up, x - left..x + right);
        let mut sum = 0;
        for i in 0..up + down {
            let pairs = line(a, i).iter().zip(line(b, i));
            sum += pairs.map(|(a, b)| u32::from(a.abs_diff(*b))).sum::<u32>();
        }
        // What is outside of the picture is not the same.
        let missing = (SIZE + 2 * MORE) * (width + 2 * MORE) - (up + down) * (left + right);
        sum + 16 * missing as u32
    }
}

/// The factors between the lines of a square and between the samples of a line, for `hash`.
const LINE_FACTOR: i32 = 0x9e37_79b1_u32 as i32;
const SAMPLE_FACTOR: i32 = 0x85eb_ca77_u32 as i32;

/// A number for the samples of a square. Different squares can have the same one, but this is rare.
fn hash(luma: &Luma, (y, x): (usize, usize), width: usize) -> i32 {
    let add = |sum: i32, factor: i32, value: i32| sum.wrapping_mul(factor).wrapping_add(value);
    let lines = (y..y + SIZE).map(|y| luma.samples.row(y, x..x + width));
    let lines = lines.map(|line| line.iter().fold(0, |sum, &s| add(sum, SAMPLE_FACTOR, s.into())));
    lines.fold(0, |sum, line| add(sum, LINE_FACTOR, line))
}

/// The list that a square belongs to, by its hash. All samples have an influence on the upper bits
/// of the product, even the last ones.
fn list_of(hash: i32) -> usize {
    (hash.wrapping_mul(LINE_FACTOR) as u32 >> (u32::BITS - LISTS_LOG2)) as usize
}

/// Finds the hashes of all squares in a row from those in the row above. `changes` are the line
/// that they do not have any more, and the one that is new. The compiler turns these loops into
/// vector instructions.
fn move_down(
    above: &[i32],
    [removed, added]: [&[i16]; 2],
    width: usize,
    [first, second]: &mut [Vec<i32>; 2],
    hashes: &mut [i32],
) {
    const REMOVED: i32 = LINE_FACTOR.wrapping_pow(SIZE as u32);
    const TWO: i32 = SAMPLE_FACTOR.wrapping_pow(2);
    const FOUR: i32 = SAMPLE_FACTOR.wrapping_pow(4);
    for ((output, &added), &removed) in first.iter_mut().zip(added).zip(removed) {
        *output = i32::from(added).wrapping_sub(i32::from(removed).wrapping_mul(REMOVED));
    }
    // The sums for 2, 4 and 8 samples
    for ((output, &a), &b) in second.iter_mut().zip(&*first).zip(&first[1..]) {
        *output = a.wrapping_mul(SAMPLE_FACTOR).wrapping_add(b);
    }
    for ((output, &a), &b) in first.iter_mut().zip(&*second).zip(&second[2..]) {
        *output = a.wrapping_mul(TWO).wrapping_add(b);
    }
    if width == HALF {
        for ((hash, &above), &change) in hashes.iter_mut().zip(above).zip(&*first) {
            *hash = above.wrapping_mul(LINE_FACTOR).wrapping_add(change);
        }
        return;
    }
    for (((hash, &above), &a), &b) in hashes.iter_mut().zip(above).zip(&*first).zip(&first[4..]) {
        let change = a.wrapping_mul(FOUR).wrapping_add(b);
        *hash = above.wrapping_mul(LINE_FACTOR).wrapping_add(change);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    const SIZE_OF_PICTURE: (usize, usize) = (256, 192);

    /// Lines of text with letters that look random. Each one has 7x11 samples.
    fn text(letters: usize) -> Grid<u16> {
        let mut random = Random::new(11);
        let shapes: Vec<Vec<u16>> =
            (0..letters).map(|_| (0..77).map(|_| [20, 230][random.below(2)]).collect()).collect();
        // Planes have room for the superblocks at the edges.
        let (width, height) = SIZE_OF_PICTURE;
        let mut plane = Grid::new(height, width, 230);
        for (line, y) in (3..height - 11).step_by(17).enumerate() {
            let mut x = 2 + line % 5;
            while x + 7 <= width {
                let shape = &shapes[random.below(letters)];
                for (i, row) in shape.chunks(7).enumerate() {
                    plane.row_mut(y + i, x..x + 7).copy_from_slice(row);
                }
                x += 9;
            }
        }
        plane
    }

    fn samples_at(plane: &Grid<u16>, (y, x): (usize, usize), width: usize) -> Vec<u16> {
        (y..y + SIZE).flat_map(|y| plane.row(y, x..x + width).to_vec()).collect()
    }

    #[test]
    fn letters_are_found_again() {
        let plane = text(12);
        let threads = &Threads::new(2);
        let luma = Luma::new(&plane, SIZE_OF_PICTURE, 8, 20.0);
        assert!(Repeats::are_common(&luma, VIDEO_SHARES, threads));
        let repeats = Repeats::find(&luma, threads);
        for (places, width) in [(&repeats.equal, SIZE), (&repeats.halves, HALF)] {
            let mut count = 0;
            let columns = places.stride();
            for (row, column) in (0..24).flat_map(|row| (0..columns).map(move |c| (row, c))) {
                let Some((down, right)) = places[(row, column)] else { continue };
                count += 1;
                let (y, x) = (SIZE * row, width * column);
                let source =
                    (y.wrapping_add_signed(down as isize), x.wrapping_add_signed(right as isize));
                assert!(
                    samples_at(&plane, (y, x), width) == samples_at(&plane, source, width),
                    "{down} and {right} are wrong for {row} and {column}"
                );
                // Decoders have the samples there.
                let known = luma.known((row, x / SIZE), source.0);
                let is_known =
                    |known: &Range<usize>| known.start <= source.1 && source.1 + width <= known.end;
                assert!(known.iter().any(is_known), "{down} and {right} from {row} and {column}");
                let mut offsets = repeats.offsets((y, x), (width, SIZE));
                assert!(offsets.any(|offset| offset == (down, right)));
            }
            // Half of the picture has letters, and most of them were there before.
            assert!(count > places.values().len() / 4, "{count}");
        }

        let mut weights = Grid::new(24, 32, 1.0);
        repeats.raise_weights(&plane, SIZE_OF_PICTURE, 8, 20.0, &mut weights, threads);
        let sum = |rows: Range<usize>| rows.flat_map(|row| weights.row(row, 0..32)).sum::<f32>();
        // The first letters are the most important ones.
        assert!(weights.values().all(|&weight| weight > 0.99));
        assert!(sum(0..8) > 1.5 * sum(16..24), "{} and {}", sum(0..8), sum(16..24));
    }

    #[test]
    fn noise_has_no_repeats() {
        let mut random = Random::new(12);
        let (width, height) = SIZE_OF_PICTURE;
        let samples = (0..width * height).map(|_| 100 + random.below(50) as u16).collect();
        let plane = Grid::from_data(width, samples);
        let luma = Luma::new(&plane, SIZE_OF_PICTURE, 8, 20.0);
        assert!(!Repeats::are_common(&luma, PICTURE_SHARES, &Threads::new(1)));
    }

    /// Hashes that move down are the same as those from the start.
    #[test]
    fn hashes_of_rows() {
        let plane = text(5);
        let luma = Luma::new(&plane, SIZE_OF_PICTURE, 8, 20.0);
        for width in [HALF, SIZE] {
            let mut lists = NeededLists::default();
            lists.0.fill(u64::MAX);
            for band in 0..3 {
                for Candidate { y, x, list } in find_candidates(&luma, width, band, &lists) {
                    let value = hash(&luma, (y.into(), x.into()), width);
                    assert_eq!(list as usize, list_of(value), "{y}, {x}");
                }
            }
        }
    }
}
