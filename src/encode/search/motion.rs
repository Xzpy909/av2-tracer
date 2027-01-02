//! Finds out where the blocks of a superblock could come from in other frames.
//!
//! Each vector is tried for the whole superblock at once. This gives the differences in all squares
//! of 8x8 samples, and their sums tell for which blocks it is the best one so far.

use super::blocks::{Blocks, Node, UNITS};
use super::motion_costs::VectorCosts;
use crate::block::Vector;
use crate::encode::copies::Offset;
use crate::encode::headers::SUPERBLOCK;
use crate::encode::logarithm::log2;
use crate::encode::motion::Guesses;
use crate::encode::pyramid::{Reference, SmallPlane};
use crate::motion::scale;
use crate::simd::{dispatch, Bytes, Ints, Simd};

/// The number of squares with 8x8 samples in a row of a superblock.
pub const SQUARES: usize = SUPERBLOCK / 8;

/// Vectors have so many steps for each sample. The search only looks at every second one.
const STEPS: i32 = 8;

/// What the blocks of a frame can be predicted from.
pub struct MotionSources<'a> {
    /// The luma samples of the frame itself.
    pub current: &'a SmallPlane,
    pub references: Vec<SearchedReference<'a>>,
}

impl<'a> MotionSources<'a> {
    /// Finds a reference by its number. The encoder does not use all of them.
    pub fn find(&self, number: i8) -> Option<&SearchedReference<'a>> {
        self.references.iter().find(|reference| reference.number == number)
    }
}

/// A frame in which the encoder looks for blocks.
pub struct SearchedReference<'a> {
    /// Its number in the list of the header.
    pub number: i8,
    pub samples: &'a Reference,
    /// A rough idea of how things have moved.
    pub guesses: &'a Guesses,
    /// How many frames it is before the current one. This is negative for frames that are shown
    /// later.
    pub distance: i32,
}

impl SearchedReference<'_> {
    /// The vector to this reference for something that has moved evenly, given the one to another
    /// reference.
    pub fn derive(&self, vector: Vector, other: &Self) -> Vector {
        scale(vector, self.distance * other.distance.signum(), other.distance.abs())
    }
}

/// A block of the current superblock: its number in the draft, its place and its size. The unit is
/// four samples.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    number: usize,
    place: (usize, usize),
    sides: (usize, usize),
}

impl Target {
    pub fn new(number: usize, node: &Node) -> Self {
        let sides = (node.size.rows(), node.size.columns());
        Target { number, place: (node.row, node.column), sides }
    }
}

/// The sums of the absolute differences in all squares of a superblock, row after row.
pub type Differences = [u16; SQUARES * SQUARES];

/// The number of a vector that was never tried.
const NONE: u16 = u16::MAX;

/// The size of the table to find vectors that were tried before.
const TABLE: usize = 4096;

/// All vectors that were tried for a superblock with one reference.
pub struct Field {
    pub vectors: Vec<Vector>,
    pub differences: Vec<Differences>,
    /// The numbers of the vectors by a hash.
    table: Box<[u16; TABLE]>,
    /// The lowest cost of each block, and the number of the vector.
    pub costs: Vec<f32>,
    pub best: Vec<u16>,
}

impl Default for Field {
    fn default() -> Self {
        Field {
            vectors: Vec::new(),
            differences: Vec::new(),
            table: Box::new([NONE; TABLE]),
            costs: Vec::new(),
            best: Vec::new(),
        }
    }
}

impl Field {
    fn start(&mut self, count: usize) {
        self.vectors.clear();
        self.differences.clear();
        self.table.fill(NONE);
        self.costs.clear();
        self.costs.resize(count, f32::INFINITY);
        self.best.clear();
        self.best.resize(count, NONE);
    }

    /// The best vector for a block, and its differences.
    pub fn best_for(&self, block: Target) -> Option<(Vector, &Differences)> {
        let best = usize::from(self.best[block.number]);
        Some((*self.vectors.get(best)?, &self.differences[best]))
    }

    /// The differences for a vector, if it has been tried.
    pub fn differences_for(&self, vector: Vector) -> Option<&Differences> {
        self.differences.get(usize::from(self.table[self.find_place(vector)]))
    }

    /// The place of a vector in the table. The last one that was looked at is free if it is new.
    fn find_place(&self, vector: Vector) -> usize {
        let hash = (vector.y as u32).wrapping_mul(0x9E37_79B1) ^ vector.x as u32;
        let mut place = hash.wrapping_mul(0x85EB_CA77) as usize >> 16 & (TABLE - 1);
        while self.table[place] != NONE && self.vectors[usize::from(self.table[place])] != vector {
            place = (place + 1) % TABLE;
        }
        place
    }
}

/// How much a search looks at.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// The most vectors with whole samples.
    pub whole: usize,
    /// How many of the best vectors are improved in smaller steps.
    pub centers: usize,
}

/// A superblock whose motion is searched.
pub struct MotionSearch {
    /// Its luma samples, in rows of 64.
    samples: Box<[u8; SUPERBLOCK * SUPERBLOCK]>,
    /// The place of the superblock in the frame, in samples.
    place: (i32, i32),
    /// How many rows and columns of its squares are inside of the frame.
    visible: (usize, usize),
    /// For each block with more than 8x8 samples, two smaller ones with the same samples together.
    halves: Vec<[u16; 2]>,
    /// What a difference costs in each of the blocks, in bits.
    pub prices: Vec<f32>,
    /// Vectors that others could be given as differences to.
    pub expected: Vec<Vector>,
    /// The vectors around the best ones that were tried, and how many samples each of the best
    /// vectors is good for.
    centers: Vec<(u32, u16)>,
    is_done: Vec<bool>,
    sums: Vec<i32>,
}

impl Default for MotionSearch {
    fn default() -> Self {
        MotionSearch {
            samples: Box::new([0; SUPERBLOCK * SUPERBLOCK]),
            place: (0, 0),
            visible: (SQUARES, SQUARES),
            halves: Vec::new(),
            prices: Vec::new(),
            expected: Vec::new(),
            centers: Vec::new(),
            is_done: Vec::new(),
            sums: Vec::new(),
        }
    }
}

impl MotionSearch {
    /// Prepares for the blocks that a superblock can have. None of them has a side with less than 8
    /// samples.
    pub fn new(blocks: &Blocks) -> Self {
        let halves = blocks.nodes.iter().enumerate().skip(SQUARES * SQUARES).map(|(number, _)| {
            let two = |way: &&super::blocks::Way| way.parts().count() == 2;
            let way = blocks.ways(number).iter().find(two).expect("all blocks can be halved");
            let mut parts = way.parts().map(|part| part as u16);
            std::array::from_fn(|_| parts.next().unwrap_or(0))
        });
        MotionSearch { halves: halves.collect(), ..Default::default() }
    }

    /// Takes the samples of a superblock. Its place and the size of the frame are in units of four
    /// samples.
    pub fn start(&mut self, current: &SmallPlane, place: (usize, usize), frame: (usize, usize)) {
        self.place = (4 * place.0 as i32, 4 * place.1 as i32);
        let visible = |place: usize, size: usize| (size - place).div_ceil(2).min(SQUARES);
        self.visible = (visible(place.0, frame.0), visible(place.1, frame.1));
        let rows = current.tail(self.place.0, self.place.1).chunks(current.stride);
        for (samples, row) in self.samples.chunks_exact_mut(SUPERBLOCK).zip(rows) {
            samples.copy_from_slice(&row[..SUPERBLOCK]);
        }
    }

    /// Tries a vector for all blocks, unless this has happened before or it leads too far away.
    /// Gives its number.
    pub fn attempt(
        &mut self,
        reference: &Reference,
        costs: &VectorCosts,
        field: &mut Field,
        vector: Vector,
    ) -> Option<usize> {
        let place = field.find_place(vector);
        if field.table[place] != NONE {
            return Some(field.table[place].into());
        }
        let number = field.vectors.len();
        if number >= TABLE / 2 {
            return None;
        }
        let differences = self.compare(reference, vector)?;
        field.table[place] = number as u16;
        field.vectors.push(vector);
        field.differences.push(differences);

        let count = self.prices.len();
        self.sums.resize(count, 0);
        let sums = &mut self.sums[..count];
        let (small, large) = sums.split_at_mut(SQUARES * SQUARES);
        for (sum, &difference) in small.iter_mut().zip(&differences) {
            *sum = difference.into();
        }
        for i in 0..large.len() {
            let [first, second] = self.halves[i].map(usize::from);
            let get = |part: usize, large: &[i32]| match part.checked_sub(SQUARES * SQUARES) {
                Some(part) => large[part],
                None => small[part],
            };
            large[i] = get(first, large) + get(second, large);
        }
        let bits = self.expected.iter().map(|&expected| costs.bits(vector + -expected));
        let bits = bits.fold(f32::INFINITY, f32::min);
        let best = field.costs[..count].iter_mut().zip(&mut field.best[..count]);
        for ((&sum, &price), (cost, best)) in sums.iter().zip(&self.prices[..count]).zip(best) {
            let new = sum as f32 * price + bits;
            *best = if new < *cost { number as u16 } else { *best };
            *cost = if new < *cost { new } else { *cost };
        }
        Some(number)
    }

    /// The differences between the superblock and another place.
    fn compare(&self, reference: &Reference, vector: Vector) -> Option<Differences> {
        let place = self.source_of(vector);
        if !reference.has_square((place[0] >> 2, place[1] >> 2), SUPERBLOCK) {
            return None;
        }
        let stride = reference.halves[0].stride;
        let mut differences = match reference.at((place[0], place[1])) {
            (samples, None) => compare(&self.samples, samples, stride),
            (samples, Some(others)) => {
                compare_with_average(&self.samples, [samples, others], stride)
            }
        };
        // It does not matter what is outside of the frame.
        let (rows, columns) = self.visible;
        differences[rows * SQUARES..].fill(0);
        if columns < SQUARES {
            let rows = differences.chunks_exact_mut(SQUARES);
            rows.for_each(|differences| differences[columns..].fill(0));
        }
        Some(differences)
    }

    /// Finds vectors for all blocks. `starts` are those that could be good.
    pub fn run(
        &mut self,
        reference: &SearchedReference,
        costs: &VectorCosts,
        field: &mut Field,
        starts: impl Iterator<Item = Vector>,
        limits: Limits,
    ) {
        field.start(self.prices.len());
        self.is_done.clear();
        let samples = reference.samples;
        for start in starts {
            self.attempt(samples, costs, field, start.to_whole().map(|value| STEPS * value));
        }
        let guesses = reference.guesses;
        let rows = guesses.values().len() / guesses.stride();
        let first = (self.place.0 as usize / 16, self.place.1 as usize / 16);
        for row in first.0..(first.0 + SUPERBLOCK / 16).min(rows) {
            for column in first.1..(first.1 + SUPERBLOCK / 16).min(guesses.stride()) {
                self.attempt(samples, costs, field, to_vector(guesses[(row, column)]));
            }
        }
        // Goes step by step to better places nearby.
        const CROSS: [Offset; 4] = [(-1, 0), (0, -1), (0, 1), (1, 0)];
        const RING: [Offset; 8] =
            [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];
        while field.vectors.len() < limits.whole
            && self.look_around(samples, costs, field, &CROSS, STEPS, limits.centers)
        {}
        for step in [STEPS / 2, STEPS / 4] {
            self.is_done.clear();
            self.look_around(samples, costs, field, &RING, step, limits.centers);
        }
    }

    /// Tries the vectors around the best ones, if that has not been done. Gives whether there was
    /// something to do.
    fn look_around(
        &mut self,
        reference: &Reference,
        costs: &VectorCosts,
        field: &mut Field,
        offsets: &[Offset],
        step: i32,
        limit: usize,
    ) -> bool {
        self.is_done.resize(field.vectors.len(), false);
        let mut centers = std::mem::take(&mut self.centers);
        centers.clear();
        centers.extend((0..field.vectors.len()).map(|number| (0, number as u16)));
        for (i, &best) in field.best.iter().enumerate() {
            // All sizes count the same.
            if best != NONE {
                centers[usize::from(best)].0 += self.weight_of(i);
            }
        }
        centers.retain(|&(weight, number)| weight > 0 && !self.is_done[usize::from(number)]);
        centers.sort_unstable_by_key(|&(weight, _)| std::cmp::Reverse(weight));
        centers.truncate(limit);
        for &(_, number) in &centers {
            self.is_done[usize::from(number)] = true;
            let center = field.vectors[usize::from(number)];
            for &(y, x) in offsets {
                self.attempt(reference, costs, field, center + Vector { y: step * y, x: step * x });
            }
        }
        let has_more = !centers.is_empty();
        self.centers = centers;
        has_more
    }

    /// How important the best vector of a block is.
    fn weight_of(&self, number: usize) -> u32 {
        if self.prices[number] > 0.0 {
            1 + number as u32 / (SQUARES * SQUARES) as u32
        } else {
            0
        }
    }

    /// What the differences for a vector cost in a block.
    pub fn cost_of(&self, differences: &Differences, block: Target) -> f32 {
        let Target { number, place: (row, column), sides: (rows, columns) } = block;
        let lines = differences.chunks_exact(UNITS / 2).skip(row / 2).take(rows / 2);
        let sum = lines.map(|line| {
            line[column / 2..(column + columns) / 2].iter().map(|&sum| i32::from(sum)).sum::<i32>()
        });
        sum.sum::<i32>() as f32 * self.prices[number]
    }

    /// What the differences between a block and the average of the samples that two vectors lead to
    /// cost. Vectors that lead too far away have none.
    pub fn cost_of_pair(&self, sources: [(&Reference, Vector); 2], block: Target) -> Option<f32> {
        let (sum, _) = self.compare_with_pair(sources, block)?;
        Some(sum as f32 * self.prices[block.number])
    }

    /// Like `cost_of`, but closer to the real cost of a block. It matters how even the differences
    /// are: if most of them are in a small part of a block, they are hard to encode together with the
    /// rest.
    pub fn cost_of_block(&self, differences: &Differences, block: Target) -> f32 {
        let Target { place: (row, column), sides: (rows, columns), .. } = block;
        let (mut all, mut squares) = (0, 0);
        for line in differences.chunks_exact(UNITS / 2).skip(row / 2).take(rows / 2) {
            for &sum in &line[column / 2..(column + columns) / 2] {
                all += u32::from(sum);
                squares += u64::from(sum) * u64::from(sum);
            }
        }
        self.cost_of_squares(all, squares, block)
    }

    /// The same for the average of two predictions, see `cost_of_pair`.
    pub fn cost_of_block_with_pair(
        &self,
        sources: [(&Reference, Vector); 2],
        block: Target,
    ) -> Option<f32> {
        let (sum, squares) = self.compare_with_pair(sources, block)?;
        Some(self.cost_of_squares(sum, squares, block))
    }

    /// Estimates the cost of a block with the sum of what `Differences` has for it, and that of the
    /// squares. The numbers in here pick the best blocks most often, compared with the real estimates
    /// for the superblocks of some videos.
    fn cost_of_squares(&self, sum: u32, squares: u64, block: Target) -> f32 {
        let price = self.prices[block.number];
        let (rows, columns) = block.sides;
        let squares = price * price * squares as f32;
        let plain = 0.075 * squares;
        // Transforms have at most 32 coefficients in each direction. Finer details get lost in
        // larger blocks.
        let count = (16 * rows.min(8) * columns.min(8)) as f32;
        let lost = if rows.max(columns) > 8 { 0.13 * plain } else { 0.0 };
        let start = 4.0 + 9.0 * log2((rows * columns) as f32 / 4.0);
        let coded = 0.12 * price * sum as f32 + 0.25 * count * log2(1.0 + 0.025 * squares / count);
        plain.min(start + coded + lost)
    }

    /// Compares a block with the average of the samples that two vectors lead to. Gives the sum of
    /// the differences, and that of the squares of the sums in squares of 8x8 samples.
    fn compare_with_pair(
        &self,
        sources: [(&Reference, Vector); 2],
        block: Target,
    ) -> Option<(u32, u64)> {
        let Target { place: (row, column), sides: (rows, columns), .. } = block;
        let mut lines: [&[u8]; 4] = [&[]; 4];
        for ((reference, vector), lines) in sources.into_iter().zip(lines.chunks_exact_mut(2)) {
            let [y, x] = self.source_of(vector);
            if !reference.has_square((y >> 2, x >> 2), SUPERBLOCK) {
                return None;
            }
            let (first, second) = reference.at((y + 16 * row as i32, x + 16 * column as i32));
            lines.copy_from_slice(&[first, second.unwrap_or(first)]);
        }
        let stride = sources[0].0.halves[0].stride;
        let samples = &self.samples[4 * (row * SUPERBLOCK + column)..];
        // It does not matter what is outside of the frame.
        let rows = rows.min((2 * self.visible.0).saturating_sub(row));
        let columns = columns.min((2 * self.visible.1).saturating_sub(column));
        Some(compare_with_averages(samples, lines, stride, (4 * columns, 4 * rows)))
    }

    /// Where the superblock comes from with a vector: the row and the column in units of a quarter
    /// of a sample.
    fn source_of(&self, vector: Vector) -> [i32; 2] {
        [(self.place.0, vector.y), (self.place.1, vector.x)]
            .map(|(start, distance)| 4 * start + (distance >> 1))
    }
}

/// The vector for an offset in whole samples.
pub fn to_vector((y, x): Offset) -> Vector {
    Vector { y: STEPS * y, x: STEPS * x }
}

dispatch! {
    /// Compares a superblock with samples in another place, whose rows have a certain distance.
    fn compare(samples: &[u8; SUPERBLOCK * SUPERBLOCK], other: &[u8], stride: usize) -> Differences
        = compare_with;
    /// The same for the average of two places.
    fn compare_with_average(
        samples: &[u8; SUPERBLOCK * SUPERBLOCK],
        others: [&[u8]; 2],
        stride: usize,
    ) -> Differences = compare_with_average_with;
    /// Adds up the absolute differences between a block and the average of two predictions. Each of
    /// them is the average of two others. The size has a width, which is 8 or a multiple of 16, and
    /// a height. The second result is the sum of the squares of the sums in squares of 8x8 samples.
    fn compare_with_averages(
        samples: &[u8],
        others: [&[u8]; 4],
        stride: usize,
        size: (usize, usize),
    ) -> (u32, u64) = compare_with_averages_with;
}

#[inline(always)]
fn compare_with<S: Simd>(
    simd: S,
    samples: &[u8; SUPERBLOCK * SUPERBLOCK],
    other: &[u8],
    stride: usize,
) -> Differences {
    add_up::<S, false>(simd, samples, [other; 2], stride)
}

#[inline(always)]
fn compare_with_average_with<S: Simd>(
    simd: S,
    samples: &[u8; SUPERBLOCK * SUPERBLOCK],
    others: [&[u8]; 2],
    stride: usize,
) -> Differences {
    add_up::<S, true>(simd, samples, others, stride)
}

/// Adds up the differences to other samples, or to the average of two others.
#[inline(always)]
fn add_up<S: Simd, const IS_AVERAGE: bool>(
    simd: S,
    samples: &[u8; SUPERBLOCK * SUPERBLOCK],
    [first, second]: [&[u8]; 2],
    stride: usize,
) -> Differences {
    /// How many samples a vector has.
    const WIDTH: usize = 32;
    let mut output = [0; SQUARES * SQUARES];
    for (i, output) in output.chunks_exact_mut(SQUARES).enumerate() {
        for (j, output) in output.chunks_exact_mut(WIDTH / 8).enumerate() {
            let mut sums = simd.ints(0);
            for y in 8 * i..8 * (i + 1) {
                let x = WIDTH * j;
                let own = simd.load_rows::<WIDTH>(&samples[y * SUPERBLOCK + x..], 0);
                let mut other = simd.load_rows::<WIDTH>(&first[y * stride + x..], 0);
                if IS_AVERAGE {
                    other = other.average(simd.load_rows::<WIDTH>(&second[y * stride + x..], 0));
                }
                sums = sums + own.differences(other);
            }
            let mut numbers = [0; WIDTH / 4];
            sums.store(&mut numbers);
            for (output, numbers) in output.iter_mut().zip(numbers.chunks_exact(2)) {
                *output = numbers[0] as u16;
            }
        }
    }
    output
}

#[inline(always)]
fn compare_with_averages_with<S: Simd>(
    simd: S,
    samples: &[u8],
    others: [&[u8]; 4],
    stride: usize,
    size: (usize, usize),
) -> (u32, u64) {
    /// Does this for some rows at once, with so many samples of each.
    #[inline(always)]
    fn add_up<S: Simd, const WIDTH: usize>(
        simd: S,
        samples: &[u8],
        [a, b, c, d]: [&[u8]; 4],
        stride: usize,
        (width, height): (usize, usize),
    ) -> (u32, u64) {
        let (mut all, mut squares) = (0, 0);
        for top in (0..height).step_by(8) {
            for x in (0..width).step_by(WIDTH) {
                let mut sums = simd.ints(0);
                for y in (top..top + 8).step_by(32 / WIDTH) {
                    let own = simd.load_rows::<WIDTH>(&samples[y * SUPERBLOCK + x..], SUPERBLOCK);
                    let place = y * stride + x;
                    let a = simd.load_rows::<WIDTH>(&a[place..], stride);
                    let b = simd.load_rows::<WIDTH>(&b[place..], stride);
                    let c = simd.load_rows::<WIDTH>(&c[place..], stride);
                    let d = simd.load_rows::<WIDTH>(&d[place..], stride);
                    sums = sums + own.differences(a.average(b).average(c.average(d)));
                }
                // Every second number is the sum for eight bytes of a row.
                let mut numbers = [0; 8];
                sums.store(&mut numbers);
                let mut parts = [0u32; 4];
                for i in 0..4 {
                    parts[i % (WIDTH / 8)] += numbers[2 * i] as u32;
                }
                for sum in parts {
                    all += sum;
                    squares += u64::from(sum * sum);
                }
            }
        }
        (all, squares)
    }
    // At the end of the frame, blocks can have any number of squares in a row.
    match size.0 % 32 {
        0 => add_up::<S, 32>(simd, samples, others, stride, size),
        16 => add_up::<S, 16>(simd, samples, others, stride, size),
        _ => add_up::<S, 8>(simd, samples, others, stride, size),
    }
}
