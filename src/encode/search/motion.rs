//! Finds out where the blocks of a superblock could come from in other frames.
//!
//! Each vector is tried for the whole superblock at once. This gives the differences in all squares
//! of 8x8 samples, and their sums tell for which blocks it is the best one so far.

use super::blocks::{Blocks, Node, UNITS};
use super::motion_costs::VectorCosts;
use crate::block::Vector;
use crate::encode::copies::Offset;
use crate::encode::headers::SUPERBLOCK;
use crate::encode::motion::Guesses;
use crate::encode::pyramid::{Reference, SmallPlane};
use crate::motion::scale;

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

    /// Takes the samples of a superblock.
    pub fn start(&mut self, current: &SmallPlane, place: (usize, usize)) {
        self.place = (place.0 as i32, place.1 as i32);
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
        Some(match reference.at((place[0], place[1])) {
            (samples, None) => compare(&self.samples, samples, stride),
            (samples, Some(others)) => {
                compare_with_average(&self.samples, [samples, others], stride)
            }
        })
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
        let Target { number, place: (row, column), sides: (rows, columns) } = block;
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
        let size = (4 * columns, 4 * rows);
        let sum = if size.0 % 16 == 0 {
            compare_with_averages::<16>(samples, lines, stride, size)
        } else {
            compare_with_averages::<8>(samples, lines, stride, size)
        };
        Some(sum as f32 * self.prices[number])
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

/// Compares a superblock with samples in rows with a certain distance.
fn compare(samples: &[u8; SUPERBLOCK * SUPERBLOCK], others: &[u8], stride: usize) -> Differences {
    add_up(samples, |row| {
        let line: Option<&[u8; SUPERBLOCK]> = others[row * stride..].first_chunk();
        *line.expect("there is a border")
    })
}

/// Compares a superblock with the average of others.
fn compare_with_average(
    samples: &[u8; SUPERBLOCK * SUPERBLOCK],
    others: [&[u8]; 2],
    stride: usize,
) -> Differences {
    add_up(samples, |row| {
        let lines = others.map(|others| {
            let line: Option<&[u8; SUPERBLOCK]> = others[row * stride..].first_chunk();
            line.expect("there is a border")
        });
        std::array::from_fn(|i| ((u16::from(lines[0][i]) + u16::from(lines[1][i]) + 1) >> 1) as u8)
    })
}

/// Adds up the absolute differences between a block and the average of two predictions. Each of
/// them is the average of two others. The width has to be a multiple of `N`.
fn compare_with_averages<const N: usize>(
    samples: &[u8],
    [a, b, c, d]: [&[u8]; 4],
    stride: usize,
    (width, height): (usize, usize),
) -> u32 {
    let average = |a: u8, b: u8| ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
    // The compiler only finds the best instructions for the differences if the averages are
    // finished before.
    let mut line = [0; SUPERBLOCK];
    let mut sum = 0;
    for y in 0..height {
        let start = y * stride;
        let (a, b) = (&a[start..][..width], &b[start..][..width]);
        let (c, d) = (&c[start..][..width], &d[start..][..width]);
        let parts = line.chunks_exact_mut(N).zip(a.chunks_exact(N)).zip(b.chunks_exact(N));
        for ((((output, a), b), c), d) in parts.zip(c.chunks_exact(N)).zip(d.chunks_exact(N)) {
            for i in 0..N {
                output[i] = average(average(a[i], b[i]), average(c[i], d[i]));
            }
        }
        let samples = &samples[y * SUPERBLOCK..][..width];
        for (samples, line) in samples.chunks_exact(N).zip(line.chunks_exact(N)) {
            let pairs = samples.iter().zip(line).map(|(&a, &b)| i32::from(a) - i32::from(b));
            sum += pairs.map(i32::abs).sum::<i32>();
        }
    }
    sum as u32
}

/// Adds up the differences to other rows. The compiler turns this into vector instructions.
#[inline(always)]
fn add_up(
    samples: &[u8; SUPERBLOCK * SUPERBLOCK],
    row_of: impl Fn(usize) -> [u8; SUPERBLOCK],
) -> Differences {
    let mut output = [0; SQUARES * SQUARES];
    let rows = samples.chunks_exact(SUPERBLOCK * 8);
    for (i, (output, rows)) in output.chunks_exact_mut(SQUARES).zip(rows).enumerate() {
        let mut sums = [0u64; SQUARES];
        for (y, row) in rows.chunks_exact(SUPERBLOCK).enumerate() {
            let other = row_of(8 * i + y);
            let mut differences = [0; SUPERBLOCK];
            for ((difference, &a), &b) in differences.iter_mut().zip(row).zip(&other) {
                *difference = a.abs_diff(b);
            }
            for (sum, differences) in sums.iter_mut().zip(differences.chunks_exact(8)) {
                *sum += differences.iter().map(|&difference| u64::from(difference)).sum::<u64>();
            }
        }
        for (output, sum) in output.iter_mut().zip(sums) {
            *output = sum as u16;
        }
    }
    output
}
