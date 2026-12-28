//! Copies of blocks from the same frame, and the vectors that say where they come from.

use super::{Block, Tile, Tree};
use crate::block::{BlockInfo, BlockSize, Vector};
use crate::header::{BlockCopy, CandidateOrder};
use crate::predict::{adapt_brightness, copy_block, Copy};

/// The number of steps in a luma sample, as a power of two.
const STEPS_LOG2: u32 = 3;

/// How precise vectors are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Precision {
    WholeSamples,
    QuarterSamples,
}

impl Precision {
    /// How many of the lowest bits are always zero.
    fn zero_bits(self) -> u32 {
        match self {
            Precision::WholeSamples => 3,
            Precision::QuarterSamples => 1,
        }
    }
}

/// How far vectors can go in any direction, in eighths of a sample.
const MAX_DISTANCE: i32 = 1 << 16;

impl Vector {
    fn map(self, f: impl Fn(i32) -> i32) -> Self {
        Vector { y: f(self.y), x: f(self.x) }
    }

    /// The nearest vector to whole samples.
    fn rounded(self) -> Self {
        let bits = Precision::WholeSamples.zero_bits();
        let unit = 1 << bits;
        self.map(|value| {
            let size = ((value.abs() - 1 + unit / 2) >> bits) << bits;
            let rounded = if value < 0 { -size } else { size };
            if size == value.abs() {
                rounded
            } else {
                rounded.clamp(unit - MAX_DISTANCE, MAX_DISTANCE - unit)
            }
        })
    }

    fn plus(self, other: Vector) -> Self {
        let limit = |value: i32| {
            if value.abs() < MAX_DISTANCE {
                value
            } else {
                value.signum() * (MAX_DISTANCE - 8)
            }
        };
        Vector { y: self.y + other.y, x: self.x + other.x }.map(limit)
    }
}

/// The most candidates for a vector.
const MAX_CANDIDATES: usize = 6;

/// After this many comparisons, candidates can be there twice.
const MAX_COMPARISONS: usize = 16;

/// Candidates for the vector of a block.
#[derive(Default)]
struct Candidates {
    /// Each vector and how often it was found.
    list: Vec<(Vector, u32)>,
    comparisons: usize,
}

impl Candidates {
    /// Looks for a vector in the list.
    fn find(&mut self, vector: Vector) -> Option<usize> {
        if self.comparisons >= MAX_COMPARISONS {
            return None;
        }
        let found = self.list.iter().position(|candidate| candidate.0 == vector);
        self.comparisons += found.map_or(self.list.len(), |index| index + 1);
        found
    }

    fn add(&mut self, vector: Vector, weight: u32) {
        if self.list.len() >= MAX_CANDIDATES {
            return;
        }
        match self.find(vector) {
            Some(index) => self.list[index].1 += weight,
            None => self.list.push((vector, weight)),
        }
    }

    /// Moves the first of the vectors that were found the most to the front.
    fn move_best_to_front(&mut self, count: usize) {
        let mut best = 0;
        for i in 1..count {
            if self.list[i].1 > self.list[best].1 {
                best = i;
            }
        }
        self.list.swap(0, best);
    }
}

/// The vectors of the last blocks in a row of superblocks, without repetitions.
#[derive(Default)]
pub(super) struct VectorBank {
    /// The last one is the newest.
    vectors: Vec<Vector>,
    /// How many vectors were added in this superblock.
    added: usize,
    /// How many can still be added, and how many were in the current part of the superblock.
    remaining: usize,
    added_in_part: usize,
}

impl VectorBank {
    const SIZE: usize = 4;

    pub fn start_superblock(&mut self) {
        (self.added, self.remaining, self.added_in_part) = (0, 0, 0);
    }

    /// Remembers the vector of a block, if it has one. Small blocks cannot fill the bank alone.
    pub fn add(&mut self, (row, column): (usize, usize), info: &BlockInfo, superblock: usize) {
        const MAX_ADDED: usize = 64;
        const MAX_IN_PART: usize = 16;
        if self.added >= MAX_ADDED {
            return;
        }
        let units = superblock / 4;
        let part = units / 8;
        let count = (info.size.columns() / part).max(1) * (info.size.rows() / part).max(1);
        if row % units == 0 && column % units == 0 {
            self.remaining = count.max(4);
            self.added_in_part = 0;
        } else if row % part == 0 && column % part == 0 {
            self.remaining += count;
            self.added_in_part = 0;
        }

        let Some(vector) = info.vector else { return };
        if self.remaining == 0 || self.added_in_part >= MAX_IN_PART {
            return;
        }
        self.remaining -= 1;
        self.added_in_part += 1;
        self.added += 1;
        match self.vectors.iter().position(|&known| known == vector) {
            Some(index) => {
                self.vectors.remove(index);
            }
            None if self.vectors.len() == Self::SIZE => {
                self.vectors.remove(0);
            }
            None => {}
        }
        self.vectors.push(vector);
    }
}

impl Tile<'_> {
    /// Reads from where a block is copied.
    pub(super) fn read_block_copy(&mut self, block: &mut Block, settings: BlockCopy) {
        let candidates = self.vector_candidates(block, settings.choice_bits);
        let is_expected = self.symbols.flag(&mut self.cdfs.modes.intrabc_mode);
        let mut choice = 0;
        while choice < settings.choice_bits && self.symbols.bit() {
            choice += 1;
        }
        let expected = candidates[choice];
        block.info.vector = Some(if is_expected {
            expected
        } else {
            let is_precise = !settings.whole_samples
                && self.symbols.flag(&mut self.cdfs.modes.intrabc_precision);
            if is_precise {
                expected.plus(self.read_vector(Precision::QuarterSamples))
            } else {
                expected.rounded().plus(self.read_vector(Precision::WholeSamples))
            }
        });
        if self.header.screen_content && self.sequence.motion.adapted_brightness {
            let context = self.neighbors(block).filter(|info| info.is_adapted).count();
            block.info.is_adapted = self.symbols.flag(&mut self.cdfs.modes.morph_pred[context]);
        }
    }

    /// Reads the difference of a vector to the expected one.
    fn read_vector(&mut self, precision: Precision) -> Vector {
        let symbols = &mut self.symbols;
        let cdfs = &mut self.cdfs.block_vectors;
        // First comes the sum of both distances. Larger classes stand for larger sums.
        let is_high = symbols.flag(&mut cdfs.joint_shell_set);
        let class = match (precision, is_high) {
            (Precision::WholeSamples, false) => symbols.symbol(&mut cdfs.joint_shell3_class0),
            (Precision::WholeSamples, true) => 7 + symbols.symbol(&mut cdfs.joint_shell3_class1),
            (Precision::QuarterSamples, false) => symbols.symbol(&mut cdfs.joint_shell5_class0),
            (Precision::QuarterSamples, true) => 8 + symbols.symbol(&mut cdfs.joint_shell5_class1),
        };
        let sum = match class {
            0 | 1 => 2 * class + symbols.symbol(&mut cdfs.shell_offset_low_class[class]),
            2 => {
                let mut offset = symbols.symbol(&mut cdfs.shell_offset_class2);
                while (1..3).contains(&offset) && symbols.bit() {
                    offset += 1;
                }
                4 + offset
            }
            _ => (0..class).fold(1 << class, |sum, i| {
                sum | symbols.symbol(&mut cdfs.shell_offset_other_class[i]) << i
            }),
        };

        // Then comes the smaller one of the distances, and which one that is.
        let half = sum / 2;
        let mut smaller = 0;
        while smaller < half.min(2) && symbols.flag(&mut cdfs.col_mv_greater[smaller]) {
            smaller += 1;
        }
        if half > 2 && smaller == 2 {
            smaller += symbols.below(half as u32 - 1) as usize;
        }
        let is_even = 2 * smaller == sum;
        let is_y_smaller = !is_even && symbols.flag(&mut cdfs.col_mv_index[class.min(3)]);
        let x = if is_y_smaller { sum - smaller } else { smaller };
        let mut read_sign = |size: usize| {
            let size = (size as i32) << precision.zero_bits();
            if size != 0 && symbols.bit() {
                -size
            } else {
                size
            }
        };
        let y = read_sign(sum - x);
        Vector { y, x: read_sign(x) }
    }

    /// Finds vectors that a block could have, starting with the most likely one. There are always
    /// enough for `choice_bits`.
    fn vector_candidates(&self, block: &Block, choice_bits: usize) -> [Vector; MAX_CANDIDATES] {
        let superblock = self.header.superblock_size;
        let is_first_row = block.row % (superblock / 4) == 0;
        let border = isize::from(is_first_row);
        let (columns, rows) = (block.size.columns() as isize, block.size.rows() as isize);

        // The places of blocks next to this one, as the distance in rows and columns.
        let places = [
            Some((rows - 1, -1)),
            Some((-1, (columns - 1 - border).max(0))),
            (rows >= 2).then_some((0, -1)),
            (columns >= if is_first_row { 4 } else { 2 }).then_some((-1, 0)),
            (rows <= 16).then_some((rows, -1)),
            (columns <= 16).then_some((-1, if is_first_row { columns.max(2) } else { columns })),
            Some((-1, -1 - border)),
        ];
        let mut candidates = Candidates::default();
        for (down, right) in places.into_iter().flatten() {
            self.add_candidate(block, (down, right), &mut candidates);
        }
        let nearest = candidates.list.len();
        // Blocks that are a bit farther to the left.
        let right = -3 + if columns == 1 { (block.column & 1) as isize } else { 0 };
        for down in [Some(rows - 1), (rows > 1).then_some(0)].into_iter().flatten() {
            let start = |right| self.block_at(block, (down, right)).map(|info| info.column);
            if start(right).is_some_and(|column| Some(column) != start(-1)) {
                self.add_candidate(block, (down, right), &mut candidates);
            }
        }
        let is_sorted = match self.sequence.motion.candidate_order {
            CandidateOrder::Unchanged => false,
            CandidateOrder::Constrained => nearest >= 4,
            CandidateOrder::Sorted => true,
        };
        if is_sorted && nearest > 0 {
            candidates.move_best_to_front(nearest);
        }

        let enough = choice_bits + 1;
        for &vector in self.vector_bank.vectors.iter().rev() {
            if candidates.list.len() >= enough {
                break;
            }
            if candidates.find(vector).is_none() && self.points_inside(block, vector) {
                candidates.list.push((vector, 0));
            }
        }
        let size = &self.header.size;
        // Vectors do not have to go far outside the frame.
        const MARGIN: i32 = 128;
        let limit = |value: i32, start: usize, length: usize, end: usize| {
            let steps = |units: usize| (units as i32) << (2 + STEPS_LOG2);
            value.clamp(-steps(start + length) - MARGIN, steps(end - start) + MARGIN)
        };
        for (vector, _) in &mut candidates.list {
            vector.y = limit(vector.y, block.row, block.size.rows(), size.rows);
            vector.x = limit(vector.x, block.column, block.size.columns(), size.columns);
        }

        /// The last samples are not available yet when a block is decoded.
        const DELAY: usize = 256;
        let others = [
            (superblock, 0),
            (0, superblock + DELAY),
            (block.size.height(), 0),
            (0, block.size.width()),
        ];
        let others = others.map(|(up, left)| Vector { y: -(up as i32), x: -(left as i32) });
        let found = candidates.list.into_iter().map(|candidate| candidate.0);
        let mut all = found.chain(others.map(|vector| vector.map(|value| value << STEPS_LOG2)));
        std::array::from_fn(|_| all.next().unwrap_or_default())
    }

    /// The block at some distance from another one, in units of four samples.
    fn block_at(&self, block: &Block, (down, right): (isize, isize)) -> Option<&BlockInfo> {
        let row = block.row.checked_add_signed(down)?;
        let column = block.column.checked_add_signed(right)?;
        let is_inside = self.rows.contains(&row) && self.columns.contains(&column);
        is_inside.then(|| &self.output.blocks[(row, column)])
    }

    fn add_candidate(
        &self,
        block: &Block,
        (down, mut right): (isize, isize),
        candidates: &mut Candidates,
    ) {
        if down < 0 && block.row % (self.header.superblock_size / 4) == 0 {
            // Only every other block above a superblock has to be remembered.
            right -= (block.column as isize + right) & 1;
        }
        let is_near = right >= -1 && (down, right) != (-1, -1);
        let info = self.block_at(block, (down, right));
        if let Some(vector) = info.and_then(|info| info.vector) {
            candidates.add(vector, u32::from(is_near));
        }
    }

    /// Whether at least a part of the source of a block is inside the frame.
    fn points_inside(&self, block: &Block, vector: Vector) -> bool {
        let is_inside = |start: usize, distance: i32, length: usize, end: usize| {
            let start = 4 * start as i32 + distance / (1 << STEPS_LOG2);
            start > -(length as i32) && start < 4 * end as i32
        };
        let (size, frame) = (block.size, &self.header.size);
        is_inside(block.row, vector.y, size.height(), frame.rows)
            && is_inside(block.column, vector.x, size.width(), frame.columns)
    }

    /// Predicts all planes of a block that is a copy from the same frame.
    pub(super) fn predict_copy(&mut self, block: &Block, vector: Vector) {
        let bit_depth = self.sequence.info.bit_depth;
        let mut copy = |plane: usize, row: usize, column: usize, size: BlockSize| {
            let (shift_x, shift_y) = self.shifts(plane);
            let (frame, buffer) = (&self.header.size, &mut self.prediction);
            let copy = Copy {
                x: (4 * column) >> shift_x,
                y: (4 * row) >> shift_y,
                width: size.width(),
                height: size.height(),
                distance: ((2 * vector.x) >> shift_x, (2 * vector.y) >> shift_y),
                plane_size: ((4 * frame.columns) >> shift_x, (4 * frame.rows) >> shift_y),
            };
            let samples = &mut self.output.planes[plane];
            copy_block(samples, &copy, buffer);
            if plane == 0 && block.info.is_adapted {
                let has_edges = (block.has_above, block.has_left);
                adapt_brightness(samples, &copy, has_edges, bit_depth);
            }
        };
        debug_assert_ne!(block.tree, Tree::Chroma);
        copy(0, block.row, block.column, block.size);
        if let Some(chroma) = block.chroma {
            for plane in 1..3 {
                copy(plane, chroma.row, chroma.column, chroma.plane_size);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectors_to_whole_samples() {
        let round = |value| Vector { y: value, x: 0 }.rounded().y;
        assert_eq!([0, 4, 5, 8, 12, 13].map(round), [0, 0, 8, 8, 8, 16]);
        assert_eq!([-4, -5, -12, -13].map(round), [0, -8, -8, -16]);
        assert_eq!(round(MAX_DISTANCE - 1), MAX_DISTANCE - 8);
    }

    #[test]
    fn best_candidate_first() {
        let vectors = [1, 2, 3].map(|x| Vector { y: 0, x });
        let mut candidates = Candidates::default();
        for i in [0, 1, 2, 2, 1] {
            candidates.add(vectors[i], 1);
        }
        candidates.move_best_to_front(3);
        let list: Vec<_> = candidates.list.iter().map(|candidate| candidate.0.x).collect();
        assert_eq!(list, [2, 1, 3]);
    }

    #[test]
    fn bank_without_repetitions() {
        let mut bank = VectorBank::default();
        for x in [1, 2, 3, 1, 4, 5] {
            let vector = Some(Vector { y: 0, x });
            let info = BlockInfo { size: BlockSize::B64X64, vector, ..Default::default() };
            bank.add((0, 0), &info, 64);
        }
        assert_eq!(bank.vectors.iter().map(|vector| vector.x).collect::<Vec<_>>(), [3, 1, 4, 5]);
    }
}
