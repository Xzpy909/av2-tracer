//! The motion of blocks next to those of the draft. New blocks take their vectors from there, and
//! many probabilities depend on them.

use super::blocks::Node;
use super::motion::{MotionSources, SearchedReference, SQUARES};
use super::motion_costs::Popularity;
use super::Search;
use crate::block::{reference, Vector};
use crate::tile::{Part, Tile, MAX_CANDIDATES};

/// The motion of 8x8 samples.
#[derive(Clone, Copy, Debug)]
pub struct Cell {
    /// The numbers of the references. They are negative if there are none.
    pub references: [i8; 2],
    pub vectors: [Vector; 2],
    /// Which of the vectors are not those of a block nearby.
    pub is_new: [bool; 2],
    /// Whether the block has no coefficients.
    pub is_plain: bool,
}

impl Cell {
    /// A block that does not come from other frames.
    pub const STILL: Self = Cell {
        references: [reference::NONE; 2],
        vectors: [Vector { y: 0, x: 0 }; 2],
        is_new: [false; 2],
        is_plain: false,
    };

    fn has_motion(&self) -> bool {
        self.references[0] >= 0
    }

    fn is_pair(&self) -> bool {
        self.references[1] >= 0
    }

    /// The vector to a reference, and whether it is a new one.
    fn find(&self, reference: i8) -> Option<(Vector, bool)> {
        let list = self.references.iter().position(|&other| other == reference)?;
        Some((self.vectors[list], self.is_new[list]))
    }

    /// The references and the vectors to them.
    fn motions(&self) -> impl Iterator<Item = (i8, Vector)> {
        self.references.into_iter().zip(self.vectors).filter(|motion| motion.0 >= 0)
    }
}

/// The best blocks of a superblock so far, with those above and on the left at index 0. Places
/// outside of the tile have nothing.
#[derive(Default)]
pub struct Cells([[Option<Cell>; SQUARES + 1]; SQUARES + 1]);

impl Cells {
    /// Takes the blocks above and on the left of a superblock.
    pub fn load(&mut self, tile: &Tile<Search>, root: &Part) {
        *self = Self::default();
        let cell = |row: usize, column: usize| {
            let info = &tile.output.blocks[(row, column)];
            if !info.has_motion() {
                return Some(Cell { is_plain: info.skip, ..Cell::STILL });
            }
            let motion = &tile.output.motions[info.motion as usize];
            Some(Cell {
                references: motion.references.map(|number| match reference::is_other(number) {
                    true => number,
                    false => reference::NONE,
                }),
                vectors: motion.vectors,
                is_new: [0, 1].map(|list| motion.mode.is_new_for(list)),
                is_plain: info.skip,
            })
        };
        for i in 0..SQUARES {
            if root.row > tile.rows.start && root.column + 2 * i < tile.columns.end {
                self.0[0][i + 1] = cell(root.row - 1, root.column + 2 * i);
            }
            if root.column > tile.columns.start && root.row + 2 * i < tile.rows.end {
                self.0[i + 1][0] = cell(root.row + 2 * i, root.column - 1);
            }
        }
    }

    /// The references and vectors of the blocks above and on the left of the superblock.
    pub fn motions_outside(&self) -> impl Iterator<Item = (i8, Vector)> + '_ {
        let cells = self.0[0].iter().chain(self.0[1..].iter().map(|row| &row[0]));
        cells.flatten().flat_map(Cell::motions)
    }

    /// Remembers the best choice for a place so far.
    pub fn fill(&mut self, node: &Node, cell: Cell) {
        let columns = node.column / 2 + 1..(node.column + node.size.columns()) / 2 + 1;
        for row in &mut self.0[node.row / 2 + 1..(node.row + node.size.rows()) / 2 + 1] {
            row[columns.clone()].fill(Some(cell));
        }
    }

    /// The blocks next to another one.
    pub fn around(&self, node: &Node) -> Neighbors {
        let (row, column) = (node.row / 2, node.column / 2);
        let (rows, columns) = (node.size.rows() / 2, node.size.columns() / 2);
        let places =
            [(row + rows, column), (row, column + columns), (row + 1, column), (row, column + 1)];
        let mut neighbors = Neighbors { list: [Cell::STILL; 4], count: 0 };
        for cell in places.into_iter().filter_map(|(row, column)| self.0[row][column]) {
            neighbors.list[neighbors.count] = cell;
            neighbors.count += 1;
        }
        neighbors
    }
}

/// The blocks next to another one, in the order in which they matter.
pub struct Neighbors {
    list: [Cell; 4],
    count: usize,
}

impl Neighbors {
    fn all(&self) -> &[Cell] {
        &self.list[..self.count]
    }

    /// Only these matter for most probabilities.
    fn first_two(&self) -> &[Cell] {
        &self.list[..self.count.min(2)]
    }

    /// The context for whether a block has coefficients.
    pub fn context_of_skip(&self) -> usize {
        self.first_two().iter().filter(|cell| cell.is_plain).count()
    }

    /// The context for whether a block comes from other frames.
    pub fn context_of_inter(&self) -> usize {
        let two = self.first_two();
        let still = two.iter().filter(|cell| !cell.has_motion()).count();
        match (two.len(), still) {
            (2, 2) => 3,
            (1, 1) => 2,
            _ => still,
        }
    }

    /// The context for whether a block has two references. `is_later` tells which references are
    /// shown after the frame.
    pub fn context_of_pair(&self, is_later: impl Fn(usize) -> bool) -> usize {
        let is_later = |cell: &Cell| cell.has_motion() && is_later(cell.references[0] as usize);
        let (first, second) = match *self.first_two() {
            [first, second] => (first, second),
            [only] if only.is_pair() => return 3,
            [only] => return usize::from(is_later(&only)),
            _ => return 1,
        };
        match (first.is_pair(), second.is_pair()) {
            (false, false) => usize::from(is_later(&first) != is_later(&second)),
            (false, true) => 2 + usize::from(is_later(&first) || !first.has_motion()),
            (true, false) => 2 + usize::from(is_later(&second) || !second.has_motion()),
            (true, true) => 4,
        }
    }

    /// How often each of `count` references is used, compared with those after it.
    pub fn popularity(&self, count: usize) -> Popularity {
        let used = || self.first_two().iter().flat_map(|cell| cell.references);
        Popularity::new(count, |number| used().filter(|&other| other == number as i8).count())
    }

    /// The context for how a block with two references gives its vectors.
    pub fn context_of_pair_mode(&self, references: [i8; 2]) -> usize {
        let same = self.all().iter().filter(|cell| cell.references == references);
        context_of_mode(same.map(|cell| cell.is_new != [false; 2]))
    }

    /// Vectors that a block with some reference will likely be able to take from others, but not
    /// more than `most`.
    pub fn vectors_to(
        &self,
        own: &SearchedReference,
        sources: &MotionSources,
        most: usize,
    ) -> KnownVectors {
        let direct = || self.all().iter().filter_map(|cell| cell.find(own.number));
        let mut vectors = KnownVectors {
            list: [Vector::default(); MAX_CANDIDATES],
            count: 0,
            context: context_of_mode(direct().map(|(_, is_new)| is_new)),
        };
        direct().for_each(|(vector, _)| vectors.add(vector, most));
        for (number, vector) in self.all().iter().flat_map(Cell::motions) {
            // Vectors only follow from others on the same side.
            let is_other = |other: &&SearchedReference| {
                other.number == number
                    && other.number != own.number
                    && other.distance.signum() == own.distance.signum()
            };
            if let Some(other) = sources.references.iter().find(is_other) {
                vectors.add(own.derive(vector, other), most);
            }
        }
        vectors.add(Vector::default(), most);
        vectors
    }
}

/// The context for how vectors are given, if blocks around with the same references do this with
/// new vectors or without.
fn context_of_mode(are_new: impl Iterator<Item = bool>) -> usize {
    let (count, has_new) =
        are_new.fold((0usize, false), |(count, any), new| (count + 1, any | new));
    count.div_ceil(2) + 2 * usize::from(has_new)
}

/// Vectors that a block can take from others nearby.
#[derive(Clone, Copy)]
pub struct KnownVectors {
    list: [Vector; MAX_CANDIDATES],
    count: usize,
    /// The context for the symbols that say how the vector is given.
    pub context: usize,
}

impl KnownVectors {
    pub fn all(&self) -> &[Vector] {
        &self.list[..self.count]
    }

    fn add(&mut self, vector: Vector, most: usize) {
        if self.count < most && !self.all().contains(&vector) {
            self.list[self.count] = vector;
            self.count += 1;
        }
    }
}
