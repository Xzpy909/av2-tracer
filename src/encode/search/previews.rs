//! Remembers predictions from other frames, because many blocks of a superblock look at the same
//! vectors.

use super::Search;
use crate::block::{BlockSize, InterpolationFilter, Vector};
use crate::encode::headers::SUPERBLOCK;
use crate::tile::Tile;

/// The size of a superblock in units of four samples.
const UNITS: usize = SUPERBLOCK / 4;

/// How many predictions of a whole superblock are remembered.
const MOST: usize = 48;

/// Where a block comes from: the number of the reference, the vector and the filter.
pub type Origin = (i8, Vector, InterpolationFilter);

/// The luma samples of a superblock that come from another frame.
struct Preview {
    origin: Origin,
    /// Which squares of 8x8 samples are there, row after row.
    known: u64,
    samples: Box<[u16; SUPERBLOCK * SUPERBLOCK]>,
}

/// Predictions for the current superblock.
#[derive(Default)]
pub struct Previews {
    list: Vec<Preview>,
    /// How many of them are in use, and which one is replaced next.
    count: usize,
    next: usize,
}

impl Previews {
    /// Forgets everything.
    pub fn start(&mut self) {
        self.count = 0;
        self.next = 0;
    }

    /// The luma samples of a block, in rows of 64. The place is in units of four samples, and all
    /// sides have at least 8 samples.
    pub fn get(
        &mut self,
        tile: &mut Tile<Search>,
        (row, column): (usize, usize),
        size: BlockSize,
        origin: Origin,
    ) -> &[u16] {
        let known = self.list[..self.count].iter().position(|preview| preview.origin == origin);
        let number = known.unwrap_or_else(|| self.add(origin));
        let preview = &mut self.list[number];
        let (inner_row, inner_column) = (row % UNITS, column % UNITS);
        let line = ((1u64 << (size.columns() / 2)) - 1) << (inner_column / 2);
        let squares = (0..size.rows() / 2).fold(0, |squares, i| squares | line << (8 * i));
        let squares = squares << (4 * inner_row);
        let first = 4 * (inner_row * SUPERBLOCK + inner_column);
        if preview.known & squares != squares {
            let place = (4 * column, 4 * row);
            let sides = (size.width(), size.height());
            tile.preview((0, place), sides, origin, &mut preview.samples[first..]);
            preview.known |= squares;
        }
        &preview.samples[first..]
    }

    /// Makes room for another one.
    fn add(&mut self, origin: Origin) -> usize {
        let number = if self.count < MOST {
            self.count += 1;
            self.count - 1
        } else {
            self.next = (self.next + 1) % MOST;
            self.next
        };
        if number == self.list.len() {
            let samples = Box::new([0; SUPERBLOCK * SUPERBLOCK]);
            self.list.push(Preview { origin, known: 0, samples });
        }
        let preview = &mut self.list[number];
        (preview.origin, preview.known) = (origin, 0);
        number
    }
}
