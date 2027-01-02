//! What errors are worth in blocks with motion.
//!
//! These blocks can be large, and errors count more in some of their parts than in others. If all
//! had the average weight, large blocks would seem to be worse than small ones, because areas where
//! errors count less also have more of them. Some of the weight still comes from the whole block,
//! because errors in letters are easy to see next to smooth areas.

use super::copies::{planes_of, squared_error};
use super::estimate::add_energies;
use super::Search;
use crate::block::BlockSize;
use crate::encode::headers::SUPERBLOCK;
use crate::encode::visibility::WEIGHT_SIZE;
use crate::grid::Grid;
use crate::tile::{Block, Tile};
use std::ops::Range;

/// The most parts in a row of a block.
const MOST_PARTS: usize = SUPERBLOCK / WEIGHT_SIZE;

/// How much of the weight of a part comes from the whole block.
const SHARED: f32 = 0.3;

/// The parts of a block in a plane that have weights of their own.
pub struct Parts {
    plane: usize,
    /// Those inside of the frame.
    rows: Range<usize>,
    columns: Range<usize>,
    /// How many samples each of them has.
    width: usize,
    height: usize,
    /// How many samples a row of the whole block has.
    stride: usize,
    /// The average weight of the parts.
    average: f32,
}

impl Parts {
    /// Finds the parts of a block. The place is a row and a column in units of four luma samples.
    /// There are none if the block only has some of the samples of a part.
    pub fn new(
        tile: &Tile<Search>,
        plane: usize,
        (row, column): (usize, usize),
        size: BlockSize,
    ) -> Option<Self> {
        const UNITS: usize = WEIGHT_SIZE / 4;
        let (rows, columns) = (row..row + size.rows(), column..column + size.columns());
        let is_whole = |range: &Range<usize>| range.start % UNITS == 0 && range.end % UNITS == 0;
        let (shift_x, shift_y) = tile.shifts(plane);
        let frame = &tile.header.size;
        let parts = |range: Range<usize>, end: usize| {
            range.start / UNITS..range.end.min(end.next_multiple_of(UNITS)) / UNITS
        };
        (is_whole(&rows) && is_whole(&columns)).then(|| Parts {
            plane,
            rows: parts(rows, frame.rows),
            columns: parts(columns, frame.columns),
            width: WEIGHT_SIZE >> shift_x,
            height: WEIGHT_SIZE >> shift_y,
            stride: size.width() >> shift_x,
            average: Search::average_weight(tile.symbols.weights.of(plane), (row, column), size),
        })
    }

    /// The sum of the squares of differences, each multiplied with the weight of its part.
    pub fn energy(&self, weights: &Grid<f32>, differences: &[f32]) -> f32 {
        let mut sum = 0.0;
        let lines = differences.chunks_exact(self.height * self.stride);
        for (row, lines) in self.rows.clone().zip(lines) {
            let mut errors = [0.0; MOST_PARTS];
            add_energies(lines, self.stride, self.width, &mut errors);
            sum += self.weigh(weights, row, errors);
        }
        sum
    }

    /// The same for the differences between the source and what was just decoded.
    fn energy_of_errors(&self, tile: &Tile<Search>) -> f32 {
        let search = &tile.symbols;
        let weights = search.weights.of(self.plane);
        let samples = self.columns.start * self.width..self.columns.end * self.width;
        let mut sum = 0.0;
        for row in self.rows.clone() {
            let mut errors = [0; MOST_PARTS];
            for y in row * self.height..(row + 1) * self.height {
                let source = search.source[self.plane].row(y, samples.clone());
                let decoded = tile.output.planes[self.plane].row(y, samples.clone());
                match self.width {
                    WEIGHT_SIZE => add_errors::<WEIGHT_SIZE>(&mut errors, source, decoded),
                    _ => add_errors::<{ WEIGHT_SIZE / 2 }>(&mut errors, source, decoded),
                }
            }
            sum += self.weigh(weights, row, errors.map(|error| error as f32));
        }
        sum
    }

    /// Adds up the errors in a row of parts, given how much they count.
    fn weigh(&self, weights: &Grid<f32>, row: usize, errors: [f32; MOST_PARTS]) -> f32 {
        let weights = weights.row(row, self.columns.clone());
        let weigh = |(error, weight)| error * (weight + SHARED * (self.average - weight));
        errors.iter().zip(weights).map(weigh).sum()
    }
}

/// Adds the squares of the differences in a row, for each part with a width of `N`.
#[inline(always)]
fn add_errors<const N: usize>(errors: &mut [u32; MOST_PARTS], source: &[u16], decoded: &[u16]) {
    let parts = source.chunks_exact(N).zip(decoded.chunks_exact(N));
    for (error, (source, decoded)) in errors.iter_mut().zip(parts) {
        *error += squared_error(source, decoded);
    }
}

/// What the errors of a block are worth that was just decoded. This is only known if it has whole
/// parts.
pub fn cost_of_block(tile: &Tile<Search>, block: &Block) -> Option<f32> {
    let mut cost = 0.0;
    for plane in 0..planes_of(block) {
        let parts = Parts::new(tile, plane, (block.row, block.column), block.size)?;
        cost += parts.energy_of_errors(tile) * tile.symbols.scales[plane].usual_weight;
    }
    Some(cost)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_have_their_own_weights() {
        let parts = Parts {
            plane: 1,
            rows: 1..3,
            columns: 2..5,
            width: 4,
            height: 8,
            stride: 12,
            average: 2.0,
        };
        let mut weights = Grid::new(4, 6, 1.0);
        weights[(2, 3)] = 5.0;
        let mut differences = vec![0.0; 16 * 12];
        differences[0] = 2.0;
        // The second row and column of parts
        differences[9 * 12 + 5] = 3.0;
        let expected = 1.3 * 4.0 + 4.1 * 9.0;
        assert!((parts.energy(&weights, &differences) - expected).abs() < 1e-4);
    }
}
