//! Copies blocks from other places in the same picture.

use super::blocks::z_order;
use super::lossless::COST_OF_DIFFERENCE;
use super::Search;
use crate::block::{BlockSize, Vector};
use crate::encode::copies::{end_of_known, Finished, Offset};
use crate::encode::headers::SUPERBLOCK;
use crate::encode::plan::{Modes, Motion};
use crate::encode::repeats::Repeats;
use crate::tile::{Block, Tile};
use std::ops::Range;

/// The size of a superblock in units of four samples.
const UNITS: usize = SUPERBLOCK / 4;

/// Vectors have so many steps for each sample.
const STEPS: i32 = 8;

/// Where blocks can be copied from.
pub struct Sources<'a> {
    pub finished: &'a Finished,
    pub repeats: &'a Repeats,
    /// The rows of the tile in the whole frame, in units of four luma samples.
    pub rows: Range<usize>,
}

/// Whether a block can be copied from some place. The specification only allows places that are
/// already decoded, and leaves out some of them to make decoders simpler. The rows and columns of the
/// tile, the place of the block and that for `is_decoded` are in units of four samples. The latter is
/// a place in the current superblock, and only known inside of the tile.
fn is_allowed(
    (rows, columns): (&Range<usize>, &Range<usize>),
    (row, column): (usize, usize),
    size: BlockSize,
    offset: Offset,
    is_decoded: impl Fn((usize, usize)) -> bool,
) -> bool {
    let (y, x) = (4 * row, 4 * column);
    let start = |place: usize, offset: i32, first: usize| {
        place.checked_add_signed(offset as isize).filter(|&place| place >= 4 * first)
    };
    let (Some(top), Some(left)) =
        (start(y, offset.0, rows.start), start(x, offset.1, columns.start))
    else {
        return false;
    };
    let (bottom, right) = (top + size.height() - 1, left + size.width() - 1);
    if bottom >= 4 * rows.end || right >= 4 * columns.end {
        return false;
    }

    // The places in units of superblocks, as seen from the start of the tile
    let first_column = columns.start / UNITS;
    let place = |y: usize, x: usize| (y / SUPERBLOCK, x / SUPERBLOCK - first_column);
    let (own_row, own_column) = place(y, x);
    let (last_row, last_column) = place(bottom, right);
    let count = columns.len().div_ceil(UNITS);
    let Some(distance) = own_row.checked_sub(last_row) else { return false };
    if last_column < end_of_known(distance, own_column, count) {
        return true;
    }

    // Decoders also have the last 64x64 samples in the same row four times.
    let is_near = |(corner_y, corner_x): (usize, usize)| {
        let (corner_row, corner_column) = place(corner_y, corner_x);
        // The unit in the current superblock at the same place
        let unit = (corner_y % SUPERBLOCK / 4, corner_x % SUPERBLOCK / 4);
        let is_in_block = (row % UNITS..row % UNITS + size.rows()).contains(&unit.0)
            && (column % UNITS..column % UNITS + size.columns()).contains(&unit.1);
        let is_after = corner_y >= y && corner_x >= x;
        // Decoders count what comes after the end of the frame as decoded, once they are past it.
        let is_outside = row / UNITS * UNITS + unit.0 >= rows.end
            || column / UNITS * UNITS + unit.1 >= columns.end;
        corner_row == own_row
            && match own_column.checked_sub(corner_column) {
                Some(0) => is_decoded(unit) && !is_after,
                Some(1..=3) => true,
                Some(4) => !is_decoded(unit) && !is_outside && !is_in_block,
                _ => false,
            }
    };
    is_near((top, left)) && is_near((bottom, right))
}

/// The same for a block of a tile.
fn can_copy_from(
    tile: &Tile<Search>,
    place: (usize, usize),
    size: BlockSize,
    offset: Offset,
    is_decoded: impl Fn((usize, usize)) -> bool,
) -> bool {
    let Some(sources) = &tile.symbols.sources else { return false };
    is_allowed((&sources.rows, &tile.columns), place, size, offset, is_decoded)
}

/// The same for a block that is not decided yet. This expects that all blocks before it are quarters
/// of larger ones.
pub fn is_likely_allowed(
    tile: &Tile<Search>,
    place: (usize, usize),
    size: BlockSize,
    offset: Offset,
) -> bool {
    let own = (place.0 % UNITS, place.1 % UNITS);
    let side = size.rows().max(size.columns());
    let is_decoded = |unit: (usize, usize)| {
        // High blocks have everything on their left.
        let is_same_part = (unit.0 / side, unit.1 / side) == (own.0 / side, own.1 / side);
        z_order(unit.0, unit.1) < z_order(own.0, own.1) || is_same_part && unit.1 < own.1
    };
    can_copy_from(tile, place, size, offset, is_decoded)
}

/// How many planes a block has.
pub fn planes_of(block: &Block) -> usize {
    if block.chroma.is_some() {
        3
    } else {
        1
    }
}

/// Puts the samples of a copy into its place.
pub fn predict(tile: &mut Tile<Search>, block: &Block) {
    let offset = offset_of(block.motion.vectors[0]);
    debug_assert!(can_copy(tile, block, offset));
    let (y, x) = (4 * block.row, 4 * block.column);
    let mut line = [0; SUPERBLOCK];
    let line = &mut line[..block.size.width()];
    for plane in 0..planes_of(block) {
        for i in 0..block.size.height() {
            load(tile, plane, (y + i, x), offset, line);
            tile.output.planes[plane].row_mut(y + i, x..x + line.len()).copy_from_slice(line);
        }
    }
}

fn offset_of(vector: Vector) -> Offset {
    let vector = vector.to_whole();
    (vector.y, vector.x)
}

fn can_copy(tile: &Tile<Search>, block: &Block, offset: Offset) -> bool {
    let is_decoded = |unit| tile.is_decoded(unit);
    can_copy_from(tile, (block.row, block.column), block.size, offset, is_decoded)
}

/// Reads a part of a line in a plane from another place.
pub fn load(
    tile: &Tile<Search>,
    plane: usize,
    (y, x): (usize, usize),
    offset: Offset,
    line: &mut [u16],
) {
    let source_y = y.wrapping_add_signed(offset.0 as isize);
    let source_x = x.wrapping_add_signed(offset.1 as isize);
    let columns = source_x..source_x + line.len();
    if source_y / SUPERBLOCK == y / SUPERBLOCK {
        line.copy_from_slice(tile.output.planes[plane].row(source_y, columns));
    } else if let Some(sources) = &tile.symbols.sources {
        sources.finished.read(plane, source_y, columns, line);
    }
}

/// The sum of the squares of the differences.
#[inline(always)]
pub fn squared_error(a: &[u16], b: &[u16]) -> u32 {
    let square = |(&a, &b): (&u16, &u16)| {
        let difference = i32::from(a as i16 - b as i16);
        (difference * difference) as u32
    };
    a.iter().zip(b).map(square).sum()
}

/// A place to copy a block from.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    /// The bits for the vector, and what the errors are worth if there are no coefficients.
    pub cost: f32,
    /// What the errors alone are worth.
    pub errors: f32,
    pub motion: Motion,
}

impl Way {
    pub fn modes(&self, skip: bool) -> Modes {
        Modes { motion: Some(self.motion), skip, ..Default::default() }
    }
}

/// Finds the best places to copy a block from. The first one is the best. `more` are places that
/// could be good, besides those that the blocks around come from.
pub fn find(
    tile: &mut Tile<Search>,
    block: &Block,
    more: impl Iterator<Item = Offset>,
) -> Vec<Way> {
    let Some(settings) = tile.header.block_copy else { return Vec::new() };
    let expected = tile.expected_copies(block);
    let choices = &expected[..=settings.choice_bits];
    let mut offsets: Vec<Offset> = Vec::with_capacity(8);
    for offset in more.chain(expected.iter().map(|&vector| offset_of(vector))) {
        if !offsets.contains(&offset) && can_copy(tile, block, offset) {
            offsets.push(offset);
        }
    }
    let mut ways: Vec<Way> = Vec::with_capacity(offsets.len());
    for offset in offsets {
        let vector = Vector { y: STEPS * offset.0, x: STEPS * offset.1 };
        let distance = |choice: &usize| {
            let expected = choices[*choice];
            (expected.y - vector.y).abs() + (expected.x - vector.x).abs() + 8 * *choice as i32
        };
        let closest = (0..choices.len()).min_by_key(distance).unwrap_or(0);
        let choice = choices.iter().position(|&choice| choice == vector).unwrap_or(closest);
        tile.symbols.counter.take();
        tile.code_copy_source(&expected, settings, (vector, choice));
        let bits = tile.symbols.counter.take();
        let errors = cost_of_errors(tile, block, offset);
        ways.push(Way { cost: bits + errors, errors, motion: Motion::copy(vector, choice) });
    }
    ways.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    ways
}

/// What the errors of a copy are worth.
fn cost_of_errors(tile: &Tile<Search>, block: &Block, offset: Offset) -> f32 {
    let (y, x) = (4 * block.row, 4 * block.column);
    let mut line = [0; SUPERBLOCK];
    let line = &mut line[..block.size.width()];
    let mut cost = 0.0;
    if block.lossless {
        let places =
            (0..planes_of(block)).flat_map(|p| (0..block.size.height()).map(move |i| (p, i)));
        let count = places.map(|(plane, i)| {
            load(tile, plane, (y + i, x), offset, line);
            let source = tile.symbols.source[plane].row(y + i, x..x + line.len());
            source.iter().zip(&*line).filter(|(a, b)| a != b).count()
        });
        return COST_OF_DIFFERENCE * count.sum::<usize>() as f32;
    }
    for plane in 0..planes_of(block) {
        let mut sum = 0;
        for i in 0..block.size.height() {
            load(tile, plane, (y + i, x), offset, line);
            let source = tile.symbols.source[plane].row(y + i, x..x + line.len());
            sum += squared_error(source, line);
        }
        cost += sum as f32 * tile.symbols.scales[plane].weight;
    }
    cost
}

/// What the errors are worth of what is in the planes for a block without coefficients.
pub fn cost_of_block(tile: &Tile<Search>, block: &Block) -> f32 {
    let mut cost = 0.0;
    for plane in 0..planes_of(block) {
        let (shift_x, shift_y) = tile.shifts(plane);
        let (y, x) = ((4 * block.row) >> shift_y, (4 * block.column) >> shift_x);
        let columns = x..x + (block.size.width() >> shift_x);
        let line = |i: usize| {
            let source = tile.symbols.source[plane].row(y + i, columns.clone());
            squared_error(source, tile.output.planes[plane].row(y + i, columns.clone()))
        };
        let sum: u32 = (0..block.size.height() >> shift_y).map(line).sum();
        cost += sum as f32 * tile.symbols.scales[plane].weight;
    }
    cost
}

/// About how many bits it takes to write an offset that is not that of a block nearby.
pub fn bits_of_offset(offset: Offset) -> f32 {
    let (y, x) = (offset.0.unsigned_abs(), offset.1.unsigned_abs());
    let log2 = |value: u32| (32 - value.leading_zeros()) as f32;
    5.0 + log2(x + y) + log2(x.min(y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    /// A block, and what is decoded before it. The names are those of the specification.
    struct Situation {
        rows: Range<usize>,
        columns: Range<usize>,
        mi_row: usize,
        mi_col: usize,
        size: BlockSize,
    }

    impl Situation {
        fn is_coded(&self, y: usize, x: usize) -> bool {
            let superblock = |row: usize, column: usize| (row / 16, column / 16);
            let (row, column) = (y / 4, x / 4);
            let (own, other) = (superblock(self.mi_row, self.mi_col), superblock(row, column));
            let in_order = |row: usize, column: usize| z_order(row % 16, column % 16);
            other < own
                || other == own && in_order(row, column) < in_order(self.mi_row, self.mi_col)
        }

        /// `check_valid_local_ibc` for superblocks with 64x64 samples
        fn is_valid_corner(&self, x: usize, y: usize) -> bool {
            if x >= 4 * self.mi_col && y >= 4 * self.mi_row || !self.is_coded(y, x) {
                return false;
            }
            let (own_row, own_col) = (self.mi_row / 16, self.mi_col / 16);
            let (row, col) = (y / 64, x / 64);
            if (row, col) == (own_row, own_col) {
                return true;
            }
            // The last superblock before the current one with this buffer
            let cols = self.columns.start / 16..self.columns.end.div_ceil(16);
            let all = (self.rows.start / 16..=own_row).rev();
            let mut all = all.flat_map(|row| cols.clone().rev().map(move |col| (row, col)));
            let before = |&other: &(usize, usize)| other < (own_row, own_col);
            let in_buffer = all.find(|other| before(other) && other.1 % 4 == col % 4);
            let same_place = (64 * own_row + y % 64, 64 * own_col + x % 64);
            in_buffer == Some((row, col))
                && (col % 4 != own_col % 4 || !self.is_coded(same_place.0, same_place.1))
        }

        /// `is_mv_valid`: whether the block can come from the local area, or from the global one.
        fn is_valid(&self, (delta_row, delta_col): Offset) -> [bool; 2] {
            let top = 4 * self.mi_row as i32 + delta_row;
            let left = 4 * self.mi_col as i32 + delta_col;
            let bottom = top + self.size.height() as i32;
            let right = left + self.size.width() as i32;
            if top < 4 * self.rows.start as i32
                || left < 4 * self.columns.start as i32
                || bottom > 4 * self.rows.end as i32
                || right > 4 * self.columns.end as i32
            {
                return [false; 2];
            }
            let [top, left, bottom, right] = [top, left, bottom, right].map(|edge| edge as usize);
            let is_local =
                self.is_valid_corner(left, top) && self.is_valid_corner(right - 1, bottom - 1);
            let (sb_row, sb_col) = ((self.mi_row / 16) as i32, (self.mi_col / 16) as i32);
            let (src_row, src_col) = (((bottom - 1) / 64) as i32, ((right - 1) / 64) as i32);
            let per_row = (self.columns.len() as i32 - 1) / 16 + 1;
            let first = (self.columns.start / 16) as i32;
            let number = |row: i32, col: i32| row * per_row + col - first;
            let is_global = number(src_row, src_col) < number(sb_row, sb_col) - 4
                && src_row <= sb_row
                && src_col < sb_col - 4 + 5 * (sb_row - src_row);
            // With several threads, the encoder may not have more yet.
            let is_finished = src_col <= sb_col + sb_row - src_row;
            [is_local, is_global && is_finished]
        }
    }

    /// Compares with the rules of the specification.
    #[test]
    fn copies_come_from_allowed_places() {
        let mut random = Random::new(7);
        let mut counts = [0; 3];
        for _ in 0..200_000 {
            let first_column = 16 * random.below(3);
            let columns = first_column..first_column + 16 * random.below(9) + 1 + random.below(16);
            let rows = 0..16 * random.below(4) + 1 + random.below(16);
            let size = loop {
                let size = BlockSize::from_log2(2 + random.below(5), 2 + random.below(5));
                if let Some(size) = size.filter(|&size| size != BlockSize::B64X64) {
                    break size;
                }
            };
            let place = |range: &Range<usize>, size: usize, random: &mut Random| {
                range.start + random.below(range.len().div_ceil(size)) * size
            };
            let mi_row = place(&rows, size.rows(), &mut random);
            let mi_col = place(&columns, size.columns(), &mut random);
            let range = [40, 150, 400][random.below(3)];
            let offset = [(); 2].map(|_| range - random.below(2 * range as usize + 1) as i32);
            let offset = (offset[0], offset[1]);
            let situation =
                Situation { rows: rows.clone(), columns: columns.clone(), mi_row, mi_col, size };
            let is_decoded = |(row, column): (usize, usize)| {
                let (row, column) = (mi_row / 16 * 16 + row, mi_col / 16 * 16 + column);
                let is_inside = row < rows.end && column < columns.end;
                is_inside && situation.is_coded(4 * row, 4 * column)
            };
            let [is_local, is_global] = situation.is_valid(offset);
            let place = (mi_row, mi_col);
            if is_allowed((&rows, &columns), place, size, offset, is_decoded) {
                counts[0] += 1;
                assert!(is_local || is_global, "{size:?} at {place:?}, {offset:?}, {columns:?}");
            } else if is_global {
                panic!("{size:?} at {place:?} could be copied from {offset:?}, {columns:?}");
            } else {
                // In the local area, the encoder leaves out the row of superblocks above.
                counts[if is_local { 1 } else { 2 }] += 1;
            }
        }
        assert!(counts[0] > 10_000 && counts[1] < counts[0] / 5, "{counts:?}");
    }
}
