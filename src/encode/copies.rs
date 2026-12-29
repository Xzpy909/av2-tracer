//! Copying blocks from other places in the same picture.

use super::headers::SUPERBLOCK;
use std::ops::Range;
use std::sync::OnceLock;

/// The way to another place in whole luma samples: down and to the right.
pub(super) type Offset = (i32, i32);

/// The samples that decoders have before the filters, as soon as they are known. Color planes are
/// only here if they are as large as luma.
pub(super) struct Finished {
    /// The number of superblocks in a row.
    columns: usize,
    /// The samples of each superblock, plane after plane and row after row.
    superblocks: Vec<OnceLock<Vec<u16>>>,
}

impl Finished {
    /// Takes the number of superblocks.
    pub fn new(rows: usize, columns: usize) -> Self {
        Finished { columns, superblocks: vec![OnceLock::new(); rows * columns] }
    }

    /// Adds a superblock. The position is in units of superblocks.
    pub fn add(&self, (row, column): (usize, usize), samples: Vec<u16>) {
        let is_new = self.superblocks[row * self.columns + column].set(samples).is_ok();
        debug_assert!(is_new);
    }

    /// Reads a part of a line in a plane. All of it has to be finished.
    pub fn read(&self, plane: usize, row: usize, columns: Range<usize>, output: &mut [u16]) {
        let mut column = columns.start;
        while column < columns.end {
            let end = ((column / SUPERBLOCK + 1) * SUPERBLOCK).min(columns.end);
            let number = row / SUPERBLOCK * self.columns + column / SUPERBLOCK;
            let samples = self.superblocks[number].get().expect("only finished samples are read");
            let first = (plane * SUPERBLOCK + row % SUPERBLOCK) * SUPERBLOCK + column % SUPERBLOCK;
            let part = &samples[first..first + end - column];
            output[column - columns.start..end - columns.start].copy_from_slice(part);
            column = end;
        }
    }
}

/// The end of the superblocks in a row that a block can be copied from, if the row is `distance` rows
/// above that of the block. `column` is the place of the superblock with the block, and `count` is how
/// many there are in a row.
///
/// The specification wants copies to come from at least 5 superblocks before, in the order in which
/// they are decoded, and not from the upper right. Also, each row is encoded only at least one
/// superblock ahead of the one below.
pub(super) fn end_of_known(distance: usize, column: usize, count: usize) -> usize {
    const DELAY: usize = 4;
    let ahead = if distance > 1 { distance + 1 } else { distance };
    (distance * count + column).saturating_sub(DELAY).min(column + ahead).min(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compares with the rules of the specification for all places.
    #[test]
    fn only_known_superblocks_are_copied() {
        for count in 1..15 {
            for column in 0..count {
                for distance in 0..9 {
                    let is_known = |&source: &i32| {
                        let is_early = source < distance * count + column - 4;
                        let is_left = source < column - 4 + 5 * distance;
                        // When a superblock is encoded, one more is finished in the row above, and
                        // so on.
                        let is_finished = source <= column + distance;
                        is_early && is_left && (is_finished || distance == 0)
                    };
                    let expected = (0..count).filter(is_known).count();
                    let end = end_of_known(distance as usize, column as usize, count as usize);
                    assert_eq!(end, expected, "{column} of {count}, {distance} rows below");
                }
            }
        }
    }

    #[test]
    fn lines_can_go_through_several_superblocks() {
        let finished = Finished::new(2, 3);
        let sample = |row: usize, column: usize| (row + 200 * column) as u16;
        for (row, column) in (0..2).flat_map(|row| (0..3).map(move |column| (row, column))) {
            let place = |i: usize| (64 * row + i / 64, 64 * column + i % 64);
            let samples = (0..64 * 64).map(|i| sample(place(i).0, place(i).1)).collect();
            finished.add((row, column), samples);
        }
        for (row, columns) in [(5, 60..192), (64, 0..64), (127, 31..65)] {
            let mut line = vec![0; columns.len()];
            finished.read(0, row, columns.clone(), &mut line);
            assert_eq!(line, columns.map(|x| sample(row, x)).collect::<Vec<_>>());
        }
    }
}
