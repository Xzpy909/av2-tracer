//! A rough idea of how things move from one frame to another. It is found in small copies of the
//! frames, so that long distances are no problem.

use super::copies::Offset;
use super::pyramid::{Pyramid, SmallPlane};
use crate::grid::Grid;

/// Where each 16x16 luma samples are in the other frame.
pub(super) type Guesses = Grid<Offset>;

/// Blocks with so many samples on each side are compared, in copies of all sizes.
const SIZE: usize = 8;

/// How far the first search goes in each direction, in samples of the smallest copy.
const RANGE: i32 = 16;

/// Finds out where the parts of a frame are in another one.
pub(super) fn guess_motion(current: &Pyramid, reference: &Pyramid) -> Guesses {
    let planes = current.planes.iter().zip(&reference.planes);
    let mut guesses: Option<Guesses> = None;
    // The largest copy is as large as the frame, and too large for this.
    for (current, reference) in planes.skip(1).rev() {
        guesses = Some(compare_copies(current, reference, guesses.as_ref()));
    }
    let mut guesses = guesses.expect("there are small copies");
    for (y, x) in guesses.values_mut() {
        (*y, *x) = (2 * *y, 2 * *x);
    }
    guesses
}

/// Finds the motion in a copy, starting with what is known from the one with half of the size.
fn compare_copies(
    current: &SmallPlane,
    reference: &SmallPlane,
    smaller: Option<&Guesses>,
) -> Guesses {
    let (rows, columns) = (current.height.div_ceil(SIZE), current.width.div_ceil(SIZE));
    let mut found = Grid::new(rows, columns, (0, 0));
    for row in 0..rows {
        for column in 0..columns {
            let mut block = Block::new(current, reference, row, column);
            match smaller {
                Some(smaller) => block.start_with(smaller, &found),
                None => block.look_everywhere(),
            }
            found[(row, column)] = block.offset;
        }
    }
    found
}

/// A block, and the best place in the other frame so far.
struct Block<'a> {
    row: usize,
    column: usize,
    samples: [[u8; SIZE]; SIZE],
    reference: &'a SmallPlane,
    offset: Offset,
    cost: u32,
}

impl<'a> Block<'a> {
    fn new(current: &SmallPlane, reference: &'a SmallPlane, row: usize, column: usize) -> Self {
        let mut samples = [[0; SIZE]; SIZE];
        let rows = current.tail((row * SIZE) as i32, (column * SIZE) as i32).chunks(current.stride);
        for (samples, row) in samples.iter_mut().zip(rows) {
            samples.copy_from_slice(&row[..SIZE]);
        }
        let mut block = Block { row, column, samples, reference, offset: (0, 0), cost: u32::MAX };
        block.attempt((0, 0));
        block
    }

    /// Looks at another place, and keeps it if it is better.
    #[inline(always)]
    fn attempt(&mut self, (y, x): Offset) {
        let row = (self.row * SIZE) as i32 + y;
        let column = (self.column * SIZE) as i32 + x;
        // The motion of other blocks can lead too far away.
        if !self.reference.has_square((row, column), SIZE, 0) {
            return;
        }
        let rows = self.reference.tail(row, column).chunks(self.reference.stride);
        // Without a clear difference, things do not move.
        let mut cost = (y.abs() + x.abs()).min(16) as u32;
        for (samples, row) in self.samples.iter().zip(rows) {
            let pairs = samples.iter().zip(&row[..SIZE]);
            cost += pairs.map(|(&a, &b)| u32::from(a.abs_diff(b))).sum::<u32>();
        }
        if cost < self.cost {
            (self.offset, self.cost) = ((y, x), cost);
        }
    }

    fn look_everywhere(&mut self) {
        for y in -RANGE..=RANGE {
            (-RANGE..=RANGE).for_each(|x| self.attempt((y, x)));
        }
    }

    /// Looks around the best place for the blocks nearby: those in the copy with half of the size,
    /// and those that come before in this one.
    fn start_with(&mut self, smaller: &Guesses, found: &Guesses) {
        let columns = smaller.stride();
        let (last_row, last_column) = (smaller.values().len() / columns - 1, columns - 1);
        // The block with the same samples, and the one that is next to it on the same side
        let both = |i: usize, last: usize| {
            [i / 2, if i % 2 > 0 { (i / 2 + 1).min(last) } else { (i / 2).saturating_sub(1) }]
        };
        let (rows, columns) = (both(self.row, last_row), both(self.column, last_column));
        let double = |(y, x)| (2 * y, 2 * x);
        // Not to move has been tried before.
        let mut offsets = [(0, 0); 7];
        for (i, (row, column)) in rows.iter().flat_map(|&r| columns.map(|c| (r, c))).enumerate() {
            offsets[1 + i] = double(smaller[(row, column)]);
        }
        if self.row > 0 {
            offsets[5] = found[(self.row - 1, self.column)];
        }
        if self.column > 0 {
            offsets[6] = found[(self.row, self.column - 1)];
        }
        // Most often, many of them are the same.
        for i in 1..offsets.len() {
            if !offsets[..i].contains(&offsets[i]) {
                self.attempt(offsets[i]);
            }
        }
        for _ in 0..2 {
            let (y, x) = self.offset;
            for y in y - 1..=y + 1 {
                (x - 1..=x + 1).for_each(|x| self.attempt((y, x)));
            }
            if self.offset == (y, x) {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::encode::threads::Threads;

    /// Guesses that lead too far out of the frame are ignored.
    #[test]
    fn motion_has_limits() {
        let mut random = Random::new(1);
        let samples = (0..64 * 64).map(|_| random.below(256) as u16).collect();
        let pyramid = Pyramid::new(&Grid::from_data(64, samples), (64, 64), 8, &Threads::new(1));
        let plane = &pyramid.planes[0];
        for guess in [(120, 0), (-120, 0), (0, 120), (0, -120)] {
            let found = compare_copies(plane, plane, Some(&Grid::new(4, 4, guess)));
            assert!(found.values().all(|&offset| offset == (0, 0)));
        }
    }

    /// Finds the motion of a picture that has moved as a whole.
    #[test]
    fn finds_large_motion() {
        let mut random = Random::new(1);
        let mut picture = Grid::new(640, 640, 0);
        for _ in 0..600 {
            let (y, x) = (random.below(600), random.below(600));
            let (rows, columns) = (y..y + 5 + random.below(35), x..x + 5 + random.below(35));
            picture.fill(rows, columns, random.below(256) as u16);
        }
        let part = |y: i32, x: i32| {
            let rows = (y as usize..y as usize + 320).flat_map(|y| {
                let columns = x as usize..x as usize + 320;
                picture.row(y, columns)
            });
            let samples = Grid::from_data(320, rows.copied().collect());
            Pyramid::new(&samples, (320, 320), 8, &Threads::new(1))
        };
        for (y, x) in [(0, 0), (3, -2), (-40, 26), (90, -100)] {
            let guesses = guess_motion(&part(150, 150), &part(150 - y, 150 - x));
            // Blocks close to the edges can have moved out of the frame, and some have only one color.
            let blocks = (8..12).flat_map(|row| (8..12).map(move |column| (row, column)));
            let is_close = |&place: &(usize, usize)| {
                let guess = guesses[place];
                (guess.0 - y).abs() <= 2 && (guess.1 - x).abs() <= 2
            };
            let count = blocks.filter(is_close).count();
            assert!(count >= 12, "only {count} blocks have moved by {:?}", (y, x));
        }
    }
}
