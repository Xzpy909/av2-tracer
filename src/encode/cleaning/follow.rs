//! Finds out exactly where the parts of a frame are in another one, so that both can be mixed.
//!
//! With noise, some places nearby always look a bit more similar by chance, most of all to small
//! blocks. A mix with these would blur the frame. So the blocks are large at first, and they are
//! only split where their parts clearly move in other ways.

use super::places::{refine, MovedBlock};
use super::{count_blocks, squared_error, Mover, SIZE};
use crate::block::Vector;
use crate::encode::copies::Offset;
use crate::encode::frame::Original;
use crate::encode::motion::{guess_motion, Guesses};
use crate::grid::Grid;

/// The largest blocks have so many of the smallest ones on each side.
const LARGEST: usize = 4;

/// If the mean squared difference between samples with 8 bits is not above this, a block is not
/// split. There would not be much to gain, but something to lose.
const ENOUGH: f32 = 2.0;

/// The parts of a block get their own motion if this makes the error so many times as large.
const SPLIT: f32 = 0.8;

/// A search for the parts of a frame in another one.
struct Search<'a> {
    original: &'a Original,
    other: &'a Original,
    /// Roughly how the parts have moved.
    guesses: Guesses,
    /// See `Cleaning`.
    rings: &'static [i32],
    mover: Mover,
    found: Grid<Vector>,
}

/// Finds the motion of all blocks of a frame to another one.
pub(super) fn follow(original: &Original, other: &Original, rings: &'static [i32]) -> Grid<Vector> {
    let (rows, columns) = count_blocks(&original.picture);
    let mut search = Search {
        original,
        other,
        guesses: guess_motion(&original.luma, &other.luma),
        rings,
        mover: Mover::default(),
        found: Grid::new(rows, columns, Vector::default()),
    };
    for row in (0..rows).step_by(LARGEST) {
        for column in (0..columns).step_by(LARGEST) {
            search.find((row, column), LARGEST, None);
        }
    }
    search.found
}

impl Search<'_> {
    /// Finds the motion of a block, which has `count` of the smallest ones on each side. It can be
    /// part of a larger one with a known motion. Gives the squared error.
    fn find(&mut self, place: (usize, usize), count: usize, whole: Option<Vector>) -> f32 {
        let start = self.find_start(place, count, whole);
        let (rings, mut error) = (self.rings, f32::INFINITY);
        let best = refine([start, whole.unwrap_or(start)], rings, |vector| {
            let new = self.error(place, count, vector);
            error = error.min(new);
            new
        });
        let (row, column) = place;
        let unit = (1u32 << (2 * (self.original.picture.bit_depth - 8))) as f32;
        if count > 1 && error > ENOUGH * unit * ((count * SIZE).pow(2)) as f32 {
            let half = count / 2;
            let parts: f32 = [(0, 0), (0, half), (half, 0), (half, half)]
                .map(|(y, x)| self.find((row + y, column + x), half, Some(best)))
                .iter()
                .sum();
            if parts < SPLIT * error {
                return parts;
            }
        }
        self.found.fill(row..row + count, column..column + count, best);
        error
    }

    /// Finds the best place of a block by whole samples.
    fn find_start(
        &self,
        (row, column): (usize, usize),
        count: usize,
        whole: Option<Vector>,
    ) -> Vector {
        let guesses = &self.guesses;
        let (last_row, last_column) =
            (guesses.values().len() / guesses.stride() - 1, guesses.stride() - 1);
        // The guess for a single small block is often wrong, so it also gets those next to it.
        let more = usize::from(count == 1);
        let rows = row.saturating_sub(more)..row + count + more;
        let columns = column.saturating_sub(more)..column + count + more;
        let around = rows.flat_map(|row| columns.clone().map(move |column| (row, column)));
        let around =
            around.map(|(row, column)| guesses[(row.min(last_row), column.min(last_column))]);
        let nearest = |vector: Vector| -> Offset { ((vector.y + 4) >> 3, (vector.x + 4) >> 3) };
        let block = MovedBlock {
            place: ((row * SIZE) as i32, (column * SIZE) as i32),
            size: count * SIZE,
            current: &self.original.luma.planes[0],
            other: &self.other.luma.planes[0],
        };
        let (y, x) = block.find(whole.map(nearest).into_iter().chain(around));
        Vector { y: 8 * y, x: 8 * x }
    }

    /// The squared error of a block that moves like this.
    fn error(&mut self, (row, column): (usize, usize), count: usize, vector: Vector) -> f32 {
        let (place, size) = ((row * SIZE, column * SIZE), (count * SIZE, count * SIZE));
        let (other, stride) = self.mover.take(&self.other.picture, 0, place, size, vector);
        let samples = &self.original.picture.planes[0];
        let samples = (samples.tail(place.0, place.1), samples.stride());
        // The filters between samples also remove some noise, so the error is smaller there even if
        // nothing fits better.
        squared_error(samples, (other, stride), size) * 2.0 / (1.0 + Mover::noise_left(vector))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, rectangles, Random};

    const SIDE: usize = 192;

    /// Adds noise to a picture, which is different each time.
    fn with_noise(picture: &Grid<u16>, random: &mut Random) -> Original {
        let mut picture = picture.clone();
        for sample in picture.values_mut() {
            *sample = 20 + *sample / 2 + random.below(9) as u16;
        }
        part(&picture, 0, 0, SIDE)
    }

    /// All blocks that are inside of the frame.
    fn blocks() -> impl Iterator<Item = (usize, usize)> {
        (0..SIDE / SIZE).flat_map(|row| (0..SIDE / SIZE).map(move |column| (row, column)))
    }

    /// Nothing moves, but each frame has its own noise.
    #[test]
    fn noise_does_not_move_things() {
        let mut random = Random::new(1);
        let picture = rectangles(SIDE, &mut random);
        let [frame, other] = [0; 2].map(|_| with_noise(&picture, &mut random));
        let found = follow(&frame, &other, &[4, 1]);
        let moving = blocks().filter(|&place| found[place] != Vector::default()).count();
        assert!(moving < blocks().count() / 20, "{moving} blocks move");
    }

    /// A part of the picture moves, and everything else stays in its place.
    #[test]
    fn parts_can_move_on_their_own() {
        let mut random = Random::new(2);
        let [picture, thing] = [0; 2].map(|_| rectangles(SIDE, &mut random));
        // This covers only parts of the largest blocks.
        let (rows, columns) = (48..112, 80..144);
        let [frame, other] = [(0, 0), (5, 11)].map(|(y, x)| {
            let mut picture = picture.clone();
            for row in rows.clone() {
                let columns = columns.start + x..columns.end + x;
                let samples = thing.row(row, 0..columns.len());
                picture.row_mut(row + y, columns).copy_from_slice(samples);
            }
            with_noise(&picture, &mut random)
        });
        let found = follow(&frame, &other, &[4, 1]);
        let is_part = |(row, column): (usize, usize)| {
            rows.contains(&(row * SIZE)) && columns.contains(&(column * SIZE))
        };
        // Noise can move the best place by a fraction of a sample.
        let count = |(y, x): (i32, i32), part: bool| {
            let is_close =
                |vector: Vector| (vector.y - 8 * y).abs().max((vector.x - 8 * x).abs()) < 4;
            blocks().filter(|&place| is_part(place) == part && is_close(found[place])).count()
        };
        let moved = count((5, 11), true);
        assert!(moved > 13, "only {moved} of 16 blocks move");
        // In the other frame, some of the blocks around it are hidden.
        let still = count((0, 0), false);
        assert!(still > 105, "only {still} of 128 blocks stay in their place");
    }
}
