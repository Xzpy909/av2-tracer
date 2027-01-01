//! Finds out how much later frames depend on each part of a frame.
//!
//! Detail that is lost in a frame is also missing in all frames that are predicted from it, unless
//! they get it with new bits. So bits for things that stay the same for a while bring more than
//! those for things that are only seen once.

use super::copies::Offset;
use super::group::{steps, Step, BASE_LEVEL};
use super::logarithm::{exp2, log2};
use super::motion::guess_motion;
use super::pyramid::{Pyramid, SmallPlane};
use super::threads::Threads;
use crate::grid::Grid;

/// How much each 16x16 luma samples of a frame count. This is 1 if no other frame depends on them.
pub(super) type Importance = Grid<f32>;

/// Blocks with so many luma samples on each side are compared.
pub(super) const SIZE: usize = 16;

/// A frame of a group, and the closest ones before and after it that are encoded earlier. These are
/// all indices, where 0 stands for the frame before the group.
#[derive(Clone, Copy)]
struct Position {
    index: usize,
    others: [Option<usize>; 2],
}

/// How a block depends on the two other frames.
#[derive(Clone, Copy, Default)]
struct Dependence {
    offsets: [Offset; 2],
    /// Which part of the lost detail of each frame is also missing in the block.
    shares: [f32; 2],
}

/// How the frames of a group depend on each other.
pub(super) struct Comparison {
    /// The number of blocks in a column and in a row.
    size: (usize, usize),
    /// All frames after the one before the group, in the order in which they are encoded.
    frames: Vec<(Position, Grid<Dependence>)>,
}

impl Comparison {
    /// Compares the frames of a group. The first one is that before the group. `step` is the size
    /// of the steps between levels, in samples with 8 bits.
    pub fn new(frames: &[&Pyramid], step: f32, threads: &Threads) -> Self {
        let plane = &frames[0].planes[0];
        let positions = positions(frames.len() - 1);
        Comparison {
            size: (plane.height.div_ceil(SIZE), plane.width.div_ceil(SIZE)),
            frames: threads.in_parallel(positions, |position| {
                let others = position.others.map(|other| Some(frames[other?]));
                (position, compare(frames[position.index], others, step))
            }),
        }
    }

    /// Finds out how important the parts of the frames are. The first ones are those of the frame
    /// before the group. `goes_on` tells whether more frames come after the group that can be
    /// predicted from it.
    pub fn importance(&self, goes_on: bool) -> Vec<Importance> {
        let (rows, columns) = self.size;
        let mut importance = vec![Grid::new(rows, columns, 1.0); self.frames.len() + 1];
        // Frames that are encoded late depend on earlier ones.
        for (i, (position, blocks)) in self.frames.iter().enumerate().rev() {
            let mut own = std::mem::take(&mut importance[position.index]);
            if i == 0 && goes_on {
                look_ahead(&mut own, &importance[0], blocks);
            }
            for place in (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column))) {
                let block = &blocks[place];
                for (list, other) in position.others.iter().enumerate() {
                    let amount = own[place] * block.shares[list];
                    if let (Some(other), true) = (other, amount > 0.0) {
                        spread(&mut importance[*other], place, block.offsets[list], amount);
                    }
                }
            }
            importance[position.index] = own;
        }
        importance
    }
}

/// The frames of a group in the order in which they are encoded.
fn positions(count: usize) -> Vec<Position> {
    let mut encoded = vec![0];
    let mut positions = Vec::new();
    for step in steps(count) {
        if let Step::Encode { index, .. } = step {
            let index = index + 1;
            let before = encoded.iter().copied().filter(|&other| other < index).max();
            let after = encoded.iter().copied().filter(|&other| other > index).min();
            positions.push(Position { index, others: [before, after] });
            encoded.push(index);
        }
    }
    positions
}

/// Adds what the next group will take from the last frame of a group. It is not known yet, but it
/// will be similar. `own` is the importance of the frame for its group, and `first` that of the
/// frame before the group.
fn look_ahead(own: &mut Importance, first: &Importance, blocks: &Grid<Dependence>) {
    let places = own.values_mut().zip(first.values()).zip(blocks.values());
    for ((own, first), block) in places {
        *own += (first - 1.0) + block.shares[0] * *own;
    }
}

/// Adds an amount to the blocks that a moved one covers.
fn spread(output: &mut Importance, (row, column): (usize, usize), offset: Offset, amount: f32) {
    let split = |place: usize, offset: i32, count: usize| {
        let place = (place * SIZE) as i32 + offset;
        let first = place.div_euclid(SIZE as i32);
        let part = place.rem_euclid(SIZE as i32) as f32 / SIZE as f32;
        [(first, 1.0 - part), (first + 1, part)]
            .map(|(i, part)| (i.clamp(0, count as i32 - 1) as usize, part))
    };
    let columns = output.stride();
    let rows = output.values().len() / columns;
    for (row, height) in split(row, offset.0, rows) {
        for (column, width) in split(column, offset.1, columns) {
            output[(row, column)] += amount * height * width;
        }
    }
}

/// Finds out how the blocks of a frame depend on one or two others.
fn compare(frame: &Pyramid, others: [Option<&Pyramid>; 2], step: f32) -> Grid<Dependence> {
    let plane = &frame.planes[0];
    let guesses = others.map(|other| Some(guess_motion(frame, other?)));
    let planes = others.map(|other| Some(&other?.planes[0]));
    let (rows, columns) = (plane.height.div_ceil(SIZE), plane.width.div_ceil(SIZE));
    let mut output = Grid::new(rows, columns, Dependence::default());
    for (row, column) in (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column))) {
        let block = Block::new(plane, (row, column));
        let mut offsets = [(0, 0); 2];
        let mut costs = [u32::MAX; 2];
        for list in 0..2 {
            if let (Some(plane), Some(guesses)) = (planes[list], &guesses[list]) {
                (offsets[list], costs[list]) = block.find(plane, guesses[(row, column)]);
            }
        }
        let mut best = costs[0].min(costs[1]);
        let mut parts = if costs[0] <= costs[1] { [1.0, 0.0] } else { [0.0, 1.0] };
        if let [Some(before), Some(after)] = planes {
            let cost = block.compare_with_average([before, after], offsets);
            if cost < best {
                // The average has less of what is wrong in each of them.
                (best, parts) = (cost, [0.25; 2]);
            }
        }
        // Small differences are lost with the other small details, so everything stays as it is in
        // the other frame. Larger ones are replaced.
        let error = 1.25 * best as f32 / (SIZE * SIZE) as f32;
        let share = 1.0 / (1.0 + (error / (0.25 * step)).powi(2));
        output[(row, column)] = Dependence { offsets, shares: parts.map(|part| part * share) };
    }
    output
}

type Samples = [[u8; SIZE]; SIZE];

/// The samples of a block.
struct Block {
    /// The first row and column.
    place: (i32, i32),
    samples: Samples,
}

impl Block {
    /// Takes the block at a place in units of its size.
    fn new(plane: &SmallPlane, (row, column): (usize, usize)) -> Self {
        let place = ((row * SIZE) as i32, (column * SIZE) as i32);
        Block { place, samples: load(plane, place) }
    }

    /// Finds out where the block is in another frame, and how large the differences are. These
    /// include a bit for the motion.
    fn find(&self, other: &SmallPlane, guess: Offset) -> (Offset, u32) {
        const MAX_STEPS: usize = 8;
        let mut best = ((0, 0), self.cost(other, (0, 0)));
        let mut attempt = |offset: Offset| {
            let cost = self.cost(other, offset);
            if cost < best.1 {
                best = (offset, cost);
            }
            best.0
        };
        let mut center = attempt(guess);
        for _ in 0..MAX_STEPS {
            let (y, x) = center;
            let around = [(y - 1, x), (y, x - 1), (y, x + 1), (y + 1, x)];
            let next = around.into_iter().fold(center, |_, offset| attempt(offset));
            if next == center {
                break;
            }
            center = next;
        }
        best
    }

    fn cost(&self, other: &SmallPlane, (y, x): Offset) -> u32 {
        let place = (self.place.0 + y, self.place.1 + x);
        if !other.has_square(place, SIZE, 0) {
            return u32::MAX;
        }
        let bits = |distance: i32| 1 + 2 * (distance.unsigned_abs() + 1).ilog2();
        difference(&self.samples, &load(other, place)) + 2 * (bits(y) + bits(x))
    }

    /// The differences to the average of the places in two other frames.
    fn compare_with_average(&self, others: [&SmallPlane; 2], offsets: [Offset; 2]) -> u32 {
        let [first, second] = [0, 1].map(|list| {
            let (y, x) = offsets[list];
            load(others[list], (self.place.0 + y, self.place.1 + x))
        });
        let average = |a: u8, b: u8| ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
        let mut mixed = first;
        for (mixed, second) in mixed.iter_mut().zip(&second) {
            mixed.iter_mut().zip(second).for_each(|(a, &b)| *a = average(*a, b));
        }
        difference(&self.samples, &mixed)
    }
}

fn load(plane: &SmallPlane, (row, column): (i32, i32)) -> Samples {
    let mut samples = [[0; SIZE]; SIZE];
    let rows = plane.tail(row, column).chunks(plane.stride);
    samples.iter_mut().zip(rows).for_each(|(samples, row)| samples.copy_from_slice(&row[..SIZE]));
    samples
}

/// The sum of the absolute differences.
fn difference(a: &Samples, b: &Samples) -> u32 {
    let row = |(a, b): (&[u8; SIZE], &[u8; SIZE])| {
        a.iter().zip(b).map(|(&a, &b)| u32::from(a.abs_diff(b))).sum::<u32>()
    };
    a.iter().zip(b).map(row).sum()
}

/// How much errors matter in each block of a frame, given how important the blocks are. `level` is
/// that of the frame in its group.
pub(super) fn weights(importance: &Importance, level: usize) -> Grid<f32> {
    /// Parts that are twice as important get smaller errors, but not half of them. This is the
    /// power for the importance of a block itself, and the same for the average of the frame,
    /// because differences inside of a frame bring less than those between frames.
    const POWER: f32 = 0.4;
    // Many more groups can depend on the last frame of a group than only the next one. And everything
    // up to the next key frame depends on the first one.
    let share = match level {
        0 => 1.4,
        BASE_LEVEL => 0.9,
        _ => 0.87,
    };
    let logarithms: f32 = importance.values().map(|&value| log2(value)).sum();
    let average = logarithms / importance.values().len() as f32;
    importance.map(|&value| (share * exp2(POWER * (log2(value) + average))).max(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    /// The left half of a video stays the same, and the right half always shows something else.
    #[test]
    fn parts_that_stay_the_same_matter() {
        let mut random = Random::new(1);
        let mut picture = Grid::new(128, 128, 0);
        for _ in 0..200 {
            let (y, x) = (random.below(120), random.below(120));
            picture.fill(y..y + 8, x..x + 8, random.below(256) as u16);
        }
        let frames: Vec<Pyramid> = (0..9)
            .map(|_| {
                for row in 0..128 {
                    for sample in picture.row_mut(row, 64..128) {
                        *sample = random.below(256) as u16;
                    }
                }
                Pyramid::new(&picture, (128, 128), 8, &Threads::new(1))
            })
            .collect();
        let frames: Vec<&Pyramid> = frames.iter().collect();
        let comparison = Comparison::new(&frames, 10.0, &Threads::new(2));
        let importance = comparison.importance(false);
        assert_eq!(importance.len(), frames.len());
        // All 8 frames after the first one depend on it, but many also on others.
        let (left, right) = (importance[0][(3, 1)], importance[0][(3, 6)]);
        assert!(left > 4.0 && right < 1.1, "{left} and {right}");
        // Nothing depends on the frames that are encoded last.
        assert!(importance[1].values().all(|&value| value == 1.0));
        // The last frame of the group matters more if there is another group.
        assert!(comparison.importance(true)[8][(3, 1)] > importance[8][(3, 1)] + 3.0);

        let weights = weights(&importance[0], 0);
        assert!(weights[(3, 1)] > 1.6 * weights[(3, 6)] && weights[(3, 6)] > 1.0);
    }

    #[test]
    fn amounts_are_spread() {
        for offset in [(0, 0), (5, -9), (-40, 100)] {
            let mut output = Grid::new(4, 5, 1.0);
            spread(&mut output, (1, 2), offset, 3.0);
            assert!((output.values().sum::<f32>() - 23.0).abs() < 1e-3);
        }
        let mut output = Grid::new(4, 5, 0.0);
        spread(&mut output, (1, 2), (8, -4), 1.0);
        assert_eq!(output.row(1, 0..5), [0.0, 0.125, 0.375, 0.0, 0.0]);
        assert_eq!(output.row(2, 0..5), [0.0, 0.125, 0.375, 0.0, 0.0]);
    }
}
