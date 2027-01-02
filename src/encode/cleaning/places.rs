//! Finds the best place of a block in another frame, at first by whole samples, and then between
//! them.

use crate::block::Vector;
use crate::encode::copies::Offset;
use crate::encode::pyramid::SmallPlane;
use crate::simd::{dispatch, Bytes, Ints, Simd};

/// The largest number of steps with whole samples.
const MAX_STEPS: usize = 24;

/// How many different places a search can start with. Many of them are often the same.
const MOST_STARTS: usize = 12;

/// What a longer offset costs, for twice the length in one of the directions.
const LENGTH_PRICE: u32 = 16;

/// A block in a frame, and another frame where it could be.
pub(super) struct MovedBlock<'a> {
    /// The row and the column of the first sample.
    pub place: (i32, i32),
    /// How many samples it has on each side.
    pub size: usize,
    pub current: &'a SmallPlane,
    pub other: &'a SmallPlane,
}

/// The samples of a plane from some place on, and the distance between its rows.
type Samples<'a> = (&'a [u8], usize);

impl<'a> MovedBlock<'a> {
    /// Finds the best place. The search starts with some of them, and with the one where the block
    /// is itself. Then it goes step by step to better ones nearby.
    pub fn find(&self, starts: impl Iterator<Item = Offset>) -> Offset {
        let mut best = (self.cost((0, 0)), (0, 0));
        let mut known = vec![(0, 0)];
        for start in starts {
            if known.len() < MOST_STARTS && !known.contains(&start) {
                known.push(start);
                let cost = self.cost(start);
                if cost < best.0 {
                    best = (cost, start);
                }
            }
        }
        for _ in 0..MAX_STEPS {
            let (cost, (y, x)) = best;
            for offset in [(y - 1, x), (y, x - 1), (y, x + 1), (y + 1, x)] {
                let new = self.cost(offset);
                if new < best.0 {
                    best = (new, offset);
                }
            }
            if best.0 == cost {
                break;
            }
        }
        best.1
    }

    /// What a place costs. It can be too far out of the frame.
    fn cost(&self, (y, x): Offset) -> u32 {
        let place = (self.place.0 + y, self.place.1 + x);
        if !self.other.has_block(place, (self.size, self.size), 0) {
            return u32::MAX;
        }
        let length = |distance: i32| LENGTH_PRICE * (distance.unsigned_abs() + 1).ilog2();
        let samples = self.samples(self.current, self.place);
        compare(samples, self.samples(self.other, place), self.size) + length(y) + length(x)
    }

    fn samples(&self, plane: &'a SmallPlane, (row, column): (i32, i32)) -> Samples<'a> {
        (plane.tail(row, column), plane.stride)
    }
}

/// Looks for a better vector than two others. For each of the `rings`, it tries the places at this
/// distance from the best one so far: above, below, to the left and to the right. Then it guesses
/// where the best one is. `price` gives the cost of a vector.
pub(super) fn refine(
    [start, guess]: [Vector; 2],
    rings: &[i32],
    price: impl FnMut(Vector) -> f32,
) -> Vector {
    let mut search = Refinement { best: (f32::INFINITY, start), price };
    search.attempt(start);
    if guess != start {
        search.attempt(guess);
    }
    for &ring in rings {
        let (cost, center) = search.best;
        let costs = [(ring, 0), (0, ring)]
            .map(|(y, x)| [-1, 1].map(|i| search.attempt(center + Vector { y: i * y, x: i * x })));
        let guess = center + guess_rest(cost, ring, costs);
        if guess != search.best.1 {
            search.attempt(guess);
        }
    }
    search.best.1
}

/// Guesses how far the best vector is from one, given the cost of that one and the costs of those
/// above, below, to the left and to the right, which have a certain distance from it. In both
/// directions, the cost should grow evenly with the distance from the best place.
fn guess_rest(cost: f32, distance: i32, costs: [[f32; 2]; 2]) -> Vector {
    let distance = distance as f32;
    let [y, x] = costs.map(|[before, after]| {
        let growth = before.max(after) - cost;
        let rest = if before == after {
            0.0
        } else if growth > 0.0 {
            (distance * (before - after) / (2.0 * growth)).clamp(-1.5 * distance, 1.5 * distance)
        } else if before < after {
            -distance
        } else {
            distance
        };
        rest.round() as i32
    });
    Vector { y, x }
}

/// The best vector so far, with its cost.
struct Refinement<F> {
    best: (f32, Vector),
    price: F,
}

impl<F: FnMut(Vector) -> f32> Refinement<F> {
    /// Tries a vector, and keeps it if it is better.
    fn attempt(&mut self, vector: Vector) -> f32 {
        let cost = (self.price)(vector);
        if cost < self.best.0 {
            self.best = (cost, vector);
        }
        cost
    }
}

dispatch! {
    /// Adds up the absolute differences between two blocks. They have 16, 32 or 64 samples on each
    /// side.
    fn compare(a: Samples, b: Samples, size: usize) -> u32 = compare_with;
}

#[inline(always)]
fn compare_with(simd: impl Simd, a: Samples, b: Samples, size: usize) -> u32 {
    #[inline(always)]
    fn add_up<const WIDTH: usize>(simd: impl Simd, a: Samples, b: Samples, size: usize) -> u32 {
        let mut sums = simd.ints(0);
        for y in (0..size).step_by(32 / WIDTH) {
            for x in (0..size).step_by(WIDTH) {
                let own = simd.load_rows::<WIDTH>(&a.0[y * a.1 + x..], a.1);
                let other = simd.load_rows::<WIDTH>(&b.0[y * b.1 + x..], b.1);
                sums = sums + own.differences(other);
            }
        }
        sums.sum() as u32
    }
    match size {
        16 => add_up::<16>(simd, a, b, size),
        _ => add_up::<32>(simd, a, b, size),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, rectangles, Random};

    /// A part of a picture that has moved far is found with a start nearby.
    #[test]
    fn steps_lead_to_the_best_place() {
        let picture = rectangles(256, &mut Random::new(1));
        let [frame, other] = [(64, 64), (41, 77)].map(|(y, x)| part(&picture, y, x, 128));
        for size in [16, 32, 64] {
            let [current, other] = [&frame, &other].map(|frame| &frame.luma.planes[0]);
            let block = MovedBlock { place: (32, 48), size, current, other };
            assert_eq!(block.find([(20, -11)].into_iter()), (23, -13), "{size}");
        }
    }

    #[test]
    fn vectors_get_better() {
        // The cost is that of the distance to a place, squared.
        let best = Vector { y: 13, x: -6 };
        let price = |vector: Vector| {
            let rest = vector + -best;
            (rest.y.pow(2) + 3 * rest.x.pow(2)) as f32
        };
        let starts = [Vector { y: 8, x: -8 }, Vector { y: 16, x: 0 }];
        let found = refine(starts, &[4, 1], price);
        assert!(price(found) <= 4.0, "{found:?}");
    }
}
