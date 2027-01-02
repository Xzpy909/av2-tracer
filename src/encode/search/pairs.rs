//! Looks for ways to predict a block of the draft from two frames at once.

use super::inter::{nearest_quarter, Way};
use super::motion::{MotionSearch, SearchedReference, Target};
use super::motion_costs::MotionCosts;
use super::TOO_MUCH;
use crate::block::{MotionMode, Vector};

/// A step up, left, right and down.
const AROUND: [(i32, i32); 4] = [(-1, 0), (0, -1), (0, 1), (1, 0)];

/// The steps to more precise vectors: a half and a quarter of a sample.
const STEPS: [i32; 2] = [4, 2];

/// The search for two vectors with certain references.
pub struct PairSearch<'a> {
    pub search: &'a MotionSearch,
    pub costs: &'a MotionCosts,
    pub block: Target,
    pub references: [&'a SearchedReference<'a>; 2],
    /// The bits for the references.
    pub bits: f32,
    /// The vectors that each reference has for blocks around, and the best new one if it is not
    /// among them.
    pub known: [&'a [Vector]; 2],
    pub new: [Option<Vector>; 2],
    /// The context for the mode.
    pub context: usize,
    /// The highest number that a known vector can have.
    pub last: usize,
}

impl PairSearch<'_> {
    /// Finds the best way with two vectors that do not depend on each other.
    pub fn run(&self) -> Option<Way> {
        let options = |list: usize| self.known[list].iter().copied().chain(self.new[list]);
        let mut best = Way::default();
        for first in options(0) {
            for second in options(1) {
                self.attempt([first, second], &mut best);
            }
        }
        if best.cost >= TOO_MUCH {
            return None;
        }
        for step in STEPS {
            for list in 0..2 {
                let center = best.vectors;
                for (y, x) in AROUND {
                    let mut vectors = center;
                    vectors[list] =
                        nearest_quarter(center[list] + Vector { y: step * y, x: step * x });
                    self.attempt(vectors, &mut best);
                }
            }
        }
        Some(best)
    }

    /// The way that takes the fewest bits, with the first known vectors.
    pub fn expected(&self) -> Option<Way> {
        let mut way = Way::default();
        self.attempt([self.known[0][0], self.known[1][0]], &mut way);
        (way.cost < TOO_MUCH).then_some(way)
    }

    /// Finds the best way with one difference to the known vectors for both. `start` has vectors
    /// that are good without this.
    pub fn run_joint(&self, start: &Way) -> Option<Way> {
        let base = base_of(self.references);
        let mut best = Way::default();
        for index in 0..=self.last {
            let known = [0, 1].map(|list| self.known[list].get(index));
            let [Some(&first), Some(&second)] = known else { break };
            let known = [first, second];
            for vector in [Some(start.vectors[base]), self.new[base]].into_iter().flatten() {
                self.attempt_joint(known, index, vector, &mut best);
            }
            if best.cost >= TOO_MUCH {
                continue;
            }
            for step in STEPS {
                let center = best.vectors[base];
                for (y, x) in AROUND {
                    let vector = center + Vector { y: step * y, x: step * x };
                    self.attempt_joint(known, index, vector, &mut best);
                }
            }
        }
        (best.cost < TOO_MUCH).then_some(best)
    }

    /// Tries two vectors, and keeps them if they are better than the best way so far.
    fn attempt(&self, vectors: [Vector; 2], best: &mut Way) {
        let is_new = [0, 1].map(|list| !self.known[list].contains(&vectors[list]));
        let mode = match is_new {
            [false, false] => MotionMode::NearNear,
            [false, true] => MotionMode::NearNew,
            [true, false] => MotionMode::NewNear,
            [true, true] => MotionMode::NewNew,
        };
        let bits = [0, 1].map(|list| self.bits_of_vector(list, vectors[list]));
        self.compare(vectors, is_new, self.bits_of_mode(mode) + bits[0] + bits[1], best);
    }

    /// The same for one difference to the known vectors with a certain number. The vector to the
    /// reference that is further away should be near `vector`, and the other one follows from it.
    fn attempt_joint(&self, known: [Vector; 2], index: usize, vector: Vector, best: &mut Way) {
        let base = base_of(self.references);
        let difference = nearest_quarter(vector + -known[base]);
        if difference == Vector::default() {
            return;
        }
        let ends = self.references;
        let mut vectors = known;
        vectors[base] = known[base] + difference;
        vectors[1 - base] = known[1 - base] + ends[1 - base].derive(difference, ends[base]);
        let bits = self.bits_of_mode(MotionMode::Joint)
            + self.costs.of_candidate(self.context, index, self.last)
            + self.costs.vectors.bits(difference);
        self.compare(vectors, [true, false], bits, best);
    }

    fn compare(&self, vectors: [Vector; 2], is_new: [bool; 2], bits: f32, best: &mut Way) {
        if bits >= best.cost {
            return;
        }
        let source = |list: usize| (self.references[list].samples, nearest_quarter(vectors[list]));
        let cost = self.search.cost_of_pair([source(0), source(1)], self.block);
        let cost = bits + cost.unwrap_or(TOO_MUCH);
        if cost < best.cost {
            let references = self.references.map(|end| end.number);
            *best = Way { references, vectors, is_new, bits, cost };
        }
    }

    /// The bits for the references and the mode.
    fn bits_of_mode(&self, mode: MotionMode) -> f32 {
        let is_uneven = self.references[0].distance != -self.references[1].distance;
        self.bits + self.costs.of_pair_mode(self.context, mode, is_uneven)
    }

    /// The bits for one of the vectors, which can be known or new.
    fn bits_of_vector(&self, list: usize, vector: Vector) -> f32 {
        let known = self.known[list];
        match known.iter().position(|&other| other == vector) {
            Some(index) => self.costs.of_candidate(self.context, index, self.last),
            None => self.costs.vectors.lowest(known, vector),
        }
    }
}

/// Which of two references gets the difference if there is only one. This is the one further away.
pub fn base_of(references: [&SearchedReference; 2]) -> usize {
    usize::from(references[0].distance.abs() < references[1].distance.abs())
}
