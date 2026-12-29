//! What the choices for the motion of a block cost, for the current probabilities.

use super::costs::costs;
use crate::block::{MotionMode, Vector};
use crate::cdf::{Cdfs, VectorCdfs};

/// What the differences between vectors cost. They have a precision of a quarter of a sample.
pub struct VectorCosts {
    /// By the sum of both parts of the difference, if it is not large.
    sums: [f32; 256],
    /// By the base two logarithm of the sum. This does not know its lower bits.
    classes: [f32; 18],
    /// Whether the smaller part is more than 0, and more than 1.
    smaller: [[f32; 2]; 2],
    /// Whether the smaller part is the one down, by class.
    is_y_smaller: [[f32; 2]; 4],
}

impl VectorCosts {
    pub fn new(cdfs: &VectorCdfs) -> Self {
        let sets: [f32; 2] = costs(&cdfs.joint_shell_set);
        let low: [f32; 8] = costs(&cdfs.joint_shell5_class0);
        let high: [f32; 8] = costs(&cdfs.joint_shell5_class1);
        let class = |class: usize| match class.checked_sub(8) {
            None => sets[0] + low[class],
            Some(rest) => sets[1] + high[rest.min(7)],
        };
        let offsets: [[f32; 2]; 2] = [0, 1].map(|class| costs(&cdfs.shell_offset_low_class[class]));
        let third: [f32; 2] = costs(&cdfs.shell_offset_class2);
        let digits: [[f32; 2]; 16] =
            std::array::from_fn(|i| costs(&cdfs.shell_offset_other_class[i]));
        let mut sums = [0.0; 256];
        for (sum, bits) in sums.iter_mut().enumerate() {
            let number = sum.max(1).ilog2() as usize;
            *bits = match sum {
                0..=3 => class(sum / 2) + offsets[sum / 2][sum % 2],
                4 => class(2) + third[0],
                // One bit says that it is not larger, unless it is the largest one.
                5..=7 => class(2) + third[1] + (sum - 4).min(2) as f32,
                _ => (0..number).fold(class(number), |bits, i| bits + digits[i][sum >> i & 1]),
            };
        }
        VectorCosts {
            sums,
            classes: std::array::from_fn(|number| {
                let digits = digits.iter().take(number).map(|costs| (costs[0] + costs[1]) / 2.0);
                class(number) + digits.sum::<f32>()
            }),
            smaller: [0, 1].map(|i| costs(&cdfs.col_mv_greater[i])),
            is_y_smaller: std::array::from_fn(|class| costs(&cdfs.col_mv_index[class])),
        }
    }

    /// The bits for a difference between two vectors.
    #[inline]
    pub fn bits(&self, difference: Vector) -> f32 {
        let (y, x) = (difference.y.unsigned_abs() / 2, difference.x.unsigned_abs() / 2);
        let sum = y + x;
        let class = sum.max(1).ilog2() as usize;
        let mut bits = match self.sums.get(sum as usize) {
            Some(bits) => *bits,
            None => self.classes[class.min(17)],
        };
        let (smaller, half) = (y.min(x), sum / 2);
        if half > 0 {
            bits += self.smaller[0][usize::from(smaller > 0)];
        }
        if half > 1 && smaller > 0 {
            bits += self.smaller[1][usize::from(smaller > 1)];
        }
        if half > 2 && smaller > 1 {
            // All numbers up to this one have the same length, except for one bit.
            bits += (half - 1).ilog2() as f32 + 0.5;
        }
        if 2 * smaller != sum {
            bits += self.is_y_smaller[class.min(3)][usize::from(y < x)];
        }
        // The signs
        bits + f32::from(u8::from(y > 0) + u8::from(x > 0))
    }

    /// The bits for the difference between a vector and one of those that are known.
    pub fn lowest(&self, known: &[Vector], vector: Vector) -> f32 {
        let bits = known.iter().map(|&other| self.bits(vector + -other));
        bits.fold(f32::INFINITY, f32::min)
    }
}

/// How the motion of a block is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// It is the same as that of another block, by the number in the list of candidates.
    Near(usize),
    /// It is written as the difference to a candidate.
    New(usize),
}

/// What the choices for the motion of a block cost.
pub struct MotionCosts {
    pub vectors: VectorCosts,
    /// Whether a block comes from other frames, by the number of blocks around that do not.
    pub is_inter: [[f32; 2]; 4],
    /// Whether it comes from two of them.
    pub is_pair: [[f32; 2]; 5],
    /// Whether a reference is used, and not one of those after it. The first index says if blocks
    /// around use these more often, and the second one is the number of the reference.
    references: [[[f32; 2]; 6]; 3],
    /// The same for the first and for the second one of two references. For the second one, it
    /// matters whether it is on the other side of the frame.
    first: [[[f32; 2]; 6]; 3],
    second: [[[[f32; 2]; 6]; 2]; 3],
    modes: [[f32; 3]; 5],
    /// Whether both vectors have one difference together, by whether the distances are different.
    is_joint: [[f32; 2]; 2],
    pair_modes: [[f32; 5]; 5],
    /// That the difference for the second vector follows from that for the first as usual.
    usual_scale: f32,
    /// Whether it is a later candidate.
    later: [[[f32; 2]; 5]; 3],
    /// By the number of blocks around without coefficients.
    pub skip: [[f32; 2]; 3],
}

impl MotionCosts {
    pub fn new(cdfs: &Cdfs) -> Self {
        let modes = &cdfs.modes;
        MotionCosts {
            vectors: VectorCosts::new(&cdfs.vectors),
            is_inter: std::array::from_fn(|context| costs(&modes.is_inter[context])),
            is_pair: std::array::from_fn(|context| costs(&modes.comp_mode[context])),
            references: std::array::from_fn(|context| {
                std::array::from_fn(|number| costs(&modes.single_ref[context][number]))
            }),
            first: std::array::from_fn(|context| {
                std::array::from_fn(|number| costs(&modes.comp_ref0[context][number]))
            }),
            second: std::array::from_fn(|context| {
                std::array::from_fn(|side| {
                    std::array::from_fn(|number| costs(&modes.comp_ref1[context][side][number]))
                })
            }),
            modes: std::array::from_fn(|context| costs(&modes.single_mode[context])),
            is_joint: std::array::from_fn(|context| costs(&modes.is_joint[context])),
            pair_modes: std::array::from_fn(|context| {
                costs(&modes.compound_mode_non_joint[context])
            }),
            usual_scale: costs::<6, 5>(&modes.jmvd_scale_mode)[0],
            later: std::array::from_fn(|step| {
                std::array::from_fn(|context| costs(&modes.drl_mode[step][context]))
            }),
            skip: std::array::from_fn(|context| costs(&modes.skip[context])),
        }
    }

    /// The bits for a reference out of `count`.
    pub fn of_reference(&self, popularity: &Popularity, number: usize, count: usize) -> f32 {
        let last = number.min(count.saturating_sub(2));
        (0..=last).map(|i| self.references[popularity.0[i]][i][usize::from(i == number)]).sum()
    }

    /// The bits for two references out of `count`. The first one has the lower number, which is not
    /// above two. `is_across` tells whether others are on the other side of the frame.
    pub fn of_references(
        &self,
        popularity: &Popularity,
        [first, second]: [usize; 2],
        count: usize,
        is_across: impl Fn(usize) -> bool,
    ) -> f32 {
        debug_assert!(first < second && second < count && first <= 2);
        let has_choice = |&i: &usize| i < 2 && i + 2 < count;
        let bits: f32 = (0..=first)
            .filter(has_choice)
            .map(|i| self.first[popularity.0[i]][i][usize::from(i == first)])
            .sum();
        let others = first + 1..=second.min(count - 2);
        let side = |i: usize| usize::from(is_across(i));
        others.fold(bits, |bits, i| {
            bits + self.second[popularity.0[i]][side(i)][i][usize::from(i == second)]
        })
    }

    /// The bits for the mode of a block with two references.
    pub fn of_pair_mode(&self, context: usize, mode: MotionMode, is_uneven: bool) -> f32 {
        let joint = self.is_joint[usize::from(is_uneven)];
        match MotionMode::PAIRS.iter().position(|&other| other == mode) {
            Some(number) => joint[0] + self.pair_modes[context][number],
            None => joint[1] + self.usual_scale,
        }
    }

    /// The bits for the number of a candidate, which can go up to `last`.
    pub fn of_candidate(&self, context: usize, index: usize, last: usize) -> f32 {
        let flags = 0..last.min(index + 1);
        flags.map(|i| self.later[i.min(2)][context][usize::from(index > i)]).sum()
    }

    /// The bits for the way in which a vector is given, without its difference. The candidate can
    /// have a number up to `last`.
    pub fn of_kind(&self, context: usize, kind: Kind, last: usize) -> f32 {
        let (mode, index) = match kind {
            Kind::Near(index) => (0, index),
            Kind::New(index) => (2, index),
        };
        self.modes[context][mode] + self.of_candidate(context, index, last)
    }
}

/// Whether the blocks around use a reference less often than those after it, as often, or more
/// often, by its number.
#[derive(Clone, Copy, Debug)]
pub struct Popularity([usize; 8]);

impl Popularity {
    /// Takes the number of references, and how often blocks around use each one.
    pub fn new(count: usize, uses: impl Fn(usize) -> usize) -> Self {
        let mut later = 0;
        let mut popularity = [1; 8];
        for number in (0..count.min(8)).rev() {
            let own = uses(number);
            popularity[number] = match own.cmp(&later) {
                std::cmp::Ordering::Less => 0,
                std::cmp::Ordering::Equal => 1,
                std::cmp::Ordering::Greater => 2,
            };
            later += own;
        }
        Popularity(popularity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Precision;
    use crate::encode::symbol::BitCounter;
    use crate::encode::tests::Random;
    use crate::tile::code_difference;

    /// Compares with the symbols that are really written.
    #[test]
    fn differences_take_as_many_bits_as_expected() {
        let mut cdfs = Cdfs::new(100, false);
        let costs = VectorCosts::new(&cdfs.vectors);
        let mut random = Random::new(5);
        let mut counter = BitCounter::default();
        counter.adapts = false;
        for i in 0..2000 {
            let limit = [3, 20, 300, 4000][i % 4];
            let mut part = || 2 * (random.below(2 * limit) as i32 - limit as i32);
            let difference = Vector { y: part(), x: part() };
            counter.take();
            let found =
                code_difference(&mut counter, &mut cdfs.vectors, Precision::QUARTER, difference);
            assert_eq!(found, difference.map(i32::abs));
            let signs = [difference.y, difference.x].into_iter().filter(|&part| part != 0).count();
            let bits = counter.take() + signs as f32;
            let expected = costs.bits(difference);
            let is_exact = found.y + found.x < 512;
            assert!(
                (bits - expected).abs() < 0.6 + if is_exact { 0.0 } else { 0.15 * bits },
                "{difference:?}: {bits} {expected}"
            );
        }
    }
}
