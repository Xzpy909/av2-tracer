//! The guided detail filter. It adds a correction to each luma sample that comes from a table,
//! by what the samples around it look like.

use super::stripe::Stripe;
use super::Area;
use crate::grid::Grid;
use crate::header::GuidedFilter;
use crate::tables::guided::{BIASES, CORRECTIONS, LIMITS, WEIGHTS};
use crate::transform::round_shift_even;

/// The samples to look at, as rows and columns. Each stands for the one on the opposite side too.
const PLACES: [(isize, isize); 18] = [
    (6, 0),
    (5, 0),
    (4, 0),
    (3, 0),
    (2, 1),
    (2, 0),
    (2, -1),
    (1, 2),
    (1, 1),
    (1, 0),
    (1, -1),
    (1, -2),
    (0, 6),
    (0, 5),
    (0, 4),
    (0, 3),
    (0, 2),
    (0, 1),
];

/// The directions in which to look for changes: vertical, horizontal and two diagonal ones.
const DIRECTIONS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (-1, 1)];

/// How many steps of the three sums the table of corrections has on each side of zero.
const STEPS: i32 = 8;

/// The size of a part of the frame, together with one sample on each side.
const SIZE: usize = 66;

pub(super) struct Guided {
    pub unit_size: usize,
    /// Which tables to use.
    strength: usize,
    scale: i32,
    bit_depth: u8,
}

impl Guided {
    pub fn new(filter: &GuidedFilter, base_index: usize, bit_depth: u8) -> Self {
        let quality = base_index as i32 - 85 - 24 * (i32::from(bit_depth) - 8);
        let strength = ((quality - 37) / 25).clamp(0, 2) as usize + filter.strength;
        Guided { unit_size: filter.unit_size, strength, scale: filter.scale, bit_depth }
    }

    /// Changes blocks in a part of the frame with at most 64 samples in both directions.
    pub fn filter(&self, source: &Stripe, output: &mut Grid<u16>, part: &Area, blocks: &[Area]) {
        let changes = find_changes(source, part);
        for block in blocks {
            for y in block.y.clone().step_by(2) {
                for x in block.x.clone().step_by(2) {
                    // The sums over 4x4 samples around a square of 2x2 samples.
                    let (i, j) = (y - part.y.start, x - part.x.start);
                    let sums: [i32; 4] = std::array::from_fn(|direction| {
                        let rows = &changes[direction][i..i + 4];
                        rows.iter().flat_map(|row| &row[j..j + 4]).map(|&v| i32::from(v)).sum()
                    });
                    self.filter_square(source, output, (x, y), &sums);
                }
            }
        }
    }

    /// Changes 2x2 samples, which use the same weights.
    fn filter_square(
        &self,
        source: &Stripe,
        output: &mut Grid<u16>,
        (x, y): (usize, usize),
        sums: &[i32; 4],
    ) {
        let class = usize::from(sums[0] <= sums[1]) + 2 * usize::from(sums[2] <= sums[3]);
        let limits = &LIMITS[self.strength];
        let weights = &WEIGHTS[self.strength];
        let mut totals = BIASES[self.strength].map(|bias| [i32::from(bias); 4]);
        let square = |down, right| {
            let first = source.row((x, y), (down, right), 2);
            let second = source.row((x, y + 1), (down, right), 2);
            [first[0], first[1], second[0], second[1]].map(|sample| sample as i16)
        };
        let depth_shift = 10 - self.bit_depth;
        let middle = square(0, 0);
        for (feature, &(down, right)) in PLACES.iter().enumerate() {
            let limit = limits[feature][class];
            let (first, second) = (square(down, right), square(-down, -right));
            let values: [i16; 4] = std::array::from_fn(|i| {
                let first = ((first[i] - middle[i]) << depth_shift).max(-limit).min(limit);
                let second = ((second[i] - middle[i]) << depth_shift).max(-limit).min(limit);
                (first + second).clamp(-512, 511)
            });
            for (totals, weights) in totals.iter_mut().zip(weights) {
                let weight = i32::from(weights[feature][class]);
                for (total, value) in totals.iter_mut().zip(values) {
                    *total += i32::from(value) * weight;
                }
            }
        }
        let sum_shift = if self.bit_depth == 8 { 2 } else { 4 };
        for (direction, sum) in sums.iter().enumerate() {
            let feature = PLACES.len() + direction;
            let value = (sum >> sum_shift).min(i32::from(limits[feature][class]));
            for (totals, weights) in totals.iter_mut().zip(weights) {
                let change = value * i32::from(weights[feature][class]);
                totals.iter_mut().for_each(|total| *total += change);
            }
        }

        let max = (1 << self.bit_depth) - 1;
        for i in 0..4 {
            let index = totals.iter().fold(0, |index, totals| {
                let step = round_shift_even(totals[i] * STEPS, 15).clamp(-STEPS, STEPS - 1);
                index * 2 * STEPS + step + STEPS
            });
            let correction = i32::from(CORRECTIONS[self.strength][index as usize]);
            let correction =
                round_shift_even(correction * self.scale, 12 - u32::from(self.bit_depth));
            let sample = &mut output[(y + i / 2, x + i % 2)];
            *sample = (i32::from(*sample) + correction).clamp(0, max) as u16;
        }
    }
}

/// How much each sample differs from those on both sides of it, for each direction.
fn find_changes(source: &Stripe, part: &Area) -> [[[u16; SIZE]; SIZE]; 4] {
    let mut changes = [[[0; SIZE]; SIZE]; 4];
    let start = (part.x.start, part.y.start);
    let width = part.x.len() + 2;
    for (changes, (down, right)) in changes.iter_mut().zip(DIRECTIONS) {
        for (i, changes) in changes[..part.y.len() + 2].iter_mut().enumerate() {
            let row = |down, right| source.row(start, (i as isize - 1 + down, right - 1), width);
            let (first, middle, last) = (row(down, right), row(0, 0), row(-down, -right));
            for (x, change) in changes[..width].iter_mut().enumerate() {
                let sum = i32::from(first[x]) + i32::from(last[x]);
                *change = (2 * i32::from(middle[x]) - sum).unsigned_abs() as u16;
            }
        }
    }
    changes
}
