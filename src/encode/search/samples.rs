//! Chooses levels for differences that are written like samples, without a transform.
//!
//! These have symbols of their own. What a level costs depends on those above it and on its left, so
//! it is cheap to write that some lines are different and that others are not. They go from the first
//! level that is not zero to the end.

use super::costs::{bits_of_rest, costs, CountCosts, TOO_MUCH};
use super::levels::Choice;
use crate::block::TxSize;
use crate::cdf::CoeffCdfs;
use crate::tile::diagonal_order;

/// The place of a level in the list. There is an empty row above them and an empty column on their
/// left.
const STRIDE: usize = 33;

/// Levels up to here have symbols.
const MAX_LEVEL: u16 = 6;

/// The bits of all symbols for transforms of about the same size.
#[derive(Clone, Copy)]
struct Table {
    /// For the first level, starting at one.
    first: [[f32; 3]; 3],
    /// Levels up to three, by the sum of those around them.
    levels: [[f32; 4]; 7],
    /// What is added to a level of three, also by the sum of those around it.
    increases: [[f32; 4]; 7],
    /// By the signs around, and then for plus and minus.
    signs: [[f32; 2]; 9],
}

/// What the levels of differences cost, in bits.
pub struct SampleCosts([Table; 3]);

impl SampleCosts {
    pub fn new(cdfs: &CoeffCdfs) -> Self {
        SampleCosts(std::array::from_fn(|size| Table {
            first: cdfs.coeff_base_bob[size].each_ref().map(costs),
            levels: cdfs.coeff_base_idtx[size].each_ref().map(costs),
            increases: cdfs.coeff_br_idtx[size].each_ref().map(costs),
            signs: cdfs.idtx_sign[size].each_ref().map(costs),
        }))
    }
}

impl SampleCosts {
    /// About how many bits a level takes with its sign, given those above it and on its left.
    #[inline(always)]
    pub fn of_level(&self, level: u16, around: [u16; 2]) -> f32 {
        self.0[2].bits(level, around) + f32::from(u8::from(level > 0))
    }
}

impl Table {
    /// The bits for a level without its sign, given those above it and on its left.
    #[inline(always)]
    fn bits(&self, level: u16, around: [u16; 2]) -> f32 {
        let bits = self.levels[sum(around, 3)][usize::from(level.min(3))];
        if level < 3 {
            bits
        } else {
            bits + self.bits_of_increase(level, around)
        }
    }

    /// The bits for what comes after the first symbol of a level from three on. Large ones take a
    /// few bits more or less, depending on those before them.
    fn bits_of_increase(&self, level: u16, around: [u16; 2]) -> f32 {
        let increase = level.min(MAX_LEVEL) - 3;
        let bits = self.increases[sum(around, 5).min(6)][usize::from(increase)];
        if level < MAX_LEVEL {
            bits
        } else {
            bits + bits_of_rest((level - MAX_LEVEL).into(), 0)
        }
    }
}

/// The sum of the levels around another one, each up to a limit.
#[inline(always)]
fn sum(around: [u16; 2], limit: u16) -> usize {
    usize::from(around[0].min(limit) + around[1].min(limit))
}

/// Differences whose levels are to be chosen.
pub struct Task<'a> {
    /// The differences in units of the step between levels.
    pub values: &'a [f32],
    pub size: TxSize,
    /// See `Contexts`.
    pub size_context: usize,
    /// How many bits a squared error of one step is worth.
    pub weight: f32,
}

/// Finds good levels, and keeps the last ones.
pub struct SampleChooser {
    levels: Box<[u16; STRIDE * STRIDE]>,
}

impl Default for SampleChooser {
    fn default() -> Self {
        SampleChooser { levels: Box::new([0; STRIDE * STRIDE]) }
    }
}

/// What is subtracted from the size of a difference before it is rounded for the first time.
const DEAD_ZONE: f32 = 0.1;

impl SampleChooser {
    /// Finds the levels for some differences. They do not cost less than writing that there are none,
    /// if the count is zero.
    pub fn choose(&mut self, task: &Task, costs: &SampleCosts, counts: &CountCosts) -> Choice {
        let Task { values, size, weight, .. } = *task;
        let (width, height) = (size.width(), size.height());
        let table = &costs.0[task.size_context.min(2)];
        self.levels[..STRIDE * (height + 1)].fill(0);
        for (row, values) in values.chunks_exact(width).take(height).enumerate() {
            let levels = &mut self.levels[STRIDE * (row + 1) + 1..][..width];
            for (level, value) in levels.iter_mut().zip(values) {
                *level = (value.abs() + 0.5 - DEAD_ZONE) as u16;
            }
        }

        // Goes on from there: each level changes if that costs less, together with those that come
        // directly after it.
        let scan = diagonal_order(size);
        for &position in scan {
            let position = usize::from(position);
            let (row, column) = (position / width, position % width);
            let i = STRIDE * (row + 1) + column + 1;
            let value = values[position].abs();
            let low = value as u16;
            let levels = &mut self.levels;
            let around = [levels[i - STRIDE], levels[i - 1]];
            let right = (column + 1 < width).then(|| (levels[i + 1], levels[i + 1 - STRIDE]));
            let below = (row + 1 < height).then(|| (levels[i + STRIDE], levels[i + STRIDE - 1]));
            let sign = f32::from(u8::from(value > 0.0));
            let mut best = (TOO_MUCH, 0);
            for level in [low, low + 1, 0].into_iter().take(if low > 0 { 3 } else { 2 }) {
                let error = value - f32::from(level);
                let mut cost = error * error * weight + table.bits(level, around);
                if level > 0 {
                    cost += sign;
                }
                for (next, other) in right.into_iter().chain(below) {
                    cost += table.bits(next, [level, other]);
                }
                if cost < best.0 {
                    best = (cost, level);
                }
            }
            levels[i] = best.1;
        }
        self.finish(task, table, counts)
    }

    /// Decides where the levels start, and computes what all of them cost.
    fn finish(&mut self, task: &Task, table: &Table, counts: &CountCosts) -> Choice {
        let Task { values, size, weight, .. } = *task;
        let width = size.width();
        let scan = diagonal_order(size);
        let area = scan.len();
        let index = |position: u16| {
            let position = usize::from(position);
            STRIDE * (position / width + 1) + position % width + 1
        };
        let square = |value: f32| value * value * weight;
        // What the differences cost before a place if all of them are lost.
        let mut lost: f32 = values[..area].iter().map(|&value| square(value)).sum();
        // What everything after the place costs.
        let mut rest = 0.0;
        let mut best = (TOO_MUCH, area);
        for (i, &position) in scan.iter().enumerate().rev() {
            let value = values[usize::from(position)];
            let at = index(position);
            let level = self.levels[at];
            lost -= square(value);
            let error = square(value.abs() - f32::from(level));
            let around = [self.levels[at - STRIDE], self.levels[at - 1]];
            if level > 0 {
                let mut cost = lost + error + rest + 1.0 + counts.get(area - i);
                cost += table.first[context_of_first(i, area)][usize::from(level.min(3)) - 1];
                if level >= 3 {
                    cost += table.bits_of_increase(level, around);
                }
                if cost < best.0 {
                    best = (cost, i);
                }
            }
            rest += error + table.bits(level, around) + f32::from(u8::from(level > 0));
        }
        let first = best.1;
        for &position in &scan[..first] {
            self.levels[index(position)] = 0;
        }
        let count = area - first;
        if count == 0 {
            let cost = values[..area].iter().map(|&value| square(value)).sum();
            return Choice { count, cost };
        }

        self.cost(task, table, counts, first)
    }

    /// Takes all differences as they are, if nothing may get lost. At least one of them is not zero.
    pub fn take(&mut self, task: &Task, costs: &SampleCosts, counts: &CountCosts) -> Choice {
        let Task { values, size, .. } = *task;
        let (width, height) = (size.width(), size.height());
        self.levels[..STRIDE * (height + 1)].fill(0);
        for (row, values) in values.chunks_exact(width).take(height).enumerate() {
            let levels = &mut self.levels[STRIDE * (row + 1) + 1..][..width];
            levels.iter_mut().zip(values).for_each(|(level, value)| *level = value.abs() as u16);
        }
        let first = diagonal_order(size).iter().position(|&i| values[usize::from(i)] != 0.0);
        let table = &costs.0[task.size_context.min(2)];
        self.cost(task, table, counts, first.unwrap_or(0))
    }

    /// Computes the exact cost of the levels from the first one on that is not zero.
    fn cost(&self, task: &Task, table: &Table, counts: &CountCosts, first: usize) -> Choice {
        let Task { values, size, weight, .. } = *task;
        let width = size.width();
        let scan = diagonal_order(size);
        let area = scan.len();
        let count = area - first;
        let index = |position: u16| {
            let position = usize::from(position);
            STRIDE * (position / width + 1) + position % width + 1
        };
        let square = |value: f32| value * value * weight;
        let sign = |levels: &[u16], at: usize, position: usize| match levels[at] {
            0 => 0,
            _ if values[position] < 0.0 => -1,
            _ => 1,
        };
        let mut errors = 0.0;
        let mut bits = counts.get(count);
        let mut average = 0;
        for (i, &position) in scan.iter().enumerate() {
            let place = usize::from(position);
            let at = index(position);
            let levels = &self.levels[..];
            let level = levels[at];
            errors += square(values[place].abs() - f32::from(level));
            if i < first {
                continue;
            }
            let around = [levels[at - STRIDE], levels[at - 1]];
            let small = usize::from(level.min(3));
            bits += match i == first {
                true => table.first[context_of_first(first, area)][small - 1],
                false => table.levels[sum(around, 3)][small],
            };
            if level == 0 {
                continue;
            }
            if level >= 3 {
                let increase = usize::from(level.min(MAX_LEVEL) - 3);
                bits += table.increases[sum(around, 5).min(6)][increase];
            }
            let mut signs = 0;
            if place >= width {
                signs += sign(levels, at - STRIDE, place - width);
            }
            if place % width > 0 {
                signs += sign(levels, at - 1, place - 1);
                if place >= width {
                    signs += sign(levels, at - STRIDE - 1, place - width - 1);
                }
            }
            let context = context_of_sign(signs, level);
            bits += table.signs[context][usize::from(values[place] < 0.0)];
            if level >= MAX_LEVEL {
                let more = u32::from(level - MAX_LEVEL);
                bits += bits_of_rest(more, average);
                average = (more + average) >> 1;
            }
        }
        Choice { count, cost: bits + errors }
    }

    /// Gives the last levels with their signs.
    pub fn read(&self, task: &Task, output: &mut [i32]) {
        let width = task.size.width();
        let rows = output.chunks_exact_mut(width).zip(task.values.chunks_exact(width));
        for (row, (output, values)) in rows.take(task.size.height()).enumerate() {
            let levels = &self.levels[STRIDE * (row + 1) + 1..][..width];
            for ((output, &level), &value) in output.iter_mut().zip(levels).zip(values) {
                let level = i32::from(level);
                *output = if value < 0.0 { -level } else { level };
            }
        }
    }
}

/// The context for the first level that is written, by its number in the order.
fn context_of_first(first: usize, area: usize) -> usize {
    match first {
        _ if first <= area >> 3 => 0,
        _ if first <= area >> 2 => 1,
        _ => 2,
    }
}

/// The context for a sign, by the sum of those around it.
fn context_of_sign(signs: i32, level: u16) -> usize {
    let context = match signs {
        3.. => 5,
        1..=2 => 1,
        0 => 0,
        -2..=-1 => 2,
        _ => 6,
    };
    if level > 3 && context != 0 {
        context + 2
    } else {
        context
    }
}
