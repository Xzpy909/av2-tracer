//! Chooses the levels of a luma transform where each one depends on the ones before.
//!
//! There are eight states. Each level leads to another state, which depends on whether it is odd,
//! and the state decides which of two quantizers the next level uses. So this keeps the best path to
//! each state, with the lowest sum of bits and errors. One vector has the costs of all eight paths,
//! in whole numbers that are parts of a bit.

use super::costs::{
    length_of_rest, levels_around, CoefficientCosts, CountCosts, LevelGroup, TOO_MUCH, UNITS,
};
use super::levels::{bits_of_level, next_average, Choice, Task, MAX_COUNT};
use crate::simd::{dispatch, Eights, Floats, Ints, Simd, Sixteens};

/// The number of a path without any levels. It is the same for all states.
const EMPTY: u8 = 8;

/// All states, and then only empty paths.
const STATES: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8];

/// The same for numbers with 16 bits, where both halves have the number.
const ORIGINS: [i16; 8] = [0, 0x0101, 0x0202, 0x0303, 0x0404, 0x0505, 0x0606, 0x0707];

/// The states that use the second quantizer.
const SECOND: i32 = 0b1100_1100;

/// The states that paths can start with: 0 after an even level and 4 after an odd one.
const STARTS: u32 = 0b1_0001;

/// Each two states lead to two new ones, one of them below 4. This says which of those is the one
/// after an odd level, from all states.
const CROSSED: i32 = 0b0101_1010;

/// The first one of the two states before each state. The second one is next to it. Empty paths stay
/// empty.
const BEFORE: [u8; 16] = [0, 2, 4, 6, 0, 2, 4, 6, 8, 8, 8, 8, 8, 8, 8, 8];

/// Changes `BEFORE` for paths that start, by the last two bits of `Step::signs`.
static CHANGES: [[u8; 16]; 4] = {
    let mut changes = [[0; 16]; 4];
    let mut signs = 0;
    while signs < 4 {
        changes[signs][0] = EMPTY * (signs as u8 & 1);
        changes[signs][4] = EMPTY * (signs as u8 >> 1);
        signs += 1;
    }
    changes
};

/// The levels that are possible for a coefficient, by its size in halves of a step: even ones for
/// each state before, and then the odd ones. Large levels are replaced by 5 and 6.
static LEVELS: [[u8; 16]; 11] = {
    let mut all = [[0; 16]; 11];
    let mut halves = 0;
    while halves < 11 {
        let mut state = 0;
        while state < 8 {
            let below = (halves + (state >> 1 & 1)) >> 1;
            all[halves][state] = ((below + 1) & !1) as u8;
            all[halves][8 + state] = (below | 1) as u8;
            state += 1;
        }
        halves += 1;
    }
    all
};

/// Where the level before each state is in `LEVELS`, if the path comes from the first state before.
/// Empty paths have no levels.
const PLACES: [u8; 16] = {
    let mut places = [0x80; 16];
    let mut state = 0;
    while state < 8 {
        places[state] = BEFORE[state] + 8 * is_odd(0, state) as u8;
        state += 1;
    }
    places
};

/// What to add to these places if the path comes from the second state.
const DIFFERENCES: [u8; 16] = {
    let mut differences = [0; 16];
    let mut state = 0;
    while state < 8 {
        let place = BEFORE[state] + 1 + 8 * is_odd(0xFF, state) as u8;
        differences[state] = place.wrapping_sub(PLACES[state]);
        state += 1;
    }
    differences
};

/// The places of odd levels in `LEVELS`.
const ODD: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255];

/// Whether the level before a state is odd. There is one bit for each state that says if the path
/// comes from the second state before.
#[inline(always)]
const fn is_odd(is_second: u32, state: usize) -> u32 {
    (is_second ^ 0b0011_1100) >> state & 1
}

/// Facts about eight coefficients next to each other. All costs depend on the size only.
#[derive(Clone, Copy, Default)]
#[repr(align(64))]
struct Facts {
    /// The sizes in halves of a step, without what is left.
    halves: [i32; 8],
    /// What the errors cost for zero, for the even levels next to the size with both quantizers, and
    /// for the odd ones. The lowest of these costs is subtracted from all. They are units, and both
    /// halves of a number have the same.
    errors: [[i32; 8]; 5],
    /// The first one of them in bits. It may be larger.
    zero_error: [f32; 8],
    /// The lowest cost in bits. What sizes below one half cost as zero is subtracted from it.
    lowest: [f32; 8],
}

/// What is known about a coefficient after the best paths were found.
#[derive(Clone, Copy, Default)]
struct Step {
    halves: u32,
    /// The lowest eight bits say for which states before the coefficient the even level is not zero.
    /// The next eight say for each state after it if its path comes from the second one of the two
    /// states before. The last two are for paths that start here, to the states 0 and 4.
    signs: u32,
}

impl Step {
    /// Goes back from a state. Gives the state before and the level between them.
    #[inline(always)]
    fn back(self, state: usize) -> (usize, u32) {
        let is_second = self.signs >> 8;
        let before = 2 * (state & 3) + (is_second >> state & 1) as usize;
        let is_odd = is_odd(is_second, state);
        let below = (self.halves + (state as u32 & 1)) >> 1;
        let level = (below + 1 - is_odd) & !1 | is_odd;
        (before, level * (is_odd | self.signs >> before & 1))
    }

    /// Whether the path to a state starts here.
    #[inline(always)]
    fn is_start(self, state: usize) -> bool {
        self.signs >> 16 > 0 && state & 3 == 0 && self.signs >> (16 + (state >> 2)) & 1 > 0
    }
}

/// The most rows, and two that are always empty.
const ROWS: usize = 32 + 2;

/// Numbers for each row, by the state at the end of the last diagonal. Those for empty paths are
/// zero.
type Rows = [[u8; 16]; ROWS];

/// Room for the work on a transform.
pub struct Trellis {
    facts: Box<[Facts; MAX_COUNT / 8]>,
    steps: Box<[Step; MAX_COUNT]>,
    /// The levels of the last two diagonals.
    levels: [Rows; 2],
    /// Twice the contexts of the current one.
    contexts: Rows,
}

impl Default for Trellis {
    fn default() -> Self {
        Trellis {
            facts: Box::new([Facts::default(); MAX_COUNT / 8]),
            steps: Box::new([Step::default(); MAX_COUNT]),
            levels: [[[0; 16]; ROWS]; 2],
            contexts: [[0; 16]; ROWS],
        }
    }
}

/// Finds the last coefficient that does not round to zero. Gives its row and its distance from the
/// first one, and what the errors cost of all those that do round to zero.
#[inline(always)]
fn find_last<S: Simd>(simd: S, task: &Task) -> (Option<(usize, usize)>, f32) {
    /// A number that is larger for coefficients that come later. There is one bit for each column
    /// from `start` on.
    #[inline(always)]
    fn key(row: usize, start: usize, columns: u32) -> Option<usize> {
        let column = start + columns.checked_ilog2()? as usize;
        Some(64 * (row + column) + 63 - row)
    }
    let width = task.coded.width();
    let half = simd.floats(0.5);
    let mut sums = simd.floats(0.0);
    let mut last = None;
    for (n, values) in task.coefficients.chunks_exact(8).enumerate() {
        let sizes = simd.load_floats(values).abs();
        let small = sizes.if_below(half);
        sums = sums + small * small;
        let columns = !simd.bits_of(sizes - half).signs() & 0xFF;
        last = match width {
            // There are two rows in the vector.
            4 => last.max(key(2 * n, 0, columns & 15)).max(key(2 * n + 1, 0, columns >> 4)),
            _ => last.max(key(8 * n / width, 8 * n % width, columns)),
        };
    }
    (last.map(|key| (63 - key % 64, key / 64)), sums.sum() * task.weight)
}

/// Writes down the facts about all coefficients up to a distance from the first one.
#[inline(always)]
fn find_facts<S: Simd>(simd: S, task: &Task, distance: usize, facts: &mut [Facts; MAX_COUNT / 8]) {
    let (width, height) = (task.coded.width(), task.coded.height());
    // Costs are even numbers of units.
    let scale = simd.floats((task.weight * (UNITS / 2.0)).sqrt());
    let to_bits = simd.floats(2.0 / UNITS);
    let highest = simd.floats(16383.0);
    // There are no fractions or odd numbers above this number, so a sum with it is rounded.
    let round = simd.floats(25_165_824.0);
    let (half, one) = (simd.floats(0.5), simd.floats(1.0));
    let rows = distance.min(height - 1) + 1;
    // Small rows are done two at a time.
    let (rows, width, step) = if width < 8 { (rows.div_ceil(2), 8, 0) } else { (rows, width, 1) };
    for row in 0..rows {
        let count = (distance + 1 - step * row).min(width).div_ceil(8);
        let first = row * width / 8;
        for (n, facts) in facts.iter_mut().enumerate().skip(first).take(count) {
            let sizes = simd.load_floats(&task.coefficients[8 * n..]).abs();
            simd.to_ints(sizes + sizes).store(&mut facts.halves);
            // How far the closest even level is with each quantizer. The closest odd one is on the
            // other side.
            let first = (sizes - ((sizes + round) - round)).abs();
            let shifted = sizes + half;
            let second = (shifted - ((shifted + round) - round)).abs();
            let mut errors = [sizes, first, second, one - first, one - second];
            for error in &mut errors {
                let scaled = *error * scale;
                *error = scaled * scaled;
            }
            let lowest = errors[1].min(errors[2]).min(errors[3].min(errors[4])).min(errors[0]);
            ((errors[0] - lowest) * to_bits).store(&mut facts.zero_error);
            let small = sizes.if_below(half) * scale;
            ((lowest - small * small) * to_bits).store(&mut facts.lowest);
            let to_subtract = lowest - half;
            for (error, output) in errors.into_iter().zip(&mut facts.errors) {
                let error = simd.to_ints((error - to_subtract).min(highest)).shift_left(1);
                (error + error.shift_left(16)).store(output);
            }
        }
    }
}

/// How many coefficients are closer to the first one than a distance.
fn count_closer(distance: usize, width: usize, height: usize) -> usize {
    // Those in a triangle, without the parts of it that are outside.
    let triangle = |outside: usize| {
        let rows = distance.saturating_sub(outside);
        rows * (rows + 1) / 2
    };
    triangle(0) + triangle(width + height) - triangle(width) - triangle(height)
}

/// What the levels on a diagonal cost.
struct Costs<'a> {
    group: &'a LevelGroup,
    increases: &'a [[i16; 8]; 8],
    /// The first level that needs more symbols.
    top: u32,
}

impl Costs<'_> {
    /// The costs of the even and the odd levels around a coefficient whose levels are all below the
    /// top. There are places for the contexts.
    #[inline(always)]
    fn of_small<S: Simd>(
        &self,
        simd: S,
        halves: u32,
        errors: [i32; 5],
        contexts: S::Places,
    ) -> [S::Eights; 2] {
        let mut parts = [simd.eights(0); 4];
        for (n, cost) in parts.iter_mut().enumerate() {
            let bits = &self.group.small[halves as usize & 7][n];
            *cost = simd.eights(errors[1 + n]) + simd.load_eights(bits);
        }
        // Zero is possible too.
        let zero = simd.eights(errors[0]);
        for (n, cost) in parts[..2].iter_mut().enumerate() {
            *cost = cost.min(zero + simd.load_eights(&self.group.levels[0][n]));
        }
        let evens = parts[0].pick(contexts).mix::<SECOND>(parts[1].pick(contexts));
        let odds = parts[2].pick(contexts).mix::<SECOND>(parts[3].pick(contexts));
        [evens, odds]
    }

    /// The same for other coefficients. Large levels have contexts of their own, and an average of
    /// the levels before decides how the rest is written.
    #[inline(always)]
    fn of_large<S: Simd>(
        &self,
        simd: S,
        halves: u32,
        errors: [i32; 5],
        [contexts, near]: [S::Places; 2],
        average: u32,
    ) -> [S::Eights; 2] {
        let mut parts = [simd.eights(0); 4];
        for (n, level) in levels_around(halves).into_iter().enumerate() {
            let (base, increase, rest) = self.split(level, average);
            let base = simd.load_eights(&self.group.levels[base & 7][n & 1]);
            let increase = simd.load_eights(&self.increases[increase & 7]);
            // The error can already be as large as possible.
            let cost = simd.closest_eights(i32::from(errors[1 + n] as i16) + rest) + base;
            parts[n] = cost.pick(contexts) + increase.pick(near);
        }
        let zero = simd.eights(errors[0]);
        for (n, cost) in parts[..2].iter_mut().enumerate() {
            let zero = zero + simd.load_eights(&self.group.levels[0][n]);
            *cost = cost.min(zero.pick(contexts));
        }
        [parts[0].mix::<SECOND>(parts[1]), parts[2].mix::<SECOND>(parts[3])]
    }

    /// Where the costs of the symbols of a level are, and the units for its rest.
    #[inline(always)]
    fn split(&self, level: u32, average: u32) -> (usize, usize, i32) {
        let top = self.top;
        if level < top {
            return (level as usize, 0, 0);
        }
        let above = level - top;
        if above < 2 {
            return (top as usize, above as usize + 1, 0);
        }
        // The rest counts in steps of two.
        let rest = length_of_rest(above / 2 - 1, average) as i32;
        (top as usize, above as usize % 2 + 3, rest * UNITS as i32)
    }
}

/// What paths cost in units that start at a coefficient, without their errors: with an even level,
/// which leads to state 0, and with an odd one, which leads to state 4.
#[inline(never)]
fn costs_of_start(
    task: &Task,
    costs: &CoefficientCosts,
    number: usize,
    is_low: bool,
    halves: u32,
    bits: f32,
) -> [i32; 2] {
    let table = &costs.luma[task.size_context];
    let area = task.coefficients.len();
    let context = match number {
        _ if number <= area / 8 => 1,
        _ if number <= area / 4 => 2,
        _ => 3,
    };
    let (base, increase) = match is_low {
        true => (&table.last_low[context], &costs.increase_low[7]),
        false => (&table.last_high[context], &costs.increase_high[0]),
    };
    let levels = levels_around(halves);
    [levels[0], levels[2]].map(|level| {
        if level == 0 {
            return i32::MAX;
        }
        let base = |level: u32| base[level as usize & 7][0];
        let bits = bits + bits_of_level(level, base, increase, is_low, true, 0);
        (bits * UNITS + 0.5) as i32
    })
}

/// The best paths to the eight states.
struct Paths<S: Simd> {
    costs: S::Eights,
    /// The states at the end of the last diagonal, or `EMPTY`. Both halves of a number are the same.
    origins: S::Eights,
}

impl<S: Simd> Paths<S> {
    /// Goes on with one more coefficient, with the costs of even and odd levels. Gives a mask for the
    /// states whose paths come from the second state before.
    #[inline(always)]
    fn go_on(&mut self, evens: S::Eights, odds: S::Eights) -> S::Eights {
        let low = self.costs + evens.mix::<CROSSED>(odds);
        let high = self.costs + odds.mix::<CROSSED>(evens);
        let [first, second] = low.separate(high);
        let is_second = first.is_above(second);
        self.costs = first.min(second);
        let [first, second] = self.origins.separate(self.origins);
        self.origins = is_second.choose(first, second);
        is_second
    }
}

dispatch! {
    /// Finds the levels with the lowest cost, and writes them in the order of the stream. Gives
    /// nothing if all coefficients are close to zero.
    pub fn choose(
        room: &mut Trellis,
        task: &Task,
        costs: &CoefficientCosts,
        counts: &CountCosts,
        chosen: &mut [u32],
    ) -> Option<Choice> = choose_with;
}

#[inline(always)]
fn choose_with<S: Simd>(
    simd: S,
    room: &mut Trellis,
    task: &Task,
    costs: &CoefficientCosts,
    counts: &CountCosts,
    chosen: &mut [u32],
) -> Option<Choice> {
    let (width, height) = (task.coded.width(), task.coded.height());
    let Trellis { facts, steps, levels: [last_levels, older_levels], contexts } = room;
    let (mut last_levels, mut older_levels) = (last_levels, older_levels);
    // This becomes the cost of everything that is not part of the paths.
    let (last, mut error) = find_last(simd, task);
    let (mut first_row, mut distance) = last?;
    find_facts(simd, task, distance, facts);
    for rows in [&mut *last_levels, &mut *older_levels, &mut *contexts] {
        rows[..height + 2].fill([0; 16]);
    }

    let highest = simd.closest_eights(i32::MAX);
    let empty = simd.eights(i32::from(EMPTY) * 0x0101_0101);
    let mut paths = Paths::<S> { costs: highest, origins: empty };
    // This is subtracted from all costs, so that they stay small.
    let mut offset = 0;
    // What it costs in bits if all coefficients after the current one are zero.
    let mut zero_error = 0.0;
    // It decides how the rest of large levels is written. All paths have nearly the same.
    let mut average = 0;
    let mut number = count_closer(distance, width, height) + distance.min(height - 1) - first_row;
    let bits_of_start = task.extra[1].min(task.extra[2]);

    // One diagonal after the other, from its first row on.
    while distance > 0 {
        let last_row = distance.min(height - 1);
        let first_number = number;
        let is_low = distance < 4;
        let top = if is_low { 5 } else { 3 };
        let current = Costs {
            group: costs.luma_group(task.size_context, distance),
            increases: &costs.luma_increases[usize::from(!is_low)],
            top,
        };
        // At least this much is the cost if a path starts here, without its first level. Errors are
        // rounded, so a sum of them may be too large by one for each coefficient.
        let least = counts.least(number + 1 + first_row - last_row, number + 1) + bits_of_start;
        let least = ((zero_error + least) * UNITS) as i32 - (last_row - first_row) as i32;
        let mut least = simd.closest_eights(least - offset);
        for row in first_row..=last_row {
            let position = row * (width - 1) + distance;
            let (facts, n) = (&facts[position / 8 % (MAX_COUNT / 8)], position % 8);
            let halves = facts.halves[n] as u32;
            let [a, b, c, d, e] = &facts.errors;
            let errors = [a[n], b[n], c[n], d[n], e[n]];
            let places = simd.places(simd.load_sixteens(&contexts[row]), paths.origins);
            let [evens, odds] = if halves < 2 * top - 3 {
                current.of_small(simd, halves, errors, places)
            } else {
                // The levels of the three nearest places count here.
                let limit = simd.sixteens(5);
                let mut sum = simd.load_sixteens(&last_levels[row]).min(limit);
                sum = sum + simd.load_sixteens(&last_levels[row + 1]).min(limit);
                sum = sum + simd.load_sixteens(&older_levels[row + 1]).min(limit);
                let context = sum.half().min(simd.sixteens(6));
                let near = simd.places(context + context, paths.origins);
                let all = current.of_large(simd, halves, errors, [places, near], average);
                average = next_average(halves.div_ceil(2), is_low, true, average);
                all
            };
            let is_second = paths.go_on(evens, odds);
            // The costs of even levels are odd numbers.
            let mut signs = evens.shift_left(15).signs(is_second);

            // Everything after this coefficient could be zero.
            if halves > 0 && paths.costs.is_above(least).has_signs::<STARTS>() {
                let extra = task.extra[if number < task.limit { 1 } else { 2 }];
                let bits = zero_error + counts.get(number + 1) + extra;
                let mut starts = costs_of_start(task, costs, number, is_low, halves, bits);
                starts[0] = starts[0].saturating_add(i32::from(errors[1] as i16) - offset);
                starts[1] = starts[1].saturating_add(i32::from(errors[3] as i16) - offset);
                let lowest = starts[0].min(starts[1]);
                if lowest < 0 {
                    // Costs must not be negative.
                    let to_add = simd.closest_eights(-lowest);
                    paths.costs = paths.costs + to_add;
                    least = least + to_add;
                    offset += lowest;
                    starts = starts.map(|cost| cost.saturating_sub(lowest));
                }
                let [even, odd] = [simd.closest_eights(starts[0]), simd.closest_eights(starts[1])];
                let starts = highest.mix::<1>(even).mix::<0b1_0000>(odd);
                let is_start = paths.costs.is_above(starts);
                paths.costs = paths.costs.min(starts);
                paths.origins = is_start.choose(paths.origins, empty);
                let starts = is_start.signs(is_start);
                if starts & 1 > 0 {
                    signs = signs & !0x100 | 0x1_0001;
                }
                if starts & 0b1_0000 > 0 {
                    signs = signs & !0x1000 | 0x2_0000;
                }
            }
            steps[number % MAX_COUNT] = Step { halves, signs };
            least = least + simd.eights(errors[0]);
            zero_error += facts.zero_error[n];
            error += facts.lowest[n];
            number = number.wrapping_sub(1);
            if row == last_row || row % 8 == 7 {
                let lowest = paths.costs.lowest();
                paths.costs = paths.costs - lowest;
                least = least - lowest;
                offset += i32::from(lowest.first());
            }
        }

        // Find the levels on this diagonal for each path, and where it was before.
        let mut states = simd.load_sixteens(&STATES);
        let (before, odd) = (simd.load_sixteens(&BEFORE), simd.load_sixteens(&ODD));
        let places = simd.load_sixteens(&PLACES);
        let differences = simd.load_sixteens(&DIFFERENCES);
        for row in (first_row..=last_row).rev() {
            let step = &steps[(first_number + first_row - row) % MAX_COUNT];
            let signs = simd.spread(step.signs);
            // Even levels are zero for some states.
            let levels = simd.load_sixteens(&LEVELS[step.halves.min(10) as usize]);
            let levels = levels.min(signs | odd);
            let is_second = signs.upper();
            let places = places + (is_second & differences);
            states.look_up(places).look_up(levels).store(&mut older_levels[row]);
            let changes = simd.load_sixteens(&CHANGES[step.signs as usize >> 16 & 3]);
            states = states.look_up((before - is_second) | changes);
        }
        std::mem::swap(&mut last_levels, &mut older_levels);
        paths.origins = simd.load_eights(&ORIGINS);

        // The contexts of the next diagonal come from the sums of the five levels around each place.
        // Those on the diagonal before this one are still in the order of its own states.
        distance -= 1;
        first_row = (distance + 1).saturating_sub(width);
        let (highest_level, highest_context) = match distance {
            0 => (5, 8),
            1 => (5, 6),
            2..=3 => (5, 4),
            _ => (3, 4),
        };
        let limit = simd.sixteens(highest_level);
        let highest_context = simd.sixteens(highest_context);
        let first = states.look_up(simd.load_sixteens(&older_levels[first_row]));
        first.store(&mut older_levels[first_row]);
        let second = states.look_up(simd.load_sixteens(&older_levels[first_row + 1]));
        second.store(&mut older_levels[first_row + 1]);
        let mut next = second.min(limit);
        let mut two = first.min(limit) + next;
        let mut last = simd.load_sixteens(&last_levels[first_row]).min(limit);
        for row in first_row..=distance.min(height - 1) {
            let third = states.look_up(simd.load_sixteens(&older_levels[row + 2]));
            third.store(&mut older_levels[row + 2]);
            let third = third.min(limit);
            let below = simd.load_sixteens(&last_levels[row + 1]).min(limit);
            let context = (two + third + (last + below)).half().min(highest_context);
            (context + context).store(&mut contexts[row]);
            (two, next, last) = (next + third, third, below);
        }
    }

    // The first coefficient has more contexts, and a sign with probabilities. Only the best path
    // counts after it.
    let (mut before, mut origins) = ([0; 8], [0; 8]);
    paths.costs.store(&mut before);
    paths.origins.store(&mut origins);
    let size = task.coefficients[0].abs();
    let halves = (size + size) as u32;
    let levels = levels_around(halves);
    let own_error = size * size * task.weight;
    let is_negative = usize::from(task.coefficients[0] < 0.0);
    let sign_bits = costs.dc_signs[0][task.sign_context][is_negative] - 1.0;
    let mut errors = [0.0; 4];
    for (n, error) in errors.iter_mut().enumerate() {
        let difference = levels[n] as f32 - [0.0, 0.5][n & 1] - size;
        *error = difference * difference * task.weight + sign_bits;
    }
    let table = &costs.luma[task.size_context];
    let (mut best, mut best_level, mut best_state) = (TOO_MUCH, 0, None);
    for state in 0..8 {
        if before[state] > i16::MAX / 2 {
            continue;
        }
        let quantizer = state >> 1 & 1;
        let origin = origins[state] as usize & 15;
        let base = &table.levels[usize::from(contexts[0][origin] / 2) % 64];
        let before = (i32::from(before[state]) + offset) as f32 * (1.0 / UNITS);
        let cost = before + base[0][quantizer] + own_error;
        if cost < best {
            (best, best_level, best_state) = (cost, 0, Some(state));
        }
        let mut sum = 0;
        for levels in [&last_levels[0], &last_levels[1], &older_levels[1]] {
            sum += levels[origin].min(5);
        }
        let increase = &costs.increase_low[usize::from(sum.div_ceil(2)).min(6)];
        for n in [quantizer, 2 + quantizer] {
            let level = levels[n];
            if level == 0 {
                continue;
            }
            let base = |level: u32| base[level as usize & 7][quantizer];
            let bits = bits_of_level(level, base, increase, true, true, average);
            let cost = before + bits + errors[n];
            if cost < best {
                (best, best_level, best_state) = (cost, level, Some(state));
            }
        }
    }
    if halves > 0 && task.extra[0] < TOO_MUCH {
        let bits = zero_error + counts.get(1) + task.extra[0];
        for n in [0, 2] {
            let level = levels[n];
            if level == 0 {
                continue;
            }
            let base = |level: u32| table.last_low[0][level as usize & 7][0];
            let bits = bits + bits_of_level(level, base, &costs.increase_low[0], true, true, 0);
            let cost = bits + errors[n];
            if cost < best {
                (best, best_level, best_state) = (cost, level, None);
            }
        }
    }
    if best >= TOO_MUCH {
        return None;
    }
    if halves == 0 {
        error -= own_error;
    }

    // Go back along the best path.
    chosen[0] = best_level;
    let mut count = 1;
    if let Some(mut state) = best_state {
        for (step, chosen) in steps[1..].iter().zip(&mut chosen[1..]) {
            let (before, level) = step.back(state);
            *chosen = level;
            count += 1;
            if step.is_start(state) {
                break;
            }
            state = before;
        }
    }
    Some(Choice { count, cost: best + error })
}
