//! Chooses the levels of coefficients: small whole numbers that are cheap to write, but still
//! close to the exact ones.

use super::costs::{bits_of_rest, CoefficientCosts, CountCosts, HIGH_CONTEXTS, TOO_MUCH};
use crate::block::{TxClass, TxSize};
use crate::tile::{Order, NEXT_STATE};
use std::sync::LazyLock;

/// The most coefficients that a transform has.
pub const MAX_COUNT: usize = 32 * 32;

/// Columns in the list of levels. There is room for four more after each row.
const STRIDE: usize = 36;

/// Facts about the place of a coefficient.
#[derive(Clone, Copy, Debug)]
struct Place {
    /// Where the coefficient is in rows of the width of the transform, and in rows of `STRIDE`.
    position: u16,
    index: u16,
    row: u8,
    /// The number of the first context in `LevelTable::levels`, and how many there are after it.
    context: u8,
    context_limit: u8,
    /// The context if it is the last coefficient.
    last_context: u8,
    /// Whether levels up to 5 have symbols of their own here, instead of up to 3.
    is_low: bool,
    /// Whether the sign has probabilities.
    has_sign_context: bool,
    /// Whether this is the last place of its diagonal.
    ends_diagonal: bool,
}

/// The places of the coefficients of a transform, in the order of the stream.
struct Places(Vec<Place>);

impl Places {
    fn new(coded: TxSize, class: TxClass, is_chroma: bool) -> Self {
        let (width, height) = (coded.width(), coded.height());
        let area = width * height;
        let order = Order::new(coded, class);
        let places = (0..area).map(|i| {
            let position = order.position(i);
            let (row, column) = (position / width, position % width);
            let distance = row + column;
            let line = if class == TxClass::Horizontal { column } else { row };
            let is_low = match (class, is_chroma) {
                (TxClass::TwoD, false) => distance < 4,
                (TxClass::TwoD, true) => distance == 0,
                (_, false) => line < 2,
                (_, true) => line == 0,
            };
            let (context, context_limit) = match (class, is_chroma) {
                (TxClass::TwoD, true) => (0, 3),
                (_, true) => (8, 3),
                (TxClass::TwoD, false) => match distance {
                    0 => (0, 8),
                    1 => (9, 6),
                    2..=3 => (16, 4),
                    4..=5 => (0, 4),
                    6..=7 => (5, 4),
                    _ => (10, 4),
                },
                (_, false) if is_low && line == 0 => (21, 6),
                (_, false) if is_low => (28, 4),
                (_, false) => (15, 4),
            };
            let context = if is_low { context } else { HIGH_CONTEXTS as u8 + context };
            let last_context = match i {
                0 => 0,
                _ if i <= area / 8 => 1,
                _ if i <= area / 4 => 2,
                _ => 3,
            };
            Place {
                position: position as u16,
                index: (row * STRIDE + column) as u16,
                row: row as u8,
                context,
                context_limit,
                last_context,
                is_low,
                has_sign_context: !is_chroma && class != TxClass::TwoD && line == 0
                    || position == 0,
                ends_diagonal: row == 0 || column == width - 1,
            }
        });
        Places(places.collect())
    }
}

/// By size, kind of plane and class.
static PLACES: LazyLock<Vec<Places>> = LazyLock::new(|| {
    let mut places = Vec::new();
    for size in 0..16 {
        let coded = TxSize::new(size / 4 + 2, size % 4 + 2);
        for is_chroma in [false, true] {
            for class in [TxClass::TwoD, TxClass::Horizontal, TxClass::Vertical] {
                places.push(Places::new(coded, class, is_chroma));
            }
        }
    }
    places
});

fn places(coded: TxSize, class: TxClass, is_chroma: bool) -> &'static [Place] {
    let size = 4 * (coded.width_log2() - 2) + coded.height_log2() - 2;
    &PLACES[6 * size + 3 * usize::from(is_chroma) + class as usize].0
}

/// A transform whose levels are to be chosen.
pub struct Task<'a> {
    /// The coefficients in units of the step between levels.
    pub coefficients: &'a [f32],
    pub coded: TxSize,
    pub class: TxClass,
    pub plane: usize,
    /// Whether the block is a copy.
    pub is_copy: bool,
    /// Whether each level depends on the ones before, see `Quantization::trellis`.
    pub has_states: bool,
    /// How many bits a squared error of one step is worth.
    pub weight: f32,
    pub size_context: usize,
    pub sign_context: usize,
    /// Bits that depend on the number of coefficients: if there is one, up to a limit, and more.
    pub extra: [f32; 3],
    pub limit: usize,
}

impl Task<'_> {
    /// The costs for the number of coefficients.
    pub fn counts(&self, costs: &CoefficientCosts) -> CountCosts {
        let kind = if self.plane > 0 { 2 } else { usize::from(self.is_copy) };
        costs.for_counts(kind, self.coded)
    }
}

/// The best levels for a transform.
#[derive(Clone, Copy, Debug)]
pub struct Choice {
    /// How many coefficients there are up to the last one that is not zero.
    pub count: usize,
    /// The bits, together with what the squared error is worth.
    pub cost: f32,
}

/// How a coefficient changes the paths.
#[derive(Clone, Copy, Default)]
struct Step {
    /// For each state, whether its path comes from the second one of the two states before it. For
    /// states from 4 on, these are in the second list.
    is_second: [Four<u32>; 2],
    /// Whether the even level is not zero, in the order of `Paths`.
    is_nonzero: [Four<u32>; 2],
    /// The levels: even ones for both quantizers, and then odd ones.
    levels: [u16; 4],
    /// Whether the paths start here that lead to the states 0 and 4, and with which level.
    starts: [u16; 2],
}

impl Step {
    /// Goes back from a state. Gives the state before and the level between them.
    #[inline(always)]
    fn back(&self, state: usize) -> (usize, u16) {
        let is_second = self.is_second[state >> 2 & 1].0[state & 3] as usize & 1;
        let before = 2 * (state & 3) + is_second;
        let is_odd = is_second ^ state >> 2 & 1 ^ state >> 1 & 1;
        let is_nonzero = self.is_nonzero[is_second].0[state & 3] > 0;
        let level = self.levels[2 * is_odd + (state & 1)];
        (before, if is_odd > 0 || is_nonzero { level } else { 0 })
    }

    /// The level with which the path to a state starts, or zero.
    #[inline(always)]
    fn start(&self, state: usize) -> u16 {
        if state & 3 == 0 {
            self.starts[state >> 2 & 1]
        } else {
            0
        }
    }
}

/// The best paths to the eight states: first to 0, 2, 4 and 6, and then to 1, 3, 5 and 7. `N` is
/// the number of rows divided by eight.
#[derive(Clone, Copy)]
struct Paths<const N: usize> {
    costs: [Four<f32>; 2],
    /// The levels on the current diagonal up to 5, with three bits for each row. The highest byte
    /// of the first number says which path of the last diagonal this one comes from.
    levels: [[Four<u32>; 2]; N],
    /// Decides how large levels are written.
    averages: [Four<u32>; 2],
}

/// The number of a path without any levels.
const EMPTY: usize = 8;

/// The place of the number of the last path in `Paths::levels`.
const ORIGIN: u32 = 24;

impl<const N: usize> Paths<N> {
    /// The levels when a diagonal starts.
    const START: [[Four<u32>; 2]; N] = {
        let mut levels = [[Four([0; 4]); 2]; N];
        levels[0] = [
            Four([0, 1 << ORIGIN, 2 << ORIGIN, 3 << ORIGIN]),
            Four([4 << ORIGIN, 5 << ORIGIN, 6 << ORIGIN, 7 << ORIGIN]),
        ];
        levels
    };

    fn new() -> Self {
        let mut levels = [[Four([0; 4]); 2]; N];
        levels[0] = [Four([(EMPTY as u32) << ORIGIN; 4]); 2];
        Paths { costs: [Four([TOO_MUCH; 4]); 2], levels, averages: [Four([0; 4]); 2] }
    }
}

/// What is around the places of a diagonal, by the path on the last diagonal. Each byte is for
/// one row.
struct Surroundings<const N: usize> {
    /// The levels of the last diagonal.
    levels: [[u64; EMPTY + 1]; N],
    /// The contexts from the sums of the levels around each place. The first ones are only for the
    /// three nearest places.
    near: [[[u8; 8]; EMPTY + 1]; N],
    all: [[[u8; 8]; EMPTY + 1]; N],
}

/// Puts numbers of three bits into one byte each.
#[inline(always)]
fn spread(numbers: u32) -> u64 {
    let numbers = u64::from(numbers & 0xFF_FFFF);
    let numbers = (numbers | numbers << 20) & 0x0000_0FFF_0000_0FFF;
    let numbers = (numbers | numbers << 10) & 0x003F_003F_003F_003F;
    (numbers | numbers << 5) & 0x0707_0707_0707_0707
}

impl<const N: usize> Surroundings<N> {
    fn new(place: &Place) -> Self {
        let context = place.context;
        Surroundings {
            levels: [[0; EMPTY + 1]; N],
            near: [[[0; 8]; EMPTY + 1]; N],
            all: [[[context; 8]; EMPTY + 1]; N],
        }
    }

    /// Goes on with the diagonal of a place, after the last one is complete.
    #[inline(always)]
    fn advance(&mut self, paths: &Paths<N>, place: &Place) {
        /// Gives each row the number of the next one.
        #[inline(always)]
        fn next<const N: usize>(lines: &[[u64; 8]; N]) -> [[u64; 8]; N] {
            let mut output = *lines;
            for i in 0..N {
                for path in 0..8 {
                    let after = if i + 1 < N { lines[i + 1][path] } else { 0 };
                    output[i][path] = lines[i][path] >> 8 | after << 56;
                }
            }
            output
        }
        /// Limits numbers to 3. None of them may be larger than 7.
        #[inline(always)]
        fn limited(numbers: u64) -> u64 {
            let is_large = numbers >> 2 & repeat(1);
            (numbers | is_large | is_large << 1) & repeat(3)
        }
        let (mut last, mut older) = ([[0; 8]; N], [[0; 8]; N]);
        for path in 0..8 {
            let (list, place) = (path >> 2, path & 3);
            let origin = (paths.levels[0][list].0[place] >> ORIGIN) as usize;
            for i in 0..N {
                last[i][path] = spread(paths.levels[i][list].0[place]);
                older[i][path] = self.levels[i][origin.min(EMPTY)];
            }
        }
        for i in 0..N {
            self.levels[i][..8].copy_from_slice(&last[i]);
        }
        let (next_last, next_older) = (next(&last), next(&older));
        let mut near = last;
        for i in 0..N {
            for path in 0..8 {
                near[i][path] += next_last[i][path] + next_older[i][path];
            }
        }
        let mut all = near;
        let farthest = next(&next_older);
        for i in 0..N {
            for path in 0..8 {
                all[i][path] = match place.is_low {
                    true => all[i][path] + older[i][path] + farthest[i][path],
                    false => {
                        limited(last[i][path])
                            + limited(next_last[i][path])
                            + limited(next_older[i][path])
                            + limited(older[i][path])
                            + limited(farthest[i][path])
                    }
                };
            }
        }
        // Contexts are half of the sums, rounded up and with a limit.
        let halves = |sums: u64, limit: u8| {
            let halves = (sums + repeat(1)) >> 1 & repeat(0x7F);
            let is_large = ((halves | repeat(0x80)) - repeat(limit)) >> 7 & repeat(1);
            let mask = ((is_large << 7) - is_large) | (is_large << 7);
            halves & !mask | repeat(limit) & mask
        };
        for i in 0..N {
            for path in 0..8 {
                self.near[i][path] = halves(near[i][path], 6).to_le_bytes();
                let contexts = halves(all[i][path], place.context_limit) + repeat(place.context);
                self.all[i][path] = contexts.to_le_bytes();
            }
            self.all[i][EMPTY] = [place.context; 8];
        }
    }
}

/// The same number in each byte.
const fn repeat(value: u8) -> u64 {
    u64::from_ne_bytes([value; 8])
}

/// Four numbers that belong together. Compilers turn work on them into vector instructions.
#[derive(Clone, Copy, Default)]
#[repr(align(16))]
struct Four<T>([T; 4]);

impl Four<f32> {
    #[inline(always)]
    fn plus(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Four([a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]])
    }

    #[inline(always)]
    fn times(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Four([a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]])
    }

    /// The lower one of each two numbers.
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        let min = |a: f32, b: f32| if a < b { a } else { b };
        let (a, b) = (self.0, other.0);
        Four([min(a[0], b[0]), min(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    }

    /// Whether numbers are lower than others. All bits are set if they are.
    #[inline(always)]
    fn is_below(self, other: Self) -> Four<u32> {
        let mask = |a: f32, b: f32| if a < b { u32::MAX } else { 0 };
        let (a, b) = (self.0, other.0);
        Four([mask(a[0], b[0]), mask(a[1], b[1]), mask(a[2], b[2]), mask(a[3], b[3])])
    }
}

impl Four<u32> {
    #[inline(always)]
    fn and(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Four([a[0] & b[0], a[1] & b[1], a[2] & b[2], a[3] & b[3]])
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        let (a, b) = (self.0, other.0);
        Four([a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]])
    }

    /// Takes bits from `a` where they are set here, and otherwise from `b`.
    #[inline(always)]
    fn select(self, a: Self, b: Self) -> Self {
        let not = self.0.map(|mask| !mask);
        self.and(a).or(Four(not).and(b))
    }
}

/// Chooses levels, with room for its steps.
pub struct LevelChooser {
    steps: Vec<Step>,
    levels: Vec<u8>,
    chosen: Vec<u16>,
}

impl Default for LevelChooser {
    fn default() -> Self {
        LevelChooser {
            steps: vec![Step::default(); MAX_COUNT],
            levels: vec![0; STRIDE * 37],
            chosen: vec![0; MAX_COUNT],
        }
    }
}

/// What the errors of the coefficients cost that round to zero. The others are left out because
/// their sum can be so large that it is not exact enough.
fn small_error(task: &Task) -> f32 {
    let mut sums = [0.0; 4];
    for values in task.coefficients.chunks_exact(4) {
        for (sum, &value) in sums.iter_mut().zip(values) {
            let square = value * value;
            *sum += if square < 0.25 { square } else { 0.0 };
        }
    }
    sums.iter().sum::<f32>() * task.weight
}

/// The part of a level that symbols can give, and the rest that follows. With states, the rest
/// counts in steps of two.
#[inline(always)]
fn split_level(level: u32, max: u32, has_states: bool) -> (u32, Option<u32>) {
    match has_states {
        true if level + 1 >= max => {
            let first = max - 1 + ((level + 1 - max) & 1);
            (first, Some((level - first) >> 1))
        }
        false if level >= max => (max, Some(level - max)),
        _ => (level, None),
    }
}

/// Bits of a level and its sign, if the sign has no probabilities. The table has the sign in it.
#[inline(always)]
fn bits_of_level(
    level: u32,
    base: impl Fn(u32) -> f32,
    increase: &[f32; 4],
    is_low: bool,
    has_states: bool,
    average: u32,
) -> f32 {
    let top = if is_low { 5 } else { 3 };
    if level < top {
        return base(level);
    }
    let (first, rest) = split_level(level, top + 3, has_states);
    let bits = base(top) + increase[(first - top) as usize & 3];
    bits + rest.map_or(0.0, |rest| bits_of_rest(rest, average))
}

/// The average after a level.
#[inline(always)]
fn next_average(level: u32, is_low: bool, has_states: bool, average: u32) -> u32 {
    let max = if is_low { 8 } else { 6 };
    if level + 1 < max {
        return average;
    }
    split_level(level, max, has_states).1.map_or(average, |rest| (rest + average) >> 1)
}

/// Goes on to the next states with one more coefficient. There are costs for even and odd levels,
/// and what they add to a line of `Paths::levels`. All lines after that one are still empty.
#[inline(never)]
fn go_on<const N: usize>(
    before: &Paths<N>,
    after: &mut Paths<N>,
    [even_costs, odd_costs]: &[[Four<f32>; 2]; 2],
    (line, words): (usize, &[[Four<u32>; 2]; 2]),
    step: &mut Step,
) {
    /// The states in the order of `Paths`, from those below 4 and the others.
    #[inline(always)]
    fn sort<T: Copy>(low: Four<T>, high: Four<T>) -> [Four<T>; 2] {
        let (a, b) = (low.0, high.0);
        [Four([a[0], a[2], b[0], b[2]]), Four([a[1], a[3], b[1], b[3]])]
    }
    let [a, b] = before.costs;
    let (first, second) =
        (a.plus(mix(even_costs[0], odd_costs[0])), b.plus(mix(odd_costs[1], even_costs[1])));
    let low_mask = second.is_below(first);
    let low = second.min(first);
    let (first, second) =
        (a.plus(mix(odd_costs[0], even_costs[0])), b.plus(mix(even_costs[1], odd_costs[1])));
    let high_mask = second.is_below(first);
    let high = second.min(first);
    after.costs = sort(low, high);
    step.is_second = [low_mask, high_mask];
    for i in 0..line {
        let [a, b] = before.levels[i];
        after.levels[i] = sort(low_mask.select(b, a), high_mask.select(b, a));
    }
    let [a, b] = before.levels[line];
    let low = low_mask.select(b.or(words[0][1]), a.or(words[0][0]));
    let high = high_mask.select(b.or(words[1][1]), a.or(words[1][0]));
    after.levels[line] = sort(low, high);
}

/// The first half of one list, and the second half of another one.
#[inline(always)]
const fn mix<T: Copy>(a: Four<T>, b: Four<T>) -> Four<T> {
    Four([a.0[0], a.0[1], b.0[2], b.0[3]])
}

/// What `go_on` needs for levels of zero and one, by the row in its line.
static ZERO_OR_ONE: [[[Four<u32>; 2]; 2]; 8] = {
    let mut all = [[[Four([0; 4]); 2]; 2]; 8];
    let mut row = 0;
    while row < 8 {
        let (zeros, ones) = (Four([0; 4]), Four([1 << (3 * row); 4]));
        all[row] = [[mix(zeros, ones), mix(ones, zeros)], [mix(ones, zeros), mix(zeros, ones)]];
        row += 1;
    }
    all
};

/// What decides how the next large levels are written.
#[inline(never)]
fn averages<const N: usize>(before: &Paths<N>, step: &Step, is_low: bool) -> [Four<u32>; 2] {
    let mut averages = [Four([0; 4]); 2];
    for state in 0..8 {
        let (from, level) = step.back(state);
        let average = before.averages[from & 1].0[from >> 1 & 3];
        averages[state & 1].0[state >> 1] = next_average(level.into(), is_low, true, average);
    }
    averages
}

/// Finds the state with the lowest cost.
#[inline(always)]
fn best_state(states: &[Four<f32>; 2]) -> (usize, f32) {
    let [even, odd] = [states[0].0, states[1].0];
    let mut best = (0, TOO_MUCH);
    for n in 0..4 {
        if even[n] < best.1 {
            best = (2 * n, even[n]);
        }
        if odd[n] < best.1 {
            best = (2 * n + 1, odd[n]);
        }
    }
    best
}

impl LevelChooser {
    /// Finds the levels with the lowest cost for a transform that has some. Gives nothing if all
    /// coefficients are close to zero.
    pub fn choose(&mut self, task: &Task, costs: &CoefficientCosts) -> Option<Choice> {
        let places = places(task.coded, task.class, task.plane > 0);
        let sizes = &task.coefficients[..places.len()];
        let last =
            places.iter().rposition(|place| sizes[usize::from(place.position)].abs() >= 0.5)?;
        let counts = task.counts(costs);
        match task.has_states {
            true => match task.coded.height() {
                ..=8 => self.walk_states::<1>(task, costs, &counts, &places[..=last]),
                16 => self.walk_states::<2>(task, costs, &counts, &places[..=last]),
                _ => self.walk_states::<4>(task, costs, &counts, &places[..=last]),
            },
            false => self.walk(task, costs, &counts, places, last),
        }
    }

    /// Finds the best way through the eight states. `N` is the number of rows divided by eight.
    fn walk_states<const N: usize>(
        &mut self,
        task: &Task,
        costs: &CoefficientCosts,
        counts: &CountCosts,
        places: &[Place],
    ) -> Option<Choice> {
        let table = &costs.luma[task.size_context];
        let weight = task.weight;
        let mut around = Surroundings::<N>::new(places.last()?);
        // The paths before and after a coefficient take turns.
        let mut paths = [Paths::<N>::new(); 2];
        let mut has_averages = false;
        // What the errors of all coefficients after the current one cost if they are zero.
        let mut zero_error = 0.0;
        // The same for all coefficients that round to zero, without those that were visited.
        let mut small_error = small_error(task);
        for (i, place) in places.iter().enumerate().rev() {
            if place.ends_diagonal {
                around.advance(&paths[!i & 1], place);
                for paths in &mut paths {
                    paths.levels = Paths::START;
                }
            }
            let [first, second] = &mut paths;
            let (before, next) = if i & 1 > 0 { (&*first, second) } else { (&*second, first) };
            let coefficient = task.coefficients[usize::from(place.position)];
            let size = coefficient.abs();
            let own_error = size * size * weight;
            let row = usize::from(place.row);
            let (line, shift) = ((row >> 3).min(N - 1), 3 * (row as u32 & 7));
            let is_low = place.is_low;
            let contexts = &around.all[line];
            let origin = |path: usize| {
                let first = before.levels[0][path >> 2 & 1].0[path & 3];
                ((first >> ORIGIN) as usize).min(EMPTY)
            };
            let base = |path: usize| {
                &table.levels[usize::from(contexts[origin(path)][row & 7]) % table.levels.len()]
            };
            let bases = [base(0), base(1), base(2), base(3), base(4), base(5), base(6), base(7)];
            // Bits for levels with an even and an odd number, for a list of paths.
            let bits = |list: usize, even: u32, odd: u32| {
                let [even, odd] = [even as usize & 7, odd as usize & 7];
                let [a, b, c, d] = [
                    bases[4 * list],
                    bases[4 * list + 1],
                    bases[4 * list + 2],
                    bases[4 * list + 3],
                ];
                Four([a[even][0], b[odd][1], c[even][0], d[odd][1]])
            };
            let zeros = [bits(0, 0, 0), bits(1, 0, 0)].map(|bits| bits.plus(Four([own_error; 4])));

            let step = &mut self.steps[i];
            if size < 0.5 && i > 0 {
                // Only zero and one are possible.
                let errors = [size - 1.0, size - 0.5].map(|error| error * error * weight);
                let errors = Four([errors[0], errors[1], errors[0], errors[1]]);
                let ones = [bits(0, 1, 1), bits(1, 1, 1)].map(|bits| bits.plus(errors));
                step.levels = [0, 0, 1, 1];
                step.starts = [0; 2];
                small_error -= own_error;
                go_on(before, next, &[zeros, ones], (line, &ZERO_OR_ONE[row & 7]), step);
                if has_averages {
                    next.averages = averages(before, step, is_low);
                }
            } else {
                let below = [size as i32, (size + 0.5) as i32];
                let numbers =
                    [(below[0] + 1) & !1, (below[1] + 1) & !1, below[0] | 1, below[1] | 1];
                let errors = Four([
                    numbers[0] as f32 - size,
                    numbers[1] as f32 - 0.5 - size,
                    numbers[2] as f32 - size,
                    numbers[3] as f32 - 0.5 - size,
                ]);
                let errors = errors.times(errors).times(Four([weight; 4])).0;
                let numbers = numbers.map(|level| level as u32);
                let sign_bits = match place.has_sign_context {
                    true => {
                        let is_negative = usize::from(coefficient < 0.0);
                        costs.dc_signs[0][task.sign_context][is_negative] - 1.0
                    }
                    false => 0.0,
                };
                let even_errors = [0, 1].map(|n| match numbers[n] {
                    0 => TOO_MUCH,
                    _ => errors[n] + sign_bits,
                });
                let odd_errors = [errors[2] + sign_bits, errors[3] + sign_bits];
                let top = if is_low { 5 } else { 3 };
                let (evens, odds);
                if numbers[1].max(numbers[3]) < top {
                    evens = [bits(0, numbers[0], numbers[1]), bits(1, numbers[0], numbers[1])];
                    odds = [bits(0, numbers[2], numbers[3]), bits(1, numbers[2], numbers[3])];
                } else {
                    let (mut all_evens, mut all_odds) = ([Four([0.0; 4]); 2], [Four([0.0; 4]); 2]);
                    for path in 0..8 {
                        let near = usize::from(around.near[line][origin(path)][row & 7]);
                        let increase = match is_low {
                            true => &costs.increase_low[if i == 0 { 0 } else { 7 } + near],
                            false => &costs.increase_high[near],
                        };
                        let average = before.averages[path >> 2].0[path & 3];
                        let base = |level: u32| bases[path][level as usize & 7][path & 1];
                        let bits = |level: u32| match level {
                            0 => 0.0,
                            _ => bits_of_level(level, base, increase, is_low, true, average),
                        };
                        all_evens[path >> 2].0[path & 3] = bits(numbers[path & 1]);
                        all_odds[path >> 2].0[path & 3] = bits(numbers[2 + (path & 1)]);
                    }
                    (evens, odds) = (all_evens, all_odds);
                }
                let errors = Four([even_errors[0], even_errors[1], even_errors[0], even_errors[1]]);
                let evens = evens.map(|bits| bits.plus(errors));
                let errors = Four([odd_errors[0], odd_errors[1], odd_errors[0], odd_errors[1]]);
                let odds = odds.map(|bits| bits.plus(errors));
                // Even levels can always be zero.
                step.is_nonzero = [evens[0].is_below(zeros[0]), evens[1].is_below(zeros[1])];
                step.levels = numbers.map(|level| level as u16);
                step.starts = [0; 2];
                let words = numbers.map(|level| level.min(5) << shift);
                let even_words = Four([words[0], words[1], words[0], words[1]]);
                let odd_words = Four([words[2], words[3], words[2], words[3]]);
                let [a, b] = step.is_nonzero.map(|mask| mask.and(even_words));
                let words = [
                    [mix(a, odd_words), mix(odd_words, b)],
                    [mix(odd_words, a), mix(b, odd_words)],
                ];
                let lowest = [evens[0].min(zeros[0]), evens[1].min(zeros[1])];
                go_on(before, next, &[lowest, odds], (line, &words), step);
                if has_averages || numbers[3] > 4 {
                    has_averages = true;
                    next.averages = averages(before, step, is_low);
                }

                // Everything after this coefficient could be zero.
                if size >= 0.5 && (i > 0 || task.extra[0] < TOO_MUCH) {
                    let extra = match i {
                        0 => task.extra[0],
                        _ if i < task.limit => task.extra[1],
                        _ => task.extra[2],
                    };
                    let start = zero_error + counts.get(i + 1) + extra + sign_bits;
                    let last_context = usize::from(place.last_context) & 3;
                    let (base, increase) = match is_low {
                        true => {
                            let context = if i == 0 { 0 } else { 7 };
                            (&table.last_low[last_context], &costs.increase_low[context])
                        }
                        false => (&table.last_high[last_context], &costs.increase_high[0]),
                    };
                    for parity in 0..2 {
                        let level = numbers[2 * parity];
                        if level == 0 {
                            continue;
                        }
                        let base = |level: u32| base[level as usize & 7][0];
                        let bits = bits_of_level(level, base, increase, is_low, true, 0);
                        let error = level as f32 - size;
                        let cost = start + bits + error * error * weight;
                        // These lead to the states 0 and 4.
                        if cost < next.costs[0].0[2 * parity] {
                            next.costs[0].0[2 * parity] = cost;
                            for levels in &mut next.levels {
                                levels[0].0[2 * parity] = 0;
                            }
                            next.levels[line][0].0[2 * parity] = level.min(5) << shift;
                            next.levels[0][0].0[2 * parity] |= (EMPTY as u32) << ORIGIN;
                            next.averages[0].0[2 * parity] = next_average(level, is_low, true, 0);
                            step.starts[parity] = level as u16;
                        }
                    }
                }
                if size < 0.5 {
                    small_error -= own_error;
                }
            }
            zero_error += own_error;
        }

        let (mut state, best) = best_state(&paths[0].costs);
        if best >= TOO_MUCH {
            return None;
        }
        let mut count = 0;
        for (chosen, step) in self.chosen.iter_mut().zip(&self.steps[..places.len()]) {
            count += 1;
            let start = step.start(state);
            if start > 0 {
                *chosen = start;
                break;
            }
            (state, *chosen) = step.back(state);
        }
        Some(Choice { count, cost: best + small_error })
    }

    /// Chooses one level after the other, starting with the last one.
    fn walk(
        &mut self,
        task: &Task,
        costs: &CoefficientCosts,
        counts: &CountCosts,
        places: &[Place],
        last: usize,
    ) -> Option<Choice> {
        const DOWN: usize = STRIDE;
        let is_chroma = task.plane > 0;
        let table = if is_chroma { &costs.chroma } else { &costs.luma[task.size_context] };
        let is_one_dimensional = task.class != TxClass::TwoD;
        // For chroma, both planes have their own contexts.
        let plane_context = if task.plane == 2 && !is_one_dimensional { 4 } else { 0 };
        let height = task.coded.height();
        self.levels[..STRIDE * (height + 4)].fill(0);
        let (near, far): ([usize; 3], [usize; 3]) = match (task.class, is_chroma) {
            (TxClass::TwoD, _) => ([1, DOWN, DOWN + 1], [2, 2 * DOWN, 0]),
            (_, true) => ([1, DOWN, 0], [0; 3]),
            (TxClass::Horizontal, _) => ([1, DOWN, 2], [3, 4, 0]),
            (TxClass::Vertical, _) => ([1, DOWN, 2 * DOWN], [3 * DOWN, 4 * DOWN, 0]),
        };
        // How many of them count.
        let (near_count, far_count) = match (task.class, is_chroma) {
            (TxClass::TwoD, true) => (3, 0),
            (_, true) => (2, 0),
            _ => (3, 2),
        };
        let weight = task.weight;
        let (mut cost, mut average, mut count) = (TOO_MUCH, 0, 0);
        let mut zero_error = 0.0;
        let mut small_error = small_error(task);
        for i in (0..=last).rev() {
            let place = &places[i];
            let coefficient = task.coefficients[usize::from(place.position)];
            let size = coefficient.abs();
            let own_error = size * size * weight;
            // Sizes just below one half must not round up.
            let nearest = if size < 0.5 { 0 } else { (size + 0.5) as u32 };
            let index = usize::from(place.index);
            let mut chosen = 0;
            if cost < TOO_MUCH {
                let levels = &self.levels[index..][..4 * STRIDE + 1];
                let limit = if place.is_low { 5 } else { 3 };
                let mut near_sum = 0;
                let mut sum = 0;
                for (n, &offset) in near[..near_count].iter().enumerate() {
                    let level = levels[offset];
                    near_sum += level;
                    // Farther levels in the same line always have the lower limit.
                    let limit = if is_one_dimensional && n == 2 { 3 } else { limit };
                    sum += level.min(limit);
                }
                for &offset in &far[..far_count] {
                    sum += levels[offset].min(if is_one_dimensional { 3 } else { limit });
                }
                let context = usize::from((sum + 1) >> 1).min(place.context_limit.into());
                let context = usize::from(place.context) + plane_context + context;
                let base = &table.levels[context % table.levels.len()];
                let base = |level: u32| base[level as usize & 7][0];
                let zero = cost + base(0) + own_error;
                if nearest == 0 {
                    cost = zero;
                } else {
                    let context = usize::from((near_sum + 1) >> 1).min(6);
                    let is_dc = i == 0 && !is_one_dimensional;
                    let increase = match (is_chroma, place.is_low) {
                        (true, _) => &costs.increase_chroma[context.min(3)],
                        (_, true) => &costs.increase_low[if is_dc { context } else { context + 7 }],
                        (_, false) => &costs.increase_high[context],
                    };
                    let mut best = zero;
                    let sign_bits = self.sign_bits(task, costs, place, coefficient);
                    for level in [nearest, nearest - 1] {
                        if level == 0 {
                            continue;
                        }
                        let error = (level as f32 - size) * (level as f32 - size) * weight;
                        let bits = match is_chroma && place.is_low {
                            true => bits_of_low_chroma(level, base, average),
                            false => {
                                bits_of_level(level, base, increase, place.is_low, false, average)
                            }
                        };
                        let own = cost + bits + sign_bits + error;
                        if own < best {
                            best = own;
                            chosen = level;
                        }
                    }
                    cost = best;
                }
            }
            if nearest > 0 && (i > 0 || task.extra[0] < TOO_MUCH) {
                let extra = match i {
                    0 => task.extra[0],
                    _ if i < task.limit => task.extra[1],
                    _ => task.extra[2],
                };
                let sign_bits = self.sign_bits(task, costs, place, coefficient);
                let start = zero_error + counts.get(i + 1) + extra + sign_bits;
                let base = match place.is_low {
                    true => &table.last_low[usize::from(place.last_context) & 3],
                    false => &table.last_high[usize::from(place.last_context) & 3],
                };
                let base = |level: u32| base[level as usize & 7][0];
                let is_dc = i == 0 && !is_one_dimensional;
                let increase = match (is_chroma, place.is_low) {
                    (true, _) => &costs.increase_chroma[0],
                    (_, true) => &costs.increase_low[if is_dc { 0 } else { 7 }],
                    (_, false) => &costs.increase_high[0],
                };
                for level in [nearest, nearest - 1] {
                    if level == 0 {
                        continue;
                    }
                    let error = (level as f32 - size) * (level as f32 - size) * weight;
                    let bits = match is_chroma && place.is_low {
                        true => bits_of_low_chroma(level, base, 0),
                        false => bits_of_level(level, base, increase, place.is_low, false, 0),
                    };
                    let own = start + bits + error;
                    if own < cost {
                        cost = own;
                        chosen = level;
                        average = 0;
                        if count > 0 {
                            self.levels[..STRIDE * height].fill(0);
                        }
                        count = i + 1;
                    }
                }
            }
            self.chosen[i] = chosen as u16;
            if chosen > 0 {
                self.levels[index] = chosen.min(5) as u8;
                average = match is_chroma && place.is_low {
                    true if chosen >= 5 => (chosen - 5 + average) >> 1,
                    true => average,
                    false => next_average(chosen, place.is_low, false, average),
                };
            }
            zero_error += own_error;
            if nearest == 0 {
                small_error -= own_error;
            }
        }
        let cost = cost + small_error;
        (count > 0).then_some(Choice { count, cost })
    }

    fn sign_bits(
        &self,
        task: &Task,
        costs: &CoefficientCosts,
        place: &Place,
        coefficient: f32,
    ) -> f32 {
        // Only luma signs have probabilities.
        if !place.has_sign_context || task.plane > 0 {
            return 0.0;
        }
        let context = if place.position == 0 { task.sign_context } else { 0 };
        costs.dc_signs[0][context][usize::from(coefficient < 0.0)] - 1.0
    }

    /// Writes the values for the levels that were chosen last. The other values of the transform
    /// become zero.
    pub fn read(&self, task: &Task, choice: &Choice, values: &mut [i32]) {
        let places = places(task.coded, task.class, task.plane > 0);
        let values = &mut values[..places.len()];
        values.fill(0);
        let mut state = 0;
        let chosen = self.chosen[..choice.count].iter().zip(places);
        for (&level, place) in chosen.rev() {
            let mut value = i32::from(level);
            if task.has_states {
                if value > 0 {
                    value = 2 * value - i32::from(state >> 1 & 1);
                }
                state = NEXT_STATE[usize::from(state)][usize::from(level) & 1];
            }
            let position = usize::from(place.position);
            values[position] = if task.coefficients[position] < 0.0 { -value } else { value };
        }
    }
}

/// The first chroma coefficients have no second symbol for large levels.
#[inline(always)]
fn bits_of_low_chroma(level: u32, base: impl Fn(u32) -> f32, average: u32) -> f32 {
    match level {
        ..5 => base(level),
        _ => base(5) + bits_of_rest(level - 5, average),
    }
}

/// Adds up the bits for a transform of 4x4 differences that loses nothing. `zero_bits` are those for
/// whether there are any coefficients, first for no and then for yes.
pub fn bits_of_square(
    values: &[i32; 16],
    plane: usize,
    costs: &CoefficientCosts,
    counts: &CountCosts,
    zero_bits: [f32; 2],
) -> f32 {
    let is_chroma = plane > 0;
    let places: &[Place; 16] = match places(TxSize::T4X4, TxClass::TwoD, is_chroma).try_into() {
        Ok(places) => places,
        Err(_) => unreachable!("there are 16 coefficients"),
    };
    let last = places.iter().rposition(|place| values[usize::from(place.position) % 16] != 0);
    let Some(last) = last else { return zero_bits[0] };

    // Each byte is for one level, up to 5 or up to 3. There are zeros around them.
    let mut rows = [[0u64; 6]; 2];
    for (y, values) in values.chunks_exact(4).enumerate() {
        let mut bytes = [0; 8];
        bytes.iter_mut().zip(values).for_each(|(b, value)| *b = value.unsigned_abs().min(5) as u8);
        rows[0][y] = u64::from_le_bytes(bytes);
        bytes.iter_mut().for_each(|byte| *byte = (*byte).min(3));
        rows[1][y] = u64::from_le_bytes(bytes);
    }
    // The contexts are half of the sums of the levels nearby, rounded up.
    let halve = |sums: u64| (sums + repeat(1)) >> 1 & repeat(0x7F);
    let mut near = [0u8; 32];
    let mut contexts = [[0u8; 32]; 2];
    for (rows, contexts) in rows.iter().zip(&mut contexts) {
        for y in 0..4 {
            let mut sums = (rows[y] >> 8) + rows[y + 1] + (rows[y + 1] >> 8);
            if !is_chroma {
                sums += (rows[y] >> 16) + rows[y + 2];
            }
            contexts[8 * y..8 * y + 8].copy_from_slice(&halve(sums).to_le_bytes());
        }
    }
    for y in 0..4 {
        let sums = (rows[0][y] >> 8) + rows[0][y + 1] + (rows[0][y + 1] >> 8);
        near[8 * y..8 * y + 8].copy_from_slice(&halve(sums).to_le_bytes());
    }

    let table = if is_chroma { &costs.chroma } else { &costs.luma[0] };
    let plane_context = if plane == 2 { 4 } else { 0 };
    let mut bits = zero_bits[1] + counts.get(last + 1);
    let mut average = 0;
    for (i, place) in places[..=last].iter().enumerate().rev() {
        let position = usize::from(place.position) % 16;
        let level = values[position].unsigned_abs();
        let index = (position + (position & !3)) % 32;
        let base = if i == last {
            let last_context = usize::from(place.last_context) & 3;
            if place.is_low {
                &table.last_low[last_context]
            } else {
                &table.last_high[last_context]
            }
        } else {
            let context = contexts[usize::from(!place.is_low)][index].min(place.context_limit);
            &table.levels[(usize::from(place.context + context) + plane_context) % 64]
        };
        let base = |level: u32| base[level as usize & 7][0];
        if level < if place.is_low { 5 } else { 3 } {
            bits += base(level);
            continue;
        }
        if is_chroma && place.is_low {
            bits += bits_of_low_chroma(level, base, average);
            average = (level - 5 + average) >> 1;
            continue;
        }
        let near = usize::from(near[index].min(6));
        let increase = match (is_chroma, place.is_low) {
            (true, _) => &costs.increase_chroma[near.min(3)],
            (_, true) => &costs.increase_low[if i == 0 { near } else { near + 7 }],
            (_, false) => &costs.increase_high[near],
        };
        bits += bits_of_level(level, base, increase, place.is_low, false, average);
        average = next_average(level, place.is_low, false, average);
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::super::costs::CoefficientCosts;
    use super::*;
    use crate::cdf::Cdfs;
    use crate::encode::tests::Random;

    /// Counts the bits of levels and what their errors cost, one coefficient after the other.
    fn cost_of(task: &Task, costs: &CoefficientCosts, values: &[i32], count: usize) -> f32 {
        let (width, height) = (task.coded.width(), task.coded.height());
        let is_chroma = task.plane > 0;
        let table = if is_chroma { &costs.chroma } else { &costs.luma[task.size_context] };
        let places = places(task.coded, task.class, is_chroma);
        let extra = match count {
            1 => task.extra[0],
            _ if count <= task.limit => task.extra[1],
            _ => task.extra[2],
        };
        let mut cost = task.counts(costs).get(count) + extra;
        let mut levels = vec![0; width * height];
        let (mut state, mut average) = (0, 0);
        for (i, place) in places.iter().enumerate().rev() {
            let position = usize::from(place.position);
            let coefficient = task.coefficients[position];
            let value = values[position];
            if i >= count {
                assert_eq!(value, 0);
                cost += coefficient * coefficient * task.weight;
                continue;
            }
            let (row, column) = (position / width, position % width);
            let around = |down: usize, right: usize, limit: u32| {
                let is_inside = row + down < height && column + right < width;
                if is_inside {
                    levels[(row + down) * width + column + right].min(limit)
                } else {
                    0
                }
            };
            let limit = if place.is_low { 5 } else { 3 };
            let near = around(0, 1, 5) + around(1, 0, 5);
            let sum = around(0, 1, limit) + around(1, 0, limit);
            let (near, sum) = match (task.class, is_chroma) {
                (TxClass::TwoD, true) => (near + around(1, 1, 5), sum + around(1, 1, limit)),
                (TxClass::TwoD, false) => (
                    near + around(1, 1, 5),
                    sum + around(1, 1, limit) + around(0, 2, limit) + around(2, 0, limit),
                ),
                (_, true) => (near, sum),
                (TxClass::Horizontal, _) => {
                    (near + around(0, 2, 5), sum + (2..5).map(|n| around(0, n, 3)).sum::<u32>())
                }
                (TxClass::Vertical, _) => {
                    (near + around(2, 0, 5), sum + (2..5).map(|n| around(n, 0, 3)).sum::<u32>())
                }
            };
            let shift = i32::from(task.has_states) * (state as i32 >> 1 & 1);
            let level = match task.has_states {
                true => (value.abs() + shift) / 2,
                false => value.abs(),
            } as u32;
            let plane_context = if task.plane == 2 && task.class == TxClass::TwoD { 4 } else { 0 };
            let context = usize::from(place.context)
                + plane_context
                + (sum as usize).div_ceil(2).min(place.context_limit.into());
            let is_last = i == count - 1;
            let base = match (is_last, place.is_low) {
                (true, true) => &table.last_low[usize::from(place.last_context)],
                (true, false) => &table.last_high[usize::from(place.last_context)],
                (false, _) => &table.levels[context],
            };
            let base = |level: u32| base[level as usize][shift as usize];
            let near = (near as usize).div_ceil(2).min(6);
            let is_dc = i == 0 && task.class == TxClass::TwoD;
            let increase = match (is_chroma, place.is_low) {
                (true, _) => &costs.increase_chroma[near.min(3)],
                (_, true) => &costs.increase_low[if is_dc { near } else { near + 7 }],
                (_, false) => &costs.increase_high[near],
            };
            let bits = match is_chroma && place.is_low {
                true => bits_of_low_chroma(level, base, average),
                false => {
                    bits_of_level(level, base, increase, place.is_low, task.has_states, average)
                }
            };
            let unit = if task.has_states { 0.5 } else { 1.0 };
            let error = coefficient - value as f32 * unit;
            cost += bits + error * error * task.weight;
            if level > 0 && place.has_sign_context && !is_chroma {
                let context = if i == 0 { task.sign_context } else { 0 };
                cost += costs.dc_signs[0][context][usize::from(value < 0)] - 1.0;
            }
            average = match is_chroma && place.is_low {
                true if level >= 5 => (level - 5 + average) >> 1,
                true => average,
                false => next_average(level, place.is_low, task.has_states, average),
            };
            state = usize::from(NEXT_STATE[state][level as usize & 1]);
            levels[position] = level;
        }
        cost
    }

    #[test]
    fn costs_are_exact() {
        let cdfs = Cdfs::new(120, false);
        let costs = CoefficientCosts::new(&cdfs.coeffs);
        let mut chooser = LevelChooser::default();
        let mut random = Random::new(5);
        let classes = [TxClass::TwoD, TxClass::Horizontal, TxClass::Vertical];
        for round in 0..2000 {
            let class = classes[(round % 5 / 3 + round % 2) % 3];
            // Transforms in one direction have up to 16 rows and columns.
            let largest = if class == TxClass::TwoD { 4 } else { 3 };
            let coded = TxSize::new(2 + random.below(largest), 2 + random.below(largest));
            let plane = if round % 3 == 0 { 1 + round % 2 } else { 0 };
            let scale = [0.7, 2.0, 5.0, 40.0][random.below(4)];
            let coefficients: Vec<f32> = (0..coded.width() * coded.height())
                .map(|position| {
                    let distance = position / coded.width() + position % coded.width();
                    let size = scale * (-(distance as f32) * 0.2).exp();
                    (random.below(2001) as f32 / 1000.0 - 1.0) * size
                })
                .collect();
            let task = Task {
                coefficients: &coefficients,
                coded,
                class,
                plane,
                is_copy: plane == 0 && round % 7 == 0,
                has_states: plane == 0 && class == TxClass::TwoD && round % 4 > 0,
                weight: [4.0, 10.0][random.below(2)],
                size_context: random.below(5),
                sign_context: random.below(3),
                extra: [1.0, 2.0, 3.0],
                limit: [0, 20][random.below(2)],
            };
            let Some(choice) = chooser.choose(&task, &costs) else { continue };
            let mut values = vec![0; coefficients.len()];
            chooser.read(&task, &choice, &mut values);
            let cost = cost_of(&task, &costs, &values, choice.count);
            assert!(
                (cost - choice.cost).abs() < 0.01 + cost * 1e-4,
                "round {round}, {coded:?}, {class:?}, plane {plane}, {} coefficients: {cost} instead of {}",
                choice.count,
                choice.cost
            );
        }
    }

    /// Counts the bits of squares without any loss in both ways.
    #[test]
    fn squares_are_exact() {
        let cdfs = Cdfs::new(0, false);
        let mut costs = CoefficientCosts::new(&cdfs.coeffs);
        // These are not in the sum.
        costs.dc_signs = [[[1.0; 2]; 3]; 2];
        let mut random = Random::new(6);
        for round in 0..1000 {
            let plane = round % 3;
            let largest = [2, 5, 30, 300][random.below(4)];
            let values = std::array::from_fn(|i| {
                random.below(2 * largest / (i / 4 + i % 4 + 1) + 1) as i32
                    - (largest / (i / 4 + i % 4 + 1)) as i32
            });
            let counts = costs.for_counts(if plane > 0 { 2 } else { 0 }, TxSize::T4X4);
            let bits = bits_of_square(&values, plane, &costs, &counts, [0.0, 2.0]);
            let places = places(TxSize::T4X4, TxClass::TwoD, plane > 0);
            let last = places.iter().rposition(|place| values[usize::from(place.position)] != 0);
            let expected = last.map_or(0.0, |last| {
                let task = Task {
                    coefficients: &values.map(|value| value as f32),
                    coded: TxSize::T4X4,
                    class: TxClass::TwoD,
                    plane,
                    is_copy: false,
                    has_states: false,
                    weight: 1.0,
                    size_context: 0,
                    sign_context: 0,
                    extra: [2.0; 3],
                    limit: 0,
                };
                cost_of(&task, &costs, &values, last + 1)
            });
            assert!((bits - expected).abs() < 0.01, "{values:?}: {bits} instead of {expected}");
        }
    }
}
