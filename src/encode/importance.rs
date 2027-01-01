//! Finds out how much later frames depend on each part of a frame.
//!
//! Detail that is lost in a frame is also missing in all frames that are predicted from it, unless
//! they get it with new bits. So bits for things that stay the same for a while bring more than
//! those for things that are only seen once.

use super::copies::Offset;
use super::frame::Original;
use super::group::{steps, Step, BASE_LEVEL, GROUP_SIZE};
use super::logarithm::{exp2, log2};
use super::motion::{guess_motion, Guesses};
use super::pyramid::SmallPlane;
use super::threads::Threads;
use crate::grid::Grid;
use crate::simd::{dispatch, Bytes, Ints, Simd};
use std::borrow::Cow;
use std::sync::Arc;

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
    /// How much the block differs from each of them, see `relative_error`.
    errors: [f32; 2],
}

/// How a block differs from a frame that can be many frames before.
#[derive(Clone, Copy, Default)]
struct Change {
    offset: Offset,
    /// If this is 1, half of the detail that was lost in the other frame is also missing here.
    error: f32,
}

/// So many frames after a group show how long things stay.
pub(super) const LOOK_AHEAD: usize = GROUP_SIZE;

/// The frames that follow after a group in the same scene.
pub(super) struct Later {
    /// How the last frame of the next group differs from that of the group.
    next: Grid<Change>,
    /// How it differs from the frame before the group.
    across: Grid<Change>,
    /// How many frames the next group has, and how many follow after that. A full group is 1.
    parts: [f32; 2],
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
    pub fn new(frames: &[&Original], step: f32, threads: &Threads) -> Self {
        let compare = |position: Position| {
            let others = position.others.map(|other| {
                let (frame, other) = (frames[position.index], other?);
                // This has been needed before, to find new scenes.
                let known = frame.motion.as_ref().filter(|_| other + 1 == position.index);
                let find = || Cow::Owned(guess_motion(&frame.luma, &frames[other].luma));
                Some((frames[other], known.map_or_else(find, Cow::Borrowed)))
            });
            (position, compare(frames[position.index], others, step))
        };
        Comparison {
            size: blocks_of(frames[0]),
            frames: threads.in_parallel(positions(frames.len() - 1), compare),
        }
    }

    /// Finds out how important the parts of the frames are. The first ones are those of the frame
    /// before the group. The scene can end with the group, or go on.
    pub fn importance(&self, later: Option<&Later>) -> Vec<Importance> {
        let (rows, columns) = self.size;
        let mut importance = vec![Grid::new(rows, columns, 1.0); self.frames.len() + 1];
        // Frames that are encoded late depend on earlier ones.
        for (i, (position, blocks)) in self.frames.iter().enumerate().rev() {
            let mut own = std::mem::take(&mut importance[position.index]);
            let mut all = None;
            if i == 0 {
                all = later.map(|later| later.look_ahead(&mut own, &importance[0], blocks));
            }
            let passed = all.as_ref().unwrap_or(&own);
            for place in (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column))) {
                let block = &blocks[place];
                for (list, other) in position.others.iter().enumerate() {
                    let amount = passed[place] * block.shares[list];
                    if let (Some(other), true) = (other, amount > 0.0) {
                        spread(&mut importance[*other], place, block.offsets[list], amount);
                    }
                }
            }
            if i > 0 {
                self.ignore_noise(position, blocks, &mut own);
            }
            importance[position.index] = own;
        }
        importance
    }

    /// Lowers the importance of a frame where most of what is new in it is noise. Frames that depend
    /// on it have other noise, so they get nothing from that. And everything else is already in the
    /// frames that this one is predicted from.
    fn ignore_noise(&self, position: &Position, blocks: &Grid<Dependence>, own: &mut Importance) {
        /// With this share of noise, nothing of the importance is left. If there is nothing but noise,
        /// the share is about the same.
        const LIMIT: f32 = 0.5;
        let Some(noise) = self.noise(position.index) else { return };
        for (own, (block, noise)) in own.values_mut().zip(blocks.values().zip(noise.values())) {
            if noise.is_finite() {
                let errors = block.errors;
                let share = noise / (errors[0].min(errors[1]).powi(2) + 1e-4);
                *own = 1.0 + (*own - 1.0) * (1.0 - (share / LIMIT).powi(2)).max(0.0);
            }
        }
    }

    /// Estimates how much noise is in the blocks of a frame, as the square of an error like those in
    /// `Dependence`. The frames right before and after it have about as much noise, but not the
    /// same, so it causes one half of the squared differences. If something moves or changes on one
    /// side, only the other side counts.
    fn noise(&self, index: usize) -> Option<Grid<f32>> {
        let (rows, columns) = self.size;
        let sides = self.frames.iter().filter_map(|(position, blocks)| {
            let is_next = position.index.abs_diff(index) == 1;
            let list = position.others.iter().position(|&other| is_next && other == Some(index))?;
            let [mut sums, mut counts] = [(); 2].map(|_| Grid::new(rows, columns, 0.0));
            for place in (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column))) {
                let Dependence { offsets, errors, .. } = blocks[place];
                spread(&mut sums, place, offsets[list], errors[list].powi(2));
                spread(&mut counts, place, offsets[list], 1.0);
            }
            for (sum, &count) in sums.values_mut().zip(counts.values()) {
                *sum = if count > 0.1 { 0.5 * *sum / count } else { f32::INFINITY };
            }
            Some(sums)
        });
        sides.reduce(|mut least, side| {
            for (least, &side) in least.values_mut().zip(side.values()) {
                *least = least.min(side);
            }
            least
        })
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

impl Later {
    /// Looks at the frames of the scene that follow after a group. The group ends with `last`, and
    /// `before` is the frame in front of it. There are `count` frames until the scene ends, and
    /// `next` are the first ones.
    pub fn new(
        [before, last]: [&Original; 2],
        next: &[Arc<Original>],
        count: usize,
        step: f32,
        threads: &Threads,
    ) -> Option<Self> {
        let known = count.min(next.len()).min(LOOK_AHEAD);
        let end = &next[known.checked_sub(1)?];
        let part = |count: usize| count.min(GROUP_SIZE) as f32 / GROUP_SIZE as f32;
        let compare = |other: &Original| compare_with(end, other, step);
        let mut changes = threads.in_parallel(vec![last, before], compare).into_iter();
        let (next, across) = (changes.next()?, changes.next()?);
        Some(Later { next, across, parts: [part(known), part(count - known)] })
    }

    /// Changes the importance of the last frame of a group, so that it is not only for the group.
    /// `first` is the importance of the frame before the group, and `blocks` tells how the last frame
    /// depends on that. The result is what all later frames take from the last one. That is what
    /// matters for the frame before the group, because the last frame passes on what it gets from
    /// there.
    ///
    /// The last frame itself only has to be better than others where something is new and stays.
    /// Then the last frame of the next group is closer to this one than to the frame before the
    /// group. If both are as far away, the difference is noise, or it goes away soon. Where nothing
    /// changes, all detail should come from the frame before the group.
    fn look_ahead(
        &self,
        own: &mut Importance,
        first: &Importance,
        blocks: &Grid<Dependence>,
    ) -> Importance {
        // What the frames of its own group and those of the next one take from the last frame of a
        // group. This is not known for the next groups, but they are often similar.
        let start = |[this, next]: [f32; 2]| {
            let mut start = own.clone();
            for (value, first) in start.values_mut().zip(first.values()) {
                *value = 1.0 + this * (*value - 1.0) + next * (first - 1.0);
            }
            start
        };
        let mut all = start([1.0, self.parts[0]]);
        let next = start(self.parts);
        let columns = next.stride();
        for place in (0..next.rows()).flat_map(|row| (0..columns).map(move |column| (row, column)))
        {
            let change = self.next[place];
            let share = share(change.error);
            // There may be another group after the next one.
            let amount = next[place] * (1.0 + self.parts[1] * share);
            spread(&mut all, place, change.offset, share * amount);
        }
        let changes = self.next.values().zip(self.across.values()).zip(blocks.values());
        for ((own, all), ((next, across), block)) in own.values_mut().zip(all.values()).zip(changes)
        {
            let new = 1.0 - ((next.error + 0.02) / (across.error + 0.02)).powi(4);
            *own += new.max(0.0) * (all - *own);
            let Dependence { offsets, shares, .. } = *block;
            if offsets[0] == (0, 0) {
                let changed = 1.0 - shares[0];
                *own = 1.0 + (*own - 1.0) * changed / (changed + 0.1 * shares[0]);
            }
        }
        all
    }
}

/// Adds an amount to the blocks that a moved one covers.
fn spread(output: &mut Importance, (row, column): (usize, usize), offset: Offset, amount: f32) {
    let split = |place: usize, offset: i32, end: usize| {
        let place = (place * SIZE) as i32 + offset;
        let first = place.div_euclid(SIZE as i32);
        let part = place.rem_euclid(SIZE as i32) as f32 / SIZE as f32;
        [(first, 1.0 - part), (first + 1, part)]
            .map(|(i, part)| (i.clamp(0, end as i32 - 1) as usize, part))
    };
    let (rows, columns) = (output.rows(), output.stride());
    for (row, height) in split(row, offset.0, rows) {
        for (column, width) in split(column, offset.1, columns) {
            output[(row, column)] += amount * height * width;
        }
    }
}

/// The number of blocks in a column and in a row of a frame.
fn blocks_of(frame: &Original) -> (usize, usize) {
    let plane = &frame.luma.planes[0];
    (plane.height.div_ceil(SIZE), plane.width.div_ceil(SIZE))
}

/// Finds out how the blocks of a frame depend on one or two others. It is known roughly how things
/// have moved since these.
fn compare(
    frame: &Original,
    others: [Option<(&Original, Cow<Guesses>)>; 2],
    step: f32,
) -> Grid<Dependence> {
    let (rows, columns) = blocks_of(frame);
    let others = others.each_ref().map(|other| {
        let (other, guesses) = other.as_ref()?;
        Some((&other.luma.planes[0], &**guesses))
    });
    let found = find_blocks(&frame.luma.planes[0], others);
    let dependence = |Found { offsets, costs, with_both }: &Found| {
        let mut best = costs[0].min(costs[1]);
        let mut parts = if costs[0] <= costs[1] { [1.0, 0.0] } else { [0.0, 1.0] };
        if *with_both < best {
            // The average has less of what is wrong in each of them.
            (best, parts) = (*with_both, [0.25; 2]);
        }
        let share = share(relative_error(best, step));
        let shares = parts.map(|part| part * share);
        Dependence {
            offsets: *offsets,
            shares,
            errors: costs.map(|cost| relative_error(cost, step)),
        }
    };
    debug_assert_eq!(found.len(), rows * columns);
    Grid::from_data(columns, found.iter().map(dependence).collect())
}

/// How large the differences in a block are, compared with those that get lost with other small
/// details. `cost` comes from `find_blocks`.
fn relative_error(cost: u32, step: f32) -> f32 {
    1.25 * cost as f32 / (SIZE * SIZE) as f32 / (0.25 * step)
}

/// Which part of the lost detail of another frame is also missing in a block with such an error.
/// Small differences are lost too, so everything stays as it is in the other frame. Larger ones are
/// replaced.
fn share(error: f32) -> f32 {
    1.0 / (1.0 + error * error)
}

/// Finds out how the blocks of a frame differ from one that can be many frames before.
fn compare_with(frame: &Original, other: &Original, step: f32) -> Grid<Change> {
    let guesses = guess_motion(&frame.luma, &other.luma);
    let found = find_blocks(&frame.luma.planes[0], [Some((&other.luma.planes[0], &guesses)), None]);
    let change = |found: &Found| Change {
        offset: found.offsets[0],
        error: relative_error(found.costs[0], step),
    };
    Grid::from_data(guesses.stride(), found.iter().map(change).collect())
}

/// Where a block is in one or two other frames, and how large the differences are. These include a
/// bit for the motion, and are `u32::MAX` if there is no other frame.
struct Found {
    offsets: [Offset; 2],
    costs: [u32; 2],
    /// The differences to the average of both.
    with_both: u32,
}

dispatch! {
    /// Looks for all blocks of a frame in one or two others, where it is known roughly how things
    /// have moved.
    fn find_blocks(plane: &SmallPlane, others: [Option<(&SmallPlane, &Guesses)>; 2]) -> Vec<Found>
        = find_blocks_with;
}

#[inline(always)]
fn find_blocks_with<S: Simd>(
    simd: S,
    plane: &SmallPlane,
    others: [Option<(&SmallPlane, &Guesses)>; 2],
) -> Vec<Found> {
    let (rows, columns) = (plane.height.div_ceil(SIZE), plane.width.div_ceil(SIZE));
    let mut output = Vec::with_capacity(rows * columns);
    for row in 0..rows {
        for column in 0..columns {
            let block = Block::new(simd, plane, (row, column));
            let mut found =
                Found { offsets: [(0, 0); 2], costs: [u32::MAX; 2], with_both: u32::MAX };
            for list in 0..2 {
                if let Some((other, guesses)) = others[list] {
                    (found.offsets[list], found.costs[list]) =
                        block.find(simd, other, guesses[(row, column)]);
                }
            }
            if let [Some((before, _)), Some((after, _))] = others {
                found.with_both = block.compare_with_average(simd, [before, after], found.offsets);
            }
            output.push(found);
        }
    }
    output
}

/// The number of vectors for a block. Each of them has two rows.
const VECTORS: usize = SIZE / 2;

/// The samples of a block.
struct Block<S: Simd> {
    /// The first row and column.
    place: (i32, i32),
    samples: [S::Bytes; VECTORS],
}

impl<S: Simd> Block<S> {
    /// Takes the block at a place in units of its size.
    #[inline(always)]
    fn new(simd: S, plane: &SmallPlane, (row, column): (usize, usize)) -> Self {
        let place = ((row * SIZE) as i32, (column * SIZE) as i32);
        let all = plane.tail(place.0, place.1);
        let mut samples = [simd.load_rows::<SIZE>(all, plane.stride); VECTORS];
        for (i, samples) in samples.iter_mut().enumerate().skip(1) {
            *samples = simd.load_rows::<SIZE>(&all[2 * i * plane.stride..], plane.stride);
        }
        Block { place, samples }
    }

    /// Finds out where the block is in another frame, and how large the differences are. These
    /// include a bit for the motion.
    #[inline(always)]
    fn find(&self, simd: S, other: &SmallPlane, guess: Offset) -> (Offset, u32) {
        const MAX_STEPS: usize = 8;
        let mut best = ((0, 0), self.cost(simd, other, (0, 0)));
        let cost = self.cost(simd, other, guess);
        if cost < best.1 {
            best = (guess, cost);
        }
        for _ in 0..MAX_STEPS {
            let center = best.0;
            for (y, x) in [(-1, 0), (0, -1), (0, 1), (1, 0)] {
                let offset = (center.0 + y, center.1 + x);
                let cost = self.cost(simd, other, offset);
                if cost < best.1 {
                    best = (offset, cost);
                }
            }
            if best.0 == center {
                break;
            }
        }
        best
    }

    #[inline(always)]
    fn cost(&self, simd: S, other: &SmallPlane, (y, x): Offset) -> u32 {
        let place = (self.place.0 + y, self.place.1 + x);
        if !other.has_square(place, SIZE, 0) {
            return u32::MAX;
        }
        let samples = other.tail(place.0, place.1);
        let mut sum = simd.ints(0);
        for (i, own) in self.samples.iter().enumerate() {
            let rows = simd.load_rows::<SIZE>(&samples[2 * i * other.stride..], other.stride);
            sum = sum + own.differences(rows);
        }
        let bits = |distance: i32| 1 + 2 * (distance.unsigned_abs() + 1).ilog2();
        sum.sum() as u32 + 2 * (bits(y) + bits(x))
    }

    /// The differences to the average of the places in two other frames.
    #[inline(always)]
    fn compare_with_average(
        &self,
        simd: S,
        [first, second]: [&SmallPlane; 2],
        offsets: [Offset; 2],
    ) -> u32 {
        let (y, x) = self.place;
        let one = first.tail(y + offsets[0].0, x + offsets[0].1);
        let other = second.tail(y + offsets[1].0, x + offsets[1].1);
        let mut sum = simd.ints(0);
        for (i, own) in self.samples.iter().enumerate() {
            let one = simd.load_rows::<SIZE>(&one[2 * i * first.stride..], first.stride);
            let other = simd.load_rows::<SIZE>(&other[2 * i * second.stride..], second.stride);
            sum = sum + own.differences(one.average(other));
        }
        sum.sum() as u32
    }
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
    use crate::encode::tests::{part, rectangles, Random};

    /// The left half of a video stays the same, and the right half always shows something else.
    #[test]
    fn parts_that_stay_the_same_matter() {
        let mut random = Random::new(1);
        let mut picture = rectangles(128, &mut random);
        let mut change = |_| {
            for row in 0..128 {
                for sample in picture.row_mut(row, 64..128) {
                    *sample = random.below(256) as u16;
                }
            }
            part(&picture, 0, 0, 128)
        };
        let frames: Vec<Original> = (0..9).map(&mut change).collect();
        let frames: Vec<&Original> = frames.iter().collect();
        let comparison = Comparison::new(&frames, 10.0, &Threads::new(2));
        let importance = comparison.importance(None);
        assert_eq!(importance.len(), frames.len());
        // All 8 frames after the first one depend on it, but many also on others.
        let (left, right) = (importance[0][(3, 1)], importance[0][(3, 6)]);
        assert!(left > 4.0 && right < 1.1, "{left} and {right}");
        // Nothing depends on the frames that are encoded last.
        assert!(importance[1].values().all(|&value| value == 1.0));
        let weights = weights(&importance[0], 0);
        assert!(weights[(3, 1)] > 1.6 * weights[(3, 6)] && weights[(3, 6)] > 1.0);
    }

    /// A video with three parts. The first one always stays the same, the second one changes once in
    /// the first group, and the third one has other noise in each frame.
    #[test]
    fn new_things_that_stay_matter() {
        let mut random = Random::new(1);
        let picture = rectangles(192, &mut random);
        let mut frame = |i: usize| {
            let mut picture = picture.clone();
            for row in 0..192 {
                if i >= 9 {
                    picture.row_mut(row, 64..128).iter_mut().for_each(|sample| *sample ^= 255);
                }
                for sample in picture.row_mut(row, 128..192) {
                    *sample = *sample + 10 + random.below(8) as u16;
                }
            }
            Arc::new(part(&picture, 0, 0, 192))
        };
        let frames: Vec<Arc<Original>> = (0..1 + 2 * GROUP_SIZE).map(&mut frame).collect();
        let (group, next) = frames.split_at(1 + GROUP_SIZE);
        let group: Vec<&Original> = group.iter().map(|frame| &**frame).collect();
        let threads = &Threads::new(2);
        let comparison = Comparison::new(&group, 10.0, threads);
        let look = |count: usize| {
            let later = Later::new([group[0], group[GROUP_SIZE]], next, count, 10.0, threads);
            let importance = comparison.importance(later.as_ref());
            [0, GROUP_SIZE].map(|i| [1, 6, 10].map(|column| importance[i][(5, column)]))
        };
        let [[same, before, _], [still, new, noise]] = look(GROUP_SIZE);
        // The frame before the group matters for everything that stays. The last frame of the group
        // only has to be better where something new stays.
        assert!(same > 2.0 * before, "{same} and {before}");
        assert!(new > 2.0 * still && new > 2.0 * noise, "{new}, {still} and {noise}");
        // If the scene goes on for longer, all of this matters even more, and less if it ends soon.
        let [[longer, ..], [_, longest, _]] = look(100);
        assert!(longer > 1.2 * same && longest > 1.2 * new, "{longer} and {longest}");
        let [[shorter, ..], [_, shortest, _]] = look(5);
        assert!(shorter < 0.8 * same && shortest < 0.7 * new, "{shorter} and {shortest}");
    }

    /// Each frame has its own noise on the left side. On the right side, most frames of the group show
    /// something else than those around it.
    #[test]
    fn noise_does_not_matter() {
        let mut random = Random::new(1);
        let pictures = [0; 2].map(|_| rectangles(192, &mut random));
        let mut frame = |i: usize| {
            let mut picture = pictures[usize::from((2..15).contains(&i))].clone();
            for row in 0..192 {
                let (noisy, clear) = (picture.row_mut(row, 0..96), pictures[0].row(row, 0..96));
                for (sample, &clear) in noisy.iter_mut().zip(clear) {
                    *sample = 10 + clear / 2 + random.below(9) as u16;
                }
            }
            part(&picture, 0, 0, 192)
        };
        let frames: Vec<Original> = (0..=GROUP_SIZE).map(&mut frame).collect();
        let frames: Vec<&Original> = frames.iter().collect();
        let importance = Comparison::new(&frames, 10.0, &Threads::new(2)).importance(None);
        // Many others depend on the frame in the middle, and some on those in the middle of a half.
        for (index, least) in [(8, 5.0), (4, 1.5), (12, 1.5)] {
            let [noisy, new] = [2, 9].map(|column| importance[index][(5, column)]);
            assert!(new > least && noisy < 1.5 && noisy < 0.7 * new, "{index}: {noisy} and {new}");
        }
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
