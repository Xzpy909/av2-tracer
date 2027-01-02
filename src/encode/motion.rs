//! A rough idea of how things move from one frame to another. It is found in small copies of the
//! frames, so that long distances are no problem.

use super::copies::Offset;
use super::pyramid::{Pyramid, SmallPlane};
use crate::grid::Grid;
use crate::simd::{dispatch, Simd};

/// Where each 16x16 luma samples are in the other frame.
pub(super) type Guesses = Grid<Offset>;

/// Blocks with so many samples on each side are compared, in copies of all sizes.
const SIZE: usize = 8;

/// How far the first search goes in each direction, in samples of the copy that is 8 times smaller:
/// first not very far, and then further if this has not found a good place.
const RANGES: [i32; 2] = [4, 16];

/// A good place costs at most this much.
const GOOD_COST: u16 = 256;

/// How far the search goes for the blocks that are still missing then, in samples of the smallest
/// copy. If the camera moves fast, things cross half of the frame in a few frames.
const FAR_RANGE: i32 = 32;

/// So far away, there is often something that looks a bit more similar by chance. A place there has
/// to cost so many times less than the best one nearby, and than a block with only one color.
const FAR_ADVANTAGES: [f32; 2] = [1.5, 2.0];

/// Finds out where the parts of a frame are in another one.
pub(super) fn guess_motion(current: &Pyramid, reference: &Pyramid) -> Guesses {
    let [_, half, quarter, eighth, sixteenth] =
        std::array::from_fn(|i| [&current.planes[i], &reference.planes[i]]);
    let (mut guesses, missing) = look_nearby(eighth, true);
    if !missing.is_empty() {
        look_far(eighth, sixteenth, &missing, &mut guesses);
    }
    enlarge(guesses, [quarter, half])
}

/// The same, but this only looks nearby, and also tells whether all parts have been found there. If
/// another scene has started, there would be something similar further away for many of them.
pub(super) fn guess_near_motion(current: &Pyramid, reference: &Pyramid) -> (Guesses, bool) {
    let [_, half, quarter, eighth, _] =
        std::array::from_fn(|i| [&current.planes[i], &reference.planes[i]]);
    let (guesses, missing) = look_nearby(eighth, false);
    (enlarge(guesses, [quarter, half]), missing.is_empty())
}

/// Turns the motion in the copy that is 8 times smaller into that of the frame. `copies` are the
/// larger ones of both frames.
fn enlarge(mut guesses: Guesses, copies: [[&SmallPlane; 2]; 2]) -> Guesses {
    // The largest copy is as large as the frame, and too large for this.
    for planes in copies {
        guesses = compare_copies(planes, &guesses);
    }
    for (y, x) in guesses.values_mut() {
        (*y, *x) = (2 * *y, 2 * *x);
    }
    guesses
}

/// A block that has not been found nearby.
struct Missing {
    row: usize,
    column: usize,
    /// What the best place nearby costs.
    cost: f32,
    /// What a place with only one color would cost.
    contrast: f32,
}

// All of them get the plane of the frame, and that of the other one.
dispatch! {
    /// Finds the motion in a small copy, as far as things have not moved far. Also lists the blocks
    /// that are not there. If this is `careful`, the first place that looks a bit similar is not
    /// enough.
    fn look_nearby(planes: [&SmallPlane; 2], careful: bool) -> (Guesses, Vec<Missing>)
        = look_nearby_with;

    /// Looks further away for the blocks that are missing. This starts in the `smaller` copies of
    /// both frames.
    fn look_far(
        planes: [&SmallPlane; 2],
        smaller: [&SmallPlane; 2],
        missing: &[Missing],
        found: &mut Guesses,
    ) = look_far_with;

    /// Finds the motion in a copy, starting with what is known from the one with half of the size.
    fn compare_copies(planes: [&SmallPlane; 2], smaller: &Guesses) -> Guesses
        = compare_copies_with;
}

/// Motion for all blocks of a plane.
fn no_motion(plane: &SmallPlane) -> Guesses {
    Grid::new(plane.height.div_ceil(SIZE), plane.width.div_ceil(SIZE), (0, 0))
}

#[inline(always)]
fn look_nearby_with<S: Simd>(
    simd: S,
    planes: [&SmallPlane; 2],
    careful: bool,
) -> (Guesses, Vec<Missing>) {
    let (mut found, mut missing) = (no_motion(planes[0]), Vec::new());
    for row in 0..found.rows() {
        for column in 0..found.stride() {
            let contrast = contrast(planes[0], row, column);
            let good = good_cost(contrast);
            let enough = if careful { good } else { GOOD_COST };
            let mut block = Block::new(simd, planes, row, column);
            for range in RANGES {
                block.look_around(simd, [(-range, range); 2]);
                if block.cost <= enough {
                    break;
                }
            }
            if block.cost > good {
                missing.push(Missing { row, column, cost: f32::from(block.cost), contrast });
            }
            found[(row, column)] = block.offset;
        }
    }
    (found, missing)
}

#[inline(always)]
fn look_far_with<S: Simd>(
    simd: S,
    planes: [&SmallPlane; 2],
    small: [&SmallPlane; 2],
    missing: &[Missing],
    found: &mut Guesses,
) {
    let mut smaller = no_motion(small[0]);
    // Only those blocks of the smaller copy that are needed are looked for.
    let mut is_known = smaller.map(|_| false);
    for &Missing { row, column, cost, contrast } in missing {
        for place in blocks_around(row, column, &smaller) {
            if !std::mem::replace(&mut is_known[place], true) {
                let mut block = Block::new(simd, small, place.0, place.1);
                let [rows, columns] = [small[0].height, small[0].width];
                let ranges = [far_range(place.0, rows), far_range(place.1, columns)];
                block.look_around(simd, ranges);
                smaller[place] = block.offset;
            }
        }
        let mut block = Block::new(simd, planes, row, column);
        block.start_with(simd, &smaller, found);
        let cost_there = f32::from(block.cost);
        if cost_there * FAR_ADVANTAGES[0] <= cost && cost_there * FAR_ADVANTAGES[1] <= contrast {
            found[(row, column)] = block.offset;
        }
    }
}

/// How far to look for a block of the smallest copy in one direction. At least half of it has to be
/// inside of the frame, which has this `length`.
fn far_range(place: usize, length: usize) -> (i32, i32) {
    let (place, half) = ((place * SIZE) as i32, SIZE as i32 / 2);
    ((-FAR_RANGE).max(-place - half), FAR_RANGE.min(length as i32 - place - half))
}

/// What a good place for a block with this contrast costs at most. In dark areas, all places are
/// similar, so even a wrong one does not cost much.
fn good_cost(contrast: f32) -> u16 {
    GOOD_COST.min(32 + (contrast / 4.0) as u16)
}

/// How much the samples of a block differ from their average.
#[inline(always)]
fn contrast(plane: &SmallPlane, row: usize, column: usize) -> f32 {
    let samples = plane.tail((row * SIZE) as i32, (column * SIZE) as i32);
    let samples = samples.chunks(plane.stride).take(SIZE).flat_map(|row| &row[..SIZE]);
    let sum: u32 = samples.clone().map(|&sample| u32::from(sample)).sum();
    let average = (sum + (SIZE * SIZE / 2) as u32) / (SIZE * SIZE) as u32;
    samples.map(|&sample| u32::from(sample).abs_diff(average)).sum::<u32>() as f32
}

/// The block in the copy with half of the size that has the samples of a block, and those that are
/// next to it on the same sides.
#[inline(always)]
fn blocks_around(row: usize, column: usize, smaller: &Guesses) -> [(usize, usize); 4] {
    let both = |i: usize, end: usize| {
        [i / 2, if i % 2 > 0 { (i / 2 + 1).min(end - 1) } else { (i / 2).saturating_sub(1) }]
    };
    let [rows, columns] = [both(row, smaller.rows()), both(column, smaller.stride())];
    std::array::from_fn(|i| (rows[i / 2], columns[i % 2]))
}

#[inline(always)]
fn compare_copies_with<S: Simd>(simd: S, planes: [&SmallPlane; 2], smaller: &Guesses) -> Guesses {
    let mut found = no_motion(planes[0]);
    for row in 0..found.rows() {
        for column in 0..found.stride() {
            let mut block = Block::new(simd, planes, row, column);
            block.start_with(simd, smaller, &found);
            found[(row, column)] = block.offset;
        }
    }
    found
}

/// A block, and the best place in the other frame so far.
struct Block<'a, S: Simd> {
    row: usize,
    column: usize,
    samples: S::Block,
    reference: &'a SmallPlane,
    offset: Offset,
    cost: u16,
}

impl<'a, S: Simd> Block<'a, S> {
    #[inline(always)]
    fn new(simd: S, [current, reference]: [&'a SmallPlane; 2], row: usize, column: usize) -> Self {
        let samples = current.tail((row * SIZE) as i32, (column * SIZE) as i32);
        let samples = simd.load_block(samples, current.stride);
        let mut block = Block { row, column, samples, reference, offset: (0, 0), cost: u16::MAX };
        block.attempt::<1>(simd, (0, 0));
        block
    }

    /// Looks at up to 8 places next to each other, and keeps the best one if it is better. The
    /// offset is that of the first one.
    #[inline(always)]
    fn attempt<const COUNT: usize>(&mut self, simd: S, (y, x): Offset) {
        let row = (self.row * SIZE) as i32 + y;
        let column = (self.column * SIZE) as i32 + x;
        // The motion of other blocks can lead too far away.
        if !self.reference.has_block((row, column), (2 * SIZE, SIZE), 0) {
            return;
        }
        let mut prices = [u16::MAX; 8];
        for (i, price) in prices.iter_mut().enumerate().take(COUNT) {
            // Without a clear difference, things do not move.
            *price = (y.abs() + (x + i as i32).abs()).min(16) as u16;
        }
        let others = self.reference.tail(row, column);
        let (cost, i) = simd.find_closest(self.samples, others, self.reference.stride, &prices);
        if cost < self.cost {
            (self.offset, self.cost) = ((y, x + i as i32), cost);
        }
    }

    /// Looks at all places in some rows and columns, compared with where the block is itself.
    #[inline(always)]
    fn look_around(&mut self, simd: S, [rows, columns]: [(i32, i32); 2]) {
        for y in rows.0..=rows.1 {
            for x in (columns.0..columns.1).step_by(8) {
                self.attempt::<8>(simd, (y, x));
            }
        }
    }

    /// Looks around the best place for the blocks nearby: those in the copy with half of the size,
    /// and those that come before in this one.
    #[inline(always)]
    fn start_with(&mut self, simd: S, smaller: &Guesses, found: &Guesses) {
        // Not to move has been tried before.
        let mut offsets = [(0, 0); 7];
        for (i, place) in blocks_around(self.row, self.column, smaller).into_iter().enumerate() {
            let (y, x) = smaller[place];
            offsets[1 + i] = (2 * y, 2 * x);
        }
        if self.row > 0 {
            offsets[5] = found[(self.row - 1, self.column)];
        }
        if self.column > 0 {
            offsets[6] = found[(self.row, self.column - 1)];
        }
        // Most often, many of them are the same.
        for i in 1..offsets.len() {
            if !offsets[..i].contains(&offsets[i]) {
                self.attempt::<1>(simd, offsets[i]);
            }
        }
        for _ in 0..2 {
            let (y, x) = self.offset;
            for y in y - 1..=y + 1 {
                self.attempt::<3>(simd, (y, x - 1));
            }
            if self.offset == (y, x) {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, rectangles, Random};

    /// Guesses that lead too far out of the frame are ignored.
    #[test]
    fn motion_has_limits() {
        let frame = part(&rectangles(64, &mut Random::new(1)), 0, 0, 64);
        let plane = &frame.luma.planes[0];
        for guess in [(120, 0), (-120, 0), (0, 120), (0, -120)] {
            let found = compare_copies([plane, plane], &Grid::new(4, 4, guess));
            assert!(found.values().all(|&offset| offset == (0, 0)));
        }
    }

    /// Finds the motion of a picture that has moved as a whole.
    #[test]
    fn finds_large_motion() {
        let picture = rectangles(1700, &mut Random::new(1));
        for (y, x) in [(0, 0), (3, -2), (-40, 26), (90, -100), (-330, 10), (270, 380)] {
            let current = part(&picture, 400, 400, 960);
            let reference = part(&picture, (400 - y) as usize, (400 - x) as usize, 960);
            // Blocks close to the edges can have moved out of the frame, and some have only one
            // color.
            let count = |guesses: Guesses| {
                let blocks = (26..34).flat_map(|row| (26..34).map(move |column| (row, column)));
                let is_close = |&place: &(usize, usize)| {
                    let guess = guesses[place];
                    (guess.0 - y).abs() <= 2 && (guess.1 - x).abs() <= 2
                };
                blocks.filter(is_close).count()
            };
            let all = count(guess_motion(&current.luma, &reference.luma));
            assert!(all >= 48, "only {all} blocks have moved by {:?}", (y, x));
            let (near, is_complete) = guess_near_motion(&current.luma, &reference.luma);
            let is_near = y.abs().max(x.abs()) <= 100;
            assert_eq!(count(near) >= 48, is_near, "{:?}", (y, x));
            assert_eq!(is_complete, (y, x) == (0, 0), "{:?}", (y, x));
        }
    }

    /// If a frame shows something else, nothing is far away only because it looks a bit similar.
    #[test]
    fn chance_is_no_motion() {
        let mut random = Random::new(1);
        let [current, reference] = [0; 2].map(|_| part(&rectangles(960, &mut random), 0, 0, 960));
        let guesses = guess_motion(&current.luma, &reference.luma);
        let is_far = |guess: &&Offset| guess.0.abs().max(guess.1.abs()) > 160;
        let count = guesses.values().filter(is_far).count();
        assert!(count < guesses.values().len() / 10, "{count} blocks are far away");
    }
}
