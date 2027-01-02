//! Finds the parts of a picture that have moved by a fraction of a sample between two frames, or have
//! become a bit brighter.
//!
//! The average of both frames would blur these parts. The differences can be smaller than those
//! that come from noise, but they are not random: where something has moved, the picture has become
//! brighter on one side of each line, and darker on the other side. A larger area shows this
//! clearly.

use super::{count_blocks, SIZE as LUMA_SIZE};
use crate::encode::frame::Original;
use crate::grid::Grid;
use crate::simd::{dispatch, Ints, Shorts, Simd, LANES};

/// Blocks have so many samples on each side, in planes that are half as large as the luma plane.
const SIZE: usize = LUMA_SIZE / 2;

/// The area around a block has so many other blocks to each side.
const REACH: usize = 4;

/// So many blocks next to each other are compared at once.
const COUNT: usize = LANES / SIZE;

/// So much of the squared slopes is noise. Where the picture has no more than that, nobody can tell if
/// it has moved.
const NOISE: f32 = 1.6;

/// If movement or light explain so much of the average squared difference between samples with 8 bits,
/// a block does not count at all.
const LIMIT: f32 = 0.012;

/// Noise can look like movement too, but this only explains a smaller part of all differences.
const CHANCE: f32 = 0.1;

/// Sums over the samples of a block or an area. Slopes are those of the sum of both frames, over two
/// samples. The sums are, in this order:
/// - the number of samples,
/// - the slopes to the right, and downwards,
/// - the squares of the slopes to the right, the products of both slopes, and the squares of those
///   downwards,
/// - the changes from the first frame to the second one,
/// - the products of the changes with the slopes to the right, and with those downwards,
/// - the squares of the changes.
type Sums = [f32; 10];

/// The samples of a plane from some place on, and the distance between its rows.
type Samples<'a> = (&'a [u8], usize);

/// How much each block of 16x16 luma samples from another frame counts. This is 1 if it is in the
/// same place, and 0 if it has moved or is brighter there. The squared differences between samples
/// with 8 bits are not looked at where their average is above `limit`, because such a block shows
/// something else.
pub(super) fn find_still_blocks(frame: &Original, other: &Original, limit: f32) -> Grid<f32> {
    let planes = [frame, other].map(|frame| &frame.luma.planes[1]);
    let (rows, columns) = count_blocks(&frame.picture);
    let mut blocks = Grid::new(rows, columns, Sums::default());
    for row in 0..rows {
        let [a, b] = planes.map(|plane| (plane.tail((SIZE * row) as i32 - 1, -1), plane.stride));
        compare_row(a, b, limit, blocks.row_mut(row, 0..columns));
    }
    let mut output = Grid::new(rows, columns, 1.0);
    let mut sums = vec![Sums::default(); columns];
    for row in 0..rows {
        sums.fill(Sums::default());
        for row in row.saturating_sub(REACH)..(row + REACH + 1).min(rows) {
            sums.iter_mut()
                .zip(blocks.row(row, 0..columns))
                .for_each(|(sums, block)| add(sums, block));
        }
        for column in 0..columns {
            let near = column.saturating_sub(REACH)..(column + REACH + 1).min(columns);
            let mut area = Sums::default();
            sums[near].iter().for_each(|sums| add(&mut area, sums));
            let change = explain_changes(&blocks[(row, column)], &area);
            // Close to exp(-change), like the weights of samples
            let root = (1.0 - change / LIMIT).max(0.0);
            output[(row, column)] = (root * root) * (root * root);
        }
    }
    output
}

fn add(sums: &mut Sums, others: &Sums) {
    sums.iter_mut().zip(others).for_each(|(sum, other)| *sum += other);
}

/// How large the average squared change in a block is that comes from movement and light, if these are
/// the same everywhere in the area around it.
fn explain_changes(block: &Sums, area: &Sums) -> f32 {
    let [count, right, down, right2, both, down2, change, change_right, change_down, change2] =
        *area;
    // This is the movement that explains the changes best (least squares), after the averages are
    // taken away.
    let without = |product: f32, a: f32, b: f32| product - a * b / count;
    let right2 = without(right2, right, right) + NOISE * count;
    let down2 = without(down2, down, down) + NOISE * count;
    let both = without(both, right, down);
    let x = without(change_right, change, right);
    let y = without(change_down, change, down);
    let determinant = right2 * down2 - both * both;
    let (x, y) = ((x * down2 - y * both) / determinant, (y * right2 - x * both) / determinant);
    let light = (change - x * right - y * down) / count;
    // How much of the squared changes in the area this explains
    let share = (light * change + x * change_right + y * change_down) / change2;
    let [count, right, down, right2, both, down2, ..] = *block;
    let explained = light * light * count
        + x * x * right2
        + y * y * down2
        + 2.0 * (light * (x * right + y * down) + x * y * both);
    // Without any changes, the share is not a number, and `max` ignores that.
    (explained / count * share / (share + CHANCE)).max(0.0)
}

dispatch! {
    /// Compares a row of blocks. Both start with the row above it and the column to the left. Nothing
    /// is added up for blocks with too large changes.
    fn compare_row(a: Samples, b: Samples, limit: f32, blocks: &mut [Sums]) = compare_blocks;
}

/// Loads some samples of a row.
#[inline(always)]
fn load<S: Simd>(simd: S, (samples, stride): Samples, row: usize, column: usize) -> S::Shorts {
    let samples = &samples[row * stride + column..][..LANES];
    let mut numbers = [0i16; LANES];
    for x in 0..LANES {
        numbers[x] = samples[x].into();
    }
    simd.load(&numbers)
}

#[inline(always)]
fn compare_blocks(simd: impl Simd, a: Samples, b: Samples, limit: f32, blocks: &mut [Sums]) {
    let ones = simd.shorts(1);
    for (i, blocks) in blocks.chunks_mut(COUNT).enumerate() {
        let mut totals = [simd.ints(0); 9];
        for y in 1..SIZE + 1 {
            let [above, own, below] = [y - 1, y, y + 1];
            let x = i * LANES;
            let right = load(simd, a, own, x + 2) + load(simd, b, own, x + 2)
                - load(simd, a, own, x)
                - load(simd, b, own, x);
            let down = load(simd, a, below, x + 1) + load(simd, b, below, x + 1)
                - load(simd, a, above, x + 1)
                - load(simd, b, above, x + 1);
            let change = load(simd, b, own, x + 1) - load(simd, a, own, x + 1);
            totals[0] = totals[0] + right.multiply_pairs(ones);
            totals[1] = totals[1] + down.multiply_pairs(ones);
            totals[2] = totals[2] + right.multiply_pairs(right);
            totals[3] = totals[3] + right.multiply_pairs(down);
            totals[4] = totals[4] + down.multiply_pairs(down);
            totals[5] = totals[5] + change.multiply_pairs(ones);
            totals[6] = totals[6] + change.multiply_pairs(right);
            totals[7] = totals[7] + change.multiply_pairs(down);
            totals[8] = totals[8] + change.multiply_pairs(change);
        }
        let mut sums = [[0.0; 10]; COUNT];
        for (k, total) in totals.into_iter().enumerate() {
            let mut parts = [0; LANES / 2];
            total.store(&mut parts);
            for (sums, parts) in sums.iter_mut().zip(parts.chunks_exact(LANES / 2 / COUNT)) {
                sums[k + 1] = (parts[0] + parts[1] + parts[2] + parts[3]) as f32;
            }
        }
        for (block, mut sums) in blocks.iter_mut().zip(sums) {
            sums[0] = (SIZE * SIZE) as f32;
            *block = if sums[9] > limit * sums[0] { Sums::default() } else { sums };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, rectangles, Random};

    const SIDE: usize = 256;

    /// Makes a frame from a picture that is twice as large, so that it can move by half a sample.
    fn half(picture: &Grid<u16>, row: usize, light: u16, random: &mut Random) -> Original {
        let mut output = Grid::new(SIDE, SIDE, 0);
        for (y, x) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (y, x))) {
            let place = |i: usize| picture[(row + 2 * y + i / 2, 2 * x + i % 2)];
            let sum: u16 = (0..4).map(place).sum();
            output[(y, x)] = sum / 8 + 20 + light + random.below(5) as u16;
        }
        part(&output, 0, 0, SIDE)
    }

    #[test]
    fn small_movement_is_found() {
        let mut random = Random::new(1);
        let picture = rectangles(2 * SIDE + 1, &mut random);
        let first = half(&picture, 0, 0, &mut random);
        let mut average = |row, light| {
            let other = half(&picture, row, light, &mut random);
            let weights = find_still_blocks(&first, &other, 40.0);
            weights.values().sum::<f32>() / weights.values().len() as f32
        };
        let [noise, movement, light] = [average(0, 0), average(1, 0), average(0, 1)];
        assert!(noise > 0.9, "{noise}");
        assert!(movement < 0.2 && light < 0.1, "{movement} and {light}");
    }

    /// The same, but without any vectors
    fn compare_slowly(a: Samples, b: Samples, limit: f32, blocks: &mut [Sums]) {
        for (i, block) in blocks.iter_mut().enumerate() {
            let sample = |(samples, stride): Samples, row: usize, column: usize| {
                i32::from(samples[row * stride + i * SIZE + column])
            };
            let both = |row, column| sample(a, row, column) + sample(b, row, column);
            let mut sums = [0; 10];
            for (row, column) in (1..=SIZE).flat_map(|row| (1..=SIZE).map(move |x| (row, x))) {
                let right = both(row, column + 1) - both(row, column - 1);
                let down = both(row + 1, column) - both(row - 1, column);
                let change = sample(b, row, column) - sample(a, row, column);
                let values = [
                    [1, 1],
                    [right, 1],
                    [down, 1],
                    [right, right],
                    [right, down],
                    [down, down],
                    [change, 1],
                    [change, right],
                    [change, down],
                    [change, change],
                ];
                sums.iter_mut().zip(values).for_each(|(sum, [a, b])| *sum += a * b);
            }
            let sums = sums.map(|sum| sum as f32);
            *block = if sums[9] > limit * sums[0] { Sums::default() } else { sums };
        }
    }

    #[test]
    fn sums_are_right() {
        let mut random = Random::new(1);
        let (blocks, stride) = (6, 53);
        let [a, b] = [0, 1].map(|_| -> Vec<u8> {
            (0..stride * (SIZE + 3)).map(|_| random.below(256) as u8).collect()
        });
        let (a, b) = ((&a[..], stride), (&b[..], stride));
        let mut expected = vec![Sums::default(); blocks];
        compare_slowly(a, b, 10000.0, &mut expected);
        // Some blocks are too different.
        let count = expected.iter().filter(|sums| sums[0] > 0.0).count();
        assert!(count > 0 && count < blocks, "{count}");
        let mut found = expected.clone();
        found.fill(Sums::default());
        compare_row(a, b, 10000.0, &mut found);
        assert_eq!(found, expected);
    }
}
