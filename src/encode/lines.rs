//! Finds weak lines, like those in the dark parts of drawings.
//!
//! What is around them is smooth, so nothing hides it when they get lost. But they are hardly
//! stronger than noise, and each frame that comes from another one would lose a bit more of them.

use super::pyramid::SmallPlane;
use super::threads::Threads;
use super::visibility::WEIGHT_SIZE;
use crate::grid::Grid;
use crate::simd::{dispatch, Ints, Shorts, Simd};

/// What is known about the changes from sample to sample in a block: the averages of those to the
/// right, of those downwards, of their squares, and of their products.
const FACTS: usize = 5;

/// So many blocks next to each other are judged at once.
const COUNT: usize = 16;

/// The share of the blocks above, below and on both sides in the facts about a block.
const SHARE: f32 = 0.25;

/// This is how many blocks to each side should be calm, or have lines too.
const REACH: usize = 2;

/// How clearly there is a weak line in each 8x8 luma samples, from 0 to 1.
pub(super) fn find_lines(plane: &SmallPlane, threads: &Threads) -> Grid<f32> {
    let [rows, columns] = [plane.height, plane.width].map(|size| size.div_ceil(WEIGHT_SIZE));
    // The blocks at the sides are there twice.
    let width = columns.next_multiple_of(COUNT) + 2;
    let mut facts = vec![0.0; rows * FACTS * width];
    threads.fill_rows(&mut facts, FACTS * width, 8, |row, facts| {
        let top = (row * WEIGHT_SIZE) as i32 - 2;
        add_up_changes((plane.tail(top, -2), plane.stride), facts);
        for facts in facts.chunks_exact_mut(width) {
            facts[0] = facts[1];
            facts[columns + 1] = facts[columns];
        }
    });
    let mut judged = vec![[0.0; 2]; rows * columns];
    threads.fill_rows(&mut judged, columns, 8, |row, judged| {
        let rows = [row.saturating_sub(1), row, (row + 1).min(rows - 1)];
        judge(rows.map(|row| &facts[row * FACTS * width..][..FACTS * width]), judged);
    });
    let mut output = Grid::new(rows, columns, 0.0);
    threads.fill_rows(output.tail_mut(0, 0), columns, 8, |row, output| {
        let near = row.saturating_sub(REACH)..(row + REACH + 1).min(rows);
        let mut sums = vec![0.0; columns];
        for row in near.clone() {
            for (sum, [_, calm]) in sums.iter_mut().zip(&judged[row * columns..]) {
                *sum += calm;
            }
        }
        for (column, output) in output.iter_mut().enumerate() {
            let sums = &sums[column.saturating_sub(REACH)..(column + REACH + 1).min(columns)];
            let calm = sums.iter().sum::<f32>() / (near.len() * sums.len()) as f32;
            *output = judged[row * columns + column][0] * ramp(calm, 0.3, 0.6);
        }
    });
    output
}

/// Goes from 0 to 1 between two numbers.
#[inline(always)]
fn ramp(value: f32, start: f32, end: f32) -> f32 {
    ((value - start) / (end - start)).clamp(0.0, 1.0)
}

dispatch! {
    /// Finds the facts about the blocks of a row. They come one after the other, and the first block
    /// has the second place in each. The samples start two rows above the blocks and two columns to
    /// the left.
    fn add_up_changes(samples: (&[u8], usize), facts: &mut [f32]) = add_up_changes_with;
}

#[inline(always)]
fn add_up_changes_with<S: Simd>(simd: S, (samples, stride): (&[u8], usize), facts: &mut [f32]) {
    /// The samples of a row in the blocks that are done at once, and in those around them that have an
    /// influence.
    const INSIDE: usize = COUNT * WEIGHT_SIZE;
    const AROUND: usize = INSIDE + 4;
    /// The changes are so many times as large as those from one sample to the next.
    const SCALE: f32 = 32.0;
    let ones = simd.shorts(1);
    let width = facts.len() / FACTS;
    for start in (0..width - 2).step_by(COUNT) {
        // The direction of a line is clearer without the noise of single samples.
        let mut smooth = [[0i16; INSIDE + 2]; WEIGHT_SIZE + 2];
        for (y, smooth) in smooth.iter_mut().enumerate() {
            let rows = &samples[y * stride + start * WEIGHT_SIZE..][..2 * stride + AROUND];
            let (above, same, below) = (rows, &rows[stride..], &rows[2 * stride..]);
            let mut sums = [0i16; AROUND];
            for x in 0..AROUND {
                sums[x] = i16::from(above[x]) + 2 * i16::from(same[x]) + i16::from(below[x]);
            }
            for (x, smooth) in smooth.iter_mut().enumerate() {
                *smooth = sums[x] + 2 * sums[x + 1] + sums[x + 2];
            }
        }
        let mut totals = [[0; COUNT]; FACTS];
        for column in (0..COUNT).step_by(2) {
            let mut sums = [simd.ints(0); FACTS];
            let x = column * WEIGHT_SIZE;
            for y in 1..=WEIGHT_SIZE {
                let right = simd.load(&smooth[y][x + 2..]) - simd.load(&smooth[y][x..]);
                let down = simd.load(&smooth[y + 1][x + 1..]) - simd.load(&smooth[y - 1][x + 1..]);
                let changes =
                    [(right, ones), (down, ones), (right, right), (down, down), (right, down)];
                for (sum, (a, b)) in sums.iter_mut().zip(changes) {
                    *sum = *sum + a.multiply_pairs(b);
                }
            }
            for (sum, totals) in sums.into_iter().zip(&mut totals) {
                let mut all = [0; 8];
                sum.store(&mut all);
                let [a, b, c, d, e, f, g, h] = all;
                totals[column..column + 2].copy_from_slice(&[a + b + c + d, e + f + g + h]);
            }
        }
        for (i, (totals, facts)) in totals.iter().zip(facts.chunks_exact_mut(width)).enumerate() {
            let scale = if i < 2 { SCALE } else { SCALE * SCALE };
            let factor = 1.0 / (scale * (WEIGHT_SIZE * WEIGHT_SIZE) as f32);
            for (fact, &total) in facts[start + 1..].iter_mut().zip(totals) {
                *fact = total as f32 * factor;
            }
        }
    }
}

/// Judges the blocks of a row by the facts about them and those above and below. The first number is
/// how clearly there is a weak line, and the second one is 1 for calm blocks and the same as the
/// first one for others.
fn judge(facts: [&[f32]; 3], output: &mut [[f32; 2]]) {
    let width = facts[0].len() / FACTS;
    for (column, output) in output.iter_mut().enumerate() {
        // The facts about the block alone, and together with those around it
        let (mut own, mut mixed) = ([0.0; FACTS], [0.0; FACTS]);
        for (fact, (own, mixed)) in own.iter_mut().zip(&mut mixed).enumerate() {
            let [above, same, below] = facts.map(|facts| {
                let facts = &facts[fact * width + column..][..3];
                facts[1] + SHARE * (facts[0] + facts[2])
            });
            *own = facts[1][fact * width + column + 1];
            let sum = same + SHARE * (above + below);
            *mixed = sum / ((1.0 + 2.0 * SHARE) * (1.0 + 2.0 * SHARE));
        }
        // How much the changes differ from their average
        let spread = |[right, down, squares_right, squares_down, products]: [f32; FACTS]| {
            [squares_right - right * right, squares_down - down * down, products - right * down]
        };
        let ([a, b, _], [right, down, product]) = (spread(own), spread(mixed));
        let (own, strength) = (a + b, right + down);
        // Next to a line, the changes only go in one direction and back.
        let difference = right - down;
        let straight = (difference * difference + 4.0 * product * product).sqrt();
        let line = ramp(strength, 0.036, 0.07)
            * (1.0 - ramp(strength, 1.5, 3.0))
            * ramp(straight / (strength + 0.01), 0.45, 0.65)
            * ramp(own / (strength + 1e-6), 0.25, 0.7);
        *output = [line, if own < 0.03 { 1.0 } else { line }];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, Random};
    use crate::simd::Portable;

    /// Finds the lines in a dark area that slowly gets brighter, with something added to it.
    fn find(add: impl Fn(usize, usize) -> i32) -> Grid<f32> {
        const SIDE: usize = 200;
        let mut picture = Grid::new(SIDE, SIDE, 0);
        for (y, x) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (y, x))) {
            picture[(y, x)] = (30 + (x + y) as i32 / 20 + add(y, x)) as u16;
        }
        find_lines(&part(&picture, 0, 0, SIDE).luma.planes[0], &Threads::new(2))
    }

    #[test]
    fn weak_lines_are_found() {
        // They go through the middle in all directions, and are two samples wide.
        let directions: [fn(usize, usize) -> usize; 5] = [
            |y, _| y,
            |_, x| x,
            |y, x| (y + x) / 2,
            |y, x| 100 + y / 2 - x / 2,
            |y, x| (3 * y + x) / 4,
        ];
        for (i, direction) in directions.into_iter().enumerate() {
            for contrast in [2, 3, 5] {
                let lines = find(|y, x| if direction(y, x) / 2 == 50 { -contrast } else { 0 });
                for (row, column) in
                    (1..24).flat_map(|row| (1..24).map(move |column| (row, column)))
                {
                    let distance = direction(row * 8 + 4, column * 8 + 4).abs_diff(101);
                    let line = lines[(row, column)];
                    let place = (i, contrast, row, column);
                    assert!(distance > 2 || line > 0.5, "{place:?}: {line}");
                    assert!(distance < 24 || line == 0.0, "{place:?}: {line}");
                }
            }
        }
    }

    #[test]
    fn other_things_are_no_lines() {
        let most =
            |add: &dyn Fn(usize, usize) -> i32| find(add).values().fold(0.0f32, |a, &b| a.max(b));
        assert_eq!(most(&|_, _| 0), 0.0);
        // Strong lines and edges
        assert_eq!(most(&|_, x| if x / 2 == 50 { 100 } else { 0 }), 0.0);
        assert_eq!(most(&|y, _| if y < 100 { 0 } else { 100 }), 0.0);
        // A steady change, dots and noise
        assert!(most(&|y, x| (x + 2 * y) as i32 / 4) < 0.1);
        assert_eq!(most(&|y, x| if (y / 4 + x / 4) % 2 == 0 { 3 } else { 0 }), 0.0);
        let mut random = Random::new(1);
        let noise: Vec<i32> = (0..200 * 200).map(|_| random.below(7) as i32).collect();
        let lines = find(|y, x| noise[y * 200 + x]);
        assert!(lines.values().sum::<f32>() < 0.01 * lines.values().len() as f32);
    }

    #[test]
    fn adds_up_all_changes() {
        const WIDTH: usize = 2 * COUNT + 2;
        let mut random = Random::new(1);
        let stride = 2 * COUNT * WEIGHT_SIZE + 7;
        let samples: Vec<u8> = (0..12 * stride).map(|_| random.below(256) as u8).collect();
        let mut expected = vec![0.0; FACTS * WIDTH];
        for (y, x) in (0..8).flat_map(|y| (0..2 * COUNT * WEIGHT_SIZE).map(move |x| (y, x))) {
            // The samples around, where the ones closer to the middle count more
            let smooth = |y: usize, x: usize| -> f32 {
                let around = (0..3).flat_map(|i| (0..3).map(move |j| (i, j)));
                let weigh = |(i, j): (usize, usize)| {
                    f32::from(samples[(y + i) * stride + x + j])
                        * [1.0, 2.0, 1.0][i]
                        * [1.0, 2.0, 1.0][j]
                };
                around.map(weigh).sum::<f32>() / 16.0
            };
            let right = (smooth(y + 1, x + 2) - smooth(y + 1, x)) / 2.0;
            let down = (smooth(y + 2, x + 1) - smooth(y, x + 1)) / 2.0;
            let facts = [right, down, right * right, down * down, right * down];
            for (i, fact) in facts.into_iter().enumerate() {
                expected[i * WIDTH + 1 + x / WEIGHT_SIZE] += fact / 64.0;
            }
        }
        let [mut best, mut portable] = [(); 2].map(|_| vec![0.0; expected.len()]);
        add_up_changes((&samples, stride), &mut best);
        add_up_changes_with(Portable, (&samples, stride), &mut portable);
        assert_eq!(best, portable);
        for (fact, expected) in best.iter().zip(&expected) {
            assert!((fact - expected).abs() < 1e-3 * expected.abs().max(1.0));
        }
    }
}
