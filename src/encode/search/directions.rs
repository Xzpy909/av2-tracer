//! Finds the directions of lines and edges in a picture. They tell which directions are good for
//! the prediction of a block.

use crate::grid::Grid;
use crate::simd::{dispatch, Simd};
use std::ops::Range;

/// The number of joint modes without a direction. Those with one come after them.
pub const FIRST_DIRECTION: usize = 5;

/// The number of directions of joint modes.
const DIRECTIONS: usize = 56;

/// A step of three degrees for each place in a histogram.
const PLACES: usize = 60;

/// The size of a superblock in units of four samples.
const UNITS: usize = 16;

/// The number of samples on each side of a superblock.
const SIDE: usize = 4 * UNITS;

/// The directions in the squares of 4x4 samples of a superblock.
pub struct Directions {
    /// How well the edges of each square fit to the steps of three degrees.
    units: Vec<[f32; PLACES]>,
    /// The samples of the superblock, until its directions are found.
    waiting: Option<(Range<usize>, Range<usize>)>,
}

impl Default for Directions {
    fn default() -> Self {
        Directions { units: vec![[0.0; PLACES]; UNITS * UNITS], waiting: None }
    }
}

/// The angle of a joint mode with a direction, in degrees.
fn angle(direction: usize) -> i32 {
    const BASES: [i32; 8] = [45, 67, 90, 113, 135, 157, 180, 203];
    BASES[direction / 7] + 3 * (direction % 7) as i32 - 9
}

/// The place of a direction in a histogram.
fn place_of(direction: usize) -> usize {
    (angle(direction) as usize + 1) / 3 % PLACES
}

impl Directions {
    /// Starts with another superblock. Many of them do not need any directions.
    pub fn start(&mut self, rows: Range<usize>, columns: Range<usize>) {
        self.waiting = Some((rows, columns));
    }

    /// Looks at the samples of the superblock, if that has not happened yet.
    pub fn prepare(&mut self, source: &Grid<u16>) {
        if let Some(samples) = self.waiting.take() {
            self.find(source, samples);
        }
    }

    /// Looks at the samples of a superblock.
    fn find(&mut self, source: &Grid<u16>, (rows, columns): (Range<usize>, Range<usize>)) {
        self.units.fill([0.0; PLACES]);
        let (last_row, last_column) = (rows.end - 1, columns.end - 1);
        let (mut strengths, mut places) = ([0.0; SIDE], [0; SIDE]);
        for y in rows.clone() {
            // Two rows with a distance of two, or less at the edges of the plane. There is one more
            // sample on both sides.
            let lines = [y.saturating_sub(1), y, (y + 1).min(last_row)].map(|y| {
                let row = source.row(y, 0..source.stride());
                let mut line = [0i16; SIDE + 2];
                line[0] = row[columns.start.saturating_sub(1)] as i16;
                for (output, &sample) in line[1..].iter_mut().zip(&row[columns.clone()]) {
                    *output = sample as i16;
                }
                line[columns.len() + 1] = row[last_column] as i16;
                line
            });
            find_edges(&lines, &mut strengths, &mut places);
            let units = &mut self.units[(y - rows.start) / 4 * UNITS..][..UNITS];
            for x in 0..columns.len() {
                units[x / 4][usize::from(places[x])] += strengths[x];
            }
        }
        // Directions near a strong one are good too. There are two more places on both sides that
        // repeat those from the other end.
        const FACTORS: [f32; 2 * REACH + 1] = [1.0, 2.0, 3.0, 2.0, 1.0];
        const REACH: usize = 2;
        for unit in &mut self.units {
            let mut around = [0.0; PLACES + 2 * REACH];
            around[..REACH].copy_from_slice(&unit[PLACES - REACH..]);
            around[REACH..][..PLACES].copy_from_slice(&unit[..]);
            around[REACH + PLACES..].copy_from_slice(&unit[..REACH]);
            unit.fill(0.0);
            for (strengths, factor) in around.windows(PLACES).zip(FACTORS) {
                for (sum, strength) in unit.iter_mut().zip(strengths) {
                    *sum += factor * strength;
                }
            }
        }
    }

    /// Marks the joint modes with the strongest directions in a part of the superblock.
    pub fn choose(
        &self,
        (rows, columns): (Range<usize>, Range<usize>),
        count: usize,
        is_chosen: &mut [bool; FIRST_DIRECTION + DIRECTIONS],
    ) {
        let mut all = [0.0; PLACES];
        for row in rows {
            for unit in &self.units[row * UNITS..][columns.clone()] {
                all.iter_mut().zip(unit).for_each(|(sum, value)| *sum += value);
            }
        }
        let mut sums: [f32; DIRECTIONS] = std::array::from_fn(|direction| all[place_of(direction)]);
        for _ in 0..count {
            let mut best = (0, -1.0);
            for (direction, &sum) in sums.iter().enumerate() {
                if sum > best.1 {
                    best = (direction, sum);
                }
            }
            is_chosen[FIRST_DIRECTION + best.0] = true;
            sums[best.0] = -1.0;
        }
    }
}

dispatch! {
    /// Finds out how strong the edge at each sample of a line is, and which place its direction has
    /// in a histogram. The lines above and below are there too, and all have one more sample on both
    /// sides.
    fn find_edges(
        lines: &[[i16; SIDE + 2]; 3],
        strengths: &mut [f32; SIDE],
        places: &mut [u8; SIDE],
    ) = find_edges_with;
}

/// The compiler turns this into vector instructions.
#[inline(always)]
fn find_edges_with<S: Simd>(
    _simd: S,
    [above, same, below]: &[[i16; SIDE + 2]; 3],
    strengths: &mut [f32; SIDE],
    places: &mut [u8; SIDE],
) {
    let (mut across, mut down) = ([0.0f32; SIDE], [0.0f32; SIDE]);
    for x in 0..SIDE {
        let corners = [above[x], above[x + 2], below[x], below[x + 2]];
        let [a, b, c, d] = [corners[0], corners[1], corners[2], corners[3]];
        across[x] = f32::from(b + d - a - c + 2 * (same[x + 2] - same[x]));
        down[x] = f32::from(c + d - a - b + 2 * (below[x + 1] - above[x + 1]));
    }
    let mut numbers = [0i32; SIDE];
    for x in 0..SIDE {
        let (dx, dy) = (across[x], down[x]);
        let strength = (dx * dx + dy * dy).sqrt();
        strengths[x] = if strength < 1.0 { 0.0 } else { strength };
        // The angle of the change from 0 to 45 degrees, in places: an arc tangent that is off by
        // less than a hundredth of a degree
        let (width, height) = (dx.abs(), dy.abs());
        let (low, high) = (width.min(height), width.max(height));
        let t = low / (high + 1e-3);
        let t2 = t * t;
        let rest =
            0.999_866 + t2 * (-0.330_300 + t2 * (0.180_141 + t2 * (-0.085_156 + t2 * 0.020_845)));
        let small = PLACES as f32 / std::f32::consts::PI * t * rest;
        let quarter = PLACES as f32 / 2.0;
        let angle = if height > width { quarter - small } else { small };
        // The edge is at a right angle to the direction of the change.
        let place = if dx * dy < 0.0 { quarter + angle } else { quarter - angle };
        numbers[x] = (place + 0.5) as i32;
    }
    for x in 0..SIDE {
        // Both ends of the histogram are the same.
        let number = numbers[x];
        places[x] = if number >= PLACES as i32 { 0 } else { number as u8 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stripes in each direction are recognized.
    #[test]
    fn finds_stripes() {
        let mut directions = Directions::default();
        for direction in 0..DIRECTIONS {
            let angle = (angle(direction) as f32).to_radians();
            let mut source = Grid::new(64, 64, 0);
            for (y, x) in (0..64 * 64).map(|i| (i / 64, i % 64)) {
                let distance = x as f32 * angle.sin() + y as f32 * angle.cos();
                source[(y, x)] = (128.0 + 100.0 * (distance * 0.7).sin()) as u16;
            }
            directions.find(&source, (0..64, 0..64));
            let mut is_chosen = [false; FIRST_DIRECTION + DIRECTIONS];
            directions.choose((2..10, 4..12), 1, &mut is_chosen);
            let chosen = is_chosen[FIRST_DIRECTION..].iter().position(|&is_chosen| is_chosen);
            // Lines do not have a start: some of them have two directions.
            let difference = super::angle(chosen.unwrap()) - super::angle(direction);
            let difference = (difference + 90).rem_euclid(180) - 90;
            assert!(difference.abs() <= 3, "{difference} for {}", super::angle(direction));
        }
    }
}
