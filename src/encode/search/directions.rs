//! Finds the directions of lines and edges in a picture. They tell which directions are good for
//! the prediction of a block.

use crate::grid::Grid;
use std::ops::Range;

/// The number of joint modes without a direction. Those with one come after them.
pub const FIRST_DIRECTION: usize = 5;

/// The number of directions of joint modes.
const DIRECTIONS: usize = 56;

/// A step of three degrees for each place in a histogram.
const PLACES: usize = 60;

/// The size of a superblock in units of four samples.
const UNITS: usize = 16;

/// The directions in the squares of 4x4 samples of a superblock.
pub struct Directions {
    /// How well the edges of each square fit to the directions.
    units: Vec<[f32; DIRECTIONS]>,
    /// The samples of the superblock, until its directions are found.
    waiting: Option<(Range<usize>, Range<usize>)>,
}

impl Default for Directions {
    fn default() -> Self {
        Directions { units: vec![[0.0; DIRECTIONS]; UNITS * UNITS], waiting: None }
    }
}

/// The angle of a joint mode with a direction, in degrees.
fn angle(direction: usize) -> i32 {
    const BASES: [i32; 8] = [45, 67, 90, 113, 135, 157, 180, 203];
    BASES[direction / 7] + 3 * (direction % 7) as i32 - 9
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
        // How strong the edges with each angle are. There are two more places on both sides that
        // repeat those from the other end.
        const SIDES: usize = 2;
        let mut strengths = vec![[0.0f32; PLACES + 2 * SIDES]; UNITS * UNITS];
        let last_row = rows.end - 1;
        let last_column = columns.end - 1;
        for y in rows.clone() {
            // Two rows with a distance of two, or less at the edges of the plane.
            let above = source.row(y.saturating_sub(1), 0..source.stride());
            let below = source.row((y + 1).min(last_row.max(y)), 0..source.stride());
            let row = source.row(y, 0..source.stride());
            for x in columns.clone() {
                let (left, right) = (x.saturating_sub(1), (x + 1).min(last_column));
                let [a, b, c, d] =
                    [above[left], above[right], below[left], below[right]].map(f32::from);
                let (n, s) = (f32::from(above[x]), f32::from(below[x]));
                let (w, e) = (f32::from(row[left]), f32::from(row[right]));
                let dx = b + d - a - c + 2.0 * (e - w);
                let dy = c + d - a - b + 2.0 * (s - n);
                let strength = (dx * dx + dy * dy).sqrt();
                if strength < 1.0 {
                    continue;
                }
                // The edge is at a right angle to the direction of the change.
                let angle = 90.0 - dy.atan2(dx).to_degrees();
                let place = (angle.rem_euclid(180.0) / 3.0).round() as usize % PLACES;
                let unit = (y - rows.start) / 4 * UNITS + (x - columns.start) / 4;
                strengths[unit][SIDES + place] += strength;
            }
        }
        // Directions near a strong one are good too.
        const FACTORS: [f32; 2 * SIDES + 1] = [1.0, 2.0, 3.0, 2.0, 1.0];
        let places: [usize; DIRECTIONS] =
            std::array::from_fn(|direction| (angle(direction) as usize + 1) / 3 % PLACES);
        for (unit, strengths) in self.units.iter_mut().zip(&mut strengths) {
            strengths.copy_within(PLACES..PLACES + SIDES, 0);
            strengths.copy_within(SIDES..2 * SIDES, SIDES + PLACES);
            for (sum, &place) in unit.iter_mut().zip(&places) {
                let near = strengths[place..].iter().zip(FACTORS);
                *sum = near.map(|(strength, factor)| strength * factor).sum();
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
        let mut sums = [0.0; DIRECTIONS];
        for row in rows {
            for unit in &self.units[row * UNITS..][columns.clone()] {
                sums.iter_mut().zip(unit).for_each(|(sum, value)| *sum += value);
            }
        }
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
