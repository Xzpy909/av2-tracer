//! How well people see errors in the parts of a frame. Texture hides them, and a bright area does a
//! bit too, but not in HDR.

use super::logarithm::{exp2, log2};
use super::threads::Threads;
use super::transform::transform;
use crate::block::{TxSize, TxType};
use crate::grid::Grid;
use crate::header::{HLG, PQ};

/// So many luma samples on each side of a square have the same weight.
pub(super) const WEIGHT_SIZE: usize = 8;

/// What hides errors in a kind of pictures.
#[derive(Clone, Copy)]
pub(super) struct Masking {
    /// How strongly texture does it, as a power of its variance.
    texture: f32,
    /// This is added to each variance. Texture that is much weaker hides nothing.
    weakest: f32,
    /// The shares of this that belong to the quarters of a square and to the texture around it. The
    /// rest is for the square as a whole.
    quarters: f32,
    surroundings: f32,
    /// Edges can have a much higher variance than any texture. A square with one hides no more than
    /// with this.
    limit: f32,
    /// How much more errors count in smooth squares and in those with strong texture than the power
    /// says. It goes with the square of the logarithm.
    extremes: f32,
    /// How much more errors count in weak texture in black, as a power of 2, and less in brighter
    /// areas. Half of it is left in dark gray, and nothing in middle gray. They are not just added to
    /// such texture: most of it disappears.
    weak_in_dark: f32,
    /// How much less errors count in white than in middle gray, and there than in black, as a power
    /// of 2.
    light: f32,
    /// Darker areas count as if they were as bright as this. It is a sample with 8 bits.
    darkest: f32,
}

impl Masking {
    pub const VIDEO: Masking = Masking {
        texture: 0.33,
        weakest: 12.0,
        quarters: 0.5,
        surroundings: 0.0,
        limit: 1000.0,
        extremes: 0.0,
        weak_in_dark: 0.0,
        light: 0.3,
        darkest: 0.0,
    };
    pub const PHOTO: Masking =
        Masking { texture: 0.35, surroundings: 0.2, limit: f32::MAX, light: 0.265, ..Self::VIDEO };
    /// Texture hides less in letters and symbols.
    pub const TEXT: Masking = Masking { texture: 0.3, limit: f32::MAX, light: 0.0, ..Self::VIDEO };

    /// The same for samples with a certain transfer function.
    ///
    /// For the brighter half of its light, SDR has 5 times as many levels as from 1 to 2 nits. That
    /// is about how well people see errors. PQ has only twice as many from 500 to 1000 nits, so
    /// errors are easier to see in bright areas. The same goes for the bright half of HLG, but the
    /// dark half is like SDR. In both, texture is a smaller difference between samples than in SDR.
    /// What the others say about weak texture was only measured for SDR.
    pub fn adapted_to(self, transfer: u8) -> Self {
        let darkest = match transfer {
            PQ => 0.0,
            HLG => 128.0,
            _ => return self,
        };
        Masking {
            texture: self.texture.min(0.35),
            weakest: 0.2 * self.weakest,
            quarters: (self.quarters + 0.2).min(1.0 - self.surroundings),
            extremes: self.extremes + 0.02,
            weak_in_dark: 0.0,
            light: -1.6,
            darkest,
            ..self
        }
    }

    /// The base 2 logarithm of how strong texture is, compared with a usual amount.
    #[inline(always)]
    fn strength(&self, variance: f32) -> f32 {
        log2((variance.min(self.limit) + self.weakest) / (100.0 + self.weakest))
    }

    /// The base 2 logarithm of how well errors are seen in texture with a certain variance.
    #[inline(always)]
    fn visibility(&self, variance: f32) -> f32 {
        -self.texture * self.strength(variance)
    }

    /// How close a variance is to that of weak texture: from 0 for smooth areas and strong texture to
    /// 1 where the samples are about 3 levels away from their average.
    #[inline(always)]
    fn weakness(variance: f32) -> f32 {
        /// The base 2 logarithm of that variance, and how far away from it half of the effect is
        /// left.
        const CENTER: f32 = 3.5;
        const WIDTH: f32 = 1.5;
        exp2(-((log2(variance + 1.0) - CENTER) / WIDTH).powi(2))
    }
}

/// What is known about 8x8 luma samples.
#[derive(Clone, Copy, Default)]
struct Square {
    /// How much errors matter without what is around the square.
    weight: f32,
    variance: f32,
}

/// The area around a square has so many others to each side.
const REACH: usize = 2;

/// Edges around a square hide no more than this variance.
const MAX_VARIANCE: f32 = 4000.0;

/// How much errors matter in each 8x8 luma samples, compared with those in gray squares with a usual
/// amount of texture. What is outside of the frame has the same weights as the squares next to it.
pub(super) fn weights(
    luma: &Grid<u16>,
    (width, height): (usize, usize),
    bit_depth: u8,
    masking: Masking,
    threads: &Threads,
) -> Grid<f32> {
    let (rows, columns) = (height.div_ceil(WEIGHT_SIZE), width.div_ceil(WEIGHT_SIZE));
    let all_columns = luma.stride() / WEIGHT_SIZE;
    let all_rows = luma.values().len() / luma.stride() / WEIGHT_SIZE;
    let squares = threads.in_parallel((0..rows).collect(), |row| -> Vec<Square> {
        let weigh = |column| weigh(luma, (row, column), bit_depth, masking);
        (0..columns).map(weigh).collect()
    });
    let weigh_row = |row: usize| -> Vec<f32> {
        let near = &squares[row.saturating_sub(REACH)..(row + REACH + 1).min(rows)];
        let sum = |column: usize| -> f32 {
            near.iter().map(|row| row[column].variance.min(MAX_VARIANCE)).sum()
        };
        let sums: Vec<f32> = (0..columns).map(sum).collect();
        let weights = squares[row].iter().enumerate().map(|(column, square)| {
            let sums = &sums[column.saturating_sub(REACH)..(column + REACH + 1).min(columns)];
            let variance = sums.iter().sum::<f32>() / (near.len() * sums.len()) as f32;
            square.weight * exp2(masking.surroundings * masking.visibility(variance))
        });
        let mut weights: Vec<f32> = weights.collect();
        weights.resize(all_columns, weights[columns - 1]);
        weights
    };
    let mut output = threads.in_parallel((0..rows).collect(), weigh_row);
    output.resize(all_rows, output[rows - 1].clone());
    Grid::from_data(all_columns, output.concat())
}

fn weigh(
    luma: &Grid<u16>,
    (row, column): (usize, usize),
    bit_depth: u8,
    masking: Masking,
) -> Square {
    // The sums of the samples in each quarter, and of their squares
    let (mut sums, mut squares) = ([0u32; 4], [0u32; 4]);
    for y in 0..WEIGHT_SIZE {
        let first = WEIGHT_SIZE * column;
        let samples = luma.row(WEIGHT_SIZE * row + y, first..first + WEIGHT_SIZE);
        for (x, half) in samples.chunks_exact(WEIGHT_SIZE / 2).enumerate() {
            let quarter = y / 4 * 2 + x;
            sums[quarter] += half.iter().map(|&sample| u32::from(sample)).sum::<u32>();
            let square = |&sample: &u16| u32::from(sample) * u32::from(sample);
            squares[quarter] += half.iter().map(square).sum::<u32>();
        }
    }
    // Samples with more bits count as if they had 8.
    let unit = f32::from(1u16 << (bit_depth - 8));
    let variance = |sum: u32, squares: u32, count: f32| {
        (squares as f32 / count - (sum as f32 / count).powi(2)) / (unit * unit)
    };
    // Squares with an edge have a smooth part too, where errors are easier to see.
    let parts = sums.iter().zip(&squares).map(|(&sum, &squares)| {
        exp2(masking.visibility(variance(sum, squares, (WEIGHT_SIZE * WEIGHT_SIZE / 4) as f32)))
    });
    let parts: f32 = parts.sum();
    let count = (WEIGHT_SIZE * WEIGHT_SIZE) as f32;
    let sum = sums.iter().sum::<u32>();
    let variance = variance(sum, squares.iter().sum(), count);
    let in_quarters = masking.quarters * log2(parts / 4.0);
    let share = 1.0 - masking.quarters - masking.surroundings;
    let in_all = share * masking.visibility(variance);
    let extreme = masking.extremes * masking.strength(variance).powi(2);
    let average = (sum as f32 / (count * unit)).max(masking.darkest);
    let darkness = 1.0 - average / 128.0;
    let light = masking.light * darkness;
    let weak = masking.weak_in_dark * darkness.max(0.0) * Masking::weakness(variance);
    Square { weight: exp2(in_quarters + in_all + extreme + light + weak), variance }
}

/// How strong the high frequencies in a picture are, on average for each coefficient. They count
/// less in dark squares and in those with a low weight, because people do not see much of them
/// there.
pub(super) fn fine_texture(
    luma: &Grid<u16>,
    weights: &Grid<f32>,
    (width, height): (usize, usize),
    bit_depth: u8,
) -> f32 {
    const SIZE: usize = WEIGHT_SIZE;
    /// High frequencies are those where the sum of the squares of both coordinates is above this.
    const LOW: usize = 20;
    let is_high = |index: usize| (index / SIZE).pow(2) + (index % SIZE).pow(2) > LOW;
    let mut buffers = Default::default();
    let (mut samples, mut coefficients) = ([0.0; SIZE * SIZE], [0.0; SIZE * SIZE]);
    let (mut sum, mut count) = (0.0, 0);
    // A quarter of them is enough.
    for row in (0..height.div_ceil(SIZE)).step_by(2) {
        for column in (0..width.div_ceil(SIZE)).step_by(2) {
            for (y, samples) in samples.chunks_exact_mut(SIZE).enumerate() {
                let columns = SIZE * column..SIZE * (column + 1);
                let source = luma.row(SIZE * row + y, columns);
                samples.iter_mut().zip(source).for_each(|(a, &b)| *a = f32::from(b as i16));
            }
            let size = TxSize::new(3, 3);
            transform(size, TxType::DctDct, &samples, &mut coefficients, &mut buffers);
            let average = coefficients[0] / SIZE as f32;
            let high = (0..SIZE * SIZE).filter(|&index| is_high(index));
            let strength: f32 = high.clone().map(|index| coefficients[index].abs()).sum();
            sum += strength * average * weights[(row, column)];
            count += high.count();
        }
    }
    // The average is compared with middle gray.
    let unit = f32::from(1u16 << (bit_depth - 8));
    sum / count as f32 / (unit * 128.0 * unit)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (usize, usize) = (60, 58);

    fn picture(sample: impl Fn(usize, usize) -> u16) -> Grid<u16> {
        let samples = (0..64 * 64).map(|i| sample(i / 64, i % 64)).collect();
        Grid::from_data(64, samples)
    }

    /// The weights in a row of 8x8 samples.
    fn row(picture: &Grid<u16>, row: usize, masking: Masking) -> [f32; 8] {
        let weights = weights(picture, SIZE, 8, masking, &Threads::new(2));
        assert_eq!((weights.values().len(), weights.stride()), (64, 8));
        weights.row(row, 0..8).try_into().unwrap()
    }

    #[test]
    fn errors_are_hidden_by_texture() {
        let picture = picture(|row, column| match (row / 8, column / 8) {
            // Weak texture, strong texture, and strong texture only in a corner
            (1, 1) => 100 + (row + column) as u16 % 2 * 10,
            (1, 3) => (row + column) as u16 % 2 * 200,
            (1, 5) if row % 8 < 4 && column % 8 < 4 => (row + column) as u16 % 2 * 200,
            _ => 100,
        });
        let row = row(&picture, 1, Masking::VIDEO);
        assert!(row[0] > 1.5 && row[0] == row[2] && row[0] == row[4] && row[0] == row[7]);
        assert!(row[1] < row[0] && row[1] > row[5]);
        assert!(row[3] < 0.6 && row[5] > 1.5 * row[3]);
        // Edges in videos hide no more than strong texture.
        assert_eq!(Masking::VIDEO.visibility(5000.0), Masking::VIDEO.visibility(1000.0));
    }

    #[test]
    fn texture_hides_errors_around_it() {
        let picture = picture(|row, column| match column {
            0..16 => (row + column) as u16 % 2 * 200,
            _ => 100,
        });
        // The closer it is, the better errors are hidden, and the texture itself hides them best.
        let [first, second, next, near, far, last, ..] = row(&picture, 4, Masking::PHOTO);
        assert!(first < second && second < next && next < near && near < far && far == last);
        let [first, second, next, near, far, last, ..] = row(&picture, 4, Masking::VIDEO);
        assert!(first == second && second < next && next == near && near == far && far == last);
    }

    #[test]
    fn errors_are_easier_to_see_in_dark_parts() {
        let picture = picture(|_, column| [0, 128, 255, 255][column / 16]);
        let [black, _, gray, _, white, ..] = row(&picture, 1, Masking::VIDEO);
        assert!(black > 1.2 * gray && gray > 1.2 * white);
        assert!((black / gray - 0.3f32.exp2()).abs() < 0.001);
    }

    #[test]
    fn errors_are_easier_to_see_in_bright_parts_of_hdr() {
        let picture = picture(|_, column| [20, 60, 100, 140, 180, 220, 220, 220][column / 8]);
        for transfer in [PQ, HLG] {
            for masking in [Masking::VIDEO, Masking::PHOTO, Masking::TEXT] {
                let weights = row(&picture, 1, masking.adapted_to(transfer));
                let (dark, bright) = weights[..6].split_at(3);
                assert!(bright.windows(2).all(|pair| pair[1] > 1.1 * pair[0]), "{weights:?}");
                // The dark half of HLG has about as many levels as SDR.
                match transfer {
                    PQ => assert!(dark.windows(2).all(|pair| pair[1] > 1.1 * pair[0])),
                    _ => assert!(dark[0] == dark[1] && dark[1] == dark[2]),
                }
                assert!(bright[0] > dark[2], "{weights:?}");
            }
        }
    }

    #[test]
    fn samples_with_more_bits() {
        let picture = picture(|row, column| (row * column % 256) as u16);
        let [low, high] = [8, 10].map(|bit_depth| {
            let picture = picture.map(|&sample| sample << (bit_depth - 8));
            let weights = weights(&picture, SIZE, bit_depth, Masking::PHOTO, &Threads::new(1));
            let texture = fine_texture(&picture, &weights, SIZE, bit_depth);
            (weights, texture)
        });
        let pairs = low.0.values().zip(high.0.values());
        assert!(pairs.clone().all(|(low, high)| (low / high - 1.0).abs() < 1e-3));
        assert!((low.1 / high.1 - 1.0).abs() < 1e-3);
    }

    #[test]
    fn fine_texture_is_bright_and_sharp() {
        let texture = |sample: fn(usize, usize) -> u16| {
            let picture = picture(sample);
            let weights = weights(&picture, SIZE, 8, Masking::PHOTO, &Threads::new(1));
            fine_texture(&picture, &weights, SIZE, 8)
        };
        assert_eq!(texture(|_, _| 100), 0.0);
        let smooth = texture(|row, column| (row + column) as u16);
        let sharp = texture(|row, column| 50 + (row * 7 + column * 13) as u16 % 40);
        let bright = texture(|row, column| 150 + (row * 7 + column * 13) as u16 % 40);
        assert!(smooth < 0.1 && sharp > 1.0 && bright > 1.3 * sharp, "{smooth} {sharp} {bright}");
    }
}
