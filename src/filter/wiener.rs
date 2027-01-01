//! Wiener filters: weighted sums of the samples around each sample.

use super::stripe::Stripe;
use super::{Area, Context};
use crate::grid::Band;
use crate::header::WienerFilter;
use crate::tables::filters::CLASSES;
use crate::transform::{quantizer_step, round_shift, round_shift_even};

/// The number of bits after the point in coefficients.
pub(crate) const PRECISION: u32 = 7;

/// Which samples the coefficients are for, as rows and columns. Each one is for the sample on the
/// opposite side too.
pub(crate) const LUMA_PLACES: [(isize, isize); 16] = [
    (1, 0),
    (0, 1),
    (2, 0),
    (0, 2),
    (1, 1),
    (-1, 1),
    (2, 1),
    (2, -1),
    (1, 2),
    (1, -2),
    (3, 0),
    (0, 3),
    (4, 0),
    (0, 4),
    (3, 3),
    (3, -3),
];
pub(crate) const CHROMA_PLACES: [(isize, isize); 6] =
    [(1, 0), (0, 1), (1, 1), (-1, 1), (2, 0), (0, 2)];

/// The number of blocks of four samples in a part of 64 samples.
pub(crate) const BLOCKS: usize = 16;

/// A filter that is ready to use.
pub(crate) struct Kernel {
    /// Pairs of neighbors and the coefficient for both.
    pairs: Vec<((isize, isize), i32)>,
    /// The coefficient of the sample itself.
    center: i32,
    /// Luma samples that chroma filters use too, and the coefficient of the one at the same place.
    luma: Vec<((isize, isize), i32)>,
    luma_center: i32,
}

impl Kernel {
    pub fn new(filter: &WienerFilter, is_chroma: bool) -> Self {
        let places = if is_chroma { &CHROMA_PLACES[..] } else { &LUMA_PLACES[..] };
        let used = |pair: &((isize, isize), i32)| pair.1 != 0;
        let coefficients = filter.map(i32::from);
        let pairs: Vec<_> = places.iter().copied().zip(coefficients).filter(used).collect();
        let mut luma = Vec::new();
        if is_chroma {
            let places = places.iter().flat_map(|&(row, column)| [(row, column), (-row, -column)]);
            luma = places.zip(coefficients[6..].iter().copied()).filter(used).collect();
        }
        // The coefficients are for the differences to the sample in the middle.
        let sum = |pairs: &[((isize, isize), i32)]| pairs.iter().map(|pair| pair.1).sum::<i32>();
        let (center, luma_center) = ((1 << PRECISION) - 2 * sum(&pairs), -sum(&luma));
        Kernel { pairs, center, luma, luma_center }
    }

    /// Takes one of the filters from the specification.
    pub fn for_class(filter: &[i16; 13]) -> Self {
        let coefficients = filter.map(i32::from);
        let pairs = LUMA_PLACES.iter().copied().zip(coefficients).take(12);
        Kernel {
            pairs: pairs.filter(|pair| pair.1 != 0).collect(),
            center: (1 << PRECISION) + coefficients[12],
            luma: Vec::new(),
            luma_center: 0,
        }
    }

    /// Filters a block of at most 64 samples in a row.
    pub fn filter(
        &self,
        source: &Stripe,
        luma: Option<&Stripe>,
        output: &mut Band<u16>,
        block: &Area,
        max: i32,
    ) {
        let width = block.x.len();
        for y in block.y.clone() {
            let place = (block.x.start, y);
            let mut sums = [0; 64];
            let sums = &mut sums[..width];
            for (sum, &sample) in sums.iter_mut().zip(source.row(place, (0, 0), width)) {
                *sum = self.center * i32::from(sample);
            }
            for &((down, right), coefficient) in &self.pairs {
                let first = source.row(place, (down, right), width);
                let second = source.row(place, (-down, -right), width);
                for ((sum, &first), &second) in sums.iter_mut().zip(first).zip(second) {
                    *sum += coefficient * (i32::from(first) + i32::from(second));
                }
            }
            if let Some(luma) = luma {
                let center = [((0, 0), self.luma_center)];
                for &(step, coefficient) in self.luma.iter().chain(&center) {
                    for (sum, &sample) in sums.iter_mut().zip(luma.row(place, step, width)) {
                        *sum += coefficient * i32::from(sample);
                    }
                }
            }
            for (sample, &sum) in output.row_mut(y, block.x.clone()).iter_mut().zip(&*sums) {
                *sample = round_shift(sum, PRECISION).clamp(0, max) as u16;
            }
        }
    }
}

/// Puts blocks of 4x4 samples into classes by how much they change in some directions.
pub(crate) struct Classifier {
    /// What to add to the features, by the number of samples whose transform is empty.
    changes: [[i32; 4]; WINDOW * WINDOW + 1],
    bit_depth: u8,
}

/// Features come from this many samples in both directions.
const WINDOW: usize = 6;

/// How much each feature counts. The first one is not in use.
const FEATURE_SCALES: [i32; 3] = [3739, 3273, 3074];

/// Two samples and the one between them, for each feature.
const FEATURE_PLACES: [(isize, isize); 3] = [(-1, 0), (-1, 1), (-1, -1)];

impl Classifier {
    pub fn new(base_index: usize, bit_depth: u8) -> Self {
        const WEIGHTS: [[i64; 3]; 4] =
            [[-527, 15325, 321], [26436, -17705, 17905], [366, -147, -194], [202, -267, -179]];
        const OFFSETS: [i64; 4] = [-547, -21565, -573, -680];
        let step = quantizer_step(base_index, 0, crate::header::max_index(bit_depth)) as i32;
        let step = i64::from(round_shift(step, u32::from(bit_depth) - 8));
        let changes = std::array::from_fn(|count| {
            let empty = 7 * count as i64;
            let product = (empty * step + 128) >> 8;
            std::array::from_fn(|i| {
                let [first, second, third] = WEIGHTS[i];
                let value = first * (empty << 5) + second * step + third * product;
                let size = (value.abs() + (1 << 12)) >> 13;
                (255 * (OFFSETS[i] + if value < 0 { -size } else { size })) as i32
            })
        });
        Classifier { changes, bit_depth }
    }

    /// Finds the classes of all blocks in a part of the frame.
    pub fn classify(
        &self,
        context: &Context,
        source: &Stripe,
        part: &Area,
        tile: &Area,
    ) -> [[u8; BLOCKS]; BLOCKS] {
        const SIZE: usize = 4 * BLOCKS + 2;
        let (width, height) = (part.x.len(), part.y.len());
        // Features start one sample above and to the left of the part, and end one sample after it.
        let mut features = [[[0u16; SIZE]; SIZE]; 3];
        let start = (part.x.start, part.y.start);
        for (feature, (down, right)) in features.iter_mut().zip(FEATURE_PLACES) {
            for (i, values) in feature[..height + 2].iter_mut().enumerate() {
                let i = i as isize - 1;
                let row = |down, right| source.row(start, (i + down, right - 1), width + 2);
                let (first, middle, last) = (row(down, right), row(0, 0), row(-down, -right));
                for (x, value) in values[..width + 2].iter_mut().enumerate() {
                    let sum = i32::from(first[x]) + i32::from(last[x]);
                    *value = (sum - 2 * i32::from(middle[x])).unsigned_abs() as u16;
                }
            }
        }

        let mut is_empty = [[false; SIZE]; SIZE];
        let rows = source.area.y.start.max(tile.y.start)..source.area.y.end.min(tile.y.end);
        for (i, row) in is_empty[..height + 2].iter_mut().enumerate() {
            let y = (start.1 + i).saturating_sub(1).clamp(rows.start, rows.end - 1);
            for (j, is_empty) in row[..width + 2].iter_mut().enumerate() {
                let x = (start.0 + j).saturating_sub(1).clamp(part.x.start, part.x.end - 1);
                *is_empty = context.decoded.transforms[0][(y / 4, x / 4)].is_zero;
            }
        }

        let depth_shift = u32::from(self.bit_depth) - 8;
        let mut classes = [[0; BLOCKS]; BLOCKS];
        for (i, classes) in classes[..height / 4].iter_mut().enumerate() {
            for (j, class) in classes[..width / 4].iter_mut().enumerate() {
                let rows = 4 * i..4 * i + WINDOW;
                let columns = 4 * j..4 * j + WINDOW;
                let empty = is_empty[rows.clone()]
                    .iter()
                    .map(|row| row[columns.clone()].iter().filter(|&&is_empty| is_empty).count())
                    .sum::<usize>();
                let changes = &self.changes[empty];
                let level = |value| (round_shift_even(value, 14).clamp(0, 255) >> 5) as usize;
                let mut index = level(changes[0]);
                for (k, feature) in features.iter().enumerate() {
                    let rows = feature[rows.clone()].iter();
                    let sum = rows
                        .flat_map(|row| &row[columns.clone()])
                        .map(|&value| i32::from(value))
                        .sum::<i32>();
                    let value = round_shift(sum * FEATURE_SCALES[k], depth_shift);
                    index = index << 3 | level(value + changes[k + 1]);
                }
                *class = CLASSES[index];
            }
        }
        classes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::Grid;

    #[test]
    fn flat_areas_stay_the_same() {
        let plane = Grid::new(64, 64, 100);
        let area = Area { x: 0..64, y: 0..56 };
        let region = Area { x: 0..64, y: 0..64 };
        let stripe = Stripe::new(&plane, &plane, &region, 0..56, Stripe::default());
        for is_chroma in [false, true] {
            let mut output = Grid::new(64, 64, 0);
            let filter = std::array::from_fn(|i| i as i8 - 8);
            let kernel = Kernel::new(&filter, is_chroma);
            let luma = is_chroma.then_some(&stripe);
            kernel.filter(&stripe, luma, &mut output.band(), &area, 255);
            assert!(output.row(55, 0..64).iter().all(|&sample| sample == 100));
        }
    }
}
