//! The guided detail filter. It adds a correction to each luma sample that comes from a table,
//! by what the samples around it look like.

use super::stripe::Stripe;
use super::Area;
use crate::grid::Band;
use crate::header::{FrameHeader, GuidedFilter};
use crate::simd::{dispatch, Ints, Shorts, Simd, LANES};
use crate::tables::guided::{BIASES, INTER_CORRECTIONS, INTRA_CORRECTIONS, LIMITS, WEIGHTS};

/// The samples to look at, as rows and columns. Each stands for the one on the opposite side too.
const PLACES: [(isize, isize); 18] = [
    (6, 0),
    (5, 0),
    (4, 0),
    (3, 0),
    (2, 1),
    (2, 0),
    (2, -1),
    (1, 2),
    (1, 1),
    (1, 0),
    (1, -1),
    (1, -2),
    (0, 6),
    (0, 5),
    (0, 4),
    (0, 3),
    (0, 2),
    (0, 1),
];

/// The number of features: one for each of these places, and one for each direction.
const FEATURES: usize = PLACES.len() + DIRECTIONS.len();

/// Each sum is over this many products of two features and their weights.
const PAIRS: usize = FEATURES / 2;

/// The directions in which to look for changes: vertical, horizontal and two diagonal ones.
const DIRECTIONS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (-1, 1)];

/// The size of a part of the frame that is filtered at once.
const PART: usize = 64;

/// What the table says for the samples of a part.
pub(crate) type Corrections = [[i8; PART]; PART];

/// The weights of two features for three sums and four samples in a row. Squares of 2x2 samples use
/// the same weights, so this is for all ways to choose them for two squares.
type Choices = [[[[i16; 2]; 4]; CLASSES * CLASSES]; 3];

/// The weights of all features for three sums, for 16 samples of two rows. They have the order of
/// `Shorts::interleave`.
type Weights = [[[[i16; LANES]; 2]; 3]; PAIRS];

/// How many weights there are for each feature.
const CLASSES: usize = 4;

pub(crate) struct Guided {
    pub unit_size: usize,
    limits: &'static [[i16; CLASSES]; FEATURES],
    weights: Vec<Choices>,
    biases: &'static [i16; 3],
    corrections: &'static [i8],
    /// How many steps of the three sums the table of corrections has on each side of zero.
    steps: i32,
    scale: i16,
    bit_depth: u8,
}

/// Which tables to use for a frame, by how far away its first references are.
fn distance_class(header: &FrameHeader) -> usize {
    let Some(inter) = header.inter.as_ref().filter(|_| !header.is_intra()) else { return 0 };
    let nearest = inter.references.iter().take(2).filter(|reference| reference.order.is_some());
    match nearest.map(|reference| reference.distance.abs()).max().unwrap_or(0) {
        1 => 1,
        2 => 2,
        3..=5 => 3,
        6..=10 => 4,
        _ => 5,
    }
}

impl Guided {
    pub fn new(filter: &GuidedFilter, header: &FrameHeader, bit_depth: u8) -> Self {
        let distance = distance_class(header);
        let base = if distance == 0 { 85 } else { 110 };
        let index = header.quantization.base_index as i32;
        let quality = index - base - 24 * (i32::from(bit_depth) - 8);
        let strength = ((quality - 37) / 25).clamp(0, 2) as usize + filter.strength;
        let (corrections, steps) = match distance {
            0 => (&INTRA_CORRECTIONS[strength][..], 8),
            _ => (&INTER_CORRECTIONS[distance - 1][strength][..], 5),
        };
        Guided {
            unit_size: filter.unit_size,
            limits: &LIMITS[distance][strength],
            weights: arrange(&WEIGHTS[distance][strength]),
            biases: &BIASES[distance][strength],
            corrections,
            steps,
            scale: filter.scale as i16,
            bit_depth,
        }
    }

    /// Changes blocks in a part of the frame with at most 64 samples in both directions.
    pub fn filter(&self, source: &Stripe, output: &mut Band<u16>, part: &Area, blocks: &[Area]) {
        let max = (1 << self.bit_depth) - 1;
        let corrections = self.corrections(source, part);
        for block in blocks {
            let columns = block.x.start - part.x.start..block.x.end - part.x.start;
            for y in block.y.clone() {
                let corrections = &corrections[y - part.y.start][columns.clone()];
                let output = output.row_mut(y, block.x.clone());
                for (sample, &correction) in output.iter_mut().zip(corrections) {
                    let change = self.scaled(correction, self.scale);
                    *sample = (*sample as i16 + change).clamp(0, max) as u16;
                }
            }
        }
    }

    /// What a value from the table adds to a sample.
    #[inline(always)]
    pub fn scaled(&self, correction: i8, scale: i16) -> i16 {
        let shift = 12 - self.bit_depth;
        let product = i16::from(correction) * scale;
        let size = (product.abs() + (1 << shift >> 1)) >> shift;
        if product < 0 {
            -size
        } else {
            size
        }
    }

    /// Looks up the corrections for a part of the frame.
    pub fn corrections(&self, source: &Stripe, part: &Area) -> Corrections {
        let mut output = [[0; PART]; PART];
        correct(self, source, part, &mut output);
        output
    }
}

/// Arranges the weights for `choose_weights`.
fn arrange(weights: &[[[i16; CLASSES]; FEATURES]; 3]) -> Vec<Choices> {
    let arrange_two = |first: usize| {
        std::array::from_fn(|sum| {
            std::array::from_fn(|classes| {
                // Each square has two of the samples.
                let classes = [classes % CLASSES, classes / CLASSES];
                std::array::from_fn(|i| {
                    [first, first + 1].map(|feature| weights[sum][feature][classes[i / 2]])
                })
            })
        })
    };
    (0..FEATURES).step_by(2).map(arrange_two).collect()
}

/// Chooses the weights for the samples of two rows. There is a class for each four of them.
#[inline(always)]
fn choose_weights(choices: &[Choices], classes: &[usize; LANES / 4], output: &mut Weights) {
    for (output, choices) in output.iter_mut().zip(choices) {
        for (output, choices) in output.iter_mut().zip(choices) {
            for (i, &class) in classes.iter().enumerate() {
                let weights = choices[class % (CLASSES * CLASSES)].as_flattened();
                output[i % 2][i / 2 * 8..][..8].copy_from_slice(weights);
            }
        }
    }
}

dispatch! {
    fn correct(guided: &Guided, source: &Stripe, part: &Area, output: &mut Corrections)
        = correct_with;
}

#[inline(always)]
fn correct_with<S: Simd>(
    simd: S,
    guided: &Guided,
    source: &Stripe,
    part: &Area,
    output: &mut Corrections,
) {
    let mut changes = [[[0; PART + LANES]; PART + 2]; DIRECTIONS.len()];
    find_changes(simd, source, part, &mut changes);
    let mut weights: Weights = [[[[0; LANES]; 2]; 3]; PAIRS];
    for i in (0..part.y.len()).step_by(2) {
        // The sums of four rows, starting one before these two.
        let mut columns = [[0; PART + LANES]; DIRECTIONS.len()];
        for (columns, changes) in columns.iter_mut().zip(&changes) {
            for x in (0..part.x.len() + 2).step_by(LANES) {
                let mut sum = simd.shorts(0);
                for row in &changes[i..i + 4] {
                    sum = sum + simd.load(&row[x..]);
                }
                sum.store(&mut columns[x..]);
            }
        }
        for x in (0..part.x.len()).step_by(LANES) {
            // These features are the same for both rows.
            let mut sums = [simd.shorts(0); DIRECTIONS.len()];
            for (sum, columns) in sums.iter_mut().zip(&columns) {
                *sum = add_squares(simd, &columns[x..]);
            }
            // The directions in which the picture changes most say which limits and weights to use.
            let is_first = sums[0].max(sums[1]).is_equal(sums[1]);
            let is_second = sums[2].max(sums[3]).is_equal(sums[3]);
            let masks = [is_first, is_second, is_first & is_second];
            choose_weights(&guided.weights, &find_classes([is_first, is_second]), &mut weights);
            let mut limits = [simd.shorts(0); FEATURES];
            for (limits, values) in limits.iter_mut().zip(guided.limits) {
                *limits = choose(simd, masks, values);
            }
            let shift = if guided.bit_depth == 8 { 2 } else { 4 };
            for (sum, &limits) in sums.iter_mut().zip(&limits[PLACES.len()..]) {
                *sum = sum.shift_right(shift).min(limits);
            }
            for j in 0..2 {
                let place = (part.x.start + x, part.y.start + i + j);
                let totals = add_features(simd, guided, source, place, (&limits, &sums), &weights);
                look_up(simd, guided, totals, &mut output[i + j][x..]);
            }
        }
    }
}

/// The three sums for each of 16 samples, in the order of `Shorts::interleave`.
#[inline(always)]
fn add_features<S: Simd>(
    simd: S,
    guided: &Guided,
    source: &Stripe,
    place: (usize, usize),
    (limits, sums): (&[S::Shorts; FEATURES], &[S::Shorts; DIRECTIONS.len()]),
    weights: &Weights,
) -> [[S::Ints; 2]; 3] {
    let mut totals = [[simd.ints(0); 2]; 3];
    for (totals, &bias) in totals.iter_mut().zip(guided.biases) {
        *totals = [simd.ints(i32::from(bias)); 2];
    }
    let shift = 10 - u32::from(guided.bit_depth);
    let middle = simd.load(source.row(place, (0, 0), LANES));
    for (k, weights) in weights.iter().enumerate() {
        let mut features = [simd.shorts(0); 2];
        for (feature, k) in features.iter_mut().zip(2 * k..) {
            if k >= PLACES.len() {
                *feature = sums[k - PLACES.len()];
                continue;
            }
            // How much the neighbors differ, up to some limits.
            let (down, right) = PLACES[k];
            let (lowest, highest) = (simd.shorts(0) - limits[k], limits[k]);
            for step in [(down, right), (-down, -right)] {
                let neighbors = simd.load(source.row(place, step, LANES));
                let differences = (neighbors - middle).shift_left(shift);
                *feature = *feature + differences.clamp(lowest, highest);
            }
            *feature = feature.clamp(simd.shorts(-512), simd.shorts(511));
        }
        let features = features[0].interleave(features[1]);
        for (totals, weights) in totals.iter_mut().zip(weights) {
            for i in 0..2 {
                totals[i] = totals[i] + features[i].multiply_pairs(simd.load(&weights[i]));
            }
        }
    }
    totals
}

/// Finds the corrections for three sums at each sample. The table has twice as many steps for each
/// of them as there are on one side of zero.
#[inline(always)]
fn look_up<S: Simd>(simd: S, guided: &Guided, totals: [[S::Ints; 2]; 3], output: &mut [i8]) {
    const BITS: u32 = 15;
    let steps = guided.steps as i16;
    let mut places = simd.shorts(0);
    for mut totals in totals {
        for total in &mut totals {
            // This is faster than a multiplication.
            let scaled = match steps {
                8 => total.shift_left(3),
                _ => total.shift_left(2) + *total,
            };
            let sizes = (scaled.abs() + simd.ints(1 << (BITS - 1))).shift_right(BITS);
            *total = sizes.with_sign_of(scaled);
        }
        let step = totals[0].pack(totals[1]).clamp(simd.shorts(-steps), simd.shorts(steps - 1));
        places = places.multiply(simd.shorts(2 * steps)) + step + simd.shorts(steps);
    }
    let mut numbers = [0u16; LANES];
    places.store(&mut numbers);
    for i in 0..LANES {
        output[i] = guided.corrections[usize::from(numbers[i])];
    }
}

/// Which weights to use for each four samples. All bits of the numbers in the masks are the same.
#[inline(always)]
fn find_classes<V: Shorts>(masks: [V; 2]) -> [usize; LANES / 4] {
    let mut numbers = [[0u16; LANES]; 2];
    masks[0].store(&mut numbers[0]);
    masks[1].store(&mut numbers[1]);
    let mut classes = [0; LANES / 4];
    for (i, class) in classes.iter_mut().enumerate() {
        let bit = |mask: usize, i: usize| usize::from(numbers[mask][i] & 1);
        let at = |i: usize| bit(0, i) + 2 * bit(1, i);
        *class = at(4 * i) + CLASSES * at(4 * i + 2);
    }
    classes
}

/// Chooses one of four values for each sample. The last mask is for those that are in both others.
#[inline(always)]
fn choose<S: Simd>(
    simd: S,
    masks: [S::Shorts; 3],
    &[first, second, third, fourth]: &[i16; CLASSES],
) -> S::Shorts {
    // What turns the first one into the others
    let steps = [second - first, third - first, fourth - second - third + first];
    let mut value = simd.shorts(first);
    for i in 0..3 {
        value = value + (masks[i] & simd.shorts(steps[i]));
    }
    value
}

/// How much samples differ from their neighbors, for a part of the frame and one more sample on
/// each side.
type Changes = [[i16; PART + LANES]; PART + 2];

/// How much each sample differs from those on both sides of it, for each direction.
#[inline(always)]
fn find_changes<S: Simd>(
    simd: S,
    source: &Stripe,
    part: &Area,
    changes: &mut [Changes; DIRECTIONS.len()],
) {
    let start = (part.x.start, part.y.start);
    for i in 0..part.y.len() + 2 {
        for x in (0..part.x.len() + 2).step_by(LANES) {
            let (y, x_step) = (i as isize - 1, x as isize - 1);
            let middle = simd.load(source.row(start, (y, x_step), LANES));
            for (changes, (down, right)) in changes.iter_mut().zip(DIRECTIONS) {
                let first = simd.load(source.row(start, (y + down, x_step + right), LANES));
                let last = simd.load(source.row(start, (y - down, x_step - right), LANES));
                (middle + middle - first - last).abs().store(&mut changes[i][x..]);
            }
        }
    }
}

/// Finds the sums over the 4x4 samples around each square of 2x2 samples, for all of its samples.
/// There is a sum for each column, starting one before the first square.
#[inline(always)]
fn add_squares<S: Simd>(simd: S, columns: &[i16]) -> S::Shorts {
    let mut sum = simd.load(columns);
    for i in 1..4 {
        sum = sum + simd.load(&columns[i..]);
    }
    sum.repeat_first()
}
