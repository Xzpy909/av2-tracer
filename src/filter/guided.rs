//! The guided detail filter. It adds a correction to each luma sample that comes from a table,
//! by what the samples around it look like.

use super::stripe::Stripe;
use super::Area;
use crate::grid::Grid;
use crate::header::{FrameHeader, GuidedFilter};
use crate::tables::guided::{BIASES, INTER_CORRECTIONS, INTRA_CORRECTIONS, LIMITS, WEIGHTS};
use crate::transform::round_shift_even;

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

/// The directions in which to look for changes: vertical, horizontal and two diagonal ones.
const DIRECTIONS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (-1, 1)];

/// The size of a part of the frame that is filtered at once.
const PART: usize = 64;

/// A row of such a part.
type Row = [i16; PART];

/// What the table says for the samples of a part.
pub(crate) type Corrections = [[i8; PART]; PART];

/// Something at an address that suits vector instructions.
#[repr(align(16))]
struct Aligned<T>(T);

/// The values of two features for each sample of a row, or their weights.
type Pairs = Aligned<[[i16; 2]; PART]>;

/// The weights of two features for three sums and four samples in a row. Squares of 2x2 samples use
/// the same weights, so this is for all ways to choose them for two squares.
type Choices = [[[[i16; 2]; 4]; CLASSES * CLASSES]; 3];

/// How many weights there are for each feature.
const CLASSES: usize = 4;

pub(crate) struct Guided {
    pub unit_size: usize,
    limits: &'static [[i16; CLASSES]; FEATURES],
    weights: Vec<Choices>,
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
            weights: arrange(&WEIGHTS[distance][strength], &BIASES[distance][strength]),
            corrections,
            steps,
            scale: filter.scale as i16,
            bit_depth,
        }
    }

    /// Changes blocks in a part of the frame with at most 64 samples in both directions.
    pub fn filter(&self, source: &Stripe, output: &mut Grid<u16>, part: &Area, blocks: &[Area]) {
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
        let changes = find_changes(source, part);
        let mut limits = [[0; PART]; FEATURES];
        // There is one more that is always 1, and one that is not used.
        let mut features = [[0; PART]; FEATURES + 2];
        features[FEATURES] = [1; PART];
        let mut pairs = Aligned([[0; 2]; PART]);
        let mut weights = [const { [const { Aligned([[0; 2]; PART]) }; 3] }; FEATURES / 2 + 1];
        let mut products = [const { Aligned([[0; PART]; 3]) }; FEATURES / 2 + 1];
        for (i, output) in output[..part.y.len()].chunks_exact_mut(2).enumerate() {
            // These features are the same for both rows.
            let sums = &mut features[PLACES.len()..];
            for (sums, changes) in sums.iter_mut().zip(&changes) {
                add_squares(&changes[2 * i..2 * i + 4], sums);
            }
            let classes = self.choose_limits(sums, &mut limits);
            for (choices, weights) in self.weights.iter().zip(&mut weights) {
                choose_weights(choices, &classes, weights);
            }
            let shift = if self.bit_depth == 8 { 2 } else { 4 };
            for (sums, limits) in sums.iter_mut().zip(&limits[PLACES.len()..]) {
                for x in 0..PART {
                    sums[x] = (sums[x] >> shift).min(limits[x]);
                }
            }
            for (j, output) in output.iter_mut().enumerate() {
                let place = (part.x.start, part.y.start + 2 * i + j);
                let row = |down, right| full_row(source, place, (down, right));
                for ((differences, limits), (down, right)) in
                    features.iter_mut().zip(&limits).zip(PLACES)
                {
                    let samples = [row(0, 0), row(down, right), row(-down, -right)];
                    find_differences(samples, limits, 10 - self.bit_depth, differences);
                }
                let weights = features.chunks_exact(2).zip(&weights);
                for ((features, weights), products) in weights.zip(&mut products) {
                    interleave(&features[0], &features[1], &mut pairs);
                    multiply(&pairs, weights, products);
                }
                match self.steps {
                    8 => self.look_up::<8>(&products, output),
                    _ => self.look_up::<5>(&products, output),
                }
            }
        }
        output
    }

    /// Chooses the limits for two rows by the directions in which the picture changes most. The
    /// result says which weights to use for each four samples.
    fn choose_limits(&self, changes: &[Row], limits: &mut [Row; FEATURES]) -> [u8; PART / 4] {
        // All bits of these numbers are the same.
        let mut masks = [[0; PART]; 3];
        for x in 0..PART {
            masks[0][x] = -i16::from(changes[0][x] <= changes[1][x]);
            masks[1][x] = -i16::from(changes[2][x] <= changes[3][x]);
            masks[2][x] = masks[0][x] & masks[1][x];
        }
        for (limits, values) in limits.iter_mut().zip(self.limits) {
            choose(&masks, values, limits);
        }
        let mut classes = [0; PART / 4];
        for (i, class) in classes.iter_mut().enumerate() {
            let bits = [masks[0][4 * i], masks[1][4 * i], masks[0][4 * i + 2], masks[1][4 * i + 2]];
            *class = bits.iter().zip([1, 2, 4, 8]).map(|(&mask, bit)| mask as u8 & bit).sum();
        }
        classes
    }

    /// Finds the corrections for three sums at each sample. The table has twice as many steps for
    /// each of them.
    fn look_up<const STEPS: i32>(
        &self,
        products: &[Aligned<[[i32; PART]; 3]>],
        output: &mut [i8; PART],
    ) {
        let mut places = [0; PART];
        let mut totals = [0; PART];
        for i in 0..3 {
            totals.fill(0);
            for products in products {
                totals
                    .iter_mut()
                    .zip(&products.0[i])
                    .for_each(|(total, product)| *total += product);
            }
            for (place, &total) in places.iter_mut().zip(&totals) {
                let step = round_shift_even(total * STEPS, 15).clamp(-STEPS, STEPS - 1);
                *place = *place * 2 * STEPS + step + STEPS;
            }
        }
        for (output, &place) in output.iter_mut().zip(&places) {
            *output = self.corrections[place as usize];
        }
    }
}

/// Arranges the weights for `choose_weights`. The biases become the weights of one more feature.
fn arrange(weights: &[[[i16; CLASSES]; FEATURES]; 3], biases: &[i16; 3]) -> Vec<Choices> {
    let weight = |sum: usize, feature: usize, class: usize| match feature {
        FEATURES => biases[sum],
        _ => weights[sum].get(feature).map_or(0, |weights| weights[class]),
    };
    let arrange_two = |first: usize| {
        std::array::from_fn(|sum| {
            std::array::from_fn(|classes| {
                // Each square has two of the samples.
                let classes = [classes % CLASSES, classes / CLASSES];
                std::array::from_fn(|i| [first, first + 1].map(|f| weight(sum, f, classes[i / 2])))
            })
        })
    };
    (0..FEATURES + 2).step_by(2).map(arrange_two).collect()
}

/// Chooses the weights of two features for the samples of two rows.
fn choose_weights(choices: &Choices, classes: &[u8; PART / 4], output: &mut [Pairs; 3]) {
    for (i, &class) in classes.iter().enumerate() {
        let class = usize::from(class) % (CLASSES * CLASSES);
        for (output, choices) in output.iter_mut().zip(choices) {
            output.0[4 * i..4 * i + 4].copy_from_slice(&choices[class]);
        }
    }
}

/// Chooses one of four values for each sample, with the bits of `choose_limits`.
fn choose(masks: &[Row; 3], &[first, second, third, fourth]: &[i16; 4], output: &mut Row) {
    // What turns the first one into the others
    let steps = [first ^ second, first ^ third, first ^ second ^ third ^ fourth];
    for x in 0..PART {
        output[x] =
            first ^ (masks[0][x] & steps[0]) ^ (masks[1][x] & steps[1]) ^ (masks[2][x] & steps[2]);
    }
}

/// Puts the values of two features next to each other.
fn interleave(first: &Row, second: &Row, output: &mut Pairs) {
    for (output, (&first, &second)) in output.0.iter_mut().zip(first.iter().zip(second)) {
        *output = [first, second];
    }
}

/// Multiplies the values of two features with their weights for three sums.
fn multiply(values: &Pairs, weights: &[Pairs; 3], output: &mut Aligned<[[i32; PART]; 3]>) {
    for x in 0..PART {
        let values = values.0[x];
        for i in 0..3 {
            let weights = weights[i].0[x];
            output.0[i][x] = i32::from(values[0]) * i32::from(weights[0])
                + i32::from(values[1]) * i32::from(weights[1]);
        }
    }
}

/// A row of a part, moved by some rows and columns. If the part is smaller, there are other samples
/// at the end.
#[inline(always)]
fn full_row(source: &Stripe, place: (usize, usize), step: (isize, isize)) -> &[u16; PART] {
    source.row(place, step, PART).try_into().expect("this is the size of the row")
}

/// How much two neighbors of each sample differ from it, up to some limits.
fn find_differences(
    [middle, first, second]: [&[u16; PART]; 3],
    limits: &Row,
    shift: u8,
    output: &mut Row,
) {
    for x in 0..PART {
        let difference = |sample: u16| {
            ((sample as i16 - middle[x] as i16) << shift).max(-limits[x]).min(limits[x])
        };
        output[x] = (difference(first[x]) + difference(second[x])).clamp(-512, 511);
    }
}

/// How much samples differ from their neighbors, for a part of the frame and one more sample on
/// each side.
type Changes = [[i16; PART + 2]; PART + 2];

/// How much each sample differs from those on both sides of it, for each direction.
fn find_changes(source: &Stripe, part: &Area) -> [Changes; 4] {
    let mut changes = [[[0; PART + 2]; PART + 2]; 4];
    let start = (part.x.start, part.y.start);
    for (changes, (down, right)) in changes.iter_mut().zip(DIRECTIONS) {
        for (i, changes) in changes[..part.y.len() + 2].iter_mut().enumerate() {
            let row = |down: isize, right: isize| -> &[u16; PART + 2] {
                let row = source.row(start, (i as isize - 1 + down, right - 1), PART + 2);
                row.try_into().expect("this is the size of the row")
            };
            let (first, middle, last) = (row(down, right), row(0, 0), row(-down, -right));
            for x in 0..PART + 2 {
                changes[x] = (2 * middle[x] as i16 - (first[x] + last[x]) as i16).abs();
            }
        }
    }
    changes
}

/// Finds the sums over the 4x4 samples around each square of 2x2 samples, for all of its samples.
fn add_squares(rows: &[[i16; PART + 2]], output: &mut Row) {
    let mut columns = [0; PART + 2];
    for row in rows {
        columns.iter_mut().zip(row).for_each(|(sum, &value)| *sum += value);
    }
    for (i, output) in output.chunks_exact_mut(2).enumerate() {
        output.fill(columns[2 * i..2 * i + 4].iter().sum());
    }
}
