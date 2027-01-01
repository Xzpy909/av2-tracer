//! Predicts blocks from the samples around them.

mod copy;
mod directional;
mod edges;
mod flow;
mod from_luma;
mod layers;
mod masks;
mod matrix;
mod motion;

pub(crate) use copy::{adapt_brightness, copy_block, Copy, Surroundings};
pub(crate) use directional::Direction;
pub(crate) use edges::Around;
pub(crate) use flow::{Changes, Gradients};
pub(crate) use from_luma::{predict_from_luma, FromLuma, LumaReference};
pub(crate) use layers::{average_blocks, compare, mix_layers, mix_samples, store_layer, Output};
pub(crate) use masks::{fill_difference, fill_wedge, intra_weight, weight_at, Mask, MASK_STRIDE};
pub(crate) use motion::{
    interpolate, warp_small_square, warp_square, Area, Buffers, Filter, Layer, Precision, Scale,
    Source, PAIR_BITS, PAIR_OFFSET,
};

use crate::block::Mode;
use crate::grid::Grid;
use edges::Edges;

/// The largest block is 64x64.
const STRIDE: usize = 64;

/// The predicted samples of a block, in rows of 64.
pub(crate) type Prediction = [u16; STRIDE * STRIDE];

/// How to predict a block.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Method {
    /// The average of the samples around the block. Every other one is enough for large blocks
    /// if `skip_samples` is set.
    Dc { skip_samples: bool, blend: bool },
    /// In a direction.
    Directional(Direction),
    /// A gradient or the most similar neighbor.
    Plain(Mode),
    /// With one of a few matrices, and maybe with rows and columns swapped.
    Matrix { number: usize, transposed: bool },
}

/// Predicts blocks from the samples around them. It remembers these samples, to predict the same
/// block in several ways.
#[derive(Default)]
pub(crate) struct Predictor {
    around: Around,
    bit_depth: u8,
    edges: Edges,
    work: directional::Work,
}

impl Predictor {
    /// Collects the samples around a block that the method needs.
    pub fn collect(&mut self, plane: &Grid<u16>, around: &Around, method: Method, bit_depth: u8) {
        let length = match method {
            Method::Matrix { .. } => around.width.max(around.height) * 5 / 4,
            _ => around.width + around.height + 2 * around.line,
        };
        (self.around, self.bit_depth) = (*around, bit_depth);
        self.edges.collect(plane, around, length, bit_depth);
    }

    /// Predicts the samples of the block.
    pub fn predict(&mut self, plane: &Grid<u16>, method: Method, buffer: &mut Prediction) {
        let Predictor { around, bit_depth, edges, work } = self;
        let (width, height) = (around.width, around.height);
        match method {
            Method::Dc { skip_samples, blend } => {
                let value = average(edges, around, skip_samples, *bit_depth);
                for row in buffer.chunks_exact_mut(STRIDE).take(height) {
                    row[..width].fill(value);
                }
                if blend {
                    blend_average(edges, around, buffer);
                }
            }
            Method::Directional(direction) => {
                directional::predict(edges, plane, around, &direction, *bit_depth, work, buffer);
            }
            Method::Plain(Mode::Paeth) => predict_paeth(edges, width, height, buffer),
            Method::Plain(mode) => predict_smooth(edges, mode, width, height, buffer),
            Method::Matrix { number, transposed } => {
                matrix::predict(edges, (width, height), number, transposed, *bit_depth, buffer);
            }
        }
    }
}

/// Predicts the samples of a block and writes them into the plane.
pub(crate) fn predict(
    plane: &mut Grid<u16>,
    around: &Around,
    method: Method,
    bit_depth: u8,
    predictor: &mut Predictor,
    buffer: &mut Prediction,
) {
    predictor.collect(plane, around, method, bit_depth);
    predictor.predict(plane, method, buffer);
    for (i, row) in buffer.chunks_exact(STRIDE).enumerate().take(around.height) {
        plane
            .row_mut(around.y + i, around.x..around.x + around.width)
            .copy_from_slice(&row[..around.width]);
    }
}

/// Finds a factor and a shift that together are about the same as a division.
pub(crate) fn divisor(value: u64) -> (u64, u32) {
    const BITS: u32 = 7;
    #[rustfmt::skip]
    const FACTORS: [u16; 129] = [
        512, 508, 504, 500, 496, 493, 489, 485, 482, 478, 475, 471, 468, 465, 462,
        458, 455, 452, 449, 446, 443, 440, 437, 434, 431, 428, 426, 423, 420, 417,
        415, 412, 410, 407, 405, 402, 400, 397, 395, 392, 390, 388, 386, 383, 381,
        379, 377, 374, 372, 370, 368, 366, 364, 362, 360, 358, 356, 354, 352, 350,
        349, 347, 345, 343, 341, 340, 338, 336, 334, 333, 331, 329, 328, 326, 324,
        323, 321, 320, 318, 317, 315, 314, 312, 311, 309, 308, 306, 305, 303, 302,
        301, 299, 298, 297, 295, 294, 293, 291, 290, 289, 287, 286, 285, 284, 282,
        281, 280, 279, 278, 277, 275, 274, 273, 272, 271, 270, 269, 267, 266, 265,
        264, 263, 262, 261, 260, 259, 258, 257, 256,
    ];
    let log2 = value.ilog2();
    let rest = value - (1 << log2);
    let index = if log2 > BITS {
        let shift = log2 - BITS;
        (rest + (1 << shift >> 1)) >> shift
    } else {
        rest << (BITS - log2)
    };
    (u64::from(FACTORS[index as usize]), log2 + 9)
}

/// About the quotient of two numbers, rounded to the nearest one.
pub(crate) fn divide_by_table(value: i64, by: u64) -> i64 {
    let (factor, shift) = divisor(by);
    let size = (value.unsigned_abs() * factor + (1 << (shift - 1))) >> shift;
    value.signum() * size as i64
}

fn divide(value: u64, by: u64) -> u64 {
    let (factor, shift) = divisor(by);
    (value * factor + (1 << (shift - 1))) >> shift
}

fn average(edges: &Edges, around: &Around, skip_samples: bool, bit_depth: u8) -> u16 {
    let mut sum = 0;
    let mut count = 0;
    let sides = [
        (around.has_left, &edges.left, around.height),
        (around.has_above, &edges.above, around.width),
    ];
    for (_, edge, length) in sides.into_iter().filter(|side| side.0) {
        let step = if skip_samples && length > 32 { 2 } else { 1 };
        let samples = edge.samples()[..length].iter().step_by(step);
        sum += samples.map(|&sample| u64::from(sample)).sum::<u64>();
        count += (length / step) as u64;
    }
    if count == 0 {
        return 1 << (bit_depth - 1);
    }
    // The division is not exact, so the result can be too large.
    divide(sum, count).min((1 << bit_depth) - 1) as u16
}

/// Blends the average with the samples near the edges.
fn blend_average(edges: &Edges, around: &Around, buffer: &mut Prediction) {
    const WEIGHTS: [[u8; 16]; 5] = [
        [96, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [86, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [77, 90, 102, 115, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [71, 78, 86, 92, 100, 107, 114, 121, 0, 0, 0, 0, 0, 0, 0, 0],
        [68, 72, 76, 79, 83, 87, 90, 94, 98, 102, 106, 109, 113, 117, 121, 124],
    ];
    let weights = |length: usize| &WEIGHTS[length.ilog2() as usize - 2][..length / 4];
    let blend = |edge: u16, sample: &mut u16, weight: u8| {
        let weight = u32::from(weight);
        *sample =
            ((u32::from(edge) * (128 - weight) + u32::from(*sample) * weight + 64) >> 7) as u16;
    };
    let (width, height) = (around.width, around.height);
    // The corner belongs to the longer side.
    if around.has_above {
        let first = if width < height && around.has_left { width / 4 } else { 0 };
        for (row, &weight) in buffer.chunks_exact_mut(STRIDE).zip(weights(height)) {
            let edge = &edges.above.samples()[..width];
            row.iter_mut().zip(edge).skip(first).for_each(|(s, &edge)| blend(edge, s, weight));
        }
    }
    if around.has_left {
        let first = if width >= height && around.has_above { height / 4 } else { 0 };
        let rows = buffer.chunks_exact_mut(STRIDE).zip(&edges.left.samples()[..height]);
        for (row, &edge) in rows.skip(first) {
            row.iter_mut().zip(weights(width)).for_each(|(s, &weight)| blend(edge, s, weight));
        }
    }
}

fn predict_paeth(edges: &Edges, width: usize, height: usize, buffer: &mut Prediction) {
    let corner = edges.above.corner();
    let above = &edges.above.samples()[..width];
    for (row, &left) in buffer.chunks_exact_mut(STRIDE).zip(&edges.left.samples()[..height]) {
        for (sample, &above) in row.iter_mut().zip(above) {
            // These are the distances from left + above - corner.
            let to_left = above.abs_diff(corner);
            let to_above = left.abs_diff(corner);
            let to_corner = (i32::from(left) + i32::from(above) - 2 * i32::from(corner)).abs();
            *sample = if to_left <= to_above && i32::from(to_left) <= to_corner {
                left
            } else if i32::from(to_above) <= to_corner {
                above
            } else {
                corner
            };
        }
    }
}

fn predict_smooth(edges: &Edges, mode: Mode, width: usize, height: usize, buffer: &mut Prediction) {
    const MAX_WEIGHT: i32 = 32;
    let (width_log2, height_log2) = (width.ilog2(), height.ilog2());
    let bottom = i32::from(edges.left.samples()[height]);
    let right = i32::from(edges.above.samples()[width]);
    let scale = (width_log2 + height_log2 - 4 + 2) >> 2;
    let weight = |i: usize| MAX_WEIGHT >> ((2 * i) >> scale).min(6);
    let round = |value: i32, shift: u32| (value + (1 << shift >> 1)) >> shift;
    // From one end to the other, and then closer to the near edge.
    let blend = |near: i32, far: i32, i: usize, length: usize, log2: u32| {
        let value = far + round((near - far) * (length - 1 - i) as i32, log2);
        value + round((near - value) * weight(i), 6)
    };
    for (i, row) in buffer.chunks_exact_mut(STRIDE).enumerate().take(height) {
        let left = i32::from(edges.left.samples()[i]);
        for (j, sample) in row[..width].iter_mut().enumerate() {
            let above = i32::from(edges.above.samples()[j]);
            let vertical = || blend(above, bottom, i, height, height_log2);
            let horizontal = || blend(left, right, j, width, width_log2);
            let value = match mode {
                Mode::SmoothVertical => vertical(),
                Mode::SmoothHorizontal => horizontal(),
                _ => (vertical() + horizontal() + 1) >> 1,
            };
            *sample = value as u16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn division() {
        assert_eq!(divide(100, 4), 25);
        assert_eq!(divide(24 * 200, 24), 200);
        assert_eq!(divide(12 * 100 + 8, 12), 101);
    }

    /// A plane where samples are brighter to the right, with a block in the middle.
    fn gradient() -> (Grid<u16>, Around) {
        let mut plane = Grid::new(64, 64, 0);
        for row in 0..64 {
            plane.row_mut(row, 0..64).iter_mut().enumerate().for_each(|(x, s)| *s = x as u16);
        }
        let around = Around {
            x: 16,
            y: 16,
            width: 16,
            height: 8,
            has_above: true,
            has_left: true,
            top_right: 8,
            bottom_left: 8,
            plane_size: (64, 64),
            line: 0,
            line_above: 0,
        };
        (plane, around)
    }

    #[test]
    fn paeth_continues_a_gradient() {
        let (mut plane, around) = gradient();
        plane.fill(16..24, 16..32, 0);
        predict(
            &mut plane,
            &around,
            Method::Plain(Mode::Paeth),
            8,
            &mut Predictor::default(),
            &mut [0; 4096],
        );
        assert_eq!(plane.row(20, 14..34), gradient().0.row(20, 14..34));
    }

    #[test]
    fn missing_edges() {
        let (mut plane, mut around) = gradient();
        around.has_above = false;
        around.has_left = false;
        let method = Method::Dc { skip_samples: false, blend: true };
        predict(&mut plane, &around, method, 8, &mut Predictor::default(), &mut [0; 4096]);
        assert_eq!(plane.row(16, 16..32), [128; 16]);
    }
}
