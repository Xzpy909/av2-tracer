//! Finds out how samples move between two predictions, from the differences between them.

use super::motion::Layer;
use super::STRIDE;
use crate::block::Vector;
use crate::warp;

/// Differences are only compared inside squares of this size.
const SQUARE: usize = 16;

/// The largest change of a vector, in sixteenths of a sample.
const MAX_CHANGE: i64 = 16;

/// Numbers with more bits are rounded.
const MAX_BITS: u32 = 26;

/// How much the vectors to the two references should change, in sixteenths of a sample.
pub(crate) type Changes = [Vector; 2];

/// How the predictions of a square of up to 16x16 samples differ.
pub(crate) struct Gradients {
    differences: [[i32; SQUARE]; SQUARE],
    horizontal: [[i32; SQUARE]; SQUARE],
    vertical: [[i32; SQUARE]; SQUARE],
    distances: [i32; 2],
}

/// Makes two distances smaller, but keeps which one is larger.
fn reduce([first, second]: [i32; 2]) -> [i32; 2] {
    let is_farther = |distance: i32, other: i32| 1 + i32::from(distance.abs() > other.abs());
    let sign = |distance: i32| if distance < 0 { -1 } else { 1 };
    [sign(first) * is_farther(first, second), sign(second) * is_farther(second, first)]
}

/// The difference between the values on both sides of a value.
fn slope(values: [i32; SQUARE], length: usize) -> [i32; SQUARE] {
    let mut slopes = [0; SQUARE];
    let last = length - 1;
    for (i, slope) in slopes[..length].iter_mut().enumerate() {
        let at = |i: usize| values[i.min(last)];
        let near = at(i + 1) - at(i.saturating_sub(1));
        let far = at(i + 2) - at(i.saturating_sub(2));
        let sum = 42 * near - 5 * far;
        let sum = if i == 0 || i == last { 2 * sum } else { sum };
        *slope = warp::round(i64::from(sum), 7) as i32;
    }
    slopes
}

impl Gradients {
    /// Compares two predictions. `first` are the places of the square in them, and `distances` say
    /// how many frames the current one is after each reference.
    pub fn new(
        layers: &[Layer; 2],
        first: [usize; 2],
        (width, height): (usize, usize),
        distances: [i32; 2],
        bit_depth: u8,
    ) -> Self {
        let distances = reduce(distances);
        let max = (1 << bit_depth) - 1;
        let shift = u32::from(bit_depth) - 8;
        let round = |value: i32| warp::round(i64::from(value), shift) as i32;
        let mut gradients = Gradients {
            differences: [[0; SQUARE]; SQUARE],
            horizontal: [[0; SQUARE]; SQUARE],
            vertical: [[0; SQUARE]; SQUARE],
            distances,
        };
        let mut scaled = [[0; SQUARE]; SQUARE];
        for i in 0..height {
            for j in 0..width {
                let at = |i: usize, place: usize| i32::from(layers[i][first[i] + place]);
                let [a, b] = [0, 1].map(|list| at(list, i * STRIDE + j).clamp(0, max));
                scaled[i][j] = round(distances[0] * a - distances[1] * b);
                gradients.differences[i][j] = round(a - b);
            }
        }
        for i in 0..height {
            gradients.horizontal[i] = slope(scaled[i], width);
        }
        for j in 0..width {
            let slopes = slope(scaled.map(|row| row[j]), height);
            for i in 0..height {
                gradients.vertical[i][j] = slopes[i];
            }
        }
        gradients
    }

    /// The best changes of the vectors for a small square, if there are some.
    pub fn changes(&self, (x, y): (usize, usize), length: usize) -> Option<Changes> {
        let (mut uu, mut uv, mut vv, mut uw, mut vw) = (0i64, 0i64, 0i64, 0i64, 0i64);
        for i in y..y + length {
            for j in x..x + length {
                let u = i64::from(self.horizontal[i][j]);
                let v = i64::from(self.vertical[i][j]);
                let w = i64::from(self.differences[i][j]);
                uu += u * u;
                uv += u * v;
                vv += v * v;
                uw += u * w;
                vw += v * w;
            }
        }
        uu += (length * length) as i64;
        vv += (length * length) as i64;
        let bits = |value: i64| 64 - value.abs().max(1).leading_zeros();
        let most = [
            bits(uu) + bits(vv),
            bits(vv) + bits(uw),
            bits(uv) + bits(vw),
            bits(uu) + bits(vw),
            bits(uv) + bits(uw),
        ];
        let most = most.into_iter().max().unwrap_or(0);
        let shift = (most + 3).saturating_sub(MAX_BITS) / 2;
        let [uu, uv, vv, uw, vw] = [uu, uv, vv, uw, vw].map(|value| warp::round(value, shift));
        let determinant = uu * vv - uv * uv;
        if determinant <= 0 {
            return None;
        }
        let x = -divide(vv * uw - uv * vw, determinant);
        let y = -divide(uu * vw - uv * uw, determinant);
        Some(self.distances.map(|distance| {
            let limit =
                |value: i64| (value * i64::from(distance)).clamp(-MAX_CHANGE, MAX_CHANGE) as i32;
            Vector { y: limit(y), x: limit(x) }
        }))
    }
}

/// About eight times the quotient of two numbers.
fn divide(value: i64, by: i64) -> i64 {
    const RESULT_BITS: i32 = 3;
    if value == 0 {
        return 0;
    }
    let (factor, shift) = if by == 1 { (1, 0) } else { super::divisor(by as u64) };
    let mut size = value.abs();
    let removed = (size.ilog2() + factor.ilog2() + 4).saturating_sub(MAX_BITS);
    size = warp::round(size, removed);
    let shift = RESULT_BITS + removed as i32 - shift as i32;
    let factor = factor as i64;
    let result = if shift <= -31 {
        warp::round(warp::round(size, (-shift - 30) as u32) * factor, 30)
    } else if shift >= 0 {
        (size * factor) << shift
    } else {
        warp::round(size * factor, -shift as u32)
    };
    value.signum() * result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_that_move() {
        // A slope in one direction, and in the second prediction it is one sample farther.
        let mut layers = [[0; STRIDE * STRIDE]; 2];
        for i in 0..64 {
            layers[0][i / 8 * STRIDE + i % 8] = 8 * (i % 8) as i16;
            layers[1][i / 8 * STRIDE + i % 8] = 8 * (i % 8) as i16 + 8;
        }
        let gradients = Gradients::new(&layers, [0; 2], (8, 8), [1, -1], 8);
        let [first, second] = gradients.changes((0, 0), 8).unwrap();
        assert_eq!((first.y, second.y), (0, 0));
        assert_eq!(first.x, -second.x);
        assert_eq!(first.x, 8);
    }

    #[test]
    fn distances_stay_different() {
        assert_eq!(reduce([4, -4]), [1, -1]);
        assert_eq!(reduce([-3, 1]), [-2, 1]);
    }
}
