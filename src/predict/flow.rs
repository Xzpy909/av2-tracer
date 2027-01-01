//! Finds out how samples move between two predictions, from the differences between them.

use super::motion::Layer;
use super::STRIDE;
use crate::block::Vector;
use crate::simd::{dispatch, Ints, Shorts, Simd};
use crate::warp;

/// Differences are only compared inside squares of this size.
const SQUARE: usize = 16;

/// The largest change of a vector, in sixteenths of a sample.
const MAX_CHANGE: i64 = 16;

/// Numbers with more bits are rounded.
const MAX_BITS: u32 = 26;

/// How much the vectors to the two references should change, in sixteenths of a sample.
pub(crate) type Changes = [Vector; 2];

/// Numbers for each sample of a square.
type Square = [[i16; SQUARE]; SQUARE];

/// How the predictions of a square of up to 16x16 samples differ.
pub(crate) struct Gradients {
    /// The differences between the samples, and how much both predictions change to the right and
    /// down. In narrow squares, the columns after the last one can have anything.
    differences: Square,
    horizontal: Square,
    vertical: Square,
    distances: [i32; 2],
}

/// Makes two distances smaller, but keeps which one is larger.
fn reduce([first, second]: [i32; 2]) -> [i32; 2] {
    let is_farther = |distance: i32, other: i32| 1 + i32::from(distance.abs() > other.abs());
    let sign = |distance: i32| if distance < 0 { -1 } else { 1 };
    [sign(first) * is_farther(first, second), sign(second) * is_farther(second, first)]
}

/// The sums of products of two numbers for some samples: those of `u` and `v` with each other, and
/// with the differences `w`.
struct Sums {
    uu: i32,
    uv: i32,
    vv: i32,
    uw: i32,
    vw: i32,
}

dispatch! {
    fn find_gradients(
        layers: [&[i16]; 2],
        size: (usize, usize),
        bit_depth: u8,
        gradients: &mut Gradients,
    ) = find_gradients_with;

    /// Sums for a square of 8x8 samples in the gradients.
    fn sum_products(gradients: &Gradients, place: (usize, usize)) -> Sums = sum_products_with;
}

/// Divides by a power of two, and rounds to the nearest number.
#[inline(always)]
fn round<S: Simd>(simd: S, values: S::Shorts, bits: u32) -> S::Shorts {
    (values.abs() + simd.shorts(1 << bits >> 1)).shift_right(bits).with_sign_of(values)
}

/// The slope at some values, given the differences between those next to them on both sides, and
/// between those after that.
#[inline(always)]
fn slope<S: Simd>(simd: S, near: S::Shorts, far: S::Shorts, factor: S::Shorts) -> S::Shorts {
    let weights = simd.pairs(42, -5);
    let [low, high] = near.multiply(factor).interleave(far.multiply(factor));
    let (low, high) = (low.multiply_pairs(weights), high.multiply_pairs(weights));
    let half = simd.ints(1 << 6);
    let low = (low.abs() + half).shift_right(7).with_sign_of(low);
    let high = (high.abs() + half).shift_right(7).with_sign_of(high);
    low.pack(high)
}

#[inline(always)]
fn find_gradients_with<S: Simd>(
    simd: S,
    [first, second]: [&[i16]; 2],
    (width, height): (usize, usize),
    bit_depth: u8,
    gradients: &mut Gradients,
) {
    /// Places before a row, for the two values that repeat.
    const BEFORE: usize = 2;
    let (zero, max) = (simd.shorts(0), simd.shorts((1 << bit_depth) - 1));
    let bits = u32::from(bit_depth) - 8;
    let distances = gradients.distances.map(|distance| distance as i16);
    let distances = [simd.shorts(distances[0]), simd.shorts(distances[1])];
    // At the ends there is a neighbor on one side only, so the slope is twice as steep.
    let mut factors = [1i16; SQUARE];
    factors[0] = 2;
    factors[width - 1] = 2;
    let factors = simd.load(&factors);
    let mut scaled = [zero; SQUARE];
    for y in 0..height {
        let (a, b) = (&first[y * STRIDE..], &second[y * STRIDE..]);
        // There are only 8 samples in the last row of narrow squares.
        let (a, b) = match width {
            8 => (simd.load_two(a, a), simd.load_two(b, b)),
            _ => (simd.load(a), simd.load(b)),
        };
        let (a, b) = (a.clamp(zero, max), b.clamp(zero, max));
        round(simd, a - b, bits).store(&mut gradients.differences[y]);
        scaled[y] = round(simd, a.multiply(distances[0]) - b.multiply(distances[1]), bits);
        let mut row = [0i16; SQUARE + 2 * BEFORE];
        scaled[y].store(&mut row[BEFORE..]);
        let start = row[BEFORE];
        row[..BEFORE].fill(start);
        let last = BEFORE + width;
        let end = row[last - 1];
        row[last..last + BEFORE].fill(end);
        let near = simd.load(&row[BEFORE + 1..]) - simd.load(&row[BEFORE - 1..]);
        let far = simd.load(&row[BEFORE + 2..]) - simd.load(&row[BEFORE - 2..]);
        slope(simd, near, far, factors).store(&mut gradients.horizontal[y]);
    }
    let last = height - 1;
    for y in 0..height {
        let near = scaled[(y + 1).min(last)] - scaled[y.saturating_sub(1)];
        let far = scaled[(y + 2).min(last)] - scaled[y.saturating_sub(2)];
        let factor = simd.shorts(if y == 0 || y == last { 2 } else { 1 });
        slope(simd, near, far, factor).store(&mut gradients.vertical[y]);
    }
}

#[inline(always)]
fn sum_products_with<S: Simd>(simd: S, gradients: &Gradients, (x, y): (usize, usize)) -> Sums {
    let mut sums = [simd.ints(0); 5];
    for y in (y..y + 8).step_by(2) {
        let rows = [&gradients.horizontal, &gradients.vertical, &gradients.differences];
        let mut values = [simd.shorts(0); 3];
        for (values, rows) in values.iter_mut().zip(rows) {
            *values = simd.load_two(&rows[y][x..], &rows[y + 1][x..]);
        }
        let [u, v, w] = values;
        sums[0] = sums[0] + u.multiply_pairs(u);
        sums[1] = sums[1] + u.multiply_pairs(v);
        sums[2] = sums[2] + v.multiply_pairs(v);
        sums[3] = sums[3] + u.multiply_pairs(w);
        sums[4] = sums[4] + v.multiply_pairs(w);
    }
    let [uu, uv, vv, uw, vw] = sums;
    Sums { uu: uu.sum(), uv: uv.sum(), vv: vv.sum(), uw: uw.sum(), vw: vw.sum() }
}

impl Gradients {
    /// Compares two predictions. `first` are the places of the square in them, and `distances` say
    /// how many frames the current one is after each reference.
    pub fn new(
        layers: &[Layer; 2],
        first: [usize; 2],
        size: (usize, usize),
        distances: [i32; 2],
        bit_depth: u8,
    ) -> Self {
        let mut gradients = Gradients {
            differences: [[0; SQUARE]; SQUARE],
            horizontal: [[0; SQUARE]; SQUARE],
            vertical: [[0; SQUARE]; SQUARE],
            distances: reduce(distances),
        };
        let layers = [&layers[0][first[0]..], &layers[1][first[1]..]];
        find_gradients(layers, size, bit_depth, &mut gradients);
        gradients
    }

    fn sums(&self, (x, y): (usize, usize), length: usize) -> Sums {
        if length == 8 {
            return sum_products(self, (x, y));
        }
        let mut sums = Sums { uu: 0, uv: 0, vv: 0, uw: 0, vw: 0 };
        for i in y..y + length {
            for j in x..x + length {
                let u = i32::from(self.horizontal[i][j]);
                let v = i32::from(self.vertical[i][j]);
                let w = i32::from(self.differences[i][j]);
                sums.uu += u * u;
                sums.uv += u * v;
                sums.vv += v * v;
                sums.uw += u * w;
                sums.vw += v * w;
            }
        }
        sums
    }

    /// The best changes of the vectors for a small square, if there are some.
    pub fn changes(&self, place: (usize, usize), length: usize) -> Option<Changes> {
        let Sums { uu, uv, vv, uw, vw } = self.sums(place, length);
        let [mut uu, uv, mut vv, uw, vw] = [uu, uv, vv, uw, vw].map(i64::from);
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
