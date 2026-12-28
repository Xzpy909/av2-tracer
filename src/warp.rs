//! Warps: how blocks turn, grow and shrink as they move.

use crate::block::{Precision, Vector};
use crate::predict::divisor;

/// How many fractional bits the numbers of a warp have.
pub(crate) const BITS: u32 = 16;

/// The factors of a warp are multiples of this power of two.
const STEP_BITS: u32 = 6;

/// The number of steps in a sample for vectors, as a power of two.
const VECTOR_BITS: u32 = 3;

/// The six parameters of a warp: the translation to the right and down, then a matrix with the
/// rows (2, 3) and (4, 5). They have 16 fractional bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Warp(pub [i32; 6]);

impl Default for Warp {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Divides by a power of two and rounds to the nearest number.
#[inline]
pub(crate) fn round(value: i64, bits: u32) -> i64 {
    let size = (value.abs() + (1 << bits >> 1)) >> bits;
    if value < 0 {
        -size
    } else {
        size
    }
}

fn to_steps(value: i64) -> i32 {
    (round(value, STEP_BITS) << STEP_BITS) as i32
}

/// Two steps that together do the same as a warp: the first one moves samples inside their rows,
/// and the second one inside their columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shear {
    /// How much the horizontal distance grows with each column and row.
    pub horizontal: [i32; 2],
    pub vertical: [i32; 2],
}

/// The movement of a sample in a block, and that in the reference. Both are positions in
/// eighths of a sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Movement {
    pub from: Vector,
    pub to: Vector,
}

impl Warp {
    pub const IDENTITY: Self = Warp([0, 0, 1 << BITS, 0, 0, 1 << BITS]);

    /// A movement without a change of the shape.
    pub fn translation(vector: Vector) -> Self {
        let mut warp = Self::IDENTITY;
        warp.0[0] = vector.x << (BITS - VECTOR_BITS);
        warp.0[1] = vector.y << (BITS - VECTOR_BITS);
        warp
    }

    /// Whether only the translation can be different.
    pub fn has_same_shape(&self, other: &Self) -> bool {
        self.0[2..] == other.0[2..]
    }

    /// Where a sample comes from, as its column and row with all fractional bits.
    #[inline]
    pub fn source(&self, x: i64, y: i64) -> (i64, i64) {
        let [x0, y0, xx, xy, yx, yy] = self.0.map(i64::from);
        (xx * x + xy * y + x0, yx * x + yy * y + y0)
    }

    /// The vector of a sample.
    pub fn vector_at(&self, x: usize, y: usize) -> Vector {
        self.distance_at(x, y, |value| round(value, BITS - VECTOR_BITS))
    }

    /// Like `vector_at`, but rounded down.
    pub fn vector_below(&self, x: usize, y: usize) -> Vector {
        self.distance_at(x, y, |value| value >> (BITS - VECTOR_BITS))
    }

    fn distance_at(&self, x: usize, y: usize, round: impl Fn(i64) -> i64) -> Vector {
        let (x, y) = (x as i64, y as i64);
        let (source_x, source_y) = self.source(x, y);
        let limit =
            |value: i64| round(value).clamp(-i64::from(Vector::MAX), i64::from(Vector::MAX)) as i32;
        Vector { y: limit(source_y - (y << BITS)), x: limit(source_x - (x << BITS)) }
    }

    /// The vector of a sample with some precision, but not rounded to less than half a sample.
    pub fn vector_with(&self, x: usize, y: usize, precision: Precision) -> Vector {
        if precision == Precision::EIGHTH {
            self.vector_at(x, y)
        } else {
            self.distance_at(x, y, |value| 2 * round(value, BITS - VECTOR_BITS + 1))
        }
    }

    /// Limits the factors, and rounds them to what the filters can use.
    pub fn reduced(mut self) -> Self {
        const MAX: i32 = (1 << (BITS - 1)) - (1 << STEP_BITS);
        for (value, offset) in self.0.iter_mut().zip(Self::IDENTITY.0).skip(2) {
            let change = (*value - offset).clamp(-MAX, MAX);
            *value = to_steps(i64::from(change)) + offset;
        }
        self
    }

    /// Limits the translation.
    pub fn moved_to(mut self, x: i64, y: i64) -> Self {
        const MAX: i64 = 1 << 27;
        self.0[0] = x.clamp(-MAX, MAX - (1 << STEP_BITS)) as i32;
        self.0[1] = y.clamp(-MAX, MAX - (1 << STEP_BITS)) as i32;
        self
    }

    /// Changes the translation so that a sample gets this vector.
    pub fn through(self, (x, y): (usize, usize), vector: Vector) -> Self {
        let (x, y) = (x as i64, y as i64);
        let shape = Warp([0, 0, self.0[2], self.0[3], self.0[4], self.0[5]]);
        let (source_x, source_y) = shape.source(x, y);
        let whole = |value: i32| i64::from(value) << (BITS - VECTOR_BITS);
        self.moved_to(
            whole(vector.x) - (source_x - (x << BITS)),
            whole(vector.y) - (source_y - (y << BITS)),
        )
    }

    /// The two steps of the warp, if they are not too large for the filters.
    pub fn shear(&self) -> Option<Shear> {
        const MAX: i64 = (1 << (BITS - 1)) - 1 - (1 << (STEP_BITS - 1));
        const ONE: i64 = 1 << BITS;
        let limit = |value: i64| to_steps(value.clamp(-(1 << (BITS - 1)), MAX));
        let [_, _, xx, xy, yx, yy] = self.0.map(i64::from);
        let divide = |value: i64| {
            let (factor, shift) = divisor(xx.unsigned_abs().max(1));
            let factor = if xx < 0 { -(factor as i64) } else { factor as i64 };
            round(value * factor, shift)
        };
        let horizontal = [limit(xx - ONE), limit(xy)];
        let vertical = [limit(divide(yx << BITS)), limit(yy - divide(xy * yx) - ONE)];
        let size = |[column, row]: [i32; 2], rows: i32| 4 * column.abs() + rows * row.abs();
        let is_valid = size(horizontal, 7) < 3 << BITS && size(vertical, 4) < 3 << BITS;
        is_valid.then_some(Shear { horizontal, vertical })
    }

    /// The warp that fits best to the movements of some samples. `center` is the one of the
    /// block.
    pub fn fit(movements: &[Movement], center: Movement) -> Self {
        /// Movements that are too different are left out.
        const MAX_CHANGE: i32 = 256;
        let product = |a: i32, b: i32| i64::from(((a * b) >> 2) + a + b);
        let (mut xx, mut xy, mut yy) = (0, 0, 0);
        let (mut to_x, mut to_y) = ([0; 2], [0; 2]);
        for movement in movements {
            let from = movement.from + -center.from;
            let to = movement.to + -center.to;
            if (from.x - to.x).abs() >= MAX_CHANGE || (from.y - to.y).abs() >= MAX_CHANGE {
                continue;
            }
            xx += product(from.x, from.x) + 8;
            xy += product(from.x, from.y) + 4;
            yy += product(from.y, from.y) + 8;
            to_x[0] += product(from.x, to.x) + 8;
            to_x[1] += product(from.y, to.x) + 4;
            to_y[0] += product(from.x, to.y) + 4;
            to_y[1] += product(from.y, to.y) + 8;
        }
        let determinant = xx * yy - xy * xy;
        if determinant == 0 {
            return Self::IDENTITY;
        }
        let (factor, shift) = divisor(determinant.unsigned_abs());
        let mut factor = factor as i128 * i128::from(determinant.signum());
        let mut shift = shift as i32 - BITS as i32;
        if shift < 0 {
            factor <<= -shift;
            shift = 0;
        }
        let divide = |value: i64| {
            let product = i128::from(value) * factor;
            let size = (product.abs() + (1 << shift >> 1)) >> shift;
            (product.signum() * size).clamp(i32::MIN.into(), i32::MAX.into()) as i32
        };
        Warp([
            0,
            0,
            divide(yy * to_x[0] - xy * to_x[1]),
            divide(xx * to_x[1] - xy * to_x[0]),
            divide(yy * to_y[0] - xy * to_y[1]),
            divide(xx * to_y[1] - xy * to_y[0]),
        ])
        .reduced()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_of_a_sample() {
        let vector = Vector { y: -5, x: 12 };
        let warp = Warp::translation(vector);
        assert_eq!(warp.vector_at(100, 30), vector);
        assert_eq!(warp.vector_with(100, 30, Precision::QUARTER), Vector { y: -6, x: 12 });
        // Twice as large, but the sample stays where it is.
        let warp = Warp([0, 0, 2 << 16, 0, 0, 2 << 16]).through((20, 10), Vector::default());
        assert_eq!(warp.vector_at(20, 10), Vector::default());
        assert_eq!(warp.vector_at(21, 12), Vector { y: 16, x: 8 });
    }

    #[test]
    fn steps_of_a_warp() {
        let shear = Warp::IDENTITY.shear();
        assert_eq!(shear, Some(Shear { horizontal: [0, 0], vertical: [0, 0] }));
        let warp = Warp([0, 0, 1 << 16, 1 << 10, 1 << 10, 1 << 16]);
        let shear = warp.shear();
        assert_eq!(shear, Some(Shear { horizontal: [0, 1024], vertical: [1024, 0] }));
        assert_eq!(Warp([0, 0, 1 << 16, 1 << 15, 0, 1 << 16]).shear(), None);
    }

    #[test]
    fn fit_to_movements() {
        let center = Movement { from: Vector { y: 0, x: 0 }, to: Vector { y: 8, x: 8 } };
        assert_eq!(Warp::fit(&[], center), Warp::IDENTITY);
        // Wider by an eighth.
        let movements = [(-64, 0), (0, -64), (64, 64)].map(|(y, x)| Movement {
            from: Vector { y, x },
            to: Vector { y: y + 8, x: x + x / 8 + 8 },
        });
        let [.., xx, xy, yx, yy] = Warp::fit(&movements, center).0;
        let is_near = |value: i32, expected: i32| (value - expected).abs() < 1500;
        assert!(is_near(xx, 73728) && is_near(xy, 0) && is_near(yx, 0) && is_near(yy, 65536));
    }
}
