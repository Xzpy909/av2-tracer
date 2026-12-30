//! Vectors for all processors. The compiler finds the right instructions for the loops.

use super::{first, first_mut, Ints, Short, Shorts, Simd, LANES};
use std::ops::{Add, BitAnd, Sub};

#[derive(Clone, Copy)]
pub(crate) struct Portable;

#[derive(Clone, Copy)]
pub(crate) struct Vector<T, const L: usize>([T; L]);

#[inline(always)]
fn zeros<T: Copy + Default, const L: usize>() -> [T; L] {
    [T::default(); L]
}

/// Computes each part of a vector. This is a loop, because functions like `map` would often stay
/// calls.
macro_rules! vector {
    (|$i:ident| $value:expr) => {{
        let mut result = zeros();
        for $i in 0..result.len() {
            result[$i] = $value;
        }
        Vector(result)
    }};
}

type Shorts16 = Vector<i16, LANES>;
type Ints8 = Vector<i32, { LANES / 2 }>;

impl Simd for Portable {
    type Shorts = Shorts16;
    type Ints = Ints8;

    #[inline(always)]
    fn pairs(self, first: i16, second: i16) -> Shorts16 {
        vector!(|i| if i % 2 == 0 { first } else { second })
    }

    #[inline(always)]
    fn ints(self, value: i32) -> Ints8 {
        Vector([value; LANES / 2])
    }

    #[inline(always)]
    fn load<T: Short>(self, values: &[T]) -> Shorts16 {
        let values: &[T; LANES] = first(values);
        vector!(|i| values[i].to_i16())
    }

    #[inline(always)]
    fn load_two<T: Short>(self, one: &[T], other: &[T]) -> Shorts16 {
        let (one, other): (&[T; 8], &[T; 8]) = (first(one), first(other));
        vector!(|i| if i < 8 { one[i].to_i16() } else { other[i - 8].to_i16() })
    }
}

impl Add for Shorts16 {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        vector!(|i| self.0[i].wrapping_add(other.0[i]))
    }
}

impl Sub for Shorts16 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        vector!(|i| self.0[i].wrapping_sub(other.0[i]))
    }
}

impl BitAnd for Shorts16 {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, other: Self) -> Self {
        vector!(|i| self.0[i] & other.0[i])
    }
}

impl Shorts for Shorts16 {
    type Ints = Ints8;

    #[inline(always)]
    fn store<T: Short>(self, output: &mut [T]) {
        for (output, value) in first_mut::<_, LANES>(output).iter_mut().zip(self.0) {
            *output = T::from_i16(value);
        }
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        vector!(|i| self.0[i].min(other.0[i]))
    }

    #[inline(always)]
    fn min_unsigned(self, other: Self) -> Self {
        vector!(|i| (self.0[i] as u16).min(other.0[i] as u16) as i16)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        vector!(|i| self.0[i].max(other.0[i]))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        vector!(|i| self.0[i].wrapping_abs())
    }

    #[inline(always)]
    fn reduce(self, other: Self) -> Self {
        vector!(|i| (self.0[i] as u16).saturating_sub(other.0[i] as u16) as i16)
    }

    #[inline(always)]
    fn multiply(self, other: Self) -> Self {
        vector!(|i| self.0[i].wrapping_mul(other.0[i]))
    }

    #[inline(always)]
    fn shift_left(self, bits: u32) -> Self {
        vector!(|i| self.0[i] << bits)
    }

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        vector!(|i| self.0[i] >> bits)
    }

    #[inline(always)]
    fn shift_right_unsigned(self, bits: u32) -> Self {
        vector!(|i| (self.0[i] as u16 >> bits) as i16)
    }

    #[inline(always)]
    fn with_sign_of(self, other: Self) -> Self {
        vector!(|i| match other.0[i] {
            0 => 0,
            1.. => self.0[i],
            _ => self.0[i].wrapping_neg(),
        })
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Self {
        vector!(|i| -i16::from(self.0[i] > other.0[i]))
    }

    #[inline(always)]
    fn is_equal(self, other: Self) -> Self {
        vector!(|i| -i16::from(self.0[i] == other.0[i]))
    }

    #[inline(always)]
    fn repeat_first(self) -> Self {
        vector!(|i| self.0[i / 2 * 2])
    }

    #[inline(always)]
    fn interleave(self, other: Self) -> [Self; 2] {
        let mut result = [[0; LANES]; 2];
        for (i, half) in result.iter_mut().enumerate() {
            for j in 0..LANES / 2 {
                let place = 4 * i + j + j / 4 * 4;
                half[2 * j] = self.0[place];
                half[2 * j + 1] = other.0[place];
            }
        }
        [Vector(result[0]), Vector(result[1])]
    }

    #[inline(always)]
    fn multiply_pairs(self, other: Self) -> Ints8 {
        vector!(|i| {
            let product = |i: usize| i32::from(self.0[i]) * i32::from(other.0[i]);
            product(2 * i).wrapping_add(product(2 * i + 1))
        })
    }
}

impl Add for Ints8 {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        vector!(|i| self.0[i].wrapping_add(other.0[i]))
    }
}

impl Sub for Ints8 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        vector!(|i| self.0[i].wrapping_sub(other.0[i]))
    }
}

impl Ints for Ints8 {
    type Shorts = Shorts16;

    #[inline(always)]
    fn shift_left(self, bits: u32) -> Self {
        vector!(|i| self.0[i] << bits)
    }

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        vector!(|i| self.0[i] >> bits)
    }

    #[inline(always)]
    fn multiply(self, other: Self) -> Self {
        vector!(|i| self.0[i].wrapping_mul(other.0[i]))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        vector!(|i| self.0[i].wrapping_abs())
    }

    #[inline(always)]
    fn with_sign_of(self, other: Self) -> Self {
        vector!(|i| match other.0[i] {
            0 => 0,
            1.. => self.0[i],
            _ => self.0[i].wrapping_neg(),
        })
    }

    #[inline(always)]
    fn sum(self) -> i32 {
        let mut sum = 0i32;
        for value in self.0 {
            sum = sum.wrapping_add(value);
        }
        sum
    }

    #[inline(always)]
    fn pack(self, other: Self) -> Shorts16 {
        vector!(|i| {
            let place = i / 8 * 4 + i % 4;
            let value = if i % 8 < 4 { self.0[place] } else { other.0[place] };
            value.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
        })
    }
}
