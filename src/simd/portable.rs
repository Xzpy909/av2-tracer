//! Vectors for all processors. The compiler finds the right instructions for the loops.

use super::{
    first, first_mut, Bytes, Eights, FloatSimd, Floats, Ints, Short, Shorts, Simd, Sixteens, LANES,
};
use std::ops::{Add, BitAnd, BitOr, Mul, Sub};

#[derive(Clone, Copy)]
pub(crate) struct Portable;

/// Vectors with only four numbers, for what is too small for the others. All processors have them.
#[derive(Clone, Copy)]
pub(crate) struct Quads;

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
type Floats8 = Vector<f32, { LANES / 2 }>;
type Bytes32 = Vector<u8, { 2 * LANES }>;
type Shorts8 = Vector<i16, 8>;
type Bytes16 = Vector<u8, 16>;

impl Simd for Portable {
    type Shorts = Shorts16;
    type Ints = Ints8;
    type Bytes = Bytes32;
    type Eights = Shorts8;
    type Places = Vector<u8, 8>;
    type Sixteens = Bytes16;
    type Block = [[u8; 8]; 8];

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

    #[inline(always)]
    fn load_rows<const WIDTH: usize>(self, values: &[u8], stride: usize) -> Bytes32 {
        let mut result = zeros();
        for (y, row) in result.chunks_exact_mut(WIDTH).enumerate() {
            row.copy_from_slice(&values[y * stride..][..WIDTH]);
        }
        Vector(result)
    }

    #[inline(always)]
    fn to_floats(self, values: Shorts16) -> [Floats8; 2] {
        [vector!(|i| f32::from(values.0[i])), vector!(|i| f32::from(values.0[LANES / 2 + i]))]
    }

    #[inline(always)]
    fn bits_of(self, values: Floats8) -> Ints8 {
        vector!(|i| values.0[i].to_bits() as i32)
    }

    #[inline(always)]
    fn to_ints(self, values: Floats8) -> Ints8 {
        vector!(|i| values.0[i] as i32)
    }

    #[inline(always)]
    fn eights(self, both: i32) -> Shorts8 {
        vector!(|i| (both >> (16 * (i % 2))) as i16)
    }

    #[inline(always)]
    fn load_eights(self, values: &[i16; 8]) -> Shorts8 {
        Vector(*values)
    }

    #[inline(always)]
    fn closest_eights(self, value: i32) -> Shorts8 {
        Vector([value.clamp(i16::MIN.into(), i16::MAX.into()) as i16; 8])
    }

    #[inline(always)]
    fn places(self, table: Bytes16, numbers: Shorts8) -> Vector<u8, 8> {
        vector!(|i| table.0[numbers.0[i] as usize % 16] / 2)
    }

    #[inline(always)]
    fn sixteens(self, value: u8) -> Bytes16 {
        Vector([value; 16])
    }

    #[inline(always)]
    fn load_sixteens(self, values: &[u8; 16]) -> Bytes16 {
        Vector(*values)
    }

    #[inline(always)]
    fn spread(self, bits: u32) -> Bytes16 {
        vector!(|i| if bits >> i & 1 > 0 { 255 } else { 0 })
    }

    #[inline(always)]
    fn load_block(self, samples: &[u8], stride: usize) -> [[u8; 8]; 8] {
        std::array::from_fn(|y| *first(&samples[y * stride..]))
    }

    #[inline(always)]
    fn find_closest(
        self,
        block: [[u8; 8]; 8],
        others: &[u8],
        stride: usize,
        prices: &[u16; 8],
    ) -> (u16, usize) {
        let mut sums = *prices;
        for (y, row) in block.iter().enumerate() {
            let others: &[u8; 16] = first(&others[y * stride..]);
            for x in 0..8 {
                for i in 0..8 {
                    sums[i] = sums[i].saturating_add(row[x].abs_diff(others[x + i]).into());
                }
            }
        }
        let mut best = (sums[0], 0);
        for (i, &sum) in sums.iter().enumerate().skip(1) {
            if sum < best.0 {
                best = (sum, i);
            }
        }
        best
    }
}

macro_rules! float_simd {
    ($($type:ident: $lanes:expr;)*) => {$(
        impl FloatSimd for $type {
            type Floats = Vector<f32, { $lanes }>;

            #[inline(always)]
            fn floats(self, value: f32) -> Self::Floats {
                Vector([value; $lanes])
            }

            #[inline(always)]
            fn load_floats(self, values: &[f32]) -> Self::Floats {
                Vector(*first(values))
            }
        }
    )*};
}
float_simd! {
    Portable: LANES / 2;
    Quads: LANES / 4;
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
    fn store(self, output: &mut [i32]) {
        *first_mut(output) = self.0;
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
    fn signs(self) -> u32 {
        let mut signs = 0;
        for (i, &value) in self.0.iter().enumerate() {
            signs |= u32::from(value < 0) << i;
        }
        signs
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

impl<const L: usize> Add for Vector<f32, L> {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        vector!(|i| self.0[i] + other.0[i])
    }
}

impl<const L: usize> Sub for Vector<f32, L> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        vector!(|i| self.0[i] - other.0[i])
    }
}

impl<const L: usize> Mul for Vector<f32, L> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        vector!(|i| self.0[i] * other.0[i])
    }
}

impl<const L: usize> Floats for Vector<f32, L> {
    const COUNT: usize = L;

    #[inline(always)]
    fn store(self, output: &mut [f32]) {
        *first_mut(output) = self.0;
    }

    #[inline(always)]
    fn times(self, factor: f32) -> Self {
        vector!(|i| self.0[i] * factor)
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        vector!(|i| if self.0[i] < other.0[i] { self.0[i] } else { other.0[i] })
    }

    #[inline(always)]
    fn abs(self) -> Self {
        vector!(|i| self.0[i].abs())
    }

    #[inline(always)]
    fn if_below(self, limits: Self) -> Self {
        vector!(|i| if self.0[i] < limits.0[i] { self.0[i] } else { 0.0 })
    }

    #[inline(always)]
    fn sum(self) -> f32 {
        // The order matters for the last digits. This one is fast with vector instructions.
        let mut sums = self.0;
        let mut count = L / 2;
        while count > 0 {
            for i in 0..count {
                sums[i] += sums[count + i];
            }
            count /= 2;
        }
        sums[0]
    }

    #[inline(always)]
    fn transpose(rows: &mut [Self]) {
        let input: [Self; L] = *first(rows);
        for (i, row) in rows.iter_mut().enumerate().take(L) {
            *row = vector!(|j| input[j].0[i]);
        }
    }
}

impl Bytes for Bytes32 {
    type Ints = Ints8;

    #[inline(always)]
    fn average(self, other: Self) -> Self {
        vector!(|i| ((u16::from(self.0[i]) + u16::from(other.0[i]) + 1) >> 1) as u8)
    }

    #[inline(always)]
    fn differences(self, other: Self) -> Ints8 {
        let differences: Self = vector!(|i| self.0[i].abs_diff(other.0[i]));
        let mut sums = [0; LANES / 2];
        for (i, differences) in differences.0.chunks_exact(8).enumerate() {
            let mut sum = 0;
            for &difference in differences {
                sum += i32::from(difference);
            }
            sums[2 * i] = sum;
        }
        Vector(sums)
    }
}

impl Add for Shorts8 {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        vector!(|i| self.0[i].saturating_add(other.0[i]))
    }
}

impl Sub for Shorts8 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        vector!(|i| self.0[i].saturating_sub(other.0[i]))
    }
}

impl Eights for Shorts8 {
    type Places = Vector<u8, 8>;

    #[inline(always)]
    fn store(self, output: &mut [i16; 8]) {
        *output = self.0;
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        vector!(|i| self.0[i].min(other.0[i]))
    }

    #[inline(always)]
    fn lowest(self) -> Self {
        let mut lowest = self.0[0];
        for value in self.0 {
            lowest = lowest.min(value);
        }
        Vector([lowest; 8])
    }

    #[inline(always)]
    fn first(self) -> i16 {
        self.0[0]
    }

    #[inline(always)]
    fn shift_left(self, bits: u32) -> Self {
        vector!(|i| self.0[i] << bits)
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Self {
        vector!(|i| -i16::from(self.0[i] > other.0[i]))
    }

    #[inline(always)]
    fn choose(self, first: Self, second: Self) -> Self {
        vector!(|i| first.0[i] & !self.0[i] | second.0[i] & self.0[i])
    }

    #[inline(always)]
    fn mix<const OTHERS: i32>(self, other: Self) -> Self {
        vector!(|i| if OTHERS >> i & 1 > 0 { other.0[i] } else { self.0[i] })
    }

    #[inline(always)]
    fn separate(self, other: Self) -> [Self; 2] {
        let mut result = [[0; 8]; 2];
        for (odd, half) in result.iter_mut().enumerate() {
            for i in 0..4 {
                half[i] = self.0[2 * i + odd];
                half[4 + i] = other.0[2 * i + odd];
            }
        }
        [Vector(result[0]), Vector(result[1])]
    }

    #[inline(always)]
    fn pick(self, places: Vector<u8, 8>) -> Self {
        vector!(|i| self.0[usize::from(places.0[i]) % 8])
    }

    #[inline(always)]
    fn signs(self, other: Self) -> u32 {
        let mut signs = 0;
        for i in 0..8 {
            signs |= u32::from(self.0[i] < 0) << i | u32::from(other.0[i] < 0) << (8 + i);
        }
        signs
    }

    #[inline(always)]
    fn has_signs<const NUMBERS: u32>(self) -> bool {
        let mut result = false;
        for (i, value) in self.0.into_iter().enumerate() {
            result |= value < 0 && NUMBERS >> i & 1 > 0;
        }
        result
    }
}

macro_rules! byte_operators {
    ($($trait:ident::$method:ident = $function:ident;)*) => {$(
        impl $trait for Bytes16 {
            type Output = Self;
            #[inline(always)]
            fn $method(self, other: Self) -> Self {
                vector!(|i| u8::$function(self.0[i], other.0[i]))
            }
        }
    )*};
}
byte_operators! {
    Add::add = wrapping_add;
    Sub::sub = wrapping_sub;
    BitAnd::bitand = bitand;
    BitOr::bitor = bitor;
}

impl Sixteens for Bytes16 {
    #[inline(always)]
    fn store(self, output: &mut [u8; 16]) {
        *output = self.0;
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        vector!(|i| self.0[i].min(other.0[i]))
    }

    #[inline(always)]
    fn half(self) -> Self {
        vector!(|i| self.0[i] / 2 + self.0[i] % 2)
    }

    #[inline(always)]
    fn upper(self) -> Self {
        vector!(|i| if i < 8 { self.0[8 + i] } else { 0 })
    }

    #[inline(always)]
    fn look_up(self, table: Self) -> Self {
        vector!(|i| if self.0[i] < 128 { table.0[usize::from(self.0[i]) % 16] } else { 0 })
    }
}
