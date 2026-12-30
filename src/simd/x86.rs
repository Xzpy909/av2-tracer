//! Vectors for x86 processors.
#![allow(unsafe_code)]

use super::{first, first_mut, Ints, Short, Shorts, Simd};
use std::arch::x86_64::*;
use std::ops::{Add, BitAnd, Sub};

/// Vectors with 256 bits. The processor has AVX2.
#[derive(Clone, Copy)]
pub(crate) struct Avx2(());

impl Avx2 {
    /// Gives this if the processor has the instructions.
    #[inline(always)]
    pub fn get() -> Option<Self> {
        // The answers are remembered, so this is fast.
        let is_there = is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
            && is_x86_feature_detected!("popcnt");
        is_there.then_some(Avx2(()))
    }
}

// SAFETY for everything below: Values of `Avx2` only come from `get`, which has checked the
// processor. Those with vectors only come from functions that have such a value or another vector. So
// the processor has all instructions. Whatever reads from memory or writes to it has a reference to
// an array with the right size.
macro_rules! run {
    ($($code:tt)*) => {{
        // SAFETY: see above
        unsafe { $($code)* }
    }};
}

#[derive(Clone, Copy)]
pub(crate) struct Shorts16(__m256i);

#[derive(Clone, Copy)]
pub(crate) struct Ints8(__m256i);

impl Simd for Avx2 {
    type Shorts = Shorts16;
    type Ints = Ints8;

    #[inline(always)]
    fn pairs(self, first: i16, second: i16) -> Shorts16 {
        let both = i32::from(second) << 16 | i32::from(first as u16);
        run!(Shorts16(_mm256_set1_epi32(both)))
    }

    #[inline(always)]
    fn ints(self, value: i32) -> Ints8 {
        run!(Ints8(_mm256_set1_epi32(value)))
    }

    #[inline(always)]
    fn load<T: Short>(self, values: &[T]) -> Shorts16 {
        run!(Shorts16(_mm256_loadu_si256(first(values).as_ptr().cast())))
    }
}

macro_rules! operators {
    ($($trait:ident::$method:ident for $type:ident = $function:ident;)*) => {$(
        impl $trait for $type {
            type Output = Self;
            #[inline(always)]
            fn $method(self, other: Self) -> Self {
                run!($type($function(self.0, other.0)))
            }
        }
    )*};
}
operators! {
    Add::add for Shorts16 = _mm256_add_epi16;
    Sub::sub for Shorts16 = _mm256_sub_epi16;
    BitAnd::bitand for Shorts16 = _mm256_and_si256;
    Add::add for Ints8 = _mm256_add_epi32;
    Sub::sub for Ints8 = _mm256_sub_epi32;
}

/// A number of bits for instructions that shift.
#[inline(always)]
fn count(bits: u32) -> __m128i {
    run!(_mm_cvtsi32_si128(bits as i32))
}

impl Shorts for Shorts16 {
    type Ints = Ints8;

    #[inline(always)]
    fn store<T: Short>(self, output: &mut [T]) {
        run!(_mm256_storeu_si256(first_mut(output).as_mut_ptr().cast(), self.0))
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        run!(Shorts16(_mm256_min_epi16(self.0, other.0)))
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        run!(Shorts16(_mm256_max_epi16(self.0, other.0)))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        run!(Shorts16(_mm256_abs_epi16(self.0)))
    }

    #[inline(always)]
    fn reduce(self, other: Self) -> Self {
        run!(Shorts16(_mm256_subs_epu16(self.0, other.0)))
    }

    #[inline(always)]
    fn multiply(self, other: Self) -> Self {
        run!(Shorts16(_mm256_mullo_epi16(self.0, other.0)))
    }

    #[inline(always)]
    fn shift_left(self, bits: u32) -> Self {
        run!(Shorts16(_mm256_sll_epi16(self.0, count(bits))))
    }

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        run!(Shorts16(_mm256_sra_epi16(self.0, count(bits))))
    }

    #[inline(always)]
    fn with_sign_of(self, other: Self) -> Self {
        run!(Shorts16(_mm256_sign_epi16(self.0, other.0)))
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Self {
        run!(Shorts16(_mm256_cmpgt_epi16(self.0, other.0)))
    }

    #[inline(always)]
    fn is_equal(self, other: Self) -> Self {
        run!(Shorts16(_mm256_cmpeq_epi16(self.0, other.0)))
    }

    #[inline(always)]
    fn replace(self, mask: Self, other: Self) -> Self {
        run!(Shorts16(_mm256_blendv_epi8(self.0, other.0, mask.0)))
    }

    #[inline(always)]
    fn interleave(self, other: Self) -> [Self; 2] {
        run!([
            Shorts16(_mm256_unpacklo_epi16(self.0, other.0)),
            Shorts16(_mm256_unpackhi_epi16(self.0, other.0)),
        ])
    }

    #[inline(always)]
    fn multiply_pairs(self, other: Self) -> Ints8 {
        run!(Ints8(_mm256_madd_epi16(self.0, other.0)))
    }
}

impl Ints for Ints8 {
    type Shorts = Shorts16;

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        run!(Ints8(_mm256_sra_epi32(self.0, count(bits))))
    }

    #[inline(always)]
    fn pack(self, other: Self) -> Shorts16 {
        run!(Shorts16(_mm256_packs_epi32(self.0, other.0)))
    }
}
