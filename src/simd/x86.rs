//! Vectors for x86 processors.
#![allow(unsafe_code)]

use super::{
    first, first_mut, Bytes, Eights, FloatSimd, Floats, Ints, Short, Shorts, Simd, Sixteens, LANES,
};
use std::arch::x86_64::*;
use std::ops::{Add, BitAnd, BitOr, Mul, Sub};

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

#[derive(Clone, Copy)]
pub(crate) struct Bytes32(__m256i);

#[derive(Clone, Copy)]
pub(crate) struct Floats8(__m256);

#[derive(Clone, Copy)]
pub(crate) struct Shorts8(__m128i);

/// Two places for the bytes of each number.
#[derive(Clone, Copy)]
pub(crate) struct Places8(__m128i);

#[derive(Clone, Copy)]
pub(crate) struct Bytes16(__m128i);

impl Simd for Avx2 {
    type Shorts = Shorts16;
    type Ints = Ints8;
    type Bytes = Bytes32;
    type Eights = Shorts8;
    type Places = Places8;
    type Sixteens = Bytes16;
    type Block = [__m256i; 4];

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
        let values: &[T; LANES] = first(values);
        run!(Shorts16(_mm256_loadu_si256(values.as_ptr().cast())))
    }

    #[inline(always)]
    fn load_two<T: Short>(self, one: &[T], other: &[T]) -> Shorts16 {
        let (one, other): (&[T; 8], &[T; 8]) = (first(one), first(other));
        run!(Shorts16(_mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(one.as_ptr().cast())),
            _mm_loadu_si128(other.as_ptr().cast()),
        )))
    }

    #[inline(always)]
    fn load_rows<const WIDTH: usize>(self, values: &[u8], stride: usize) -> Bytes32 {
        /// Loads a row of 16 numbers, or two rows with 8.
        #[inline(always)]
        fn load_half<const WIDTH: usize>(values: &[u8], stride: usize) -> __m128i {
            if WIDTH == 8 {
                let first: &[u8; 8] = first(values);
                let second: &[u8; 8] = super::first(&values[stride..]);
                run!(_mm_unpacklo_epi64(
                    _mm_loadl_epi64(first.as_ptr().cast()),
                    _mm_loadl_epi64(second.as_ptr().cast()),
                ))
            } else {
                let values: &[u8; 16] = first(values);
                run!(_mm_loadu_si128(values.as_ptr().cast()))
            }
        }
        if WIDTH == 32 {
            let values: &[u8; 32] = first(values);
            return run!(Bytes32(_mm256_loadu_si256(values.as_ptr().cast())));
        }
        let one = load_half::<WIDTH>(values, stride);
        let other = load_half::<WIDTH>(&values[16 / WIDTH * stride..], stride);
        run!(Bytes32(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(one), other)))
    }

    #[inline(always)]
    fn to_floats(self, values: Shorts16) -> [Floats8; 2] {
        run!(
            let first = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(values.0));
            let second = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(values.0));
            [Floats8(_mm256_cvtepi32_ps(first)), Floats8(_mm256_cvtepi32_ps(second))]
        )
    }

    #[inline(always)]
    fn bits_of(self, values: Floats8) -> Ints8 {
        run!(Ints8(_mm256_castps_si256(values.0)))
    }

    #[inline(always)]
    fn to_ints(self, values: Floats8) -> Ints8 {
        run!(Ints8(_mm256_cvttps_epi32(values.0)))
    }

    #[inline(always)]
    fn eights(self, both: i32) -> Shorts8 {
        run!(Shorts8(_mm_set1_epi32(both)))
    }

    #[inline(always)]
    fn load_eights(self, values: &[i16; 8]) -> Shorts8 {
        run!(Shorts8(_mm_loadu_si128(values.as_ptr().cast())))
    }

    #[inline(always)]
    fn closest_eights(self, value: i32) -> Shorts8 {
        run!(
            let value = _mm_cvtsi32_si128(value);
            Shorts8(_mm_broadcastw_epi16(_mm_packs_epi32(value, value)))
        )
    }

    #[inline(always)]
    fn places(self, table: Bytes16, numbers: Shorts8) -> Places8 {
        run!(
            let first = _mm_shuffle_epi8(table.0, numbers.0);
            Places8(_mm_or_si128(first, _mm_set1_epi16(0x0100)))
        )
    }

    #[inline(always)]
    fn sixteens(self, value: u8) -> Bytes16 {
        run!(Bytes16(_mm_set1_epi8(value as i8)))
    }

    #[inline(always)]
    fn load_sixteens(self, values: &[u8; 16]) -> Bytes16 {
        run!(Bytes16(_mm_loadu_si128(values.as_ptr().cast())))
    }

    #[inline(always)]
    fn spread(self, bits: u32) -> Bytes16 {
        run!(
            let order = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
            let single = _mm_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
            let all = _mm_shuffle_epi8(_mm_cvtsi32_si128(bits as i32), order);
            Bytes16(_mm_cmpeq_epi8(_mm_and_si128(all, single), single))
        )
    }

    #[inline(always)]
    fn load_block(self, samples: &[u8], stride: usize) -> [__m256i; 4] {
        let mut block = [run!(_mm256_setzero_si256()); 4];
        for (i, pair) in block.iter_mut().enumerate() {
            let above: &[u8; 8] = first(&samples[2 * i * stride..]);
            let below: &[u8; 8] = first(&samples[(2 * i + 1) * stride..]);
            // Each half has one of two rows, and only needs its first 8 bytes.
            *pair = run!(_mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_loadl_epi64(above.as_ptr().cast())),
                _mm_loadl_epi64(below.as_ptr().cast()),
            ));
        }
        block
    }

    #[inline(always)]
    fn find_closest(
        self,
        block: [__m256i; 4],
        others: &[u8],
        stride: usize,
        prices: &[u16; 8],
    ) -> (u16, usize) {
        let mut sums = run!(_mm256_setzero_si256());
        for (i, rows) in block.into_iter().enumerate() {
            let above: &[u8; 16] = first(&others[2 * i * stride..]);
            let below: &[u8; 16] = first(&others[(2 * i + 1) * stride..]);
            run! {
                let others = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_loadu_si128(above.as_ptr().cast())),
                    _mm_loadu_si128(below.as_ptr().cast()),
                );
                // The left half of each row, and then the right one
                sums = _mm256_add_epi16(sums, _mm256_mpsadbw_epu8::<0b000_000>(others, rows));
                sums = _mm256_add_epi16(sums, _mm256_mpsadbw_epu8::<0b101_101>(others, rows));
            }
        }
        let lowest = run! {
            let (above, below) =
                (_mm256_castsi256_si128(sums), _mm256_extracti128_si256::<1>(sums));
            let prices = _mm_loadu_si128(prices.as_ptr().cast());
            let sums = _mm_adds_epu16(_mm_add_epi16(above, below), prices);
            _mm_cvtsi128_si32(_mm_minpos_epu16(sums)) as u32
        };
        (lowest as u16, (lowest >> 16) as usize)
    }
}

impl FloatSimd for Avx2 {
    type Floats = Floats8;

    #[inline(always)]
    fn floats(self, value: f32) -> Floats8 {
        run!(Floats8(_mm256_set1_ps(value)))
    }

    #[inline(always)]
    fn load_floats(self, values: &[f32]) -> Floats8 {
        let values: &[f32; LANES / 2] = first(values);
        run!(Floats8(_mm256_loadu_ps(values.as_ptr())))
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
    Add::add for Floats8 = _mm256_add_ps;
    Sub::sub for Floats8 = _mm256_sub_ps;
    Mul::mul for Floats8 = _mm256_mul_ps;
    Add::add for Shorts8 = _mm_adds_epi16;
    Sub::sub for Shorts8 = _mm_subs_epi16;
    Add::add for Bytes16 = _mm_add_epi8;
    Sub::sub for Bytes16 = _mm_sub_epi8;
    BitAnd::bitand for Bytes16 = _mm_and_si128;
    BitOr::bitor for Bytes16 = _mm_or_si128;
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
        let output: &mut [T; LANES] = first_mut(output);
        run!(_mm256_storeu_si256(output.as_mut_ptr().cast(), self.0))
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        run!(Shorts16(_mm256_min_epi16(self.0, other.0)))
    }

    #[inline(always)]
    fn min_unsigned(self, other: Self) -> Self {
        run!(Shorts16(_mm256_min_epu16(self.0, other.0)))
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
    fn shift_right_unsigned(self, bits: u32) -> Self {
        run!(Shorts16(_mm256_srl_epi16(self.0, count(bits))))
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
    fn repeat_first(self) -> Self {
        run!(Shorts16(_mm256_blend_epi16::<0b1010_1010>(self.0, _mm256_slli_epi32::<16>(self.0),)))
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
    fn store(self, output: &mut [i32]) {
        let output: &mut [i32; LANES / 2] = first_mut(output);
        run!(_mm256_storeu_si256(output.as_mut_ptr().cast(), self.0))
    }

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        run!(Ints8(_mm256_sra_epi32(self.0, count(bits))))
    }

    #[inline(always)]
    fn shift_left(self, bits: u32) -> Self {
        run!(Ints8(_mm256_sll_epi32(self.0, count(bits))))
    }

    #[inline(always)]
    fn multiply(self, other: Self) -> Self {
        run!(Ints8(_mm256_mullo_epi32(self.0, other.0)))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        run!(Ints8(_mm256_abs_epi32(self.0)))
    }

    #[inline(always)]
    fn with_sign_of(self, other: Self) -> Self {
        run!(Ints8(_mm256_sign_epi32(self.0, other.0)))
    }

    #[inline(always)]
    fn sum(self) -> i32 {
        run!(
            let half = _mm256_extracti128_si256::<1>(self.0);
            let four = _mm_add_epi32(_mm256_castsi256_si128(self.0), half);
            let two = _mm_add_epi32(four, _mm_unpackhi_epi64(four, four));
            _mm_cvtsi128_si32(_mm_add_epi32(two, _mm_shuffle_epi32::<1>(two)))
        )
    }

    #[inline(always)]
    fn signs(self) -> u32 {
        run!(_mm256_movemask_ps(_mm256_castsi256_ps(self.0)) as u32)
    }

    #[inline(always)]
    fn pack(self, other: Self) -> Shorts16 {
        run!(Shorts16(_mm256_packs_epi32(self.0, other.0)))
    }
}

impl Bytes for Bytes32 {
    type Ints = Ints8;

    #[inline(always)]
    fn average(self, other: Self) -> Self {
        run!(Bytes32(_mm256_avg_epu8(self.0, other.0)))
    }

    #[inline(always)]
    fn differences(self, other: Self) -> Ints8 {
        run!(Ints8(_mm256_sad_epu8(self.0, other.0)))
    }
}

impl Floats for Floats8 {
    const COUNT: usize = LANES / 2;

    #[inline(always)]
    fn store(self, output: &mut [f32]) {
        let output: &mut [f32; LANES / 2] = first_mut(output);
        run!(_mm256_storeu_ps(output.as_mut_ptr(), self.0))
    }

    #[inline(always)]
    fn times(self, factor: f32) -> Self {
        run!(Floats8(_mm256_mul_ps(self.0, _mm256_set1_ps(factor))))
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        run!(Floats8(_mm256_min_ps(self.0, other.0)))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        run!(Floats8(_mm256_andnot_ps(_mm256_set1_ps(-0.0), self.0)))
    }

    #[inline(always)]
    fn if_below(self, limits: Self) -> Self {
        run!(Floats8(_mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(self.0, limits.0), self.0)))
    }

    #[inline(always)]
    fn sum(self) -> f32 {
        run!(
            let half = _mm256_extractf128_ps::<1>(self.0);
            let four = _mm_add_ps(_mm256_castps256_ps128(self.0), half);
            let two = _mm_add_ps(four, _mm_movehl_ps(four, four));
            _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps::<1>(two, two)))
        )
    }

    #[inline(always)]
    fn transpose(rows: &mut [Self]) {
        let rows: &mut [Self; LANES / 2] = first_mut(rows);
        run!(
            let [a, b, c, d, e, f, g, h] = [
                rows[0].0, rows[1].0, rows[2].0, rows[3].0, rows[4].0, rows[5].0, rows[6].0,
                rows[7].0,
            ];
            let (ab, ab2) = (_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
            let (cd, cd2) = (_mm256_unpacklo_ps(c, d), _mm256_unpackhi_ps(c, d));
            let (ef, ef2) = (_mm256_unpacklo_ps(e, f), _mm256_unpackhi_ps(e, f));
            let (gh, gh2) = (_mm256_unpacklo_ps(g, h), _mm256_unpackhi_ps(g, h));
            const LOW: i32 = 0b01_00_01_00;
            const HIGH: i32 = 0b11_10_11_10;
            let first = [
                _mm256_shuffle_ps::<LOW>(ab, cd),
                _mm256_shuffle_ps::<HIGH>(ab, cd),
                _mm256_shuffle_ps::<LOW>(ab2, cd2),
                _mm256_shuffle_ps::<HIGH>(ab2, cd2),
            ];
            let second = [
                _mm256_shuffle_ps::<LOW>(ef, gh),
                _mm256_shuffle_ps::<HIGH>(ef, gh),
                _mm256_shuffle_ps::<LOW>(ef2, gh2),
                _mm256_shuffle_ps::<HIGH>(ef2, gh2),
            ];
            for i in 0..4 {
                rows[i] = Floats8(_mm256_permute2f128_ps::<0x20>(first[i], second[i]));
                rows[4 + i] = Floats8(_mm256_permute2f128_ps::<0x31>(first[i], second[i]));
            }
        )
    }
}

impl Eights for Shorts8 {
    type Places = Places8;

    #[inline(always)]
    fn store(self, output: &mut [i16; 8]) {
        run!(_mm_storeu_si128(output.as_mut_ptr().cast(), self.0))
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        run!(Shorts8(_mm_min_epi16(self.0, other.0)))
    }

    #[inline(always)]
    fn lowest(self) -> Self {
        run!(Shorts8(_mm_broadcastw_epi16(_mm_minpos_epu16(self.0))))
    }

    #[inline(always)]
    fn first(self) -> i16 {
        run!(_mm_cvtsi128_si32(self.0) as i16)
    }

    #[inline(always)]
    fn shift_left(self, bits: u32) -> Self {
        run!(Shorts8(_mm_sll_epi16(self.0, count(bits))))
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Self {
        run!(Shorts8(_mm_cmpgt_epi16(self.0, other.0)))
    }

    #[inline(always)]
    fn choose(self, first: Self, second: Self) -> Self {
        run!(Shorts8(_mm_blendv_epi8(first.0, second.0, self.0)))
    }

    #[inline(always)]
    fn mix<const OTHERS: i32>(self, other: Self) -> Self {
        run!(Shorts8(_mm_blend_epi16::<OTHERS>(self.0, other.0)))
    }

    #[inline(always)]
    fn separate(self, other: Self) -> [Self; 2] {
        run!(
            let order = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
            let (one, other) = (_mm_shuffle_epi8(self.0, order), _mm_shuffle_epi8(other.0, order));
            [Shorts8(_mm_unpacklo_epi64(one, other)), Shorts8(_mm_unpackhi_epi64(one, other))]
        )
    }

    #[inline(always)]
    fn pick(self, places: Places8) -> Self {
        run!(Shorts8(_mm_shuffle_epi8(self.0, places.0)))
    }

    #[inline(always)]
    fn signs(self, other: Self) -> u32 {
        run!(_mm_movemask_epi8(_mm_packs_epi16(self.0, other.0)) as u32)
    }

    #[inline(always)]
    fn has_signs<const NUMBERS: u32>(self) -> bool {
        /// Two bits for each number, the upper one of them for its sign.
        const fn double(numbers: u32) -> i32 {
            let (mut result, mut i) = (0, 0);
            while i < 8 {
                result |= (numbers >> i & 1) << (2 * i + 1);
                i += 1;
            }
            result as i32
        }
        run!(_mm_movemask_epi8(self.0) & const { double(NUMBERS) } != 0)
    }
}

impl Sixteens for Bytes16 {
    #[inline(always)]
    fn store(self, output: &mut [u8; 16]) {
        run!(_mm_storeu_si128(output.as_mut_ptr().cast(), self.0))
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        run!(Bytes16(_mm_min_epu8(self.0, other.0)))
    }

    #[inline(always)]
    fn half(self) -> Self {
        run!(Bytes16(_mm_avg_epu8(self.0, _mm_setzero_si128())))
    }

    #[inline(always)]
    fn upper(self) -> Self {
        run!(Bytes16(_mm_srli_si128::<8>(self.0)))
    }

    #[inline(always)]
    fn look_up(self, table: Self) -> Self {
        run!(Bytes16(_mm_shuffle_epi8(table.0, self.0)))
    }
}
