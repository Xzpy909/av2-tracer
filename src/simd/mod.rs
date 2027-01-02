//! Vector instructions, which do the same with several numbers at once.
//!
//! A type with the trait [`Simd`] stands for the instructions of a processor. Code that uses this
//! trait works with AVX2, and with [`Portable`], which leaves everything to the compiler. The
//! results are always the same. [`dispatch!`] makes functions that pick the best type while the
//! program runs.
//!
//! All unsafe code of the library is in here, except for one line that lets the threads of the encoder
//! share their work. It is right because there are no values of the types for instructions that the
//! processor does not have.

mod portable;
#[cfg(target_arch = "x86_64")]
mod x86;

pub(crate) use portable::{Portable, Quads};
use std::ops::{Add, BitAnd, BitOr, Mul, Sub};
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::Avx2;

/// The number of 16-bit numbers in a vector.
pub(crate) const LANES: usize = 16;

/// The instructions of a processor.
///
/// Functions that load or store something need slices that are long enough, and leave the rest
/// alone.
pub(crate) trait Simd: FloatSimd {
    type Shorts: Shorts<Ints = Self::Ints>;
    type Ints: Ints<Shorts = Self::Shorts>;
    type Bytes: Bytes<Ints = Self::Ints>;
    type Eights: Eights<Places = Self::Places>;
    /// Places in [`Simd::Eights`].
    type Places: Copy;
    type Sixteens: Sixteens;
    /// A block with 8x8 samples.
    type Block: Copy;

    /// Repeats two numbers in turns.
    fn pairs(self, first: i16, second: i16) -> Self::Shorts;
    /// Repeats a number.
    #[inline(always)]
    fn shorts(self, value: i16) -> Self::Shorts {
        self.pairs(value, value)
    }
    /// Repeats a number.
    fn ints(self, value: i32) -> Self::Ints;
    fn load<T: Short>(self, values: &[T]) -> Self::Shorts;
    /// Loads 8 numbers from each of two places.
    fn load_two<T: Short>(self, first: &[T], second: &[T]) -> Self::Shorts;
    /// Loads 32 numbers in rows of `WIDTH`, which is 8, 16 or 32. The rows have the distance
    /// `stride`.
    fn load_rows<const WIDTH: usize>(self, values: &[u8], stride: usize) -> Self::Bytes;
    /// Turns whole numbers into others: the first 8, and then the rest.
    fn to_floats(self, values: Self::Shorts) -> [Self::Floats; 2];
    /// The bits that numbers have in memory.
    fn bits_of(self, values: Self::Floats) -> Self::Ints;
    /// Turns numbers into whole ones, without their fractions.
    fn to_ints(self, values: Self::Floats) -> Self::Ints;

    /// Repeats the lower and the upper half of a number in turns.
    fn eights(self, both: i32) -> Self::Eights;
    fn load_eights(self, values: &[i16; 8]) -> Self::Eights;
    /// Repeats the number with 16 bits that is closest.
    fn closest_eights(self, value: i32) -> Self::Eights;
    /// Looks up places in a table, which has twice the number of each one. Both bytes of the numbers
    /// say where to look.
    fn places(self, table: Self::Sixteens, numbers: Self::Eights) -> Self::Places;
    /// Repeats a number.
    fn sixteens(self, value: u8) -> Self::Sixteens;
    fn load_sixteens(self, values: &[u8; 16]) -> Self::Sixteens;
    /// Turns each of the lowest 16 bits into a number, which is 255 if the bit is set and 0 if not.
    fn spread(self, bits: u32) -> Self::Sixteens;

    /// Loads a block whose rows have the distance `stride`.
    fn load_block(self, samples: &[u8], stride: usize) -> Self::Block;
    /// Compares a block with the blocks at 8 places next to each other in other samples. Adds up the
    /// absolute differences and the price of each place. Gives the lowest sum, and the first place
    /// that has it.
    fn find_closest(
        self,
        block: Self::Block,
        others: &[u8],
        stride: usize,
        prices: &[u16; 8],
    ) -> (u16, usize);
}

/// Makes vectors of numbers with a fraction.
pub(crate) trait FloatSimd: Copy {
    type Floats: Floats;

    /// Repeats a number.
    fn floats(self, value: f32) -> Self::Floats;
    fn load_floats(self, values: &[f32]) -> Self::Floats;
}

/// Whole numbers with 16 bits. If a result is too large, its upper bits are lost.
pub(crate) trait Shorts:
    Copy + Add<Output = Self> + Sub<Output = Self> + BitAnd<Output = Self>
{
    type Ints: Ints;

    fn store<T: Short>(self, output: &mut [T]);
    fn min(self, other: Self) -> Self;
    /// The same for numbers from 0 to 65535.
    fn min_unsigned(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    #[inline(always)]
    fn clamp(self, lowest: Self, highest: Self) -> Self {
        self.max(lowest).min(highest)
    }
    fn abs(self) -> Self;
    /// Subtracts numbers from 0 to 65535. The result is zero if it would be below.
    fn reduce(self, other: Self) -> Self;
    /// Multiplies the numbers of both vectors.
    fn multiply(self, other: Self) -> Self;
    fn shift_left(self, bits: u32) -> Self;
    /// Divides by a power of two, and rounds down.
    fn shift_right(self, bits: u32) -> Self;
    /// The same for numbers from 0 to 65535.
    fn shift_right_unsigned(self, bits: u32) -> Self;
    /// Negates the numbers where the others are negative, and makes them zero where those are.
    fn with_sign_of(self, other: Self) -> Self;
    /// Compares each number: sets all bits of those that are larger than the others, and none of
    /// the rest. The result can be used as a mask.
    fn is_above(self, other: Self) -> Self;
    fn is_equal(self, other: Self) -> Self;
    /// Replaces each second number by the one before.
    fn repeat_first(self) -> Self;
    /// Takes numbers from both vectors in turns. The first result has the numbers 0 to 3 and 8 to 11
    /// of each, and the second one the others.
    fn interleave(self, other: Self) -> [Self; 2];
    /// Multiplies the numbers of both vectors, and adds the products of neighbors.
    fn multiply_pairs(self, other: Self) -> Self::Ints;
}

/// Half as many whole numbers with 32 bits.
pub(crate) trait Ints: Copy + Add<Output = Self> + Sub<Output = Self> {
    type Shorts;

    fn store(self, output: &mut [i32]);
    fn shift_left(self, bits: u32) -> Self;
    fn shift_right(self, bits: u32) -> Self;
    /// Multiplies the numbers of both vectors. The upper bits of the products are lost.
    fn multiply(self, other: Self) -> Self;
    fn abs(self) -> Self;
    /// Negates the numbers where the others are negative, and makes them zero where those are.
    fn with_sign_of(self, other: Self) -> Self;
    fn sum(self) -> i32;
    /// One bit for each number, which says if it is negative. The lowest one is for the first number.
    fn signs(self) -> u32;
    /// Turns the results for both vectors of [`Shorts::interleave`] into one vector with the usual
    /// order. Numbers that need more than 16 bits become the closest one that does not.
    fn pack(self, other: Self) -> Self::Shorts;
}

/// Whole numbers from 0 to 255, twice as many as [`Shorts`].
pub(crate) trait Bytes: Copy {
    type Ints;

    /// The averages of both vectors, rounded up.
    fn average(self, other: Self) -> Self;
    /// Adds up the absolute differences of 8 neighbors each. Every second result is zero.
    fn differences(self, other: Self) -> Self::Ints;
}

/// Only eight whole numbers with 16 bits. If a sum is too large, it becomes the largest number.
pub(crate) trait Eights: Copy + Add<Output = Self> + Sub<Output = Self> {
    type Places;

    fn store(self, output: &mut [i16; 8]);
    fn min(self, other: Self) -> Self;
    /// Repeats the lowest one. None of them may be negative.
    fn lowest(self) -> Self;
    fn first(self) -> i16;
    fn shift_left(self, bits: u32) -> Self;
    /// Sets all bits of the numbers that are larger than the others, and none of the rest.
    fn is_above(self, other: Self) -> Self;
    /// Takes the second number where all bits are set here, and the first one where none are.
    fn choose(self, first: Self, second: Self) -> Self;
    /// Takes those numbers from the other vector whose bits are set in `OTHERS`. The lowest bit is for
    /// the first number.
    fn mix<const OTHERS: i32>(self, other: Self) -> Self;
    /// The numbers at even places of both vectors, and those at odd places.
    fn separate(self, other: Self) -> [Self; 2];
    fn pick(self, places: Self::Places) -> Self;
    /// One bit for each number of both vectors, which says if it is negative. The lowest one is for
    /// the first number.
    fn signs(self, other: Self) -> u32;
    /// Whether one of those numbers is negative whose bits are set in `NUMBERS`.
    fn has_signs<const NUMBERS: u32>(self) -> bool;
}

/// Only sixteen whole numbers from 0 to 255. If a result is too large, its upper bits are lost.
pub(crate) trait Sixteens:
    Copy + Add<Output = Self> + Sub<Output = Self> + BitAnd<Output = Self> + BitOr<Output = Self>
{
    fn store(self, output: &mut [u8; 16]);
    fn min(self, other: Self) -> Self;
    /// Half of each number, rounded up.
    fn half(self) -> Self;
    /// The second half of the numbers, and zeros after them.
    fn upper(self) -> Self;
    /// Takes the numbers at these places of a table. For places from 128 on, the result is zero.
    fn look_up(self, table: Self) -> Self;
}

/// Numbers with a fraction. All processors round results in the same way.
pub(crate) trait Floats:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
    /// How many there are.
    const COUNT: usize;

    fn store(self, output: &mut [f32]);
    /// Multiplies all numbers with another one.
    fn times(self, factor: f32) -> Self;
    /// Takes the second number if the first one is not lower.
    fn min(self, other: Self) -> Self;
    fn abs(self) -> Self;
    /// Keeps those numbers that are lower than the others. The rest becomes zero.
    fn if_below(self, limits: Self) -> Self;
    fn sum(self) -> f32;
    /// Swaps rows and columns. There are as many vectors as numbers in each of them.
    fn transpose(rows: &mut [Self]);
}

/// Numbers in memory with 16 bits.
///
/// # Safety
///
/// They need 16 bits, and every pattern of bits has to be right.
#[allow(unsafe_code)]
pub(crate) unsafe trait Short: Copy + Default {
    fn from_i16(value: i16) -> Self;
    fn to_i16(self) -> i16;
}

macro_rules! shorts {
    ($($type:ident)*) => {$(
        // SAFETY: This is true for whole numbers with 16 bits.
        #[allow(unsafe_code)]
        unsafe impl Short for $type {
            #[inline(always)]
            fn from_i16(value: i16) -> Self {
                value as $type
            }

            #[inline(always)]
            fn to_i16(self) -> i16 {
                self as i16
            }
        }
    )*};
}
shorts!(i16 u16);

/// The first values, which have to be there.
#[inline(always)]
fn first<T, const N: usize>(values: &[T]) -> &[T; N] {
    values.first_chunk().expect("there are enough values")
}

#[inline(always)]
fn first_mut<T, const N: usize>(values: &mut [T]) -> &mut [T; N] {
    values.first_chunk_mut().expect("there is enough room")
}

/// Makes a function that calls another one with the best instructions of the processor. The first
/// argument of the other one is a value with the trait [`Simd`].
///
/// The other function and everything in it that uses vectors needs `#[inline(always)]`, because the
/// compiler only knows inside of the function made here that it may use the instructions. That is
/// why such code has loops instead of closures, which it could not make part of this function.
macro_rules! dispatch {
    ($(
        $(#[$attribute:meta])*
        $visibility:vis fn $name:ident($($argument:ident: $type:ty),* $(,)?) $(-> $result:ty)?
            = $work:ident;
    )*) => {$(
        $(#[$attribute])*
        #[inline]
        #[allow(unsafe_code, clippy::too_many_arguments)]
        $visibility fn $name($($argument: $type),*) $(-> $result)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
                unsafe fn with_avx2(
                    simd: $crate::simd::Avx2, $($argument: $type),*
                ) $(-> $result)? {
                    $work(simd, $($argument),*)
                }

                if let Some(simd) = $crate::simd::Avx2::get() {
                    // SAFETY: Such a value exists only if the processor has these instructions.
                    return unsafe { with_avx2(simd, $($argument),*) };
                }
            }
            #[inline(never)]
            fn with_others($($argument: $type),*) $(-> $result)? {
                $work($crate::simd::Portable, $($argument),*)
            }

            with_others($($argument),*)
        }
    )*};
}
pub(crate) use dispatch;

#[cfg(test)]
mod tests {
    use super::*;

    /// Puts the results of all functions one after the other.
    #[inline(always)]
    fn use_everything<S: Simd>(simd: S, a: &[i16], b: &[i16], results: &mut Vec<i16>) {
        let (a, b) = (simd.load(a), simd.load(b));
        let mut add = |vector: S::Shorts| {
            let mut output = [0i16; LANES];
            vector.store(&mut output);
            results.extend(output);
        };
        for vector in [a + b, a - b, a & b, a.min(b), a.max(b), a.abs(), a.reduce(b)] {
            add(vector);
        }
        for vector in [a.multiply(b), a.shift_left(3), a.shift_right(5), a.with_sign_of(b)] {
            add(vector);
        }
        add(a.min_unsigned(b));
        add(a.shift_right_unsigned(5));
        add(a.repeat_first());
        add(a.is_above(b));
        add(a.is_equal(b));
        add(simd.shorts(7) + simd.pairs(1, -2));
        add(simd.load_two(&[1i16, 2, 3, 4, 5, 6, 7, 8, 9], &[9i16, 8, 7, 6, 5, 4, 3, 2]));
        let [first, second] = a.interleave(b);
        let factors = simd.pairs(-300, 5);
        let sum = |vector: S::Shorts| {
            (vector.multiply_pairs(factors) + simd.ints(9) - simd.ints(4)).shift_right(6)
        };
        add(sum(first).pack(sum(second)));
        let [first, second] = [first, second].map(|vector| vector.multiply_pairs(factors));
        add(first.abs().shift_right(9).pack(second.shift_left(3).with_sign_of(first)));
        add(first.multiply(second).shift_right(12).pack(first));
        add(simd.shorts((first.sum() >> 8) as i16));

        // Numbers with a fraction
        let [first, second] = simd.to_floats(a);
        let [third, fourth] = simd.to_floats(b).map(|vector| vector.times(0.3));
        let mut rows = [first, second, third, fourth, first + third, first - fourth, first, third];
        rows[6] = (second * third).min(simd.floats(1000.0));
        rows[7] = simd.floats(first.sum());
        S::Floats::transpose(&mut rows);
        let mut output = [0.0; 8];
        for row in rows {
            row.store(&mut output);
            let bits = simd.bits_of(simd.load_floats(&output));
            add(bits.pack(bits.shift_right(16)));
            add(bits.shift_left(16).shift_right(16).pack(bits));
        }
    }

    /// The same for functions that work with bytes.
    #[inline(always)]
    fn use_bytes<S: Simd>(simd: S, a: &[u8], b: &[u8], results: &mut Vec<i32>) {
        let rows = |values: &[u8]| {
            [
                simd.load_rows::<8>(values, 9),
                simd.load_rows::<16>(values, 20),
                simd.load_rows::<32>(values, 0),
            ]
        };
        let ([a, b, c], [d, e, f]) = (rows(a), rows(b));
        for (one, other) in [(a, d), (b, e), (c, f), (a.average(d), b), (c.average(a), f)] {
            let mut output = [0; 8];
            one.differences(other).store(&mut output);
            results.extend(output);
        }
    }

    /// The same for the search for a block.
    #[inline(always)]
    fn use_block<S: Simd>(simd: S, a: &[u8], b: &[u8], results: &mut Vec<i32>) {
        for (stride, other_stride) in [(8, 16), (11, 30)] {
            let block = simd.load_block(a, stride);
            for prices in [[0; 8], [900, 0, 20, 30, 0, 60, 70, 65000], [u16::MAX; 8]] {
                let (sum, place) = simd.find_closest(block, b, other_stride, &prices);
                results.extend([i32::from(sum), place as i32]);
            }
        }
    }

    /// The same for small vectors, and for functions that go with them.
    #[inline(always)]
    fn use_small<S: Simd>(simd: S, a: &[i16; 16], bytes: &[u8; 16], results: &mut Vec<i32>) {
        let (one, other) = (first(a), first(&a[8..]));
        let (a, b) = (simd.load_eights(one), simd.load_eights(other));
        let mask = a.is_above(b);
        let places = simd.places(simd.load_sixteens(&STEPS), simd.load_eights(&PLACES));
        let [first, second] = a.separate(b);
        let positive = mask.choose(simd.eights(5 << 16 | 700), simd.closest_eights(i32::MAX));
        let vectors = [
            a + b,
            a - b,
            a.min(b),
            mask,
            mask.choose(a, b),
            a.mix::<0b0101_1010>(b),
            first,
            second,
            a.pick(places),
            a.shift_left(3),
            positive,
            positive.lowest(),
            simd.closest_eights(-40_000),
            simd.closest_eights(77),
            simd.eights(0x1234_5678),
        ];
        for vector in vectors {
            let mut output = [0; 8];
            vector.store(&mut output);
            results.extend(output.map(i32::from));
            results.push(vector.first().into());
        }
        results.push(a.signs(b) as i32);
        results.push(a.has_signs::<0b0001_0001>().into());
        results.push(b.has_signs::<0b0100_0010>().into());

        let (a, b) = (simd.load_sixteens(bytes), simd.load_sixteens(&STEPS));
        let spread = simd.spread(0xA5_3C96);
        for vector in [a + b, a - b, a & b, a | b, a.min(b), a.half(), a.upper(), spread] {
            let mut output = [0; 16];
            vector.store(&mut output);
            results.extend(output.map(i32::from));
        }
        let mut output = [0; 16];
        (a & simd.sixteens(0x8F)).look_up(b).store(&mut output);
        results.extend(output.map(i32::from));

        // Numbers with a fraction
        let numbers: [f32; 8] = one.map(|number| f32::from(number) * 0.37);
        let numbers = simd.load_floats(&numbers);
        let limited = numbers.abs().if_below(simd.floats(1000.0));
        for vector in [simd.to_ints(numbers), simd.to_ints(limited)] {
            let mut output = [0; 8];
            vector.store(&mut output);
            results.extend(output);
            results.push(vector.signs() as i32);
        }
    }

    /// Twice the numbers of places.
    const STEPS: [u8; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 14, 12, 10, 8, 6, 4, 2, 0];
    /// Places in this list. Both bytes of each number have the same.
    const PLACES: [i16; 8] = [0x0303, 0, 0x0505, 0x0F0F, 0x0808, 0x0C0C, 0x0101, 0x0707];

    dispatch! {
        fn with_best(a: &[i16], b: &[i16], results: &mut Vec<i16>) = use_everything;
        fn bytes_with_best(a: &[u8], b: &[u8], results: &mut Vec<i32>) = use_bytes;
        fn block_with_best(a: &[u8], b: &[u8], results: &mut Vec<i32>) = use_block;
        fn small_with_best(a: &[i16; 16], bytes: &[u8; 16], results: &mut Vec<i32>) = use_small;
    }

    #[test]
    fn all_vectors_give_the_same() {
        let numbers = |factor: i32| -> [i16; LANES] {
            let mut numbers = std::array::from_fn(|i| ((i as i32 + 1) * factor) as i16);
            (numbers[3], numbers[4], numbers[5]) = (0, i16::MIN, i16::MAX);
            numbers
        };
        for factors in [(3, -5), (12345, 777), (-31, -31), (4099, 30011)] {
            let (a, mut b) = (numbers(factors.0), numbers(factors.1));
            b.reverse();
            let (mut best, mut portable) = (Vec::new(), Vec::new());
            with_best(&a, &b, &mut best);
            use_everything(Portable, &a, &b, &mut portable);
            assert_eq!(best, portable);

            let bytes = |factor: i32| -> [u8; 36] {
                std::array::from_fn(|i| (((i as i32 + 1) * factor) >> 3) as u8)
            };
            let (few, a, b) = (a, bytes(factors.0), bytes(factors.1));
            let (mut best, mut portable) = (Vec::new(), Vec::new());
            bytes_with_best(&a, &b, &mut best);
            use_bytes(Portable, &a, &b, &mut portable);
            assert_eq!(best, portable);
            assert!(best.iter().any(|&sum| sum > 0));

            let bytes = |factor: i32| -> Vec<u8> {
                (0..256).map(|i| (((i + 1) * factor) >> 2) as u8).collect()
            };
            let (c, d) = (bytes(factors.0), bytes(factors.1));
            let (mut best, mut portable) = (Vec::new(), Vec::new());
            block_with_best(&c, &d, &mut best);
            use_block(Portable, &c, &d, &mut portable);
            assert_eq!(best, portable);

            let (mut best, mut portable) = (Vec::new(), Vec::new());
            small_with_best(&few, first(&a), &mut best);
            use_small(Portable, &few, first(&a), &mut portable);
            assert_eq!(best, portable);
        }
    }
}
