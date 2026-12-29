//! The arithmetic encoder, which writes everything inside tiles, and a count of the bits that
//! symbols take.

use crate::symbol::{adapt, part_size, part_start, Symbols};

/// Writes symbols whose probabilities adapt to the values written so far. `SymbolDecoder` reads
/// them again.
pub(super) struct SymbolEncoder {
    bytes: Vec<u8>,
    /// The smallest number that stands for all symbols so far, without the bits that are in
    /// `bytes`. Its lowest 15 bits are compared with the range. The next symbols can only change
    /// the ones above with a carry.
    low: u64,
    /// How many larger numbers stand for the same symbols.
    range: u32,
    /// How many bits of `low` are above the lowest 15.
    held: u32,
}

/// How many bits of `low` are always there.
const OPEN_BITS: u32 = 15;

impl SymbolEncoder {
    pub fn new() -> Self {
        SymbolEncoder { bytes: Vec::new(), low: 0, range: 1 << 15, held: 0 }
    }

    /// Narrows the range to the part from `low` to `high`, and doubles it until it is large again.
    /// The decoder counts these positions from the end of the range.
    #[inline(always)]
    fn narrow(&mut self, low: u32, high: u32) {
        let range = high - low;
        let shift = range.leading_zeros() - 16;
        self.move_on(self.range - high, shift);
        self.range = range << shift;
    }

    /// Moves the start of the range, and then all bits.
    #[inline(always)]
    fn move_on(&mut self, start: u32, shift: u32) {
        self.low = (self.low + u64::from(start)) << shift;
        self.held += shift;
        if self.held >= 32 {
            self.held -= 32;
            let shift = OPEN_BITS + self.held;
            self.push(self.low >> shift, 4);
            self.low &= (1 << shift) - 1;
        }
    }

    /// Adds a number of `count` bytes. What is too large for them is added to the bytes before.
    fn push(&mut self, value: u64, count: usize) {
        let mut carry = value >> (8 * count);
        for byte in self.bytes.iter_mut().rev() {
            if carry == 0 {
                break;
            }
            carry += u64::from(*byte);
            *byte = carry as u8;
            carry >>= 8;
        }
        self.bytes.extend_from_slice(&value.to_be_bytes()[8 - count..]);
    }

    /// The bytes with all symbols. After the bits that are needed there is a one, and only zeros
    /// follow it.
    pub fn finish(mut self) -> Vec<u8> {
        // The first number in the range that ends like this
        let half = 1 << (OPEN_BITS - 1);
        let bits = (self.low + half - 1) >> OPEN_BITS << 1 | 1;
        let count = self.held + 1;
        self.push(bits << (count.next_multiple_of(8) - count), count.div_ceil(8) as usize);
        self.bytes
    }
}

impl Symbols for SymbolEncoder {
    #[inline(always)]
    fn code<const N: usize>(&mut self, cdf: &mut [u16; N], known: usize) -> usize {
        debug_assert!(known < N - 1, "{known} of {}", N - 1);
        let start = |symbol| part_start(self.range, cdf, symbol);
        let low = if known < N - 2 { start(known) } else { 0 };
        let high = if known > 0 { start(known - 1) } else { self.range };
        self.narrow(low, high);
        adapt(cdf, known);
        known
    }

    #[inline]
    fn code_bit(&mut self, known: bool) -> bool {
        // The range is halved and doubled again. True is the half with the larger numbers.
        self.move_on(if known { self.range >> 1 } else { 0 }, 1);
        known
    }
}

/// Bits are counted in units of this.
const PARTS: u32 = 1 << 10;

/// The size of a symbol by its probability in units of 1/4096, in units of 1 / `PARTS` bits.
static SIZES: [u16; 4097] = {
    let mut sizes = [0; 4097];
    let mut i = 1;
    while i < 4097 {
        sizes[i] = size_of_symbol(i as u32);
        i += 1;
    }
    sizes[0] = sizes[1];
    sizes
};

/// The base 2 logarithm of 4096 / `probability`.
const fn size_of_symbol(probability: u32) -> u16 {
    let log2 = probability.ilog2();
    let mut size = (12 - log2) * PARTS;
    // The rest is a number from 1 to 2. Each time it is squared, its logarithm gets another digit.
    let mut rest = (probability as u64) << (31 - log2);
    let mut digit = PARTS / 2;
    while digit > 0 {
        rest = (rest * rest) >> 31;
        if rest >> 32 > 0 {
            rest >>= 1;
            size -= digit;
        }
        digit /= 2;
    }
    size as u16
}

/// The size of a symbol in units of 1 / `PARTS` bits.
#[inline(always)]
fn size_of<const N: usize>(cdf: &[u16; N], symbol: usize) -> u32 {
    let end = if symbol > 0 { part_size(cdf, symbol - 1) } else { 4096 };
    let start = if symbol < N - 2 { part_size(cdf, symbol) } else { 0 };
    u32::from(SIZES[((end - start) & 0xfff) as usize])
}

/// How many bits a symbol takes.
#[inline(always)]
pub(super) fn bits_of<const N: usize>(cdf: &[u16; N], symbol: usize) -> f32 {
    size_of(cdf, symbol) as f32 * (1.0 / PARTS as f32)
}

/// Counts how many bits symbols take.
#[derive(Default)]
pub(super) struct BitCounter {
    total: u32,
    /// Whether the probabilities adapt to the symbols, as if they were written.
    pub adapts: bool,
}

impl BitCounter {
    pub fn peek(&self) -> f32 {
        self.total as f32 * (1.0 / PARTS as f32)
    }

    /// Starts again, and gives the number of bits so far.
    pub fn take(&mut self) -> f32 {
        std::mem::take(&mut self.total) as f32 * (1.0 / PARTS as f32)
    }
}

impl Symbols for BitCounter {
    #[inline(always)]
    fn code<const N: usize>(&mut self, cdf: &mut [u16; N], known: usize) -> usize {
        debug_assert!(known < N - 1, "{known} of {}", N - 1);
        self.total += size_of(cdf, known);
        if self.adapts {
            adapt(cdf, known);
        }
        known
    }

    #[inline(always)]
    fn code_bit(&mut self, known: bool) -> bool {
        self.total += PARTS;
        known
    }

    #[inline(always)]
    fn code_bits(&mut self, count: u32, known: u32) -> u32 {
        self.total += count * PARTS;
        known & ((1 << count) - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::symbol::SymbolDecoder;

    #[derive(Clone, Copy)]
    enum Step {
        Symbol(usize),
        Flag(bool),
        Bits(u32, u32),
    }

    /// Goes through some symbols, and checks that they are what they should be.
    fn go_through(steps: &[Step], mut row: [u16; 7], mut flags: [u16; 3], s: &mut impl Symbols) {
        for (i, step) in steps.iter().enumerate() {
            match *step {
                Step::Symbol(value) => assert_eq!(s.code(&mut row, value), value, "step {i}"),
                Step::Flag(value) => assert_eq!(s.code_flag(&mut flags, value), value, "step {i}"),
                Step::Bits(value, count) => assert_eq!(s.code_bits(count, value), value),
            }
        }
    }

    /// Writes symbols and reads them again.
    fn check(steps: &[Step], row: [u16; 7]) -> Vec<u8> {
        let flags = [20_000, 0, 0];
        let mut encoder = SymbolEncoder::new();
        go_through(steps, row, flags, &mut encoder);
        let bytes = encoder.finish();
        let mut decoder = SymbolDecoder::new(&bytes, true);
        go_through(steps, row, flags, &mut decoder);
        assert!(!decoder.is_exhausted());

        // The count is about right.
        let mut counter = BitCounter { adapts: true, ..Default::default() };
        go_through(steps, row, flags, &mut counter);
        let (bits, size) = (counter.take(), 8.0 * bytes.len() as f32);
        assert!((bits - size).abs() < 10.0 + 0.02 * size, "{bits} bits are {size}");
        bytes
    }

    #[test]
    fn everything_can_be_read_again() {
        let mut random = Random::new(1);
        for length in (0..60).chain([1000, 20_000]) {
            let steps: Vec<Step> = (0..length)
                .map(|_| match random.below(3) {
                    0 => Step::Symbol(random.below(6)),
                    1 => Step::Flag(random.below(3) == 0),
                    _ => {
                        let count = 1 + random.below(12) as u32;
                        Step::Bits(random.below(1 << count) as u32, count)
                    }
                })
                .collect();
            check(&steps, [7000, 14_000, 24_000, 28_000, 32_000, 0, 0]);
        }
    }

    /// Unlikely symbols move the start of the range as far as possible, which gives long carries.
    #[test]
    fn carries() {
        for (first, second) in [(5, 0), (0, 5), (4, 5), (5, 5), (0, 0)] {
            for length in 1..200 {
                let steps: Vec<Step> = (0..length)
                    .map(|i| Step::Symbol(if i % 7 == 6 { second } else { first }))
                    .collect();
                check(&steps, [100, 200, 300, 400, 500, 0, 0]);
                check(&steps, [32_300, 32_400, 32_500, 32_600, 32_700, 0, 0]);
            }
        }
    }

    /// The bit after the last one that the decoder needs is a one, and only zeros follow.
    #[test]
    fn end_of_the_data() {
        for count in 0..40 {
            for value in [false, true] {
                let steps: Vec<Step> = (0..count).map(|_| Step::Bits(value.into(), 1)).collect();
                let bytes = check(&steps, [0; 7]);
                let last = *bytes.last().unwrap();
                let used = 8 * bytes.len() as u32 - last.trailing_zeros() - 1;
                assert_eq!(used, count);
            }
        }
    }

    #[test]
    fn sizes() {
        assert_eq!([SIZES[4096], SIZES[2048], SIZES[1024], SIZES[1]], [0, 1024, 2048, 12 * 1024]);
        assert!((f32::from(SIZES[3000]) / 1024.0 - (4096f32 / 3000.0).log2()).abs() < 0.002);
    }
}
