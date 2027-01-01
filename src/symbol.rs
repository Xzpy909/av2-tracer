//! The symbols that everything inside tiles is made of, and the arithmetic decoder for them.

use crate::tables::symbols::{ADAPTATION, PROBABILITY_STEPS};

/// Where the symbols of a tile come from, or where they go.
///
/// The decoder and the encoder go through the blocks of a tile with the same code. The decoder
/// reads every symbol. The encoder has decided about it before: it gets the `known` value, and
/// gives it back.
pub(crate) trait Symbols {
    /// A symbol with `N - 1` possible values.
    ///
    /// The second to last number of `cdf` says how fast the row adapts, and the last one counts
    /// its uses.
    fn code<const N: usize>(&mut self, cdf: &mut [u16; N], known: usize) -> usize;

    /// A bit whose two values are equally likely.
    fn code_bit(&mut self, known: bool) -> bool;

    #[inline(always)]
    fn code_flag(&mut self, cdf: &mut [u16; 3], known: bool) -> bool {
        self.code(cdf, usize::from(known)) == 1
    }

    /// Like `code`, if the last value stands for everything above it too.
    #[inline(always)]
    fn code_up_to<const N: usize>(&mut self, cdf: &mut [u16; N], known: usize) -> usize {
        self.code(cdf, known.min(N - 2))
    }

    /// A number of `count` bits.
    fn code_bits(&mut self, count: u32, known: u32) -> u32 {
        (0..count)
            .rev()
            .fold(0, |value, i| value << 1 | u32::from(self.code_bit(known >> i & 1 == 1)))
    }

    /// A number below `limit`, where the smaller numbers may take one bit less.
    fn code_below(&mut self, limit: u32, known: u32) -> u32 {
        if limit <= 1 {
            return 0;
        }
        let width = 32 - limit.leading_zeros();
        let short = (1 << width) - limit;
        // The numbers from here on have another bit.
        let long = known + short;
        let value = self.code_bits(width - 1, if known < short { known } else { long >> 1 });
        if value < short {
            return value;
        }
        (value << 1) - short + self.code_bits(1, long & 1)
    }

    // The encoder does not decide about these. For it, all of them are zero.

    #[inline(always)]
    fn symbol<const N: usize>(&mut self, cdf: &mut [u16; N]) -> usize {
        self.code(cdf, 0)
    }

    #[inline(always)]
    fn flag(&mut self, cdf: &mut [u16; 3]) -> bool {
        self.code_flag(cdf, false)
    }

    #[inline]
    fn bit(&mut self) -> bool {
        self.code_bit(false)
    }

    fn bits(&mut self, count: u32) -> u32 {
        self.code_bits(count, 0)
    }
}

/// Reads symbols whose probabilities adapt to the values read so far.
pub(crate) struct SymbolDecoder<'a> {
    data: &'a [u8],
    position: usize,
    /// The upper 16 bits are the value that is compared with parts of the range. The bits below
    /// have been read ahead.
    window: u64,
    range: u32,
    /// How many bits have been read ahead, or a negative number if there are too few.
    ahead: i32,
    /// How many bytes behind the end of the data were read.
    missing: i32,
    adapt: bool,
}

/// Below the 16 bits in use, the window has room for this many bits minus the last byte.
const REFILL_SHIFT: i32 = 40;

impl<'a> SymbolDecoder<'a> {
    pub fn new(data: &'a [u8], adapt: bool) -> Self {
        let mut decoder = SymbolDecoder {
            data,
            position: 0,
            window: u64::MAX >> 1,
            range: 1 << 15,
            ahead: -15,
            missing: 0,
            adapt,
        };
        decoder.refill();
        decoder
    }

    /// Whether symbols were read after the end of the data.
    pub fn is_exhausted(&self) -> bool {
        self.ahead - 8 * self.missing < -14
    }

    /// Fills the window. Behind the end of the data, zeros follow.
    #[inline]
    fn refill(&mut self) {
        let mut shift = REFILL_SHIFT - self.ahead;
        if let Some(&bytes) = self.data.get(self.position..).and_then(|data| data.first_chunk()) {
            // As many bytes as there is room for, at once
            let count = shift / 8 + 1;
            let bytes = u64::from_be_bytes(bytes) >> (64 - 8 * count);
            self.window ^= bytes << (shift - 8 * (count - 1));
            self.position += count as usize;
            self.ahead += 8 * count;
            return;
        }
        while shift >= 0 {
            // The window holds the complement of the data, and new bits start out as ones.
            if let Some(&byte) = self.data.get(self.position) {
                self.window ^= u64::from(byte) << shift;
                self.position += 1;
            } else {
                self.missing += 1;
            }
            shift -= 8;
            self.ahead += 8;
        }
    }

    /// A symbol with four possible values. Nobody can guess most of them, so this has no jumps that
    /// depend on them. Only very likely first values are faster with one.
    #[inline(always)]
    fn code_four(&mut self, cdf: &mut [u16; 5]) -> usize {
        /// The first value is likely if its probability is at least this, divided by 32768.
        const LIKELY: u16 = 28000;
        let value = (self.window >> 48) as u32;
        let first = part_start(self.range, cdf, 0);
        if cdf[0] >= LIKELY && value >= first {
            self.narrow(first, self.range);
            if self.adapt {
                adapt(cdf, 0);
            }
            return 0;
        }
        let (second, third) = (part_start(self.range, cdf, 1), part_start(self.range, cdf, 2));
        let (is_first, is_second, is_third) = (value >= first, value >= second, value >= third);
        let low = select(is_third, third, 0);
        let low = select(is_first, first, select(is_second, second, low));
        let high = select(is_second, first, select(is_third, second, third));
        self.narrow(low, select(is_first, self.range, high));
        let symbol = 3 - usize::from(is_first) - usize::from(is_second) - usize::from(is_third);
        if self.adapt {
            adapt(cdf, symbol);
        }
        symbol
    }

    /// Narrows the range to the part from `low` to `high`, and doubles it until it is large again.
    #[inline(always)]
    fn narrow(&mut self, low: u32, high: u32) {
        let range = high - low;
        let window = self.window - (u64::from(low) << 48);
        let shift = range.leading_zeros() - 16;
        self.range = range << shift;
        self.window = window << shift | ((1 << shift) - 1);
        self.ahead -= shift as i32;
        if self.ahead < 0 {
            self.refill();
        }
    }
}

impl Symbols for SymbolDecoder<'_> {
    #[inline(always)]
    fn code<const N: usize>(&mut self, cdf: &mut [u16; N], _: usize) -> usize {
        // Most symbols have four values.
        if let Ok(cdf) = <&mut [u16; 5]>::try_from(&mut cdf[..]) {
            return self.code_four(cdf);
        }
        let count = N - 1;
        let value = (self.window >> 48) as u32;
        let mut high = self.range;
        let mut low = 0;
        let mut symbol = count - 1;
        for i in 0..count - 1 {
            low = part_start(self.range, cdf, i);
            if value >= low {
                symbol = i;
                break;
            }
            high = low;
            low = 0;
        }
        self.narrow(low, high);
        if self.adapt {
            adapt(cdf, symbol);
        }
        symbol
    }

    #[inline]
    fn code_bit(&mut self, _: bool) -> bool {
        let half = self.range >> 1;
        let result = ((self.window >> 48) as u32) < half;
        self.window -= u64::from(select(result, 0, half)) << 48;
        self.window = self.window << 1 | 1;
        self.ahead -= 1;
        if self.ahead < 0 {
            self.refill();
        }
        result
    }
}

/// Where the part of the range for a symbol starts, except for the last symbol, which starts at
/// zero. Each part ends where the one before starts, and the first one at the end of the range.
#[inline(always)]
pub(crate) fn part_start<const N: usize>(range: u32, cdf: &[u16; N], symbol: usize) -> u32 {
    ((range >> 8) * part_size(cdf, symbol)) >> 7 << 3
}

/// How likely all symbols after this one are together, in units of 1/4096.
#[inline(always)]
pub(crate) fn part_size<const N: usize>(cdf: &[u16; N], symbol: usize) -> u32 {
    let steps = &PROBABILITY_STEPS[N - 3];
    ((32768 - u32::from(cdf[symbol])) >> 7 << 4) + u32::from(steps[symbol])
}

/// One of two numbers, without a jump.
#[inline(always)]
fn select(is_first: bool, first: u32, second: u32) -> u32 {
    second ^ ((first ^ second) & u32::from(is_first).wrapping_neg())
}

/// What to add to the rate of a row, see [`ADAPTATION`]. Each row of four is for the same index.
static RATES: [u8; 4 * 128] = {
    let mut rates = [0; 4 * 128];
    let mut i = 0;
    while i < 3 * ADAPTATION.len() {
        let (row, stage) = (i / 3, i % 3);
        // The rate itself is at least three.
        rates[4 * row + stage] = (3 + stage as i8 + ADAPTATION[row][stage]) as u8;
        i += 1;
    }
    rates
};

/// Makes the last symbol more likely. The first uses of a row change it the most.
#[inline(always)]
pub(crate) fn adapt<const N: usize>(cdf: &mut [u16; N], symbol: usize) {
    let count = N - 1;
    let uses = cdf[N - 1];
    let stage = usize::from(uses >> 4);
    let rate =
        u32::from(RATES[usize::from(cdf[N - 2]) % 128 * 4 + stage % 4]) + count.ilog2().min(2);
    if count <= 4 {
        adapt_few(cdf, symbol, rate);
    } else {
        for (i, part) in cdf[..count - 1].iter_mut().enumerate() {
            if i < symbol {
                *part -= *part >> rate;
            } else {
                *part += (32768 - *part) >> rate;
            }
        }
    }
    cdf[N - 1] = uses + u16::from(uses < 32);
}

/// Changes up to three numbers of a row. They are in one number with 64 bits, which changes all of
/// them at once.
#[inline(always)]
fn adapt_few<const N: usize>(cdf: &mut [u16; N], symbol: usize, rate: u32) {
    const EACH: u64 = 1 | 1 << 16 | 1 << 32;
    let mut all = 0;
    for (i, &part) in cdf[..N - 2].iter().enumerate() {
        all |= u64::from(part) << (16 * i);
    }
    // Without the bits that come from the number above
    let kept = u64::from(u16::MAX >> rate) * EACH;
    let smaller = all >> rate & kept;
    let larger = ((EACH << 15) - all) >> rate & kept;
    let before = (1 << (16 * symbol)) - 1;
    let all = all + larger - ((smaller + larger) & before);
    for (i, part) in cdf[..N - 2].iter_mut().enumerate() {
        *part = (all >> (16 * i)) as u16;
    }
}
