//! The arithmetic decoder, which reads everything inside tiles.

use crate::tables::symbols::{ADAPTATION, PROBABILITY_STEPS};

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

    /// Reads a symbol with `N - 1` possible values.
    ///
    /// The second to last number of `cdf` says how fast the row adapts, and the last one counts
    /// its uses.
    #[inline(always)]
    pub fn symbol<const N: usize>(&mut self, cdf: &mut [u16; N]) -> usize {
        let count = N - 1;
        let value = (self.window >> 48) as u32;
        let scale = self.range >> 8;
        let steps = &PROBABILITY_STEPS[count - 2];
        let mut high = self.range;
        let mut low = 0;
        let mut symbol = count - 1;
        for i in 0..count - 1 {
            let part = ((32768 - u32::from(cdf[i])) >> 7 << 4) + u32::from(steps[i]);
            low = (scale * part) >> 7 << 3;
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

    #[inline(always)]
    pub fn flag(&mut self, cdf: &mut [u16; 3]) -> bool {
        self.symbol(cdf) == 1
    }

    /// Reads a bit whose two values are equally likely.
    #[inline]
    pub fn bit(&mut self) -> bool {
        let half = self.range >> 1;
        let result = ((self.window >> 48) as u32) < half;
        if !result {
            self.window -= u64::from(half) << 48;
        }
        self.window = self.window << 1 | 1;
        self.ahead -= 1;
        if self.ahead < 0 {
            self.refill();
        }
        result
    }

    /// Reads a number of `count` bits.
    pub fn bits(&mut self, count: u32) -> u32 {
        (0..count).fold(0, |value, _| value << 1 | u32::from(self.bit()))
    }

    /// Reads a number below `limit`, where the smaller numbers may take one bit less.
    pub fn below(&mut self, limit: u32) -> u32 {
        if limit <= 1 {
            return 0;
        }
        let width = 32 - limit.leading_zeros();
        let short = (1 << width) - limit;
        let value = self.bits(width - 1);
        if value < short {
            return value;
        }
        (value << 1) - short + self.bits(1)
    }
}

/// Makes the symbol that was just read more likely. The first uses of a row change it the most.
#[inline(always)]
fn adapt<const N: usize>(cdf: &mut [u16; N], symbol: usize) {
    let count = N - 1;
    let uses = cdf[N - 1];
    let stage = usize::from(uses > 15) + usize::from(uses > 31);
    let change = ADAPTATION[usize::from(cdf[N - 2])][stage];
    let rate = (3 + stage as i32 + count.ilog2().min(2) as i32 + i32::from(change)) as u32;
    for (i, part) in cdf[..count - 1].iter_mut().enumerate() {
        if i < symbol {
            *part -= *part >> rate;
        } else {
            *part += (32768 - *part) >> rate;
        }
    }
    cdf[N - 1] = uses + u16::from(uses < 32);
}
