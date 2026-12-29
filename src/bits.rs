//! Reads the parts of the stream that are not arithmetic coded: headers and sizes.

use crate::error::{DecodeError, Result};

/// Reads bits from the highest to the lowest bit of each byte.
#[derive(Clone)]
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// In bits, from the start of `data`.
    position: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, position: 0 }
    }

    pub fn flag(&mut self) -> Result<bool> {
        let byte = self
            .data
            .get(self.position / 8)
            .ok_or(DecodeError::Invalid("a header ends too early"))?;
        let bit = byte >> (7 - self.position % 8) & 1;
        self.position += 1;
        Ok(bit == 1)
    }

    /// An unsigned number of `count` bits, at most 32.
    pub fn bits(&mut self, count: u32) -> Result<u32> {
        let mut value = 0;
        for _ in 0..count {
            value = value << 1 | u32::from(self.flag()?);
        }
        Ok(value)
    }

    /// Like `bits`, for numbers of at most 8 bits.
    pub fn small(&mut self, count: u32) -> Result<u8> {
        Ok(self.bits(count)? as u8)
    }

    /// A signed number of `count` bits.
    pub fn signed(&mut self, count: u32) -> Result<i32> {
        let value = self.bits(count)? as i32;
        let sign = 1 << (count - 1);
        Ok(if value & sign != 0 { value - 2 * sign } else { value })
    }

    /// A number below `limit`, where the smaller numbers may take one bit less.
    pub fn below(&mut self, limit: u32) -> Result<u32> {
        if limit <= 1 {
            return Ok(0);
        }
        let width = 32 - limit.leading_zeros();
        let short = (1 << width) - limit;
        let value = self.bits(width - 1)?;
        if value < short {
            return Ok(value);
        }
        Ok((value << 1) - short + self.bits(1)?)
    }

    /// A number below `limit`. Those close to `expected` take the fewest bits.
    pub fn near(&mut self, limit: i32, expected: i32, bits: u32) -> Result<i32> {
        let mut start = 0;
        let mut width = bits;
        let distance = loop {
            if limit <= start + (3 << width) {
                break start + self.below((limit - start) as u32)? as i32;
            }
            if !self.flag()? {
                break start + self.bits(width)? as i32;
            }
            // The first two steps have the same size, and then it doubles.
            let is_first = start == 0;
            start += 1 << width;
            width += u32::from(!is_first);
        };
        Ok(undo_distance(distance, limit, expected))
    }

    /// A number whose length is given by the zero bits in front of it.
    pub fn variable_length(&mut self) -> Result<u32> {
        let mut zeros = 0;
        while !self.flag()? {
            zeros += 1;
        }
        if zeros >= 32 {
            return Ok(u32::MAX);
        }
        Ok(self.bits(zeros)? + ((1u64 << zeros) - 1) as u32)
    }

    /// A number with `count` bits after some that count in larger steps (Rice-Golomb coding).
    pub fn rice(&mut self, count: u32) -> Result<u32> {
        let mut steps = 0;
        while self.flag()? {
            steps += 1;
            if steps == 32 {
                return Err(DecodeError::Invalid("a number in a header is too large"));
            }
        }
        Ok((steps << count) + self.bits(count)?)
    }

    /// Like `variable_length`, but positive and negative numbers take turns.
    pub fn signed_variable_length(&mut self) -> Result<i64> {
        let value = i64::from(self.variable_length()?);
        Ok(if value % 2 == 1 { (value + 1) / 2 } else { -value / 2 })
    }

    /// Moves on to the next byte boundary.
    pub fn align(&mut self) {
        self.position = self.position.next_multiple_of(8);
    }

    /// The bytes after the ones read so far.
    pub fn remaining_bytes(&self) -> &'a [u8] {
        &self.data[self.position.div_ceil(8).min(self.data.len())..]
    }
}

/// Finds a number below `limit` from how far it is from the expected one. Steps in both directions
/// take turns while that is possible.
pub(crate) fn undo_distance(distance: i32, limit: i32, expected: i32) -> i32 {
    let undo = |expected| {
        if distance > 2 * expected {
            distance
        } else if distance % 2 == 1 {
            expected - (distance + 1) / 2
        } else {
            expected + distance / 2
        }
    };
    if 2 * expected <= limit {
        undo(expected)
    } else {
        limit - 1 - undo(limit - 1 - expected)
    }
}

/// The other way around: how far a number below `limit` is from the expected one.
pub(crate) fn distance_to(value: i32, limit: i32, expected: i32) -> i32 {
    let distance = |value: i32, expected: i32| match value - expected {
        _ if value > 2 * expected => value,
        difference if difference < 0 => -2 * difference - 1,
        difference => 2 * difference,
    };
    if 2 * expected <= limit {
        distance(value, expected)
    } else {
        distance(limit - 1 - value, limit - 1 - expected)
    }
}

/// Reads a number stored in groups of seven bits. Gives the number and the bytes after it.
pub(crate) fn leb128(data: &[u8]) -> Result<(usize, &[u8])> {
    let mut value = 0u64;
    for (i, &byte) in data.iter().take(8).enumerate() {
        value |= u64::from(byte & 0x7f) << (7 * i);
        if byte & 0x80 == 0 {
            if value > u64::from(u32::MAX) {
                break;
            }
            return Ok((value as usize, &data[i + 1..]));
        }
    }
    Err(DecodeError::Invalid("a size is damaged"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_near_another() {
        let numbers = |limit, expected| {
            (0..limit).map(|i| undo_distance(i, limit, expected)).collect::<Vec<_>>()
        };
        assert_eq!(numbers(8, 2), [2, 1, 3, 0, 4, 5, 6, 7]);
        assert_eq!(numbers(8, 6), [6, 7, 5, 4, 3, 2, 1, 0]);
        for expected in 0..16 {
            let numbers = numbers(16, expected).into_iter();
            assert!(numbers.map(|value| distance_to(value, 16, expected)).eq(0..16));
        }
        // Two steps of 8, and then five or six bits for the rest.
        assert_eq!(BitReader::new(&[0b1100_0110]).near(64, 0, 3), Ok(19));
    }

    #[test]
    fn numbers_below_a_limit() {
        // The five codes for a limit of 5: 00, 01, 10, 110, 111.
        let mut bits = BitReader::new(&[0b0001_1011, 0b0111_0000]);
        let values: Vec<u32> = (0..5).map(|_| bits.below(5).unwrap()).collect();
        assert_eq!(values, [0, 1, 2, 3, 4]);
    }

    #[test]
    fn signed_numbers() {
        let mut bits = BitReader::new(&[0b0111_1000, 0b1111_0000]);
        assert_eq!(bits.signed(4).unwrap(), 7);
        assert_eq!(bits.signed(4).unwrap(), -8);
        assert_eq!(bits.signed(4).unwrap(), -1);
    }

    #[test]
    fn sizes() {
        assert_eq!(leb128(&[0x05, 9]).unwrap(), (5, &[9][..]));
        assert_eq!(leb128(&[0xe5, 0x8e, 0x26]).unwrap(), (624_485, &[][..]));
        assert!(leb128(&[0x80, 0x80]).is_err());
        assert!(leb128(&[0xff, 0xff, 0xff, 0xff, 0x7f]).is_err());
    }

    #[test]
    fn reading_past_the_end_is_an_error() {
        let mut bits = BitReader::new(&[0xff]);
        assert_eq!(bits.bits(8).unwrap(), 0xff);
        assert!(bits.flag().is_err());
        assert!(BitReader::new(&[0]).variable_length().is_err());
    }
}
