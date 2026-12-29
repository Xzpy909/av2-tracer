//! Writes the parts of the stream that are not arithmetic coded: headers and sizes.

use crate::bits::distance_to;
use crate::obu::ObuKind;

/// Writes bits from the highest to the lowest bit of each byte.
#[derive(Default)]
pub(super) struct BitWriter {
    bytes: Vec<u8>,
    /// How many bits of the last byte are not used yet.
    free: u32,
}

impl BitWriter {
    pub fn flag(&mut self, value: bool) {
        if self.free == 0 {
            self.bytes.push(0);
            self.free = 8;
        }
        self.free -= 1;
        if let Some(byte) = self.bytes.last_mut() {
            *byte |= u8::from(value) << self.free;
        }
    }

    /// An unsigned number of `count` bits, at most 32.
    pub fn bits(&mut self, value: u32, count: u32) {
        debug_assert!(count == 32 || value >> count == 0, "{value} needs more than {count} bits");
        for i in (0..count).rev() {
            self.flag(value >> i & 1 == 1);
        }
    }

    /// A signed number of `count` bits.
    pub fn signed(&mut self, value: i32, count: u32) {
        debug_assert!(value >= -1 << (count - 1) && value < 1 << (count - 1));
        self.bits(value as u32 & ((1 << count) - 1), count);
    }

    /// A number below `limit`. The first ones need one bit less.
    pub fn below(&mut self, value: u32, limit: u32) {
        debug_assert!(value < limit);
        let width = 32 - limit.leading_zeros();
        let short = (1 << width) - limit;
        if value < short {
            self.bits(value, width - 1);
        } else {
            self.bits(value + short, width);
        }
    }

    /// A number below `limit`. Those close to `expected` take the fewest bits.
    pub fn near(&mut self, value: i32, limit: i32, expected: i32, bits: u32) {
        let distance = distance_to(value, limit, expected);
        let (mut start, mut width) = (0, bits);
        while limit > start + (3 << width) {
            let is_first = start == 0;
            let is_farther = distance >= start + (1 << width);
            self.flag(is_farther);
            if !is_farther {
                self.bits((distance - start) as u32, width);
                return;
            }
            start += 1 << width;
            width += u32::from(!is_first);
        }
        self.below((distance - start) as u32, (limit - start) as u32);
    }

    /// A number after as many zero bits as it needs.
    pub fn variable_length(&mut self, value: u32) {
        let zeros = (value + 1).ilog2();
        self.bits(0, zeros);
        self.bits(value + 1, zeros + 1);
    }

    /// A number with `count` bits after some that count in larger steps (Rice-Golomb coding).
    pub fn rice(&mut self, value: u32, count: u32) {
        for _ in 0..value >> count {
            self.flag(true);
        }
        self.flag(false);
        self.bits(value & ((1 << count) - 1), count);
    }

    /// The number of bits so far.
    pub fn len(&self) -> usize {
        8 * self.bytes.len() - self.free as usize
    }

    /// Fills up the last byte with zeros.
    pub fn align(&mut self) {
        self.free = 0;
    }

    /// The bytes. The last one is filled up with zeros.
    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }

    /// Ends a unit that has nothing behind its fields: with a one, and zeros after it.
    pub fn finish_with_one(mut self) -> Vec<u8> {
        self.flag(true);
        self.bytes
    }
}

/// Adds a unit of the stream (OBU) with its size and its header.
pub(super) fn write_obu(kind: ObuKind, payload: &[u8], output: &mut Vec<u8>) {
    let number = match kind {
        ObuKind::SequenceHeader => 1,
        ObuKind::TemporalDelimiter => 2,
        ObuKind::ClosedLoopKey => 4,
        ObuKind::TileGroup => 7,
        ObuKind::ExistingFrame => 12,
        ObuKind::ContentInterpretation => 24,
        _ => unreachable!("the encoder does not write {kind:?}"),
    };
    let mut size = payload.len() + 1;
    while size >= 0x80 {
        output.push(size as u8 | 0x80);
        size >>= 7;
    }
    output.push(size as u8);
    output.push(number << 2);
    output.extend_from_slice(payload);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::obu::read_obu;

    #[test]
    fn numbers_can_be_read_again() {
        let mut writer = BitWriter::default();
        writer.bits(5, 3);
        writer.signed(-3, 7);
        writer.flag(true);
        writer.bits(u32::MAX - 1, 32);
        writer.signed(63, 7);
        for value in [0, 1, 2, 6, 7, 30, 1000] {
            writer.variable_length(value);
            writer.rice(value % 40, 2);
        }
        for value in 0..5 {
            writer.below(value, 5);
        }
        for expected in [0, 5, 20, 40, 63] {
            (0..64).for_each(|value| writer.near(value, 64, expected, 3));
        }
        let bytes = writer.finish_with_one();
        let mut reader = BitReader::new(&bytes);
        assert_eq!(reader.bits(3), Ok(5));
        assert_eq!(reader.signed(7), Ok(-3));
        assert_eq!(reader.flag(), Ok(true));
        assert_eq!(reader.bits(32), Ok(u32::MAX - 1));
        assert_eq!(reader.signed(7), Ok(63));
        for value in [0, 1, 2, 6, 7, 30, 1000] {
            assert_eq!(reader.variable_length(), Ok(value));
            assert_eq!(reader.rice(2), Ok(value % 40));
        }
        for value in 0..5 {
            assert_eq!(reader.below(5), Ok(value));
        }
        for expected in [0, 5, 20, 40, 63] {
            (0..64).for_each(|value| assert_eq!(reader.near(64, expected, 3), Ok(value)));
        }
        assert_eq!(reader.flag(), Ok(true));
    }

    #[test]
    fn units_can_be_read_again() {
        for size in [0, 1, 126, 127, 128, 20_000] {
            let payload = vec![7; size];
            let mut data = Vec::new();
            write_obu(ObuKind::ClosedLoopKey, &payload, &mut data);
            write_obu(ObuKind::TemporalDelimiter, &[], &mut data);
            let (obu, rest) = read_obu(&data).unwrap();
            assert_eq!((obu.kind, obu.payload), (ObuKind::ClosedLoopKey, &payload[..]));
            let (obu, rest) = read_obu(rest).unwrap();
            assert_eq!((obu.kind, obu.payload), (ObuKind::TemporalDelimiter, &[][..]));
            assert!(rest.is_empty());
        }
    }
}
