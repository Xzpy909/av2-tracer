//! Open bitstream units (OBUs), the packets an AV2 stream is made of.

use crate::bits::leb128;
use crate::error::{DecodeError, Result};

/// What an OBU holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObuKind {
    SequenceHeader,
    TemporalDelimiter,
    MultiFrameHeader,
    /// Tiles of a key frame that all later frames can be decoded from.
    ClosedLoopKey,
    /// Tiles of a key frame that some later frames look behind.
    OpenLoopKey,
    /// Tiles of any other frame.
    TileGroup,
    /// Tiles of a frame after which the video can go on with a different quality.
    Switch,
    /// Shows an earlier frame.
    ExistingFrame,
    /// A frame that is interpolated between two earlier ones.
    InterpolatedFrame,
    /// An earlier frame with a new size.
    Bridge,
    /// Tiles of a frame from which decoding can start if some earlier key frames are there.
    RandomAccess,
    QuantizationMatrix,
    FilmGrain,
    /// What the colors of a video mean.
    ContentInterpretation,
    /// Metadata, padding and kinds that are not defined yet. These are skipped.
    Other,
}

/// The part of a video that an OBU belongs to. Lower layers can be decoded without higher ones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Layer {
    /// The number of the version, if there are several of each picture.
    pub version: u8,
    /// Frames with a higher temporal level can be left out for a lower frame rate.
    pub level: u8,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Obu<'a> {
    pub kind: ObuKind,
    /// Whether the frame comes after the next open key frame, but is shown before it.
    pub is_leading: bool,
    pub layer: Layer,
    /// Which of several videos the OBU belongs to.
    pub stream: u8,
    pub payload: &'a [u8],
}

/// Reads one OBU with its size from the start of `data`, and gives it with the bytes after it.
pub(crate) fn read_obu(data: &[u8]) -> Result<(Obu<'_>, &[u8])> {
    let (size, rest) = leb128(data)?;
    if size > rest.len() {
        return Err(DecodeError::Invalid("an OBU is cut off"));
    }
    let (obu, rest) = rest.split_at(size);
    let (&header, mut payload) =
        obu.split_first().ok_or(DecodeError::Invalid("an OBU header is missing"))?;
    let kind = match header >> 2 & 31 {
        1 => ObuKind::SequenceHeader,
        2 => ObuKind::TemporalDelimiter,
        3 => ObuKind::MultiFrameHeader,
        4 => ObuKind::ClosedLoopKey,
        5 => ObuKind::OpenLoopKey,
        6 | 7 => ObuKind::TileGroup,
        10 => ObuKind::Switch,
        11 | 12 => ObuKind::ExistingFrame,
        13 | 14 => ObuKind::InterpolatedFrame,
        19 => ObuKind::Bridge,
        21 => ObuKind::RandomAccess,
        22 => ObuKind::QuantizationMatrix,
        23 => ObuKind::FilmGrain,
        24 => ObuKind::ContentInterpretation,
        _ => ObuKind::Other,
    };
    let is_leading = matches!(header >> 2 & 31, 6 | 11 | 13);
    let mut layers = 0;
    if header & 0x80 != 0 {
        (layers, payload) = match payload.split_first() {
            Some((&layers, payload)) => (layers, payload),
            None => return Err(DecodeError::Invalid("an OBU header is missing")),
        };
    }
    let layer = Layer { version: layers >> 5, level: header & 3 };
    Ok((Obu { kind, is_leading, layer, stream: layers & 31, payload }, rest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_and_without_layers() {
        let (obu, rest) = read_obu(&[1, 0x08, 0x0a]).unwrap();
        assert_eq!(obu.kind, ObuKind::TemporalDelimiter);
        assert!(obu.payload.is_empty());
        assert_eq!(rest, [0x0a]);

        let (obu, rest) = read_obu(&[5, 0x92, 0b0100_0011, 1, 2, 3]).unwrap();
        assert_eq!(obu.kind, ObuKind::ClosedLoopKey);
        assert_eq!(obu.layer, Layer { version: 2, level: 2 });
        assert_eq!(obu.stream, 3);
        assert_eq!(obu.payload, [1, 2, 3]);
        assert!(rest.is_empty());
    }

    #[test]
    fn damaged() {
        assert!(read_obu(&[]).is_err());
        assert!(read_obu(&[0]).is_err());
        assert!(read_obu(&[1, 0x90]).is_err());
        assert!(read_obu(&[5, 0x10, 1, 2]).is_err());
    }
}
