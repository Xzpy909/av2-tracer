//! How AV2 is stored in AVIF files.
//!
//! The AVIF specification is only about AV1 so far, so this may still change. All that depends on it
//! is here:
//!
//! - libavif has experimental support for AV2. Its files are like those with AV1, but `av02` and
//!   `av2C` replace `av01` and `av1C`. The configuration keeps the fields that it has for AV1.
//! - A draft of AOMedia for videos in MP4 files (AV2-ISOBMFF, as of December 2026) has the same names,
//!   but another configuration, which is a list of OBUs.
//!
//! The first bits of the configuration tell the two apart.

use super::boxes::{Kind, Reader};
use crate::error::{DecodeError, Result};
use crate::frame::Frame;
use crate::header::{ChromaLayout, ChromaPosition, ColorInfo, StreamInfo};
use crate::obu::{read_obu, ObuKind};

/// The type of an item that is an image.
pub(super) const IMAGE: Kind = *b"av02";

/// libavif writes this number into the first box of files with AV2. With AV1 it is zero.
pub(super) const FORMAT_VERSION: u32 = 2;

/// Whether frames with this type of description are AV2. The second one is for videos whose
/// headers can change.
pub(super) fn is_video(kind: &Kind) -> bool {
    kind == &IMAGE || kind == b"au02"
}

/// What the `av2C` box says about AV2 data.
#[derive(Clone, Copy, Debug)]
pub(super) struct Av2Config<'a> {
    /// Headers that belong in front of the data, if they are not in there.
    pub obus: &'a [u8],
}

impl<'a> Av2Config<'a> {
    pub fn parse(mut r: Reader<'a>) -> Result<Self> {
        let first = r.u8()?;
        if first == 0x81 {
            // Fields for AV1. What they say is also in the headers.
            r.bytes(3)?;
            return Ok(Av2Config { obus: r.rest() });
        }
        if first >> 4 != 0 {
            return Err(DecodeError::Unsupported("the version of the AV2 configuration"));
        }
        let count = usize::from(r.u8()?) + 1;
        let obus = r.rest();
        let mut rest = obus;
        for _ in 0..count {
            (_, rest) = read_obu(rest)?;
        }
        Ok(Av2Config { obus: &obus[..obus.len() - rest.len()] })
    }
}

/// The content of the `av2C` box for an image, with the same fields as for AV1.
pub(super) fn config(info: &StreamInfo, color: &ColorInfo) -> [u8; 4] {
    let is_monochrome = info.layout == ChromaLayout::Monochrome;
    let (shift_x, shift_y) = if is_monochrome { (1, 1) } else { info.layout.shifts() };
    let position = match color.chroma_position {
        ChromaPosition::Left => 1,
        ChromaPosition::TopLeft => 2,
        _ => 0,
    };
    let format = u8::from(info.high_tier) << 7
        | u8::from(info.bit_depth > 8) << 6
        | u8::from(is_monochrome) << 4
        | (shift_x as u8) << 3
        | (shift_y as u8) << 2
        | position;
    [0x81, info.profile << 5 | info.level, format, 0]
}

/// Whether the data can be decoded without the headers from another place.
pub(super) fn has_sequence_header(mut data: &[u8]) -> bool {
    while let Ok((obu, rest)) = read_obu(data) {
        if obu.kind == ObuKind::SequenceHeader {
            return true;
        }
        data = rest;
    }
    false
}

/// Which of the layers to show.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LayerChoice {
    /// The version of the picture. Without a choice, it is the best one.
    version: Option<u8>,
    /// Which one of several videos. Without a choice, it is the first one.
    stream: Option<u8>,
}

impl LayerChoice {
    /// Reads the number of a layer. Its parts are as in the draft for videos, and simple numbers mean
    /// the same in files of libavif.
    pub fn new(number: u16) -> Self {
        let [stream, version] = number.to_be_bytes();
        LayerChoice {
            version: (version != 255).then_some(version),
            stream: Some(stream & 31).filter(|&stream| stream != 31),
        }
    }

    /// Finds the frame to show among those of an image.
    pub fn find(self, frames: Vec<Frame>) -> Option<Frame> {
        let first = frames.iter().map(Frame::stream).min()?;
        let stream = self.stream.unwrap_or(first);
        let is_wanted = |frame: &Frame| {
            frame.stream() == stream
                && self.version.map_or(true, |version| frame.layer() == version)
        };
        frames.into_iter().rev().find(is_wanted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configurations() {
        let parse = |bytes: &'static [u8]| Av2Config::parse(Reader::new(bytes));
        let obus = |bytes| parse(bytes).unwrap().obus;
        // The fields of AV1, without and with headers
        assert_eq!(obus(&[0x81, 0, 0x0c, 0]), []);
        assert_eq!(obus(&[0x81, 0, 0x0c, 0, 1, 0x08]), [1, 0x08]);
        // A list of two OBUs
        assert_eq!(obus(&[0, 1, 2, 0x04, 7, 1, 0x08, 99]), [2, 0x04, 7, 1, 0x08]);
        for wrong in [&[][..], &[0x81, 0], &[0x82, 0, 0, 0], &[0x10, 0, 1, 8], &[0, 1, 1, 8]] {
            assert!(parse(wrong).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn layers() {
        let choice = |version, stream| LayerChoice { version, stream };
        assert_eq!(LayerChoice::new(0xffff), LayerChoice::default());
        assert_eq!(LayerChoice::new(2), choice(Some(2), Some(0)));
        assert_eq!(LayerChoice::new(0x03ff), choice(None, Some(3)));
    }
}
