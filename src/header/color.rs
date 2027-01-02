//! What the samples of a video mean as colors.

use crate::bits::BitReader;
use crate::error::Result;

/// Where the samples of the color planes lie, if these planes are smaller than the luma plane.
///
/// Each color sample belongs to two or four luma samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChromaPosition {
    /// The video does not say it.
    #[default]
    Unknown,
    /// At the left, in the middle between top and bottom.
    Left,
    /// In the middle of the luma samples.
    Center,
    /// In the same place as the first luma sample.
    TopLeft,
    /// At the top, in the middle between left and right.
    Top,
    /// In the same place as the luma sample at the bottom left.
    BottomLeft,
    /// At the bottom, in the middle between left and right.
    Bottom,
}

/// How to turn the samples into colors.
///
/// The three numbers have the meaning defined by ITU-T H.273, where 2 means that it is not known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorInfo {
    /// The color primaries, for example 1 for BT.709 and 9 for BT.2020.
    pub primaries: u8,
    /// The transfer characteristics, for example 1 for BT.709 and 16 for PQ.
    pub transfer: u8,
    /// The matrix coefficients, for example 1 for BT.709, 9 for BT.2020 and 0 for RGB.
    pub matrix: u8,
    /// Whether samples use the full range of values, instead of 16 to 235 (for 8 bits).
    pub full_range: bool,
    /// Where the color samples lie.
    pub chroma_position: ChromaPosition,
}

impl ColorInfo {
    /// The usual colors for images: sRGB, and the matrix of BT.601 with the full range of values.
    pub const SRGB: ColorInfo = ColorInfo {
        primaries: 1,
        transfer: 13,
        matrix: 6,
        full_range: true,
        chroma_position: ChromaPosition::Unknown,
    };

    /// Usual colors for HDR images: BT.2020 with PQ, and the full range of values.
    pub const HDR: ColorInfo = ColorInfo { primaries: 9, transfer: 16, matrix: 9, ..Self::SRGB };

    /// The matrix coefficients for luma and differences that lose nothing (YCgCo-Re). All samples
    /// have two bits more than red, green and blue.
    pub(crate) const EXACT_DIFFERENCES: u8 = 16;

    /// Whether the transfer function is that of HDR: PQ or HLG.
    pub(crate) fn is_hdr(&self) -> bool {
        matches!(self.transfer, PQ | HLG)
    }
}

/// Numbers of transfer functions.
pub(crate) const PQ: u8 = 16;
pub(crate) const HLG: u8 = 18;

impl Default for ColorInfo {
    /// Nothing is known about the colors, and the samples do not use the full range.
    fn default() -> Self {
        ColorInfo {
            primaries: 2,
            transfer: 2,
            matrix: 2,
            full_range: false,
            chroma_position: ChromaPosition::Unknown,
        }
    }
}

impl ColorInfo {
    /// Reads a content interpretation OBU. What it says about anything else is skipped.
    pub(crate) fn parse(data: &[u8]) -> Result<Self> {
        let r = &mut BitReader::new(data);
        let mut color = ColorInfo::default();
        r.bits(2)?; // Whether the frames are interlaced
        let (has_colors, has_position) = (r.flag()?, r.flag()?);
        r.bits(4)?;
        if has_colors {
            let (primaries, transfer, matrix) = match r.rice(2)? {
                0 => (r.small(8)?, r.small(8)?, r.small(8)?),
                1 => (1, 1, 1),
                2 => (9, 16, 9),
                3 => (9, 18, 9),
                4 => (1, 13, 0),
                5 => (1, 13, 5),
                _ => (2, 2, 2),
            };
            color = ColorInfo { primaries, transfer, matrix, ..color };
            color.full_range = r.flag()?;
        }
        if has_position {
            color.chroma_position = match r.variable_length()? {
                0 => ChromaPosition::Left,
                1 => ChromaPosition::Center,
                2 => ChromaPosition::TopLeft,
                3 => ChromaPosition::Top,
                4 => ChromaPosition::BottomLeft,
                5 => ChromaPosition::Bottom,
                _ => ChromaPosition::Unknown,
            };
        }
        Ok(color)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_descriptions() {
        // Three numbers, the full range, and no position
        let own = ColorInfo::parse(&[0b0010_0000, 0, 0b1100_0010, 0, 0b1101_0000]);
        let expected = ColorInfo { primaries: 6, transfer: 16, matrix: 6, ..Default::default() };
        assert_eq!(own, Ok(ColorInfo { full_range: true, ..expected }));
        // A number for all three (sYCC), and the position at the top left
        let known = ColorInfo::parse(&[0b0011_0000, 0b1001_1011]).unwrap();
        assert_eq!((known.primaries, known.transfer, known.matrix), (1, 13, 5));
        assert_eq!((known.full_range, known.chroma_position), (true, ChromaPosition::TopLeft));
        // Nothing at all
        assert_eq!(ColorInfo::parse(&[0]), Ok(ColorInfo::default()));
        assert!(ColorInfo::parse(&[0b0010_0000]).is_err());
    }
}
