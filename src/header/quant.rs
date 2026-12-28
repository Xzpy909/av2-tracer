//! How coefficients are scaled.

use super::segmentation::{Segmentation, MAX_SEGMENTS};
use super::sequence::{Choice, SequenceHeader};
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Quantization {
    /// The number in the header. The other quantizer indices of the frame start from it.
    pub base_index: usize,
    /// What to add to the index for the first coefficient of each plane, and for the others.
    pub dc_change: [i32; 3],
    pub ac_change: [i32; 3],
    /// The matrices with more exact scales for each segment and plane, if there are some.
    pub matrix_levels: Option<[[u8; 3]; MAX_SEGMENTS]>,
    /// The matrices for transforms of more than eight samples in a direction.
    pub large_matrix_levels: [u8; 3],
    /// Blocks can change the index in steps of this size, as a shift.
    pub block_change_shift: Option<u32>,
    /// The segments without any loss.
    pub lossless: [bool; MAX_SEGMENTS],
    pub all_lossless: bool,
    pub trellis: bool,
    pub parity_hiding: bool,
}

fn read_change(r: &mut BitReader) -> Result<i32> {
    if r.flag()? {
        r.signed(7)
    } else {
        Ok(0)
    }
}

impl Quantization {
    /// Reads the settings for the whole frame.
    /// Interpolated frames only need the index and some of the changes.
    pub fn parse(
        r: &mut BitReader,
        sequence: &SequenceHeader,
        is_interpolated: bool,
    ) -> Result<Self> {
        let tools = &sequence.transform;
        let bits = if sequence.info.bit_depth == 8 { 8 } else { 9 };
        let base_index = r.bits(bits)? as usize;
        if base_index > max_index(sequence.info.bit_depth) {
            return Err(DecodeError::Invalid("a quantizer index is too large"));
        }
        let frame_uv_dc = tools.frame_uv_dc && !is_interpolated;
        let mut dc = [0; 3];
        let mut ac = [0; 3];
        if tools.frame_y_dc && !is_interpolated {
            dc[0] = read_change(r)?;
        }
        if sequence.info.layout.planes() > 1 && (tools.frame_uv_ac || frame_uv_dc) {
            let different = tools.separate_uv_delta && r.flag()?;
            for plane in 1..if different { 3 } else { 2 } {
                if frame_uv_dc {
                    dc[plane] = read_change(r)?;
                }
                if tools.frame_uv_ac {
                    ac[plane] = read_change(r)?;
                }
                if tools.equal_ac_dc {
                    dc[plane] = ac[plane];
                }
            }
            if !different {
                (dc[2], ac[2]) = (dc[1], ac[1]);
            }
        }
        let base_dc = [tools.base_y_dc, tools.base_uv_dc, tools.base_uv_dc];
        let base_ac = [0, tools.base_uv_ac, tools.base_uv_ac];
        Ok(Quantization {
            base_index,
            dc_change: std::array::from_fn(|plane| dc[plane] + base_dc[plane]),
            ac_change: std::array::from_fn(|plane| ac[plane] + base_ac[plane]),
            ..Default::default()
        })
    }

    /// The settings for a frame that is made from two others, given by their quantizer indices
    /// and the changes for the color planes.
    pub fn between(first: (usize, [i32; 2]), second: (usize, [i32; 2])) -> Self {
        let mut ac_change = [0; 3];
        for plane in 0..2 {
            ac_change[plane + 1] = (first.1[plane] + second.1[plane] + 1) >> 1;
        }
        let base_index = (first.0 + second.0).div_ceil(2);
        Quantization { base_index, ac_change, ..Default::default() }
    }

    /// What to add to the index for the color planes. Later frames can use this.
    pub fn chroma_change(&self) -> [i32; 2] {
        [self.ac_change[1], self.ac_change[2]]
    }

    /// Reads the settings that depend on segments.
    pub fn parse_segments(
        &mut self,
        r: &mut BitReader,
        sequence: &SequenceHeader,
        segmentation: &Segmentation,
    ) -> Result<()> {
        let has_chroma = sequence.info.layout.planes() > 1;
        let mut matrices = Vec::new();
        if r.flag()? {
            let count = if segmentation.enabled { r.bits(2)? + 1 } else { 1 };
            for _ in 0..count {
                let y = r.small(4)?;
                let (mut u, mut v) = (y, y);
                if has_chroma && !r.flag()? {
                    u = r.small(4)?;
                    v = if sequence.transform.separate_uv_delta { r.small(4)? } else { u };
                }
                matrices.push([y, u, v]);
            }
        }
        if self.base_index > 0 && r.flag()? {
            self.block_change_shift = Some(r.bits(2)?);
        }

        let no_changes = self.dc_change.iter().chain(&self.ac_change).all(|&change| change <= 0);
        let mut levels = [[MATRIX_NONE; 3]; MAX_SEGMENTS];
        self.all_lossless = true;
        for (i, level) in levels.iter_mut().enumerate().take(sequence.max_segments) {
            let index = self.segment_index(self.base_index, sequence, segmentation, i as u8);
            self.lossless[i] = index == 0 && self.block_change_shift.is_none() && no_changes;
            self.all_lossless &= self.lossless[i];
            if !matrices.is_empty() && !self.lossless[i] {
                let bits = matrices.len().next_power_of_two().ilog2();
                let choice = r.bits(bits)? as usize;
                *level = matrices[choice.min(matrices.len() - 1)];
            }
        }
        self.large_matrix_levels = matrices.first().copied().unwrap_or_default();
        self.matrix_levels = (!matrices.is_empty()).then_some(levels);
        if !self.all_lossless {
            let tools = &sequence.transform;
            self.trellis = match tools.trellis {
                Choice::PerFrame => r.flag()?,
                choice => choice == Choice::On,
            };
            self.parity_hiding = tools.parity_hiding && !self.trellis && r.flag()?;
        }
        Ok(())
    }

    /// The quantizer index of a segment, given the one of the frame or block.
    pub fn segment_index(
        &self,
        index: usize,
        sequence: &SequenceHeader,
        segmentation: &Segmentation,
        segment: u8,
    ) -> usize {
        let change = segmentation.segments[usize::from(segment)].quantizer_change;
        let Some(change) = change.filter(|_| segmentation.enabled) else { return index };
        (index as i32 + change).clamp(0, max_index(sequence.info.bit_depth) as i32) as usize
    }
}

/// The level that stands for no matrix.
pub(crate) const MATRIX_NONE: u8 = 15;

/// The largest quantizer index.
pub(crate) fn max_index(bit_depth: u8) -> usize {
    if bit_depth == 8 {
        255
    } else {
        303
    }
}
