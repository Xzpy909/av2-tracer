//! The multi-frame header: settings that several frames can refer to.

use super::segmentation::{Segment, SegmentFeatures};
use crate::bits::BitReader;
use crate::error::Result;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MultiFrameHeader {
    pub sequence_id: u32,
    /// Frames refer to it by this number, which is never zero.
    pub id: u32,
    pub size: Option<(usize, usize)>,
    /// Which edges are filtered: vertical and horizontal ones in luma, then in U and in V.
    pub deblocking: Option<[bool; 4]>,
    pub segments: Option<MultiFrameSegments>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MultiFrameSegments {
    /// 8 or 16.
    pub count: usize,
    pub can_change: bool,
    pub segments: SegmentFeatures,
}

impl MultiFrameHeader {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let r = &mut BitReader::new(data);
        let sequence_id = r.variable_length()?;
        let id = r.variable_length()?.saturating_add(1);
        let mut size = None;
        if r.flag()? {
            let width_bits = r.bits(4)? + 1;
            let height_bits = r.bits(4)? + 1;
            let width = r.bits(width_bits)? as usize + 1;
            let height = r.bits(height_bits)? as usize + 1;
            size = Some((width, height));
        }
        let mut deblocking = None;
        if r.flag()? {
            deblocking = Some([r.flag()?, r.flag()?, r.flag()?, r.flag()?]);
        }
        let mut segments = None;
        if r.flag()? {
            let count = if r.flag()? { 16 } else { 8 };
            let can_change = r.flag()?;
            let features = Segment::parse_all(r, count)?;
            segments = Some(MultiFrameSegments { count, can_change, segments: features });
        }
        Ok(MultiFrameHeader { sequence_id, id, size, deblocking, segments })
    }
}
