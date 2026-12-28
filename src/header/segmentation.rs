//! Segments: groups of blocks with their own settings.

use crate::bits::BitReader;
use crate::error::Result;

pub(crate) const MAX_SEGMENTS: usize = 16;

/// The largest change of the quantizer index.
const MAX_QUANTIZER_CHANGE: i32 = 351;

/// The settings that differ from the rest of the frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Segment {
    pub quantizer_change: Option<i32>,
    /// Blocks have no coefficients.
    pub skip: bool,
    /// Blocks of inter frames use the motion of the whole frame.
    pub global_motion: bool,
}

pub(crate) type SegmentFeatures = [Segment; MAX_SEGMENTS];

impl Segment {
    pub fn parse_all(r: &mut BitReader, count: usize) -> Result<SegmentFeatures> {
        let mut segments = SegmentFeatures::default();
        for segment in &mut segments[..count] {
            if r.flag()? {
                let change = r.signed(10)?;
                let change = change.clamp(-MAX_QUANTIZER_CHANGE, MAX_QUANTIZER_CHANGE);
                segment.quantizer_change = Some(change);
            }
            segment.skip = r.flag()?;
            segment.global_motion = r.flag()?;
        }
        Ok(segments)
    }
}

/// How the blocks of a frame are divided into segments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Segmentation {
    pub enabled: bool,
    pub segments: SegmentFeatures,
    /// Whether the blocks say to which segment they belong. Otherwise they belong to the same
    /// ones as in an earlier frame.
    pub updates: bool,
    /// Whether blocks can say that they belong to the same segment as in the earlier frame.
    pub temporal: bool,
    /// The segment of a block comes before its skip flag.
    pub before_skip: bool,
    pub last_active: usize,
}

impl Segmentation {
    /// Whether blocks belong to the same segments as in an earlier frame.
    pub fn keeps_map(&self) -> bool {
        self.enabled && !self.updates
    }

    /// `known` are the segments of an earlier header, if there are some. `has_map` says if there
    /// is an earlier frame with segments, and `can_predict` if blocks can refer to it.
    pub fn parse(
        r: &mut BitReader,
        known: Option<&SegmentFeatures>,
        can_change: bool,
        count: usize,
        has_map: bool,
        can_predict: bool,
    ) -> Result<Self> {
        if !r.flag()? {
            return Ok(Segmentation::default());
        }
        let segments = match known {
            Some(segments) if !can_change || r.flag()? => *segments,
            _ => Segment::parse_all(r, count)?,
        };
        let updates = !has_map || r.flag()?;
        let temporal = has_map && updates && can_predict && r.flag()?;
        let mut before_skip = false;
        let mut last_active = 0;
        for (i, segment) in segments[..count].iter().enumerate() {
            if segment.skip || segment.global_motion {
                before_skip = true;
                last_active = i;
            }
            if segment.quantizer_change.is_some() {
                last_active = i;
            }
        }
        Ok(Segmentation { enabled: true, segments, updates, temporal, before_skip, last_active })
    }
}
