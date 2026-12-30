//! What the tiles of a frame have in common, what comes from earlier frames, and what is left for
//! later ones.

use super::Decoded;
use crate::block::BlockInfo;
use crate::cdf::Cdfs;
use crate::frame::Picture;
use crate::grid::Grid;
use crate::header::{ColorInfo, FrameHeader, Reference, SequenceHeader, Slot, StoredFrame};
use crate::matrices::OwnMatrices;
use crate::motion::MotionField;
use crate::obu::Layer;
use crate::predict::Scale;
use std::sync::Arc;

/// What all tiles of a frame have in common.
pub(crate) struct FrameContext<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    /// The probabilities for the start of each tile.
    pub cdfs: &'a Cdfs,
    /// The quantization matrices of the video.
    pub own_matrices: &'a OwnMatrices,
    /// The references, in the order of the header.
    pub references: &'a [Slot],
    /// How large the references are compared to the frame.
    pub scales: Vec<Scale>,
    pub motion_field: &'a MotionField,
    /// The segments of an earlier frame, if they are known.
    pub known_segments: Option<&'a Grid<u8>>,
    pub place: Place,
}

/// Where the rows of `Decoded` are in the whole frame, in units of four luma samples. Decoders have
/// all of them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Place {
    pub first_row: usize,
    /// The number of rows of the whole frame.
    pub rows: usize,
}

impl<'a> FrameContext<'a> {
    /// The context for all tiles of a whole frame, given its references with their motion, and the
    /// probabilities at the start.
    pub fn new(
        sequence: &'a SequenceHeader,
        header: &'a FrameHeader,
        (references, motion_field): (&'a [Slot], &'a MotionField),
        (cdfs, own_matrices): (&'a Cdfs, &'a OwnMatrices),
        blocks: &Grid<BlockInfo>,
    ) -> Self {
        let size = (header.size.width, header.size.height);
        let scale = |slot: &Slot| {
            let known = slot.frame.size();
            Scale::new((known.width, known.height), size)
        };
        FrameContext {
            sequence,
            header,
            cdfs,
            own_matrices,
            references,
            scales: references.iter().map(scale).collect(),
            motion_field,
            known_segments: known_segments(header, references, blocks),
            place: Place { first_row: 0, rows: header.size.rows },
        }
    }
}

/// The probabilities for the start of the tiles of a frame.
pub(crate) fn start_cdfs(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    references: &[Slot],
) -> Cdfs {
    let origins = header.inter.as_ref().map(|inter| inter.origins).unwrap_or_default();
    let known = |index: Option<usize>| Some(&references.get(index?)?.frame.cdfs);
    match known(origins.cdfs) {
        Some(cdfs) => {
            let mut cdfs = cdfs.clone();
            if let Some(other) = known(origins.blended_cdfs) {
                cdfs.blend(other);
            }
            cdfs
        }
        None => Cdfs::new(header.quantization.base_index, sequence.transform.reduced_partitions),
    }
}

/// The segments of the earlier frame that a frame refers to, if it has the same size.
fn known_segments<'a>(
    header: &FrameHeader,
    references: &'a [Slot],
    blocks: &Grid<BlockInfo>,
) -> Option<&'a Grid<u8>> {
    let origin = header.inter.as_ref()?.origins.segments?;
    let segments = &references.get(origin)?.frame.segments;
    segments.is_like(blocks).then_some(segments)
}

/// Whether later frames can go on with the probabilities at the end of a tile.
pub(crate) fn keeps_cdfs(header: &FrameHeader, tile: usize) -> bool {
    match header.tiles.kept {
        Some(kept) => tile == kept,
        None => tile < 8,
    }
}

impl StoredFrame {
    /// Puts together what later frames can use from a frame that went through all filters. `ends`
    /// are the probabilities at the end of those tiles that `keeps_cdfs` is true for, and `start`
    /// those that they all had at the start. `decoded` is left without its samples.
    pub fn new(
        sequence: &SequenceHeader,
        header: &FrameHeader,
        references: &[Slot],
        (layer, color): (Layer, ColorInfo),
        (start, ends): (Cdfs, &[Cdfs]),
        decoded: &mut Decoded,
    ) -> Self {
        let mut cdfs = start;
        if let Some(end) = Cdfs::average(ends) {
            cdfs = end;
            cdfs.forget_some_uses();
        }
        let quantization = &header.quantization;
        // Blocks without a segment of their own are in the same one as before.
        let known = known_segments(header, references, &decoded.blocks);
        let segments = match known.filter(|_| header.segmentation.keeps_map()) {
            Some(known) => known.clone(),
            None => decoded.blocks.map(|block| block.segment),
        };
        let picture = Picture {
            size: header.size,
            bit_depth: sequence.info.bit_depth,
            layout: sequence.info.layout,
            color,
            planes: std::mem::take(&mut decoded.planes),
        };
        let inter = header.inter.as_ref();
        let orders =
            |references: &[Reference]| references.iter().map(|other| other.order).collect();
        StoredFrame {
            picture: Arc::new(picture),
            kind: header.kind,
            layer,
            long_term_id: header.long_term_id,
            is_shown: header.is_shown_now || header.is_shown_later,
            base_index: quantization.base_index,
            chroma_change: quantization.chroma_change(),
            filters: header.filters.clone(),
            offset_units: std::mem::take(&mut decoded.filters.offsets),
            references: inter.map(|inter| orders(&inter.references)).unwrap_or_default(),
            global_motion: inter.map(|inter| inter.global_motion.clone()).unwrap_or_default(),
            cdfs,
            motion: std::mem::take(&mut decoded.motion),
            segments,
        }
    }
}
