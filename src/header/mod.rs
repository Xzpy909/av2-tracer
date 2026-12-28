//! Headers of the video and of frames.

mod multi;
mod quant;
mod segmentation;
mod sequence;
mod tiles;

pub(crate) use multi::MultiFrameHeader;
pub(crate) use quant::{max_index, Quantization, MATRIX_NONE};
pub(crate) use segmentation::Segmentation;
pub(crate) use sequence::{Choice, SequenceHeader};
pub use sequence::{ChromaLayout, StreamInfo};
pub(crate) use tiles::{size_in_units, TileInfo, TileSettings};

use crate::bits::BitReader;
use crate::error::{DecodeError, Result};
use crate::obu::ObuKind;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrameSize {
    pub width: usize,
    pub height: usize,
    /// The size in units of 4x4 luma samples.
    pub rows: usize,
    pub columns: usize,
    /// The part to show.
    pub left: usize,
    pub top: usize,
    pub shown_width: usize,
    pub shown_height: usize,
}

impl FrameSize {
    fn new((width, height): (usize, usize), sequence: &SequenceHeader) -> Self {
        // Cropping is given for the largest size.
        let scale_x = |x: usize| x * width / sequence.info.max_width as usize;
        let scale_y = |y: usize| y * height / sequence.info.max_height as usize;
        let cropping = &sequence.cropping;
        let (left, top) = (scale_x(cropping.left), scale_y(cropping.top));
        FrameSize {
            width,
            height,
            rows: size_in_units(height),
            columns: size_in_units(width),
            left,
            top,
            shown_width: width - scale_x(cropping.right) - left,
            shown_height: height - scale_y(cropping.bottom) - top,
        }
    }
}

/// The header of a frame. For now this can only be an intra frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FrameHeader {
    pub show_frame: bool,
    pub size: FrameSize,
    /// The width of a superblock: 64 or 128.
    pub superblock_size: usize,
    pub screen_content: bool,
    pub intra_block_copy: bool,
    /// Whether probabilities adapt to the symbols read so far.
    pub adapt_cdfs: bool,
    pub tiles: TileInfo,
    pub quantization: Quantization,
    pub segmentation: Segmentation,
    /// Transforms can be smaller than their block.
    pub select_transform_size: bool,
    /// Which transform types to leave out.
    pub reduced_transforms: u8,
}

/// The headers sent before a frame.
#[derive(Default)]
pub(crate) struct KnownHeaders {
    pub sequences: Vec<Arc<SequenceHeader>>,
    pub multi: Vec<MultiFrameHeader>,
}

impl KnownHeaders {
    pub fn add_sequence(&mut self, sequence: SequenceHeader) {
        self.sequences.retain(|known| known.id != sequence.id);
        self.sequences.push(Arc::new(sequence));
    }

    pub fn add_multi(&mut self, header: MultiFrameHeader) {
        self.multi.retain(|known| known.id != header.id);
        self.multi.push(header);
    }

    fn sequence(&self, id: u32) -> Result<&Arc<SequenceHeader>> {
        let mut sequences = self.sequences.iter();
        sequences
            .find(|known| known.id == id)
            .ok_or(DecodeError::Invalid("there is no sequence header"))
    }
}

impl FrameHeader {
    /// Reads the header of a frame at the start of its first tile group.
    pub fn parse(
        r: &mut BitReader,
        kind: ObuKind,
        known: &KnownHeaders,
    ) -> Result<(Arc<SequenceHeader>, Self)> {
        let mut multi = None;
        let sequence_id = match r.variable_length()? {
            0 => r.variable_length()?,
            id => {
                multi = known.multi.iter().find(|header| header.id == id);
                multi.ok_or(DecodeError::Invalid("a multi-frame header is missing"))?.sequence_id
            }
        };
        let sequence = known.sequence(sequence_id)?;
        let header = Self::parse_intra(r, kind, sequence, multi)?;
        Ok((sequence.clone(), header))
    }

    fn parse_intra(
        r: &mut BitReader,
        kind: ObuKind,
        sequence: &SequenceHeader,
        multi: Option<&MultiFrameHeader>,
    ) -> Result<Self> {
        let fields = &sequence.fields;
        let is_key = matches!(kind, ObuKind::ClosedLoopKey | ObuKind::OpenLoopKey);
        let slot_bits = fields.references.next_power_of_two().ilog2();
        let mut show_frame = true;
        let mut other_size = false;
        if !sequence.single_picture {
            if !is_key && r.flag()? {
                return Err(DecodeError::Unsupported("inter frames"));
            }
            if is_key {
                r.bits(fields.long_term_id_bits)?;
            }
            if kind == ObuKind::OpenLoopKey && fields.long_term_id_bits != 0 {
                for _ in 0..r.bits(3)? {
                    r.bits(fields.long_term_id_bits)?;
                }
            }
            show_frame = kind != ObuKind::OpenLoopKey && r.flag()?;
            if !show_frame && !fields.monotonic_output && r.flag()? {
                return Err(DecodeError::Unsupported("frames that are shown later"));
            }
            other_size = r.flag()?;
            r.bits(fields.order_hint_bits)?;
        }
        // The slots for this frame. Only inter frames would look at them.
        if kind == ObuKind::ClosedLoopKey && !sequence.has_layers {
            // All slots
        } else if !fields.short_refresh_flags {
            r.bits(fields.references)?;
        } else if is_key || r.flag()? {
            r.bits(slot_bits)?;
        }

        let max_size = (sequence.info.max_width as usize, sequence.info.max_height as usize);
        let mut size = multi.and_then(|multi| multi.size).unwrap_or(max_size);
        if other_size {
            size.0 = r.bits(fields.width_bits)? as usize + 1;
            size.1 = r.bits(fields.height_bits)? as usize + 1;
        }
        if size.0 > max_size.0 || size.1 > max_size.1 {
            return Err(DecodeError::Invalid("a frame is larger than the header allows"));
        }
        let screen_content = parse_choice(r, sequence.screen_content)?;
        if screen_content {
            parse_choice(r, sequence.integer_motion)?;
        }
        let intra_block_copy = r.flag()?;
        if intra_block_copy {
            if r.flag()? {
                r.flag()?;
            }
            if fields.block_vector_count && r.flag()? {
                r.below(2)?;
            }
        }
        let adapt_cdfs = !r.flag()?;

        let superblock_size = sequence.superblock_size.min(128);
        let settings = TileSettings {
            limits: sequence.tile_limits(),
            superblock_size: sequence.superblock_size,
            known: sequence.tiles.as_ref(),
            can_change: sequence.tiles_can_change,
            average_cdfs: sequence.transform.average_cdfs,
        };
        let tiles = TileInfo::parse(r, size, superblock_size, &settings)?;
        let mut quantization = Quantization::parse(r, sequence)?;
        let segmentation = match multi.and_then(|multi| multi.segments.as_ref()) {
            Some(known) => {
                let segments =
                    Some(&known.segments).filter(|_| known.count == sequence.max_segments);
                Segmentation::parse(r, segments, known.can_change, sequence.max_segments)?
            }
            None => {
                let segments = sequence.segments.as_ref();
                let can_change = sequence.segments_can_change;
                Segmentation::parse(r, segments, can_change, sequence.max_segments)?
            }
        };
        quantization.parse_segments(r, sequence, &segmentation)?;
        let mut select_transform_size = false;
        if !quantization.all_lossless {
            check_filters(r, sequence, multi)?;
            select_transform_size = r.flag()?;
        }
        let reduced_transforms = r.small(2)?;
        if sequence.info.film_grain && show_frame && (sequence.single_picture || r.flag()?) {
            return Err(DecodeError::Unsupported("film grain"));
        }
        Ok(FrameHeader {
            show_frame,
            size: FrameSize::new(size, sequence),
            superblock_size,
            screen_content,
            intra_block_copy,
            adapt_cdfs,
            tiles,
            quantization,
            segmentation,
            select_transform_size,
            reduced_transforms,
        })
    }
}

fn parse_choice(r: &mut BitReader, choice: Choice) -> Result<bool> {
    match choice {
        Choice::Off => Ok(false),
        Choice::On => Ok(true),
        Choice::PerFrame => r.flag(),
    }
}

/// Reads whether the frame uses filters. None of them is there yet.
fn check_filters(
    r: &mut BitReader,
    sequence: &SequenceHeader,
    multi: Option<&MultiFrameHeader>,
) -> Result<()> {
    let deblocking = match multi.and_then(|multi| multi.deblocking) {
        Some(edges) => edges[0] || edges[1],
        None => r.bits(2)? != 0,
    };
    if deblocking {
        return Err(DecodeError::Unsupported("the deblocking filter"));
    }
    let filters = &sequence.filters;
    if filters.guided && (sequence.single_picture || r.flag()?) {
        return Err(DecodeError::Unsupported("the guided detail filter"));
    }
    if filters.cdef && (sequence.single_picture || r.flag()?) {
        return Err(DecodeError::Unsupported("the directional enhancement filter"));
    }
    if filters.restoration {
        for plane in 0..sequence.info.layout.planes() {
            let kinds = filters.restoration_kinds[usize::from(plane > 0)];
            let kinds = kinds.iter().filter(|&&allowed| allowed).count() as u32;
            // None, one of the kinds, or a choice for each unit.
            let choices = 1 + kinds + u32::from(kinds > 1);
            if r.below(choices)? != 0 {
                return Err(DecodeError::Unsupported("loop restoration"));
            }
        }
    }
    if filters.sample_offset && (sequence.single_picture || r.flag()?) {
        for _ in 0..sequence.info.layout.planes() {
            if r.flag()? {
                return Err(DecodeError::Unsupported("cross-component sample offset"));
            }
        }
    }
    Ok(())
}
