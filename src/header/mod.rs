//! Headers of the video and of frames.

mod color;
mod filters;
mod grain;
mod inter;
mod multi;
mod quant;
mod references;
mod segmentation;
mod sequence;
mod tiles;

pub use color::{ChromaPosition, ColorInfo};
pub(crate) use color::{HLG, PQ};
pub(crate) use filters::{
    coefficient_count, earlier_filters, filter_set, filter_shape, has_coefficient,
    offset_unit_log2, restoration_kinds, unit_fits, Cdef, CdefStrength, FilterContext,
    FilterSources, Filters, FrameFilters, GuidedFilter, Restoration, RestorationKind,
    SampleOffsets, WienerFilter, FRAME_FILTER_COUNTS, WIENER_RANGES,
};
pub(crate) use grain::{parse_models, Grain, GrainModel, GrainModels, PlaneGrain};
pub(crate) use inter::{InterHeader, Reference};
pub(crate) use multi::MultiFrameHeader;
pub(crate) use quant::{max_index, Quantization, MATRIX_NONE};
pub(crate) use references::{can_scale, distance, Order, Slot, Slots, StoredFrame, MAX_REFERENCES};
pub(crate) use segmentation::{Segment, SegmentFeatures, Segmentation};
pub(crate) use sequence::{
    CandidateOrder, Choice, Cropping, FilterTools, FrameFields, IntraTools, Layers, MotionTools,
    OpticalFlow, PartitionTools, SequenceHeader, TransformTools,
};
pub use sequence::{ChromaLayout, StreamInfo};
pub(crate) use tiles::{size_in_units, TileInfo, TileLimits, TileSettings};

use crate::bits::BitReader;
use crate::error::{DecodeError, Result};
use crate::obu::ObuKind;
use inter::{slots_of, ReferenceChoice};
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
    /// A frame that is shown as a whole.
    pub fn whole(width: usize, height: usize) -> Self {
        FrameSize {
            width,
            height,
            rows: size_in_units(height),
            columns: size_in_units(width),
            left: 0,
            top: 0,
            shown_width: width,
            shown_height: height,
        }
    }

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

/// How blocks can be copied from the same frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockCopy {
    /// How many bits there can be for the choice of an expected vector.
    pub choice_bits: usize,
    /// Whether all vectors point to whole samples.
    pub whole_samples: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameKind {
    /// An intra frame that later frames can be decoded from.
    Key,
    IntraOnly,
    Inter,
    /// An inter frame after which the video can go on with a different quality.
    Switch,
}

/// The header of a frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FrameHeader {
    pub kind: FrameKind,
    /// Whether to show the frame as soon as it is decoded, or when its time has come. Otherwise
    /// it is only shown if a later frame asks for it.
    pub is_shown_now: bool,
    pub is_shown_later: bool,
    /// The place of the frame in the order in which frames are shown.
    pub order: i32,
    pub long_term_id: Option<u32>,
    /// The slots that the frame goes to, as bits.
    pub refreshes: u32,
    /// Whether later frames can only use the samples of earlier ones.
    pub hides_references: bool,
    pub size: FrameSize,
    /// The width of a superblock: 64, 128 or 256.
    pub superblock_size: usize,
    pub screen_content: bool,
    pub whole_vectors: bool,
    pub block_copy: Option<BlockCopy>,
    pub inter: Option<InterHeader>,
    /// Whether probabilities adapt to the symbols read so far.
    pub adapt_cdfs: bool,
    pub tiles: TileInfo,
    pub quantization: Quantization,
    pub segmentation: Segmentation,
    pub filters: Filters,
    /// Whether to deblock an interpolated frame.
    pub deblocks_interpolation: bool,
    /// Transforms can be smaller than their block.
    pub select_transform_size: bool,
    /// Which transform types to leave out.
    pub reduced_transforms: u8,
    /// The film grain to show the frame with.
    pub grain: Option<Grain>,
}

/// An order to show an earlier frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExistingFrame {
    pub slot: usize,
    /// The new place in the order of frames, if it changes.
    pub order: Option<i32>,
    pub grain: Option<Grain>,
}

/// The headers sent before a frame.
#[derive(Default)]
pub(crate) struct KnownHeaders {
    pub sequences: Vec<Arc<SequenceHeader>>,
    pub multi: Vec<MultiFrameHeader>,
    pub grain_models: GrainModels,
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

/// Reads which headers a frame refers to.
fn parse_start<'a>(
    r: &mut BitReader,
    kind: ObuKind,
    known: &'a KnownHeaders,
) -> Result<(&'a Arc<SequenceHeader>, Option<&'a MultiFrameHeader>)> {
    let mut multi = None;
    let multi_id = if kind == ObuKind::Bridge { 0 } else { r.variable_length()? };
    let sequence_id = match multi_id {
        0 => r.variable_length()?,
        id => {
            multi = known.multi.iter().find(|header| header.id == id);
            multi.ok_or(DecodeError::Invalid("a multi-frame header is missing"))?.sequence_id
        }
    };
    Ok((known.sequence(sequence_id)?, multi))
}

impl ExistingFrame {
    pub fn parse(
        r: &mut BitReader,
        known: &KnownHeaders,
        slots: &Slots,
    ) -> Result<(Arc<SequenceHeader>, Self)> {
        let (sequence, _) = parse_start(r, ObuKind::ExistingFrame, known)?;
        let fields = &sequence.fields;
        let slot = r.bits(fields.slot_bits())? as usize;
        let mut order = None;
        if !r.flag()? {
            let low = r.bits(fields.order_hint_bits)? as i32;
            let slots = slots.in_reach(&sequence.layers);
            order = Some(slots.whole_order(low, fields.order_hint_bits));
        }
        let grain = Grain::parse(r, sequence, &known.grain_models)?;
        Ok((sequence.clone(), ExistingFrame { slot, order, grain }))
    }
}

impl FrameHeader {
    /// Reads the header of a frame at the start of its first tile group.
    pub fn parse(
        r: &mut BitReader,
        kind: ObuKind,
        known: &KnownHeaders,
        slots: &Slots,
    ) -> Result<(Arc<SequenceHeader>, Self)> {
        let (sequence, multi) = parse_start(r, kind, known)?;
        let grain_models = &known.grain_models;
        let is_switch = matches!(kind, ObuKind::Switch | ObuKind::RandomAccess);
        let hides_references = is_switch && !sequence.single_picture && r.flag()?;
        let layers = &sequence.layers;
        if !layers.contains(slots.layer) {
            return Err(DecodeError::Invalid("a frame is of an unknown layer"));
        }
        let mut slots = slots.in_reach(layers);
        if hides_references {
            slots = slots.without_order(layers);
        }
        let slots = &slots;
        let parser = Parser { obu: kind, sequence, multi, grain_models, slots, hides_references };
        let header = match kind {
            ObuKind::Bridge => parser.parse_bridge(r)?,
            _ => parser.parse(r)?,
        };
        Ok((sequence.clone(), header))
    }

    /// A header with nothing but the size and the number of the frame.
    pub fn new(
        kind: FrameKind,
        order: i32,
        size: (usize, usize),
        sequence: &SequenceHeader,
    ) -> Self {
        FrameHeader {
            kind,
            is_shown_now: false,
            is_shown_later: false,
            order,
            long_term_id: None,
            refreshes: 0,
            hides_references: false,
            size: FrameSize::new(size, sequence),
            superblock_size: sequence.superblock_size,
            screen_content: false,
            whole_vectors: false,
            block_copy: None,
            inter: None,
            adapt_cdfs: false,
            tiles: TileInfo::single(size),
            quantization: Quantization::default(),
            segmentation: Segmentation::default(),
            filters: Filters::default(),
            deblocks_interpolation: false,
            select_transform_size: false,
            reduced_transforms: 0,
            grain: None,
        }
    }

    /// The part of a header for inter frames.
    pub fn is_intra(&self) -> bool {
        self.inter.is_none()
    }

    /// Whether blocks can come from other places or other frames.
    pub fn has_vectors(&self) -> bool {
        self.block_copy.is_some() || self.inter.is_some()
    }

    /// Whether there is nothing after the header, because the frame has no blocks of its own.
    pub fn has_no_blocks(&self) -> bool {
        self.inter.as_ref().is_some_and(InterHeader::has_no_blocks)
    }
}

/// What the meaning of a frame header depends on.
struct Parser<'a> {
    obu: ObuKind,
    sequence: &'a SequenceHeader,
    multi: Option<&'a MultiFrameHeader>,
    grain_models: &'a GrainModels,
    slots: &'a Slots,
    /// Whether later frames can only use the samples of earlier ones.
    hides_references: bool,
}

impl Parser<'_> {
    fn parse(&self, r: &mut BitReader) -> Result<FrameHeader> {
        let sequence = self.sequence;
        let fields = &sequence.fields;
        let is_interpolated = self.obu == ObuKind::InterpolatedFrame;
        let is_key = matches!(self.obu, ObuKind::ClosedLoopKey | ObuKind::OpenLoopKey);
        let kind = match self.obu {
            _ if is_key || sequence.single_picture => FrameKind::Key,
            ObuKind::InterpolatedFrame => FrameKind::Inter,
            ObuKind::Switch | ObuKind::RandomAccess => FrameKind::Switch,
            _ if r.flag()? => FrameKind::Inter,
            _ => FrameKind::IntraOnly,
        };
        let is_intra = matches!(kind, FrameKind::Key | FrameKind::IntraOnly);

        let mut long_term_id = None;
        let mut kept_ids = Vec::new();
        let (mut is_shown_now, mut is_shown_later) = (true, false);
        let mut has_size = false;
        let mut low_order = 0;
        let mut origin = None;
        let mut keeps_cdfs = true;
        if !sequence.single_picture {
            if kind == FrameKind::Key {
                long_term_id = r.bits(fields.long_term_id_bits)?.checked_sub(1);
            }
            let lists_ids = matches!(self.obu, ObuKind::RandomAccess | ObuKind::OpenLoopKey);
            if lists_ids && fields.long_term_id_bits != 0 {
                for _ in 0..r.bits(3)? {
                    kept_ids.push(r.bits(fields.long_term_id_bits)?);
                }
            }
            is_shown_now = self.obu != ObuKind::OpenLoopKey && r.flag()?;
            is_shown_later = !is_shown_now && !fields.monotonic_output && r.flag()?;
            has_size = kind == FrameKind::Switch || r.flag()?;
            low_order = r.bits(fields.order_hint_bits)? as i32;
            if kind == FrameKind::Inter {
                const NONE: u32 = 7;
                let has_origin = r.flag()?;
                keeps_cdfs = is_interpolated || !r.flag()?;
                if has_origin {
                    let index = r.bits(3)?;
                    origin = Some((index != NONE).then_some(index as usize));
                }
            }
        }
        let order = if self.obu == ObuKind::ClosedLoopKey || self.hides_references {
            low_order
        } else {
            self.slots.whole_order(low_order, fields.order_hint_bits)
        };
        let refreshes = self.parse_refreshes(r, kind, &kept_ids)?;

        let mut choice = None;
        if !is_intra {
            choice = Some(ReferenceChoice::parse(r, sequence, kind, order, self.slots)?);
        }
        let size = self.parse_size(r, kind, has_size, choice.as_ref())?;
        let superblock_size =
            if is_intra { sequence.superblock_size.min(128) } else { sequence.superblock_size };
        let mut inter = None;
        if let Some(mut choice) = choice {
            if !choice.is_explicit {
                let limit = MAX_REFERENCES.min(fields.references as usize);
                choice.indices = self.slots.choose(order, limit, Some(size));
            }
            for &index in &choice.indices {
                self.check_reference(index, size)?;
            }
            let mut header = InterHeader::new(&choice.indices, order, self.slots)?;
            let tools = &sequence.motion;
            header.parse_temporal(r, tools, kind, superblock_size, is_interpolated)?;
            inter = Some(header);
        }

        let mut header = FrameHeader {
            is_shown_now,
            is_shown_later,
            long_term_id,
            refreshes,
            hides_references: self.hides_references,
            superblock_size,
            inter,
            ..FrameHeader::new(kind, order, size, sequence)
        };
        if header.has_no_blocks() {
            self.parse_without_blocks(r, &mut header, origin)?;
        } else {
            self.parse_with_blocks(r, &mut header, origin)?;
        }
        if let Some(inter) = header.inter.as_mut().filter(|_| !keeps_cdfs) {
            (inter.origins.cdfs, inter.origins.blended_cdfs) = (None, None);
        }
        if is_shown_now || is_shown_later {
            header.grain = Grain::parse(r, sequence, self.grain_models)?;
        }
        Ok(header)
    }

    /// Reads the header of a frame that is a smaller copy of another one.
    fn parse_bridge(&self, r: &mut BitReader) -> Result<FrameHeader> {
        let sequence = self.sequence;
        let fields = &sequence.fields;
        if sequence.single_picture {
            return Err(DecodeError::Invalid("a single picture has no other frames"));
        }
        let index = r.bits(fields.slot_bits())? as usize;
        let refreshes = match r.flag()? {
            true => self.parse_refreshes(r, FrameKind::Inter, &[])?,
            false => 1 << index,
        };
        let reference = self.slots.get(index)?;
        let known = reference.frame.size();
        let width = r.bits(fields.width_bits)? as usize + 1;
        let height = r.bits(fields.height_bits)? as usize + 1;
        let size = (width.min(known.width), height.min(known.height));
        self.check_reference(index, size)?;

        let order = reference.order.unwrap_or(0);
        let mut inter = InterHeader::new(&[index], order, self.slots)?;
        inter.is_bridge = true;
        let mut header = FrameHeader {
            refreshes,
            inter: Some(inter),
            ..FrameHeader::new(FrameKind::Inter, order, size, sequence)
        };
        let quality = (reference.frame.base_index, reference.frame.chroma_change);
        header.quantization = Quantization::between(quality, quality);
        Ok(header)
    }

    /// Reads which slots the frame goes to.
    fn parse_refreshes(&self, r: &mut BitReader, kind: FrameKind, kept_ids: &[u32]) -> Result<u32> {
        let fields = &self.sequence.fields;
        let all = u32::MAX >> (32 - fields.references);
        if self.obu == ObuKind::ClosedLoopKey && !self.sequence.layers.has_versions() {
            return Ok(all);
        }
        if self.obu == ObuKind::RandomAccess && !self.sequence.layers.has_versions() {
            // All frames that were not listed are lost.
            let is_kept = |index: usize| {
                let slot = self.slots.slots[index].as_ref();
                let id = slot.and_then(|slot| slot.frame.long_term_id);
                id.is_some_and(|id| kept_ids.contains(&id))
            };
            let lost = (0..fields.references as usize).filter(|&index| !is_kept(index));
            return Ok(lost.fold(0, |slots, index| slots | 1 << index));
        }
        if !fields.short_refresh_flags || kind == FrameKind::Switch {
            return r.bits(fields.references);
        }
        if kind == FrameKind::Key || r.flag()? {
            return Ok(1 << r.bits(fields.slot_bits())? & all);
        }
        Ok(0)
    }

    fn parse_size(
        &self,
        r: &mut BitReader,
        kind: FrameKind,
        has_size: bool,
        choice: Option<&ReferenceChoice>,
    ) -> Result<(usize, usize)> {
        let sequence = self.sequence;
        let max = (sequence.info.max_width as usize, sequence.info.max_height as usize);
        if let Some(choice) = choice.filter(|_| has_size && kind != FrameKind::Switch) {
            for &index in &choice.indices {
                if r.flag()? {
                    let size = self.slots.get(index)?.frame.size();
                    return Ok((size.width, size.height));
                }
            }
        }
        let mut size = self.multi.and_then(|multi| multi.size).unwrap_or(max);
        if has_size {
            size.0 = r.bits(sequence.fields.width_bits)? as usize + 1;
            size.1 = r.bits(sequence.fields.height_bits)? as usize + 1;
        }
        if size.0 > max.0 || size.1 > max.1 {
            return Err(DecodeError::Invalid("a frame is larger than the header allows"));
        }
        Ok(size)
    }

    fn check_reference(&self, index: usize, size: (usize, usize)) -> Result<()> {
        let picture = &self.slots.get(index)?.frame.picture;
        let info = &self.sequence.info;
        if picture.bit_depth != info.bit_depth || picture.layout != info.layout {
            return Err(DecodeError::Invalid("a reference has another format"));
        }
        if !can_scale(size, (picture.size.width, picture.size.height)) {
            return Err(DecodeError::Invalid("a reference has a very different size"));
        }
        Ok(())
    }

    /// Reads the rest of the header of a frame that is made from others.
    fn parse_without_blocks(
        &self,
        r: &mut BitReader,
        header: &mut FrameHeader,
        origin: Option<Option<usize>>,
    ) -> Result<()> {
        let sequence = self.sequence;
        let size = (header.size.width, header.size.height);
        let Some(inter) = &mut header.inter else { return Ok(()) };
        if inter.is_interpolated() {
            if sequence.motion.interpolated_quantizer {
                header.quantization = Quantization::parse(r, sequence, true)?;
            } else if let Some((first, second)) = inter.interpolated_references(header.order) {
                let first = &self.slots.get(inter.references[first].slot)?.frame;
                let second = &self.slots.get(inter.references[second].slot)?.frame;
                header.quantization = Quantization::between(
                    (first.base_index, first.chroma_change),
                    (second.base_index, second.chroma_change),
                );
            }
            header.filters.deblocks_parts = sequence.motion.deblocks_parts && r.flag()?;
            header.deblocks_interpolation = header.filters.deblocks_parts && r.flag()?;
            if header.deblocks_interpolation {
                let settings = self.tile_settings(true);
                header.tiles = TileInfo::parse(r, size, header.superblock_size, &settings)?;
            }
        } else if let Some(update) = inter.update {
            let frame = &self.slots.get(inter.references[update.reference].slot)?.frame;
            let known = (frame.base_index, frame.chroma_change);
            header.quantization = Quantization::between(known, known);
        }
        let base_index = header.quantization.base_index;
        inter.choose_origins(header.kind, header.order, base_index, self.slots, origin)?;
        inter.origins.blended_cdfs = None;
        Ok(())
    }

    fn tile_settings(&self, is_empty: bool) -> TileSettings<'_> {
        let sequence = self.sequence;
        TileSettings {
            limits: sequence.tile_limits(),
            superblock_size: sequence.superblock_size,
            known: sequence.tiles.as_ref(),
            can_change: sequence.tiles_can_change,
            average_cdfs: sequence.transform.average_cdfs,
            is_empty,
        }
    }

    /// Reads the rest of the header of any other frame.
    fn parse_with_blocks(
        &self,
        r: &mut BitReader,
        header: &mut FrameHeader,
        origin: Option<Option<usize>>,
    ) -> Result<()> {
        let sequence = self.sequence;
        header.screen_content = parse_choice(r, sequence.screen_content)?;
        header.whole_vectors = header.screen_content && parse_choice(r, sequence.integer_motion)?;
        if r.flag()? {
            // How far vectors can go. Streams have to follow that, but decoders need not check it.
            if header.is_intra() && r.flag()? {
                r.flag()?;
            }
            let mut choice_bits = sequence.motion.block_vector_bits;
            if sequence.motion.block_vector_bits_can_change && r.flag()? {
                let other = r.below(2)? as usize + 1;
                choice_bits = other + usize::from(other >= choice_bits);
            }
            let whole_samples = header.whole_vectors;
            header.block_copy = Some(BlockCopy { choice_bits, whole_samples });
        }
        if let Some(inter) = &mut header.inter {
            inter.parse_vectors(r, &sequence.motion, header.whole_vectors)?;
        }
        header.adapt_cdfs = !r.flag()?;

        let size = (header.size.width, header.size.height);
        let settings = self.tile_settings(false);
        header.tiles = TileInfo::parse(r, size, header.superblock_size, &settings)?;
        let mut quantization = Quantization::parse(r, sequence, false)?;
        let base_index = quantization.base_index;
        if let Some(inter) = &mut header.inter {
            inter.choose_origins(header.kind, header.order, base_index, self.slots, origin)?;
            if !sequence.transform.blend_cdfs {
                inter.origins.blended_cdfs = None;
            }
        }
        let has_map = header.inter.as_ref().is_some_and(|inter| inter.origins.segments.is_some());
        let (segments, can_change) = match self.multi.and_then(|multi| multi.segments.as_ref()) {
            Some(known) => {
                let segments = (known.count == sequence.max_segments).then_some(&known.segments);
                (segments, known.can_change)
            }
            None => (sequence.segments.as_ref(), sequence.segments_can_change),
        };
        let count = sequence.max_segments;
        let can_predict = header.kind != FrameKind::Switch;
        let segmentation =
            Segmentation::parse(r, segments, can_change, count, has_map, can_predict)?;
        quantization.parse_segments(r, sequence, &segmentation)?;
        if !quantization.all_lossless {
            let references = match header.kind {
                FrameKind::Inter => slots_of(header, self.slots)?,
                _ => Vec::new(),
            };
            let context = FilterContext {
                sequence,
                multi: self.multi,
                superblock_size: header.superblock_size,
                tiles: &header.tiles,
                base_index,
                is_inter: header.kind == FrameKind::Inter,
                references: &references,
            };
            header.filters = Filters::parse(r, &context)?;
            header.select_transform_size = r.flag()?;
        }
        (header.quantization, header.segmentation) = (quantization, segmentation);
        if let Some(inter) = &mut header.inter {
            inter.pairs = r.flag()?;
            if header.kind == FrameKind::Inter {
                inter.parse_skip_mode(r)?;
            }
            inter.adapted_brightness = sequence.motion.adapted_brightness && r.flag()?;
            inter.warp_vectors = inter.modes.delta_warp && r.flag()?;
        }
        header.reduced_transforms = r.small(2)?;
        if let Some(inter) = header.inter.as_mut().filter(|_| sequence.motion.global_motion) {
            inter.parse_global_motion(r, header.kind, self.slots)?;
        }
        Ok(())
    }
}

fn parse_choice(r: &mut BitReader, choice: Choice) -> Result<bool> {
    match choice {
        Choice::Off => Ok(false),
        Choice::On => Ok(true),
        Choice::PerFrame => r.flag(),
    }
}
