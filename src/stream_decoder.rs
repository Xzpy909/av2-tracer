//! Decodes the OBUs of a single video.

use crate::bits::BitReader;
use crate::block::BlockInfo;
use crate::cdf::Cdfs;
use crate::error::{DecodeError, Result};
use crate::filter::filter_frame;
use crate::frame::{Frame, Picture};
use crate::grid::Grid;
use crate::header::{
    parse_models, ColorInfo, ExistingFrame, FrameHeader, FrameKind, InterHeader, KnownHeaders,
    MultiFrameHeader, SequenceHeader, Slot, Slots, StoredFrame,
};
use crate::matrices::OwnMatrices;
use crate::motion::{self, MotionField, SavedVectors};
use crate::obu::{Layer, Obu, ObuKind};
use crate::predict::Scale;
use crate::symbol::SymbolDecoder;
use crate::tile::{Decoded, FrameContext, Place, Tile};
use std::sync::Arc;

/// Decodes one of the videos of a stream. Usually there is only one.
pub(crate) struct StreamDecoder {
    headers: KnownHeaders,
    /// The quantization matrices of the video.
    matrices: OwnMatrices,
    slots: Slots,
    /// What the colors of each version mean, if the video says it.
    colors: [Option<ColorInfo>; 8],
    /// The versions whose colors this packet has told, as bits.
    new_colors: u8,
    /// What later frames can use after an open key frame.
    open_key: Option<OpenKey>,
    /// Whether no frame of this packet was decoded yet.
    is_first: bool,
    /// A frame of which some tiles are still missing.
    current: Option<Current>,
    /// The frames to give out.
    pub shown: Vec<Frame>,
    /// How many frames of this packet were decoded, or shown again.
    pub frame_count: usize,
}

/// An open key frame: a key frame followed by some that are shown before it and can still use
/// what was there before.
#[derive(Clone, Copy)]
struct OpenKey {
    /// The slots with the key frame and those after it, as bits.
    slots: u32,
    /// Where the last of them is shown.
    place: i64,
}

/// A frame that is being decoded.
struct Current {
    layer: Layer,
    sequence: Arc<SequenceHeader>,
    header: FrameHeader,
    color: ColorInfo,
    /// The probabilities for the start of each tile, and those for later frames.
    cdfs: Cdfs,
    ends: Vec<Cdfs>,
    /// The references, in the order of the header.
    references: Vec<Slot>,
    motion_field: MotionField,
    /// The quantization matrices of the video at the start of the frame.
    matrices: OwnMatrices,
    decoded: Decoded,
    next_tile: usize,
}

impl Default for StreamDecoder {
    fn default() -> Self {
        StreamDecoder {
            headers: KnownHeaders::default(),
            matrices: OwnMatrices::default(),
            slots: Slots::default(),
            colors: [None; 8],
            new_colors: 0,
            open_key: None,
            is_first: true,
            current: None,
            shown: Vec::new(),
            frame_count: 0,
        }
    }
}

impl StreamDecoder {
    /// Notes that a new packet starts.
    pub fn start_packet(&mut self) {
        self.is_first = true;
        self.current = None;
        self.new_colors = 0;
        self.frame_count = 0;
    }

    /// Shows the frames that are still missing at the end of the video.
    pub fn finish(&mut self) {
        self.slots.show_before(None, &mut self.shown);
        self.slots = Slots::default();
        self.open_key = None;
    }

    /// Checks that there is no frame without some of its tiles.
    pub fn check_complete(&self) -> Result<()> {
        match self.current {
            Some(_) => Err(DecodeError::Invalid("some tiles of a frame are missing")),
            None => Ok(()),
        }
    }

    /// Decodes an OBU. Frames with more luma samples than `max_samples` give an error.
    pub fn decode(&mut self, obu: &Obu, max_samples: usize) -> Result<()> {
        match obu.kind {
            ObuKind::SequenceHeader => {
                self.headers.add_sequence(SequenceHeader::parse(obu.payload)?);
            }
            ObuKind::MultiFrameHeader => {
                self.headers.add_multi(MultiFrameHeader::parse(obu.payload)?);
            }
            ObuKind::FilmGrain => parse_models(obu.payload, &mut self.headers.grain_models)?,
            ObuKind::ContentInterpretation => {
                let version = obu.layer.version;
                self.colors[usize::from(version)] = Some(ColorInfo::parse(obu.payload)?);
                self.new_colors |= 1 << version;
            }
            ObuKind::QuantizationMatrix => self.matrices.parse(obu.payload, obu.layer.version)?,
            ObuKind::ClosedLoopKey
            | ObuKind::OpenLoopKey
            | ObuKind::TileGroup
            | ObuKind::Switch
            | ObuKind::RandomAccess => self.decode_tile_group(obu, max_samples)?,
            ObuKind::InterpolatedFrame | ObuKind::Bridge => {
                self.start_frame(&mut BitReader::new(obu.payload), obu, max_samples)?;
                self.finish_frame()?;
            }
            ObuKind::ExistingFrame => self.show_existing(obu)?,
            ObuKind::TemporalDelimiter => self.matrices.start_packet(),
            ObuKind::Other => {}
        }
        Ok(())
    }

    /// Prepares the slots of earlier frames for the next frame.
    fn prepare_slots(&mut self, obu: &Obu) {
        let is_closed_key = obu.kind == ObuKind::ClosedLoopKey;
        self.slots.allowed = u32::MAX;
        self.slots.layer = obu.layer;
        if is_closed_key && self.is_first {
            self.slots.show_before(None, &mut self.shown);
            self.slots = Slots { layer: obu.layer, ..Slots::default() };
        }
        if is_closed_key {
            self.open_key = None;
        } else if let Some(key) = self.open_key.filter(|_| !obu.is_leading) {
            if self.is_first {
                self.slots.show_before(Some(key.place), &mut self.shown);
                for (i, slot) in self.slots.slots.iter_mut().enumerate() {
                    let is_kept =
                        |slot: &Slot| key.slots >> i & 1 == 1 || slot.frame.long_term_id.is_some();
                    *slot = slot.take().filter(is_kept);
                }
                self.open_key = None;
            } else {
                self.slots.allowed = key.slots;
            }
        }
        self.is_first = false;
    }

    /// Shows an earlier frame.
    fn show_existing(&mut self, obu: &Obu) -> Result<()> {
        self.check_complete()?;
        self.frame_count += 1;
        self.prepare_slots(obu);
        let mut r = BitReader::new(obu.payload);
        let (sequence, existing) = ExistingFrame::parse(&mut r, &self.headers, &self.slots)?;
        let slot = self.slots.get(existing.slot)?.clone();
        let order = existing.order.or(slot.order);
        if let (Some(key), Some(order), false) = (&mut self.open_key, order, obu.is_leading) {
            key.place = sequence.layers.place(order, Layer::default());
        }
        match existing.order {
            // The frame is shown again later, if it is still waiting.
            Some(order) => {
                let version = obu.layer.version;
                let frame = Frame::shown(&slot.frame.picture, existing.grain.as_ref(), version);
                self.show_now(frame, sequence.layers.place(order, obu.layer));
            }
            None => {
                self.slots.slots[existing.slot] = Some(Slot { grain: existing.grain, ..slot });
                self.slots.show_with_others(existing.slot, &mut self.shown);
            }
        }
        Ok(())
    }

    fn show_now(&mut self, frame: Frame, place: i64) {
        self.slots.show_before(Some(place), &mut self.shown);
        self.shown.push(frame);
        self.slots.show_after(place, &mut self.shown);
    }

    /// Decodes some or all tiles of a frame. The first group starts with the header of the frame.
    fn decode_tile_group(&mut self, obu: &Obu, max_samples: usize) -> Result<()> {
        let mut r = BitReader::new(obu.payload);
        let is_first = r.flag()?;
        if is_first {
            self.start_frame(&mut r, obu, max_samples)?;
        } else if r.flag()? {
            // A copy of the header.
            let (_, header) = FrameHeader::parse(&mut r, obu.kind, &self.headers, &self.slots)?;
            if self.current.as_ref().map(|current| &current.header) != Some(&header) {
                return Err(DecodeError::Invalid("the header changed within a frame"));
            }
        }
        let current = self.current.as_mut();
        let current = current.ok_or(DecodeError::Invalid("tiles without a frame header"))?;
        if !current.header.has_no_blocks() {
            current.decode_tiles(r)?;
            if current.next_tile < current.header.tiles.count() {
                return Ok(());
            }
        }
        self.finish_frame()
    }

    /// Reads the header of a frame.
    fn start_frame(&mut self, r: &mut BitReader, obu: &Obu, max_samples: usize) -> Result<()> {
        self.check_complete()?;
        self.frame_count += 1;
        let is_first = self.is_first;
        self.prepare_slots(obu);
        let kind = obu.kind;
        let (sequence, header) = FrameHeader::parse(r, kind, &self.headers, &self.slots)?;
        if header.size.width.saturating_mul(header.size.height) > max_samples {
            return Err(DecodeError::Unsupported("the frame is larger than allowed"));
        }
        let layers = &sequence.layers;
        let version = obu.layer.version;
        match header.kind {
            FrameKind::Key if is_first => self.matrices.reset(|_| true),
            FrameKind::Switch if header.hides_references || kind == ObuKind::RandomAccess => {
                self.matrices.reset(|other| layers.depends(other, version));
            }
            _ => {}
        }
        self.matrices.check(&header.quantization, sequence.info.layout.planes())?;
        if header.hides_references {
            for index in 0..Slots::COUNT {
                let frame = self.slots.slots[index].as_ref().map(|slot| &slot.frame);
                let is_hidden = |frame: &StoredFrame| layers.depends(frame.layer.version, version);
                if self.slots.is_waiting(index) && frame.is_some_and(|frame| is_hidden(frame)) {
                    self.slots.show_with_others(index, &mut self.shown);
                }
            }
            self.slots = self.slots.without_order(layers);
        }
        if kind == ObuKind::OpenLoopKey {
            // Each version can have its own one.
            self.open_key.get_or_insert(OpenKey { slots: 0, place: 0 });
        }
        if let Some(key) = self.open_key.as_mut().filter(|_| !obu.is_leading) {
            key.slots |= header.refreshes;
            if header.is_shown_now || header.is_shown_later {
                key.place = layers.place(header.order, Layer::default());
            }
        }
        let references = header.inter.iter().flat_map(|inter| &inter.references);
        let references = references.map(|reference| self.slots.get(reference.slot).cloned());
        let references = references.collect::<Result<Vec<_>>>()?;
        if let Some(update) = header.inter.as_ref().and_then(|inter| inter.update) {
            let size = references[update.reference].frame.size();
            if (size.width, size.height) != (header.size.width, header.size.height) {
                return Err(DecodeError::Invalid("an update has another size than its reference"));
            }
        }
        let cdfs = start_cdfs(&sequence, &header, &references);
        let motion_field = motion::estimate(&sequence, &header, &references);
        let interpolation = header.inter.as_ref().and_then(|inter| inter.interpolation);
        if interpolation.is_some() && motion_field.pair.is_none() {
            return Err(DecodeError::Invalid("there are no frames to interpolate between"));
        }
        let decoded = Decoded::new(&sequence, &header, &references);
        if is_first && matches!(kind, ObuKind::ClosedLoopKey | ObuKind::OpenLoopKey) {
            // Nothing from before a key frame counts.
            for (i, color) in self.colors.iter_mut().enumerate() {
                *color = color.filter(|_| self.new_colors >> i & 1 == 1);
            }
        }
        // Without a description, the colors are those of the version below.
        let mut known = (0..=version).rev().filter(|&other| layers.depends(version, other));
        let color = known.find_map(|other| self.colors[usize::from(other)]).unwrap_or_default();
        self.current = Some(Current {
            layer: obu.layer,
            sequence,
            header,
            color,
            cdfs,
            ends: Vec::new(),
            references,
            motion_field,
            matrices: self.matrices.clone(),
            decoded,
            next_tile: 0,
        });
        Ok(())
    }

    /// Finishes the current frame, stores it and shows it if it is time.
    fn finish_frame(&mut self) -> Result<()> {
        let Some(current) = self.current.take() else { return Ok(()) };
        let header = &current.header;
        let (refreshes, order) = (header.refreshes, header.order);
        // A copy of a frame without a place in the order has none either.
        let is_bridge = header.inter.as_ref().is_some_and(|inter| inter.is_bridge);
        let stored_order = if is_bridge { current.references[0].order } else { Some(order) };
        let place = current.sequence.layers.place(order, current.layer);
        let version = current.layer.version;
        let (is_shown_now, is_waiting) = (header.is_shown_now, header.is_shown_later);
        let grain = header.grain.clone();
        let only_first = matches!(header.kind, FrameKind::Key | FrameKind::Switch);
        let frame = Arc::new(current.finish()?);
        let picture = frame.picture.clone();
        let mut slot =
            Some(Slot { frame, order: stored_order, place, is_waiting, grain: grain.clone() });
        let mut previous: Option<usize> = None;
        for index in (0..Slots::COUNT).filter(|index| refreshes >> index & 1 == 1) {
            if self.slots.is_waiting(index) {
                self.slots.show_with_others(index, &mut self.shown);
            }
            if let Some(previous) = previous {
                // The new frame may have been shown from the other slot by now.
                slot = self.slots.slots[previous].clone().filter(|_| !only_first);
            }
            self.slots.slots[index] = slot.take();
            previous = Some(index);
        }
        if is_shown_now {
            self.show_now(Frame::shown(&picture, grain.as_ref(), version), place);
        }
        Ok(())
    }
}

/// The probabilities for the start of the tiles of a frame.
fn start_cdfs(sequence: &SequenceHeader, header: &FrameHeader, references: &[Slot]) -> Cdfs {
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

/// What the tiles of a frame have in common.
fn frame_context<'a>(
    sequence: &'a SequenceHeader,
    header: &'a FrameHeader,
    (references, motion_field): (&'a [Slot], &'a MotionField),
    (cdfs, own_matrices): (&'a Cdfs, &'a OwnMatrices),
    blocks: &Grid<BlockInfo>,
) -> FrameContext<'a> {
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

impl Current {
    /// Makes the whole frame from two references.
    fn interpolate(&mut self) {
        let context = frame_context(
            &self.sequence,
            &self.header,
            (&self.references, &self.motion_field),
            (&self.cdfs, &self.matrices),
            &self.decoded.blocks,
        );
        let size = &self.header.size;
        let symbols = SymbolDecoder::new(&[], false);
        Tile::new(&context, &mut self.decoded, 0..size.rows, 0..size.columns, symbols)
            .interpolate_frame();
    }

    /// Copies the reference to a frame of another size.
    fn copy_resized(&mut self) -> Result<()> {
        let context = frame_context(
            &self.sequence,
            &self.header,
            (&self.references, &self.motion_field),
            (&self.cdfs, &self.matrices),
            &self.decoded.blocks,
        );
        let size = &self.header.size;
        let symbols = SymbolDecoder::new(&[], false);
        Tile::new(&context, &mut self.decoded, 0..size.rows, 0..size.columns, symbols)
            .decode(false)?;
        Ok(())
    }

    /// Copies the reference if it is only updated, and nothing is new.
    fn copy_unchanged(&mut self) {
        let update = self.header.inter.as_ref().and_then(|inter| inter.update);
        let Some(update) = update.filter(|update| update.is_empty) else { return };
        let reference = &self.references[update.reference].frame;
        self.decoded.planes.clone_from(&reference.picture.planes);
        let motion =
            SavedVectors { references: [update.reference as i8; 2], vectors: Default::default() };
        let size = &self.header.size;
        self.decoded.motion.fill(0..size.rows / 2, 0..size.columns / 2, motion);
    }

    fn decode_tiles(&mut self, mut r: BitReader) -> Result<()> {
        let tiles = &self.header.tiles;
        let (mut first, mut last) = (0, tiles.count() - 1);
        if tiles.count() > 1 && r.flag()? {
            first = r.bits(tiles.number_bits)? as usize;
            last = r.bits(tiles.number_bits)? as usize;
        }
        if first != self.next_tile || last < first || last >= tiles.count() {
            return Err(DecodeError::Invalid("tiles are out of order"));
        }
        // Tiles can be without any changes in frames that are updates of a reference.
        let is_update = self.header.inter.as_ref().is_some_and(|inter| inter.update.is_some());
        let has_changes: Vec<bool> = match is_update && tiles.count() > 1 {
            true => (first..=last).map(|_| r.flag()).collect::<Result<_>>()?,
            false => vec![true; last + 1 - first],
        };
        r.align();
        let mut data = r.remaining_bytes();
        let context = frame_context(
            &self.sequence,
            &self.header,
            (&self.references, &self.motion_field),
            (&self.cdfs, &self.matrices),
            &self.decoded.blocks,
        );
        for number in first..=last {
            let mut size = data.len();
            if number < last {
                let (head, rest) = data
                    .split_at_checked(tiles.size_bytes)
                    .ok_or(DecodeError::Invalid("a tile is cut off"))?;
                size = head.iter().rev().fold(0, |size, &byte| size << 8 | usize::from(byte)) + 1;
                data = rest;
            }
            if size > data.len() || size == 0 {
                return Err(DecodeError::Invalid("a tile is cut off"));
            }
            let (tile, rest) = data.split_at(size);
            data = rest;
            let (row, column) = (number / tiles.columns(), number % tiles.columns());
            let rows = tiles.row_starts[row]..tiles.row_starts[row + 1];
            let columns = tiles.column_starts[column]..tiles.column_starts[column + 1];
            let symbols = SymbolDecoder::new(tile, self.header.adapt_cdfs);
            let has_changes = has_changes[number - first];
            let (end, symbols) = Tile::new(&context, &mut self.decoded, rows, columns, symbols)
                .decode(has_changes)?;
            if has_changes && symbols.is_exhausted() {
                return Err(DecodeError::Invalid("a tile is cut off"));
            }
            let is_kept = match tiles.kept {
                Some(kept) => number == kept,
                None => number < 8,
            };
            if is_kept {
                self.ends.push(*end);
            }
        }
        self.next_tile = last + 1;
        Ok(())
    }

    /// Runs the filters and puts together what later frames need.
    fn finish(mut self) -> Result<StoredFrame> {
        if self.header.inter.as_ref().is_some_and(InterHeader::is_interpolated) {
            self.interpolate();
        }
        if self.header.inter.as_ref().is_some_and(|inter| inter.is_bridge) {
            self.copy_resized()?;
        }
        self.copy_unchanged();
        let header = &self.header;
        filter_frame(&self.sequence, header, &mut self.decoded);
        let mut cdfs = self.cdfs;
        if let Some(end) = Cdfs::average(&self.ends) {
            cdfs = end;
            cdfs.forget_some_uses();
        }
        let picture = Picture {
            size: header.size,
            bit_depth: self.sequence.info.bit_depth,
            layout: self.sequence.info.layout,
            color: self.color,
            planes: self.decoded.planes,
        };
        let inter = header.inter.as_ref();
        let references = inter.map(|inter: &InterHeader| &inter.references[..]).unwrap_or(&[]);
        let quantization = &header.quantization;
        // Blocks without a segment of their own are in the same one as before.
        let known = known_segments(header, &self.references, &self.decoded.blocks);
        let segments = match known.filter(|_| header.segmentation.keeps_map()) {
            Some(known) => known.clone(),
            None => self.decoded.blocks.map(|block| block.segment),
        };
        Ok(StoredFrame {
            picture: Arc::new(picture),
            kind: header.kind,
            layer: self.layer,
            long_term_id: header.long_term_id,
            is_shown: header.is_shown_now || header.is_shown_later,
            base_index: quantization.base_index,
            chroma_change: quantization.chroma_change(),
            filters: self.header.filters.clone(),
            offset_units: self.decoded.filters.offsets,
            references: references.iter().map(|reference| reference.order).collect(),
            global_motion: inter.map(|inter| inter.global_motion.clone()).unwrap_or_default(),
            cdfs,
            motion: self.decoded.motion,
            segments,
        })
    }
}
