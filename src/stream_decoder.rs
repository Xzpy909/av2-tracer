//! Decodes the OBUs of a single video.

use crate::bits::BitReader;
use crate::cdf::Cdfs;
use crate::error::{DecodeError, Result};
use crate::filter::filter_frame;
use crate::frame::Picture;
use crate::header::{
    parse_models, ColorInfo, ExistingFrame, FrameHeader, FrameKind, Grain, InterHeader,
    KnownHeaders, MultiFrameHeader, SequenceHeader, Slot, Slots, StoredFrame,
};
use crate::matrices::OwnMatrices;
use crate::motion::{self, MotionField, SavedVectors};
use crate::obu::{Layer, Obu, ObuKind};
use crate::output::Shown;
use crate::symbol::SymbolDecoder;
use crate::threads::Threads;
use crate::tile::{keeps_cdfs, start_cdfs, Decoded, FrameContext, Tile};
use crate::tile_threads::{self, Canvases, TileData};
use std::sync::Arc;

/// Decodes one of the videos of a stream. Usually there is only one.
pub(crate) struct StreamDecoder {
    /// How many threads work on a frame.
    pub threads: Threads,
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
    /// Memory of earlier frames.
    memory: Memory,
    /// The frames to give out.
    pub shown: Shown,
    /// How many frames of this packet were decoded, or shown again.
    pub frame_count: usize,
}

/// What is left of earlier frames. Getting new memory from the system for each of them would take
/// longer.
#[derive(Default)]
struct Memory {
    decoded: Option<Decoded>,
    motion_field: MotionField,
    canvases: Canvases,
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

impl StreamDecoder {
    pub fn new(threads: Threads) -> Self {
        StreamDecoder {
            threads,
            headers: KnownHeaders::default(),
            matrices: OwnMatrices::default(),
            slots: Slots::default(),
            colors: [None; 8],
            new_colors: 0,
            open_key: None,
            is_first: true,
            current: None,
            memory: Memory::default(),
            shown: Shown { frames: Vec::new(), threads },
            frame_count: 0,
        }
    }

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
                let place = sequence.layers.place(order, obu.layer);
                self.show_now(&slot.frame.picture, existing.grain.as_ref(), version, place);
            }
            None => {
                self.slots.slots[existing.slot] = Some(Slot { grain: existing.grain, ..slot });
                self.slots.show_with_others(existing.slot, &mut self.shown);
            }
        }
        Ok(())
    }

    fn show_now(&mut self, picture: &Arc<Picture>, grain: Option<&Grain>, version: u8, place: i64) {
        self.slots.show_before(Some(place), &mut self.shown);
        self.shown.add(picture, grain, version);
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
            current.decode_tiles(r, self.threads, &self.memory.canvases)?;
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
        let motion_field = motion::estimate(
            &sequence,
            &header,
            &references,
            std::mem::take(&mut self.memory.motion_field),
            self.threads,
        );
        let interpolation = header.inter.as_ref().and_then(|inter| inter.interpolation);
        if interpolation.is_some() && motion_field.pair.is_none() {
            return Err(DecodeError::Invalid("there are no frames to interpolate between"));
        }
        let old = self.memory.decoded.take().unwrap_or_else(Decoded::empty);
        let decoded = Decoded::with_memory(&sequence, &header, &references, old, self.threads);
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
        let (frame, memory) = current.finish(self.threads)?;
        (self.memory.decoded, self.memory.motion_field) = (Some(memory.0), memory.1);
        let frame = Arc::new(frame);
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
            self.show_now(&picture, grain.as_ref(), version, place);
        }
        Ok(())
    }
}

impl Current {
    /// Makes the whole frame from two references.
    fn interpolate(&mut self) {
        let context = FrameContext::new(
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
        let context = FrameContext::new(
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

    fn decode_tiles(
        &mut self,
        mut r: BitReader,
        threads: Threads,
        canvases: &Canvases,
    ) -> Result<()> {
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
        let context = FrameContext::new(
            &self.sequence,
            &self.header,
            (&self.references, &self.motion_field),
            (&self.cdfs, &self.matrices),
            &self.decoded.blocks,
        );
        let mut waiting = Vec::new();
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
            if threads.count() > 1 {
                waiting.push(TileData { symbols, rows, columns, has_changes });
                continue;
            }
            let (end, symbols) = Tile::new(&context, &mut self.decoded, rows, columns, symbols)
                .decode(has_changes)?;
            if has_changes && symbols.is_exhausted() {
                return Err(DecodeError::Invalid("a tile is cut off"));
            }
            if keeps_cdfs(&self.header, number) {
                self.ends.push(*end);
            }
        }
        if threads.count() > 1 {
            let ends = tile_threads::decode_tiles(
                &context,
                &mut self.decoded,
                waiting,
                canvases,
                threads,
            )?;
            if ends.iter().any(|&(_, is_too_short)| is_too_short) {
                return Err(DecodeError::Invalid("a tile is cut off"));
            }
            let kept = (first..).zip(ends).filter(|&(tile, _)| keeps_cdfs(&self.header, tile));
            self.ends.extend(kept.map(|(_, (end, _))| *end));
        }
        self.next_tile = last + 1;
        Ok(())
    }

    /// Runs the filters and puts together what later frames need. This also gives back memory.
    fn finish(mut self, threads: Threads) -> Result<(StoredFrame, (Decoded, MotionField))> {
        if self.header.inter.as_ref().is_some_and(InterHeader::is_interpolated) {
            self.interpolate();
        }
        if self.header.inter.as_ref().is_some_and(|inter| inter.is_bridge) {
            self.copy_resized()?;
        }
        self.copy_unchanged();
        let header = &self.header;
        filter_frame(&self.sequence, header, &mut self.decoded, threads);
        let stored = StoredFrame::new(
            &self.sequence,
            header,
            &self.references,
            (self.layer, self.color),
            (self.cdfs, &self.ends),
            &mut self.decoded,
        );
        Ok((stored, (self.decoded, self.motion_field)))
    }
}
