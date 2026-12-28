//! Puts the parts together: takes packets and gives frames.

use crate::bits::BitReader;
use crate::cdf::Cdfs;
use crate::error::{DecodeError, Result};
use crate::filter::filter_frame;
use crate::frame::{Frame, Picture};
use crate::header::{FrameHeader, KnownHeaders, MultiFrameHeader, SequenceHeader, StreamInfo};
use crate::obu::{read_obu, Obu, ObuKind};
use crate::tile::{Decoded, FrameContext, Tile};
use std::sync::Arc;

/// Decodes AV2 video. For now this works for intra frames only.
///
/// Pass the data of each packet to [`decode`](Self::decode), in the order of the file. After an
/// error, go on with the next packet.
pub struct Decoder {
    max_samples: usize,
    headers: KnownHeaders,
    /// Whether the video has its own quantization matrices.
    has_own_matrices: bool,
    /// A frame of which some tiles are still missing.
    current: Option<Current>,
    /// The frames to give out for this packet.
    shown: Vec<Frame>,
}

/// A frame that is being decoded.
struct Current {
    sequence: Arc<SequenceHeader>,
    header: FrameHeader,
    /// The probabilities for the start of each tile.
    cdfs: Cdfs,
    decoded: Decoded,
    next_tile: usize,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// A decoder that has not seen any data yet.
    pub fn new() -> Self {
        Decoder {
            max_samples: 16384 * 16384,
            headers: KnownHeaders::default(),
            has_own_matrices: false,
            current: None,
            shown: Vec::new(),
        }
    }

    /// Frames with more luma samples than this give an error. The default is 16384 * 16384.
    ///
    /// A few bytes are enough to ask for a very large frame, so this keeps damaged files from
    /// using up the memory.
    pub fn set_max_samples(&mut self, max_samples: usize) {
        self.max_samples = max_samples;
    }

    /// Decodes a packet of a video, which is called a temporal unit. Usually this gives one
    /// frame.
    pub fn decode(&mut self, data: &[u8]) -> Result<Vec<Frame>, DecodeError> {
        let result = self.decode_unit(data);
        let shown = std::mem::take(&mut self.shown);
        self.current = None;
        result.map(|()| shown)
    }

    fn decode_unit(&mut self, mut data: &[u8]) -> Result<()> {
        while !data.is_empty() {
            let (obu, rest) = read_obu(data)?;
            data = rest;
            self.decode_obu(&obu)?;
        }
        self.check_complete()
    }

    fn check_complete(&self) -> Result<()> {
        match self.current {
            Some(_) => Err(DecodeError::Invalid("some tiles of a frame are missing")),
            None => Ok(()),
        }
    }

    fn decode_obu(&mut self, obu: &Obu) -> Result<()> {
        if obu.layer > 0 || obu.stream > 0 {
            return Err(DecodeError::Unsupported("several layers"));
        }
        match obu.kind {
            ObuKind::SequenceHeader => {
                self.headers.add_sequence(SequenceHeader::parse(obu.payload)?);
            }
            ObuKind::MultiFrameHeader => {
                self.headers.add_multi(MultiFrameHeader::parse(obu.payload)?);
            }
            ObuKind::QuantizationMatrix => self.has_own_matrices = true,
            ObuKind::ClosedLoopKey | ObuKind::OpenLoopKey | ObuKind::TileGroup => {
                self.decode_tile_group(obu)?;
            }
            ObuKind::OtherFrame => return Err(DecodeError::Unsupported("inter frames")),
            ObuKind::TemporalDelimiter | ObuKind::Other => {}
        }
        Ok(())
    }

    /// Decodes some or all tiles of a frame. The first group starts with the header of the frame.
    fn decode_tile_group(&mut self, obu: &Obu) -> Result<()> {
        let mut r = BitReader::new(obu.payload);
        let is_first = r.flag()?;
        if is_first {
            self.check_complete()?;
            self.start_frame(&mut r, obu.kind)?;
        } else if r.flag()? {
            // A copy of the header.
            let (_, header) = FrameHeader::parse(&mut r, obu.kind, &self.headers)?;
            if self.current.as_ref().map(|current| &current.header) != Some(&header) {
                return Err(DecodeError::Invalid("the header changed within a frame"));
            }
        }
        let current = self.current.as_mut();
        let current = current.ok_or(DecodeError::Invalid("tiles without a frame header"))?;
        current.decode_tiles(r)?;
        if current.next_tile == current.header.tiles.count() {
            self.shown.extend(self.current.take().and_then(Current::finish));
        }
        Ok(())
    }

    /// Reads the header of a frame.
    fn start_frame(&mut self, r: &mut BitReader, kind: ObuKind) -> Result<()> {
        let (sequence, header) = FrameHeader::parse(r, kind, &self.headers)?;
        if header.size.width.saturating_mul(header.size.height) > self.max_samples {
            return Err(DecodeError::Unsupported("the frame is larger than allowed"));
        }
        let quantization = &header.quantization;
        if self.has_own_matrices && quantization.matrix_levels.is_some() {
            return Err(DecodeError::Unsupported("quantization matrices in the video"));
        }
        let reduced_partitions = sequence.transform.reduced_partitions;
        let cdfs = Cdfs::new(quantization.base_index, reduced_partitions);
        let decoded = Decoded::new(&sequence, &header);
        self.current = Some(Current { sequence, header, cdfs, decoded, next_tile: 0 });
        Ok(())
    }
}

impl Current {
    fn decode_tiles(&mut self, mut r: BitReader) -> Result<()> {
        let tiles = &self.header.tiles;
        let (mut first, mut last) = (0, tiles.count() - 1);
        if tiles.count() > 1 && r.flag()? {
            first = r.bits(tiles.number_bits)? as usize;
            last = r.bits(tiles.number_bits)? as usize;
        }
        r.align();
        if first != self.next_tile || last < first || last >= tiles.count() {
            return Err(DecodeError::Invalid("tiles are out of order"));
        }
        let mut data = r.remaining_bytes();
        let context =
            FrameContext { sequence: &self.sequence, header: &self.header, cdfs: &self.cdfs };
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
            Tile::new(&context, &mut self.decoded, rows, columns, tile).decode()?;
        }
        self.next_tile = last + 1;
        Ok(())
    }

    /// Runs the filters and gives the frame, if it is one to show.
    fn finish(mut self) -> Option<Frame> {
        filter_frame(&self.sequence, &self.header, &mut self.decoded);
        let picture = Picture {
            size: self.header.size,
            bit_depth: self.sequence.info.bit_depth,
            layout: self.sequence.info.layout,
            planes: self.decoded.planes,
        };
        self.header.show_frame.then(|| Frame { picture: Arc::new(picture) })
    }
}

/// Reads the properties of a video from the start of its data, without decoding anything.
pub fn read_info(mut data: &[u8]) -> Result<StreamInfo, DecodeError> {
    while !data.is_empty() {
        let (obu, rest) = read_obu(data)?;
        if obu.kind == ObuKind::SequenceHeader {
            return Ok(SequenceHeader::parse(obu.payload)?.info);
        }
        data = rest;
    }
    Err(DecodeError::Invalid("there is no sequence header"))
}
