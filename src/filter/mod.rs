//! The filters that run on a whole frame after its tiles are decoded.

pub(crate) mod cdef;
pub(crate) mod deblocking;
pub(crate) mod guided;
pub(crate) mod offset;
pub(crate) mod restoration;
pub(crate) mod stripe;
pub(crate) mod wiener;

use crate::grid::Grid;
use crate::header::{FrameHeader, InterHeader, SequenceHeader};
use crate::tile::Decoded;
use std::ops::Range;

/// A part of a plane or frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Area {
    pub x: Range<usize>,
    pub y: Range<usize>,
}

impl Area {
    /// The same part in a plane with fewer samples.
    pub fn shifted(&self, (x, y): (usize, usize)) -> Self {
        Area { x: self.x.start >> x..self.x.end >> x, y: self.y.start >> y..self.y.end >> y }
    }
}

/// What the filters need to know about a frame.
pub(crate) struct Context<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    pub decoded: &'a Decoded,
    pub bit_depth: u8,
    /// The areas whose filters only use their own samples: the tiles, or the whole frame.
    pub regions: Vec<Area>,
}

impl<'a> Context<'a> {
    pub fn new(
        sequence: &'a SequenceHeader,
        header: &'a FrameHeader,
        decoded: &'a Decoded,
    ) -> Self {
        let regions = if sequence.filters.across_tiles {
            vec![Area { x: 0..4 * header.size.columns, y: 0..4 * header.size.rows }]
        } else {
            tiles(header)
        };
        Context { sequence, header, decoded, bit_depth: sequence.info.bit_depth, regions }
    }

    pub fn shifts(&self, plane: usize) -> (usize, usize) {
        if plane > 0 {
            self.sequence.info.layout.shifts()
        } else {
            (0, 0)
        }
    }

    /// Whether a block has no loss. The position is in units of four luma samples.
    fn is_lossless(&self, plane: usize, row: usize, column: usize) -> bool {
        if plane > 0 {
            self.decoded.chroma[(row, column)].quantizer.lossless
        } else {
            self.decoded.blocks[(row, column)].quantizer.lossless
        }
    }
}

/// All tiles, in samples of the first plane.
pub(crate) fn tiles(header: &FrameHeader) -> Vec<Area> {
    let starts = &header.tiles;
    let samples = |ends: &[usize]| 4 * ends[0]..4 * ends[1];
    starts
        .row_starts
        .windows(2)
        .flat_map(|rows| {
            let columns = starts.column_starts.windows(2);
            columns.map(move |columns| Area { x: samples(columns), y: samples(rows) })
        })
        .collect()
}

/// Runs all filters that a frame uses.
pub(crate) fn filter_frame(sequence: &SequenceHeader, header: &FrameHeader, decoded: &mut Decoded) {
    let filters = &header.filters;
    let mut planes = std::mem::take(&mut decoded.planes);
    let context = Context::new(sequence, header, decoded);
    if header.inter.as_ref().is_some_and(InterHeader::is_interpolated) {
        if header.deblocks_interpolation {
            deblocking::filter_interpolated(&context, &mut planes);
        }
        decoded.planes = planes;
        return;
    }
    deblocking::filter(&context, &mut planes);

    let restores = filters.restoration.iter().any(Option::is_some) || filters.guided.is_some();
    if filters.cdef.is_some() || filters.sample_offsets.iter().any(Option::is_some) || restores {
        // The other filters use samples that only went through the first one.
        let deblocked: Vec<Grid<u16>> = planes.clone();
        cdef::filter(&context, &deblocked, &mut planes);
        offset::filter(&context, &deblocked[0], &mut planes);
        if restores {
            restoration::filter(&context, &deblocked, &mut planes);
        }
    }
    decoded.planes = planes;
}
