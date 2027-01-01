//! The filters that run on a whole frame after its tiles are decoded.

pub(crate) mod cdef;
pub(crate) mod deblocking;
pub(crate) mod guided;
pub(crate) mod offset;
pub(crate) mod restoration;
pub(crate) mod stripe;
pub(crate) mod wiener;

use crate::grid::{Band, Grid, HasRows};
use crate::header::{FrameHeader, InterHeader, SequenceHeader};
use crate::threads::{lock, Threads};
use crate::tile::Decoded;
use std::ops::Range;
use std::sync::Mutex;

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

    /// The rows of all stripes in the frame, from the first to the last one.
    pub fn all_stripes(&self) -> Vec<Range<usize>> {
        let regions = self.regions.iter().filter(|region| region.x.start == 0);
        regions.flat_map(restoration::stripes).collect()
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

/// How many rows above and below a stripe the filters use.
const REACH: usize = 4;

/// The samples around the places where stripes end: for each stripe the last rows of it, and the
/// first ones of the next.
fn keep_edges(samples: &Grid<u16>, stripes: &[Range<usize>], shift: usize) -> Grid<u16> {
    let mut data = Vec::with_capacity(stripes.len() * 2 * REACH * samples.stride());
    for rows in stripes {
        let end = rows.end >> shift;
        for row in end - REACH..end + REACH {
            // There is nothing that counts after the last row.
            data.extend_from_slice(samples.row(row.min(samples.rows() - 1), 0..samples.stride()));
        }
    }
    Grid::from_data(samples.stride(), data)
}

/// A copy of the first columns of a stripe, with some rows above and below. The edges are all of
/// them and the number of the stripe.
fn with_edges(
    band: &Band<u16>,
    (edges, number): (&Grid<u16>, usize),
    columns: usize,
    old: Grid<u16>,
) -> Grid<u16> {
    let (rows, stride) = (band.rows.clone(), edges.stride());
    let above = if number > 0 { REACH } else { 0 };
    let mut samples = old.resized(rows.len() + 2 * REACH, stride, 0);
    samples.move_to(rows.start - above);
    for i in 0..above {
        let row = edges.row((number - 1) * 2 * REACH + i, 0..columns);
        samples.row_mut(rows.start - above + i, 0..columns).copy_from_slice(row);
    }
    for row in rows.clone() {
        samples.row_mut(row, 0..columns).copy_from_slice(band.row(row, 0..columns));
    }
    for i in 0..REACH {
        let row = edges.row((2 * number + 1) * REACH + i, 0..columns);
        samples.row_mut(rows.end + i, 0..columns).copy_from_slice(row);
    }
    samples
}

/// Runs all filters that a frame uses.
pub(crate) fn filter_frame(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    decoded: &mut Decoded,
    threads: Threads,
) {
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
    deblocking::filter(&context, &mut planes, threads);

    let restores = filters.restoration.iter().any(Option::is_some) || filters.guided.is_some();
    if filters.cdef.is_some() || filters.sample_offsets.iter().any(Option::is_some) || restores {
        // The other filters use samples that only went through the first one. Outside of its own
        // rows, a stripe needs only few of them, so stripes do not depend on each other.
        let stripes = context.all_stripes();
        let edges: Vec<Grid<u16>> = planes
            .iter()
            .enumerate()
            .map(|(plane, samples)| keep_edges(samples, &stripes, context.shifts(plane).1))
            .collect();
        let mut bands: Vec<Vec<Band<u16>>> = stripes.iter().map(|_| Vec::new()).collect();
        for (plane, samples) in planes.iter_mut().enumerate() {
            let (_, shift) = context.shifts(plane);
            let ends = stripes.iter().map(|rows| rows.end >> shift);
            bands.iter_mut().zip(samples.bands(ends)).for_each(|(bands, band)| bands.push(band));
        }
        let restorer = restores.then(|| restoration::Restorer::new(&context));
        let columns = 4 * context.header.size.columns;
        // Memory for each thread.
        let memory: Mutex<Vec<(Vec<Grid<u16>>, restoration::Source)>> = Mutex::default();
        let work: Vec<_> = stripes.into_iter().zip(bands).enumerate().collect();
        threads.in_parallel(work, |(number, (rows, mut bands))| {
            let (mut deblocked, mut source) = lock(&memory).pop().unwrap_or_default();
            deblocked.resize_with(bands.len(), Grid::default);
            for (plane, band) in bands.iter().enumerate() {
                let (shift_x, shift_y) = context.shifts(plane);
                let old = std::mem::take(&mut deblocked[plane]);
                let edges = (&edges[plane], number);
                deblocked[plane] = with_edges(band, edges, columns >> shift_x, old);
                debug_assert_eq!(band.rows.start, rows.start >> shift_y);
            }
            cdef::filter(&context, &deblocked, &mut bands, &rows);
            offset::filter(&context, &deblocked[0], &mut bands, &rows);
            if let Some(restorer) = &restorer {
                restorer.filter(&deblocked, &mut bands, &rows, &mut source);
            }
            lock(&memory).push((deblocked, source));
        });
    }
    decoded.planes = planes;
}
