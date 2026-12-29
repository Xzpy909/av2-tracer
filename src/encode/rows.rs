//! Rows of superblocks, which several threads search at the same time.
//!
//! A superblock needs what is on its left, above it, and above the next one. So a thread can start
//! with a row while another one is still busy with the row before. Each row is a small frame of its
//! own, and the lower end of the row above is copied into it.

use super::copies::Finished;
use super::effort::Effort;
use super::plan::Plan;
use super::progress::ImageProgress;
use super::quality::FrameQuality;
use super::repeats::Repeats;
use super::search::{Search, Sources};
use super::{frame_context, tile_areas, NO_ERRORS};
use crate::cdf::Cdfs;
use crate::grid::Grid;
use crate::header::{FrameHeader, FrameSize, SequenceHeader};
use crate::matrices::OwnMatrices;
use crate::motion::MotionField;
use crate::threads::{lock, Shared, Threads};
use crate::tile::{Border, Decoded, Place, Tile};
use std::ops::Range;
use std::sync::Mutex;

/// A row starts with the probabilities after so many superblocks of the row above. The data has
/// those at the end of that row, but nobody wants to wait for them. The choices get a bit worse.
const LEAD: usize = 3;

/// A frame whose blocks are not chosen yet.
pub(super) struct Rows<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    pub source: &'a [Grid<u16>],
    /// See `Search`.
    pub rough: &'a [Grid<u16>],
    pub details: &'a [Grid<f32>],
    pub quality: &'a FrameQuality,
    pub effort: &'a Effort,
    pub progress: &'a ImageProgress,
    /// If blocks can be copied from others.
    pub copies: Option<(&'a Repeats, Finished)>,
}

/// A row of superblocks in a tile.
struct Row<'a> {
    /// The first row of the tile, in units of four luma samples.
    tile_start: usize,
    /// The rows from here to the end of the tile, in units of four luma samples.
    rows: Range<usize>,
    columns: Range<usize>,
    /// The border of the row above, if that is in the same tile.
    above: Option<&'a Shared<Border>>,
    border: &'a Shared<Border>,
}

/// If a thread panics, others do not have to wait for its row.
struct Guard<'a>(&'a Shared<Border>);

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.fail();
        }
    }
}

impl Rows<'_> {
    /// Finds out how to encode the blocks of all tiles. `decoded` has their samples before filters
    /// afterwards.
    pub fn plan(&self, decoded: &mut Decoded, threads: Threads) -> Vec<Plan> {
        let units = self.header.superblock_size / 4;
        let areas: Vec<(Range<usize>, Range<usize>)> = tile_areas(self.header).collect();
        let count = |rows: &Range<usize>| rows.len().div_ceil(units);
        let has_motion = self.copies.is_some();
        let new_borders = |rows| {
            (0..count(rows)).map(|_| Shared::new(Border::new(decoded, has_motion))).collect()
        };
        let borders: Vec<Vec<Shared<Border>>> =
            areas.iter().map(|(rows, _)| new_borders(rows)).collect();
        let mut rows = Vec::new();
        for ((area, columns), borders) in areas.iter().zip(&borders) {
            for (i, border) in borders.iter().enumerate() {
                let above = i.checked_sub(1).map(|above| &borders[above]);
                rows.push(Row {
                    tile_start: area.start,
                    rows: area.start + i * units..area.end,
                    columns: columns.clone(),
                    above,
                    border,
                });
            }
        }
        let decoded = Mutex::new(decoded);
        let mut parts = threads.in_parallel(rows, |row| self.plan_row(&row, &decoded)).into_iter();
        let mut plan_tile = |(rows, _): &(Range<usize>, _)| {
            let mut plan = Plan::default();
            parts.by_ref().take(count(rows)).for_each(|part| plan.append(&part));
            plan
        };
        areas.iter().map(&mut plan_tile).collect()
    }

    fn plan_row(&self, row: &Row, decoded: &Mutex<&mut Decoded>) -> Plan {
        let _guard = Guard(row.border);
        let units = self.header.superblock_size / 4;
        let count = row.columns.len().div_ceil(units);
        // The place of the row in its own frame, which starts there in the whole one
        let top = if row.above.is_some() { units } else { 0 };
        let first = row.rows.start - top;
        let frame = first..first + top + units;

        let mut header = self.header.clone();
        header.size = part_of(&self.header.size, &frame);
        let cdfs = match row.above {
            Some(above) => above.wait_for(|above| above.cdfs.take()),
            None => {
                let reduced = self.sequence.transform.reduced_partitions;
                Box::new(Cdfs::new(header.quantization.base_index, reduced))
            }
        };
        let (own_matrices, motion_field) = (OwnMatrices::default(), MotionField::default());
        let place = Place { first_row: first, rows: self.header.size.rows };
        let context =
            frame_context(self.sequence, &header, &cdfs, &own_matrices, &motion_field, place);
        let layout = self.sequence.info.layout;
        let part_of_plane = |(i, plane): (usize, &Grid<u16>)| {
            let shift = if i > 0 { layout.shifts().1 } else { 0 };
            plane.part((4 * frame.start) >> shift..(4 * frame.end) >> shift)
        };
        let parts = [self.source, self.rough]
            .map(|planes| planes.iter().enumerate().map(part_of_plane).collect::<Vec<_>>());
        let details = self.details.iter().enumerate().map(|(i, details)| {
            let shift = if i > 0 { layout.shifts().1 } else { 0 };
            details.part((frame.start / 2) >> shift..(frame.end / 2) >> shift)
        });
        let details: Vec<Grid<f32>> = details.collect();
        let weights = self.quality.weights.part(frame.start / 2..frame.end / 2);
        let [source, rough] = &parts;
        let segments = &self.quality.segments;
        let mut search =
            Search::new(source, rough, &details, &weights, segments, self.effort, self.progress);
        search.sources = self.copies.as_ref().map(|(repeats, finished)| Sources {
            finished,
            repeats,
            rows: row.tile_start..row.rows.end,
        });
        let mut output = Decoded::new(self.sequence, &header, &[]);
        let rows = 0..row.rows.end.min(frame.end) - first;
        let mut tile = Tile::new(&context, &mut output, rows, row.columns.clone(), search);

        let superblock = |number: usize| {
            let start = row.columns.start + number * units;
            start..start + units
        };
        tile.start_row(top);
        for number in 0..count {
            if let Some(above) = row.above {
                // The others have been copied before.
                let new = if number == 0 { 0 } else { number + 1 }..(number + 2).min(count);
                above.wait_for(|above| {
                    (above.finished >= new.end).then(|| {
                        new.clone().for_each(|i| tile.load_border(top, superblock(i), above));
                    })
                });
            }
            tile.decode_superblock(top, superblock(number).start, true).expect(NO_ERRORS);
            if let Some((_, finished)) = &self.copies {
                let start = superblock(number).start;
                let columns = 4 * start..4 * (start + units);
                let has_color =
                    !self.sequence.partition.separate_chroma && layout.shifts() == (0, 0);
                let planes = &tile.output.planes[..if has_color { layout.planes() } else { 1 }];
                let lines = planes.iter().flat_map(|plane| {
                    (4 * top..4 * (top + units)).flat_map(|y| plane.row(y, columns.clone()))
                });
                finished.add((row.rows.start / units, start / units), lines.copied().collect());
            }
            row.border.change(|border| {
                tile.save_border(top + units, superblock(number), border);
                border.finished = number + 1;
                if border.finished == LEAD.min(count) {
                    border.cdfs = Some(tile.cdfs.clone());
                }
            });
        }
        let plan = tile.symbols.plan;
        let columns = row.columns.start..superblock(count).start;
        lock(decoded).copy_part(first + top, &output, top..top + units, columns, layout);
        plan
    }
}

/// The size of some rows of a frame, which are in units of four samples.
fn part_of(size: &FrameSize, rows: &Range<usize>) -> FrameSize {
    let height = size.height.min(4 * rows.end) - 4 * rows.start;
    FrameSize { height, rows: size.rows.min(rows.end) - rows.start, ..*size }
}
