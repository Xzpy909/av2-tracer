//! Rows of superblocks, which several threads search at the same time.
//!
//! A superblock needs what is on its left, above it, and above the next one. So a thread can start
//! with a row while another one is still busy with the row before. Each row has its own part of the
//! frame, and the lower end of the row above is copied into it.

use super::copies::Finished;
use super::effort::Effort;
use super::frame::{tile_areas, NO_ERRORS};
use super::plan::Plan;
use super::progress::ImageProgress;
use super::quality::FrameQuality;
use super::repeats::Repeats;
use super::search::{MotionSources, Search, Sources};
use super::threads::Threads;
use crate::grid::Grid;
use crate::threads::lock;
use crate::tile::{Border, Decoded, FrameContext, Tile};
use std::ops::Range;
use std::sync::Mutex;

/// Each row stays so many superblocks behind the one above, and starts with the probabilities that
/// are there then. The data has those at the end of that row, but nobody wants to wait for them. The
/// choices get a bit worse.
pub(super) const LEAD: usize = 3;

/// A frame whose blocks are not chosen yet.
pub(super) struct Rows<'a> {
    pub context: &'a FrameContext<'a>,
    pub source: &'a [Grid<u16>],
    /// See `Search`.
    pub rough: &'a [Grid<u16>],
    pub details: &'a [Grid<f32>],
    pub quality: &'a FrameQuality,
    pub effort: &'a Effort,
    pub progress: &'a ImageProgress,
    /// If blocks can be copied from others.
    pub copies: Option<(&'a Repeats, Finished)>,
    /// If they can be predicted from other frames.
    pub motion: Option<&'a MotionSources<'a>>,
}

/// The state of a row of superblocks.
enum Row<'a> {
    /// The room for its part of the frame, which is empty.
    Waiting(&'a mut Decoded),
    /// The search, and the number of superblocks that are done.
    InWork(Box<Tile<'a, Search<'a>>>, usize),
    Done(Plan),
}

impl Rows<'_> {
    /// Finds out how to encode the blocks of all tiles. `decoded` has their samples before filters
    /// afterwards.
    pub fn plan(&self, decoded: &mut Decoded, threads: &Threads) -> Vec<Plan> {
        let areas = tile_areas(self.context.header).collect();
        let decoded = Mutex::new(decoded);
        threads.in_parallel(areas, |area| self.plan_tile(area, &decoded, threads))
    }

    fn plan_tile(
        &self,
        (rows, columns): (Range<usize>, Range<usize>),
        decoded: &Mutex<&mut Decoded>,
        threads: &Threads,
    ) -> Plan {
        let FrameContext { sequence, header, .. } = *self.context;
        let units = header.superblock_size / 4;
        let starts: Vec<usize> = rows.clone().step_by(units).collect();
        let new_border = |_| Mutex::new(Border::new(&lock(decoded), header.has_vectors()));
        let borders: Vec<Mutex<Border>> = starts.iter().map(new_border).collect();
        // Rows use the memory of others that are done.
        let unused: Mutex<Vec<Decoded>> = Mutex::default();
        let mut outputs: Vec<Decoded> = starts.iter().map(|_| Decoded::empty()).collect();
        let waiting = outputs.iter_mut().map(Row::Waiting).collect();
        let count = columns.len().div_ceil(units);
        let found = threads.in_rows(waiting, count, LEAD, |number, row: &mut Row| {
            let start = starts[number];
            let above = number.checked_sub(1).map(|above| &borders[above]);
            let (mut tile, done) = match std::mem::replace(row, Row::Done(Plan::default())) {
                Row::Waiting(output) => {
                    // The units above are only for what comes from the border.
                    let first = if above.is_some() { start - units } else { start };
                    let own = first..start + units;
                    let memory = lock(&unused).pop().unwrap_or_else(Decoded::empty);
                    *output = Decoded::for_rows(sequence, header, &own, memory);
                    let own = first..own.end.min(rows.end);
                    let search = self.new_search(rows.start..rows.end);
                    let tile = Tile::new(self.context, output, own, columns.clone(), search);
                    let mut tile = Box::new(tile);
                    if let Some(cdfs) = above.and_then(|above| lock(above).cdfs.take()) {
                        tile.cdfs = cdfs;
                    }
                    tile.start_row(start);
                    (tile, 0)
                }
                Row::InWork(tile, done) => (tile, done),
                Row::Done(_) => unreachable!("there are no superblocks left"),
            };
            self.plan_superblock(&mut tile, (start, done), above, &borders[number]);
            *row = if done + 1 < count {
                Row::InWork(tile, done + 1)
            } else {
                let columns = columns.start..columns.start + count * units;
                let layout = sequence.info.layout;
                lock(decoded).copy_part(tile.output, start..start + units, columns, layout);
                lock(&unused).push(std::mem::replace(tile.output, Decoded::empty()));
                Row::Done(tile.symbols.plan)
            };
        });
        let mut plan = Plan::default();
        for row in found {
            if let Row::Done(part) = row {
                plan.append(&part);
            }
        }
        plan
    }

    /// The search for a row in a tile with these rows.
    fn new_search(&self, rows: Range<usize>) -> Search<'_> {
        let FrameQuality { weights, segments } = self.quality;
        let (effort, progress) = (self.effort, self.progress);
        let mut search =
            Search::new(self.source, self.rough, self.details, weights, segments, effort, progress);
        let copies = self.copies.as_ref();
        search.sources = copies.map(|(repeats, finished)| Sources { finished, repeats, rows });
        search.motion_sources = self.motion;
        search
    }

    /// Finds out how to encode the blocks of a superblock. Its place is the row in the frame, and the
    /// number in that row. `border` is the lower end of the row, and `above` that of the one before.
    fn plan_superblock(
        &self,
        tile: &mut Tile<Search>,
        (row, number): (usize, usize),
        above: Option<&Mutex<Border>>,
        border: &Mutex<Border>,
    ) {
        let FrameContext { sequence, header, .. } = *self.context;
        let units = header.superblock_size / 4;
        let start = tile.columns.start;
        let count = tile.columns.len().div_ceil(units);
        let superblock = |number: usize| start + number * units..start + (number + 1) * units;
        if let Some(above) = above {
            // The others have been copied before.
            let above = lock(above);
            let new = if number == 0 { 0 } else { number + 1 }..(number + 2).min(count);
            new.for_each(|i| tile.load_border(row, superblock(i), &above));
        }
        let columns = superblock(number);
        tile.decode_superblock(row, columns.start, true).expect(NO_ERRORS);
        if let Some((_, finished)) = &self.copies {
            let layout = sequence.info.layout;
            let has_color = !sequence.partition.separate_chroma && layout.shifts() == (0, 0);
            let planes = &tile.output.planes[..if has_color { layout.planes() } else { 1 }];
            let samples = 4 * columns.start..4 * columns.end;
            let lines = planes.iter().flat_map(|plane| {
                (4 * row..4 * (row + units)).flat_map(|y| plane.row(y, samples.clone()))
            });
            finished.add((row / units, columns.start / units), lines.copied().collect());
        }
        let mut border = lock(border);
        tile.save_border(row + units, columns, &mut border);
        if number + 1 == LEAD.min(count) {
            border.cdfs = Some(tile.cdfs.clone());
        }
    }
}
