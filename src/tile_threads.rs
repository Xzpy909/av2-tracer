//! Decodes the tiles of a frame on several threads.
//!
//! Each tile has one thread that reads its symbols, because each symbol depends on the ones before.
//! Meanwhile, others draw its rows of superblocks. A superblock needs what is on its left, above it
//! and above the next one, so a thread can start with a row while another one is still busy with
//! the row before. The lower end of that row is copied for it.

use crate::block::PartInfo;
use crate::cdf::Cdfs;
use crate::error::Result;
use crate::grid::{Band, Grid};
use crate::motion::SavedVectors;
use crate::symbol::SymbolDecoder;
use crate::threads::{lock, Shared, Threads};
use crate::tile::{Border, Decoded, FrameContext, Recorder, Replay, Superblock, Tile};
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Mutex;

/// So many rows above a superblock are used for it, or fewer, in units of four luma samples.
const ROWS_ABOVE: usize = 4;

/// Copies can read samples after the last row, even if they do not need them.
const ROWS_BELOW: usize = 4;

/// A tile that was not decoded yet.
pub(crate) struct TileData<'a> {
    pub symbols: SymbolDecoder<'a>,
    /// The part of the frame, in units of four luma samples.
    pub rows: Range<usize>,
    pub columns: Range<usize>,
    /// Whether not all superblocks are copies.
    pub has_changes: bool,
}

/// What is left after a tile: the probabilities, and whether the data was too short.
pub(crate) type TileEnd = (Box<Cdfs>, bool);

/// Some rows of a tile that one thread draws.
struct Strip {
    tile: usize,
    rows: Range<usize>,
    /// Whether the strip before is above this one.
    has_above: bool,
    notes: Shared<Notes>,
    border: Shared<Border>,
}

/// The superblocks of a strip that were read but not drawn yet.
#[derive(Default)]
struct Notes {
    superblocks: VecDeque<Superblock>,
    /// Whether there will not be any more.
    is_over: bool,
}

/// The place of a row of superblocks in the frame.
struct Target<'a> {
    planes: Vec<Band<'a, u16>>,
    motion: Band<'a, SavedVectors>,
    parts: Vec<Band<'a, PartInfo>>,
}

/// If a thread panics, others do not have to wait for it.
struct Guard<'a>(&'a [Strip]);

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            for strip in self.0 {
                strip.notes.fail();
                strip.border.fail();
            }
        }
    }
}

struct Work<'a, 'b> {
    context: &'a FrameContext<'a>,
    tiles: &'a [(Range<usize>, Range<usize>)],
    strips: &'a [Strip],
    targets: &'a [Mutex<Target<'b>>],
}

/// Decodes some tiles. The results are in the same order.
pub(crate) fn decode_tiles(
    context: &FrameContext,
    decoded: &mut Decoded,
    data: Vec<TileData>,
    threads: Threads,
) -> Result<Vec<TileEnd>> {
    let header = context.header;
    let units = header.superblock_size / 4;
    let tiles: Vec<_> = data.iter().map(|tile| (tile.rows.clone(), tile.columns.clone())).collect();
    let mut strips = Vec::new();
    for (tile, (rows, _)) in tiles.iter().enumerate() {
        // Copies in intra frames can come from anywhere in the tile.
        let has_far_copies = header.is_intra() && header.block_copy.is_some();
        let step = if has_far_copies { rows.len().max(1) } else { units };
        for start in rows.clone().step_by(step) {
            strips.push(Strip {
                tile,
                rows: start..(start + step).min(rows.end),
                has_above: start > rows.start,
                notes: Shared::default(),
                border: Shared::new(Border::new(decoded, false)),
            });
        }
    }

    // The threads that draw change all of these, and those that read do not need them.
    let mut planes = std::mem::take(&mut decoded.planes);
    let mut motion = std::mem::take(&mut decoded.motion);
    let mut parts = std::mem::take(&mut decoded.parts);
    let shift_y = context.sequence.info.layout.shifts().1;
    let ends = || (1..=decoded.blocks.rows() / units).map(move |number| number * units);
    fn divide<T: Copy>(
        grids: &mut [Grid<T>],
        ends: impl Fn(usize) -> Vec<usize>,
    ) -> Vec<std::vec::IntoIter<Band<'_, T>>> {
        grids.iter_mut().enumerate().map(|(i, grid)| grid.bands(ends(i)).into_iter()).collect()
    }
    let shift = |plane: usize| if plane > 0 { shift_y } else { 0 };
    let mut plane_bands =
        divide(&mut planes, |plane| ends().map(|end| (4 * end) >> shift(plane)).collect());
    let mut part_bands =
        divide(&mut parts, |plane| ends().map(|end| end >> shift(plane)).collect());
    let targets: Vec<Mutex<Target>> = motion
        .bands(ends().map(|end| end / 2))
        .into_iter()
        .map(|motion| {
            Mutex::new(Target {
                planes: plane_bands.iter_mut().filter_map(Iterator::next).collect(),
                motion,
                parts: part_bands.iter_mut().filter_map(Iterator::next).collect(),
            })
        })
        .collect();

    let work = Work { context, tiles: &tiles, strips: &strips, targets: &targets };
    let count = threads.count().min(tiles.len() + strips.len());
    let ends: Vec<Mutex<Option<Result<TileEnd>>>> =
        tiles.iter().map(|_| Mutex::new(None)).collect();
    let is_only = tiles.len() == 1;
    {
        let decoded = Mutex::new(&mut *decoded);
        let unread = Mutex::new(data.into_iter().enumerate());
        let undrawn = Mutex::new(0..strips.len());
        threads.in_parallel(vec![(); count], |()| {
            loop {
                let next = lock(&unread).next();
                let Some((number, data)) = next else { break };
                let end = if is_only {
                    work.read_tile(number, data, &mut lock(&decoded))
                } else {
                    let mut own = Decoded::for_reading(
                        context.sequence,
                        header,
                        context.references,
                        data.rows.clone(),
                    );
                    let columns = data.columns.clone();
                    let end = work.read_tile(number, data, &mut own);
                    lock(&decoded).take_tile(
                        own,
                        tiles[number].0.clone(),
                        columns,
                        context.sequence.info.layout,
                    );
                    end
                };
                *lock(&ends[number]) = Some(end);
            }
            work.draw_strips(&undrawn);
        });
    }
    drop(targets);
    drop((plane_bands, part_bands));
    (decoded.planes, decoded.motion, decoded.parts) = (planes, motion, parts);
    let inside = |end: Mutex<_>| end.into_inner().expect("no thread has panicked");
    ends.into_iter().map(|end| inside(end).expect("all tiles were read")).collect()
}

impl Work<'_, '_> {
    /// Reads the symbols of a tile. `output` gets what the filters need to know about its blocks.
    fn read_tile(&self, number: usize, data: TileData, output: &mut Decoded) -> Result<TileEnd> {
        let first = self.strips.partition_point(|strip| strip.tile < number);
        let end = self.strips.partition_point(|strip| strip.tile <= number);
        let strips = &self.strips[first..end];
        let _guard = Guard(strips);
        let result = self.read_strips(strips, data, output);
        strips.iter().for_each(|strip| strip.notes.change(|notes| notes.is_over = true));
        result
    }

    fn read_strips(
        &self,
        strips: &[Strip],
        data: TileData,
        output: &mut Decoded,
    ) -> Result<TileEnd> {
        let units = self.context.header.superblock_size / 4;
        let TileData { symbols, rows, columns, has_changes } = data;
        let symbols = Recorder::new(symbols);
        let mut tile = Tile::new(self.context, output, rows, columns.clone(), symbols);
        for strip in strips {
            for row in strip.rows.clone().step_by(units) {
                tile.start_row(row);
                for column in columns.clone().step_by(units) {
                    let superblock = tile.read_superblock(row, column, has_changes)?;
                    strip.notes.change(|notes| notes.superblocks.push_back(superblock));
                }
            }
        }
        let is_too_short = has_changes && tile.symbols.symbols.is_exhausted();
        Ok((tile.cdfs, is_too_short))
    }

    /// Draws strips until there are none left.
    fn draw_strips(&self, undrawn: &Mutex<Range<usize>>) {
        let FrameContext { sequence, header, .. } = *self.context;
        let next = || lock(undrawn).next().map(|number| (number, &self.strips[number]));
        let Some(mut current) = next() else { return };
        let units = header.superblock_size / 4;
        let longest = self.strips.iter().map(|strip| strip.rows.len().next_multiple_of(units));
        let rows = ROWS_ABOVE + longest.max().unwrap_or(0) + ROWS_BELOW;
        let mut output = Decoded::for_drawing(sequence, header, rows);
        let mut tile = Tile::new(self.context, &mut output, 0..0, 0..0, Replay::default());
        loop {
            let (number, strip) = current;
            let _guard = Guard(std::slice::from_ref(strip));
            (tile.rows, tile.columns) = self.tiles[strip.tile].clone();
            if self.draw_strip(number, strip, &mut tile).is_some() {
                self.copy_strip(strip, &tile);
            }
            let Some(next) = next() else { break };
            current = next;
        }
    }

    /// Gives nothing if there was an error in the symbols.
    fn draw_strip(&self, number: usize, strip: &Strip, tile: &mut Tile<Replay>) -> Option<()> {
        let units = self.context.header.superblock_size / 4;
        let columns = tile.columns.clone();
        let count = columns.len().div_ceil(units);
        let superblock = |number: usize| {
            let start = columns.start + number * units;
            start..start + units
        };
        let above = strip.has_above.then(|| &self.strips[number - 1].border);
        let has_below = strip.rows.end < tile.rows.end;
        let top = strip.rows.start;
        tile.move_to(if above.is_some() { top - ROWS_ABOVE } else { top });
        for row in strip.rows.clone().step_by(units) {
            for i in 0..count {
                let notes = strip.notes.wait_for(|notes| {
                    let next = notes.superblocks.pop_front();
                    (next.is_some() || notes.is_over).then_some(next)
                })?;
                if let Some(above) = above {
                    // The others have been copied before.
                    let new = if i == 0 { 0 } else { i + 1 }..(i + 2).min(count);
                    above.wait_for(|above| {
                        (above.finished >= new.end).then(|| {
                            new.clone().for_each(|i| tile.load_border(top, superblock(i), above));
                        })
                    });
                }
                tile.draw_superblock(row, superblock(i).start, notes);
                if has_below {
                    strip.border.change(|border| {
                        tile.save_border(row + units, superblock(i), border);
                        border.finished = i + 1;
                    });
                }
            }
        }
        Some(())
    }

    /// Copies a finished strip into the frame.
    fn copy_strip(&self, strip: &Strip, tile: &Tile<Replay>) {
        let units = self.context.header.superblock_size / 4;
        let layout = self.context.sequence.info.layout;
        let drawn = tile.drawn();
        let columns = tile.columns.clone();
        for row in strip.rows.clone().step_by(units) {
            let rows = row..(row + units).min(strip.rows.end);
            let mut target = lock(&self.targets[row / units]);
            let shifts = |plane: usize| if plane > 0 { layout.shifts() } else { (0, 0) };
            for (plane, target) in target.planes.iter_mut().enumerate() {
                let (x, y) = shifts(plane);
                let rows = (4 * rows.start) >> y..(4 * rows.end) >> y;
                let columns = (4 * columns.start) >> x..(4 * columns.end) >> x;
                target.copy_columns(&drawn.planes[plane], rows, columns);
            }
            let halves = |range: &Range<usize>| range.start / 2..range.end.div_ceil(2);
            target.motion.copy_columns(&drawn.motion, halves(&rows), halves(&columns));
            for (plane, target) in target.parts.iter_mut().enumerate() {
                if drawn.parts[plane].stride() > 0 {
                    let (x, y) = shifts(plane);
                    let rows = rows.start >> y..rows.end.next_multiple_of(units) >> y;
                    let columns = columns.start >> x..columns.end.next_multiple_of(units) >> x;
                    target.copy_columns(&drawn.parts[plane], rows, columns);
                }
            }
        }
    }
}
