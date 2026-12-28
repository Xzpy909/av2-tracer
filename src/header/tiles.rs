//! How a frame is divided into tiles.

use crate::bits::BitReader;
use crate::error::{DecodeError, Result};

const MAX_TILE_WIDTH: usize = 4096;
const MAX_TILE_AREA: usize = 4096 * 2304;
const MAX_TILES: usize = 64;

/// The level that no limits apply to.
const LEVEL_WITHOUT_LIMITS: u8 = 31;

/// What limits the size of tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileLimits {
    pub level: u8,
    pub high_tier: bool,
}

impl TileLimits {
    /// By how much the largest width and area of a tile grow, in quarters.
    fn scales(self) -> Result<(usize, usize)> {
        let high = usize::from(self.high_tier);
        match self.level {
            0..=13 => Ok((4, 4)),
            14..=17 => Ok((4 << high, 8 << high)),
            18..=21 => Ok((8 << high, 16 << high)),
            _ => Err(DecodeError::Unsupported("an unknown level")),
        }
    }
}

/// The tiles as a header describes them, in units of superblocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TileLayout {
    uniform: bool,
    superblock_columns: usize,
    superblock_rows: usize,
    /// The unit of the positions below, as the base two logarithm in units of 4x4 luma samples.
    shift: usize,
    columns: Vec<usize>,
    rows: Vec<usize>,
    columns_log2: u32,
    rows_log2: u32,
}

/// How many tiles there can be, as base two logarithms.
struct TileCounts {
    min_columns: u32,
    max_columns: u32,
    max_rows: u32,
    /// The smallest number of all tiles together.
    min: u32,
    /// The largest width of a tile, in superblocks.
    max_width: usize,
}

impl TileCounts {
    /// `shift` is the size of superblocks as the base two logarithm in units of 4x4 luma samples.
    fn new(columns: usize, rows: usize, shift: usize, limits: TileLimits) -> Result<Self> {
        let (mut max_width, mut max_area) = (columns, columns * rows);
        if limits.level != LEVEL_WITHOUT_LIMITS {
            let (width_scale, area_scale) = limits.scales()?;
            max_width = (width_scale * MAX_TILE_WIDTH) >> (shift + 4);
            max_area = (area_scale * MAX_TILE_AREA) >> (2 * (shift + 2) + 2);
        }
        let min_columns = tile_log2(max_width, columns);
        Ok(TileCounts {
            min_columns,
            max_columns: tile_log2(1, columns.min(MAX_TILES)),
            max_rows: tile_log2(1, rows.min(MAX_TILES)),
            min: min_columns.max(tile_log2(max_area, columns * rows)),
            max_width,
        })
    }

    /// The smallest number of rows for a number of columns.
    fn min_rows(&self, columns: usize) -> u32 {
        self.min.saturating_sub(tile_log2(1, columns))
    }
}

/// The smallest `k` for which `size << k` is at least `target`.
fn tile_log2(size: usize, target: usize) -> u32 {
    let mut k = 0;
    while size << k < target {
        k += 1;
    }
    k
}

/// The size of a frame in units of 4x4 luma samples. It is always a multiple of two.
pub(crate) fn size_in_units(size: usize) -> usize {
    2 * size.div_ceil(8)
}

impl TileLayout {
    /// Tiles of equal size are made from superblocks as large as `uniform_size`, which the
    /// sequence header gives. Those of the frame can be smaller.
    pub fn parse(
        r: &mut BitReader,
        (width, height): (usize, usize),
        limits: TileLimits,
        uniform_size: usize,
        superblock_size: usize,
    ) -> Result<Self> {
        let (width, height) = (size_in_units(width), size_in_units(height));
        let shift = superblock_size.ilog2() as usize - 2;
        let superblock_columns = width.div_ceil(1 << shift);
        let superblock_rows = height.div_ceil(1 << shift);
        let counts = TileCounts::new(superblock_columns, superblock_rows, shift, limits)?;
        let area = superblock_rows * superblock_columns;

        let mut layout = TileLayout {
            uniform: r.flag()?,
            superblock_columns,
            superblock_rows,
            shift,
            columns: Vec::new(),
            rows: Vec::new(),
            columns_log2: 0,
            rows_log2: 0,
        };
        if layout.uniform {
            layout.shift = uniform_size.ilog2() as usize - 2;
            let log2 = read_increments(r, counts.min_columns, counts.max_columns)?;
            layout.columns = equal_steps(log2, width, layout.shift);
            let min = counts.min_rows(layout.columns.len());
            let log2 = read_increments(r, min, counts.max_rows)?;
            layout.rows = equal_steps(log2, height, layout.shift);
        } else {
            let widest;
            (layout.columns, widest) = read_steps(r, superblock_columns, counts.max_width)?;
            let max_area = if counts.min > 0 { area >> (counts.min + 1) } else { area };
            let max_height = (max_area / widest).max(1);
            (layout.rows, _) = read_steps(r, superblock_rows, max_height)?;
        }
        if layout.columns.len() > MAX_TILES || layout.rows.len() > MAX_TILES {
            return Err(DecodeError::Invalid("there are too many tiles"));
        }
        layout.columns_log2 = tile_log2(1, layout.columns.len());
        layout.rows_log2 = tile_log2(1, layout.rows.len());
        Ok(layout)
    }

    /// The same layout for a frame, if it is possible there.
    fn reuse(&self, width: usize, height: usize, superblock_size: usize) -> Option<Self> {
        let shift = superblock_size.ilog2() as usize - 2;
        let columns = width.div_ceil(1 << shift);
        let rows = height.div_ceil(1 << shift);
        let mut layout = self.clone();
        if !self.uniform {
            layout.shift = shift;
            let is_same = self.superblock_columns == columns && self.superblock_rows == rows;
            return is_same.then_some(layout);
        }
        if !fits(self.columns_log2, columns) || !fits(self.rows_log2, rows) {
            return None;
        }
        layout.columns = equal_steps(self.columns_log2, width, self.shift);
        layout.rows = equal_steps(self.rows_log2, height, self.shift);
        layout.columns_log2 = tile_log2(1, layout.columns.len());
        layout.rows_log2 = tile_log2(1, layout.rows.len());
        Some(layout)
    }
}

/// Whether a number of superblocks is enough for that many tiles.
fn fits(log2: u32, superblocks: usize) -> bool {
    let tiles = 1 << log2;
    superblocks > (tiles - 1) * superblocks.div_ceil(tiles)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TileInfo {
    /// Where each column starts, in units of 4x4 luma samples, and the end of the last one.
    pub column_starts: Vec<usize>,
    pub row_starts: Vec<usize>,
    /// The number of bits for the number of a tile.
    pub number_bits: u32,
    /// The number of bytes that hold the size of a tile.
    pub size_bytes: usize,
    /// The tile whose probabilities are kept for later frames, if they are not averaged.
    pub kept: Option<usize>,
}

/// What the sequence header says about tiles.
pub(crate) struct TileSettings<'a> {
    pub limits: TileLimits,
    pub superblock_size: usize,
    pub known: Option<&'a TileLayout>,
    pub can_change: bool,
    pub average_cdfs: bool,
    /// Whether the tiles have no data of their own.
    pub is_empty: bool,
}

impl TileInfo {
    /// A single tile.
    pub fn single(size: (usize, usize)) -> Self {
        TileInfo {
            column_starts: vec![0, size_in_units(size.0)],
            row_starts: vec![0, size_in_units(size.1)],
            number_bits: 0,
            size_bytes: 0,
            kept: Some(0),
        }
    }

    /// As few tiles of the same size as possible. Also tells whether there could be more columns
    /// and rows, which the header then has to deny.
    pub fn fewest(
        size: (usize, usize),
        superblock_size: usize,
        limits: TileLimits,
    ) -> Result<(Self, [bool; 2])> {
        let (width, height) = (size_in_units(size.0), size_in_units(size.1));
        let shift = superblock_size.ilog2() as usize - 2;
        let (columns, rows) = (width.div_ceil(1 << shift), height.div_ceil(1 << shift));
        let counts = TileCounts::new(columns, rows, shift, limits)?;
        let starts = |log2: u32, size: usize| -> Vec<usize> {
            let steps = equal_steps(log2, size, shift).into_iter();
            steps.map(|step| step << shift).chain([size]).collect()
        };
        let column_starts = starts(counts.min_columns, width);
        let min_rows = counts.min_rows(column_starts.len() - 1);
        let row_starts = starts(min_rows, height);
        if column_starts.len() > MAX_TILES + 1 || row_starts.len() > MAX_TILES + 1 {
            return Err(DecodeError::Unsupported("a frame of this size"));
        }
        let mut tiles = TileInfo {
            number_bits: tile_log2(1, column_starts.len() - 1) + tile_log2(1, row_starts.len() - 1),
            column_starts,
            row_starts,
            size_bytes: 0,
            kept: None,
        };
        tiles.size_bytes = if tiles.count() > 1 { 4 } else { 0 };
        let could_be_more = [counts.min_columns < counts.max_columns, min_rows < counts.max_rows];
        Ok((tiles, could_be_more))
    }

    pub fn parse(
        r: &mut BitReader,
        size: (usize, usize),
        superblock_size: usize,
        settings: &TileSettings,
    ) -> Result<Self> {
        let (width, height) = (size_in_units(size.0), size_in_units(size.1));
        let known = settings.known.and_then(|known| known.reuse(width, height, superblock_size));
        let layout = match known {
            Some(layout) if !settings.can_change || r.flag()? => layout,
            _ => {
                let uniform_size = settings.superblock_size;
                TileLayout::parse(r, size, settings.limits, uniform_size, superblock_size)?
            }
        };
        let starts = |steps: &[usize], end| {
            steps.iter().map(|step| step << layout.shift).chain([end]).collect::<Vec<_>>()
        };
        let mut tiles = TileInfo {
            column_starts: starts(&layout.columns, width),
            row_starts: starts(&layout.rows, height),
            number_bits: layout.columns_log2 + layout.rows_log2,
            size_bytes: 0,
            kept: (!settings.average_cdfs).then_some(0),
        };
        if tiles.count() > 1 && !settings.is_empty {
            if !settings.average_cdfs {
                let kept = r.bits(tiles.number_bits)? as usize;
                if kept >= tiles.count() {
                    return Err(DecodeError::Invalid("a tile does not exist"));
                }
                tiles.kept = Some(kept);
            }
            tiles.size_bytes = r.bits(2)? as usize + 1;
        }
        Ok(tiles)
    }

    pub fn columns(&self) -> usize {
        self.column_starts.len() - 1
    }

    pub fn rows(&self) -> usize {
        self.row_starts.len() - 1
    }

    pub fn count(&self) -> usize {
        self.columns() * self.rows()
    }
}

fn read_increments(r: &mut BitReader, min: u32, max: u32) -> Result<u32> {
    let mut value = min;
    while value < max && r.flag()? {
        value += 1;
    }
    Ok(value)
}

/// Starts of tiles of about the same size. The first ones may be one superblock larger.
fn equal_steps(log2: u32, size: usize, shift: usize) -> Vec<usize> {
    let superblocks = size.div_ceil(1 << shift);
    let whole = size >> shift;
    let step = whole >> log2;
    let larger = if step == 0 { superblocks } else { whole - (step << log2) };
    let mut starts = Vec::new();
    let mut start = 0;
    while starts.len() < 1 << log2 && start < superblocks {
        let extra = usize::from(starts.len() < larger);
        starts.push(start);
        start += step + extra;
    }
    starts
}

/// Starts of tiles whose sizes are in the header, and the largest of these sizes.
fn read_steps(r: &mut BitReader, superblocks: usize, max: usize) -> Result<(Vec<usize>, usize)> {
    let mut starts = Vec::new();
    let mut start = 0;
    let mut widest = 1;
    while start < superblocks {
        starts.push(start);
        let size = r.below((superblocks - start).min(max) as u32)? as usize + 1;
        widest = widest.max(size);
        start += size;
    }
    Ok((starts, widest))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_of_equal_size() {
        // Ten and a half superblocks: the half one belongs to the last tile.
        assert_eq!(equal_steps(2, 10 * 16 + 8, 4), [0, 3, 6, 8]);
        // Fewer superblocks than tiles.
        assert_eq!(equal_steps(3, 40, 4), [0, 1, 2]);
        assert_eq!(equal_steps(0, 40, 4), [0]);
    }
}
