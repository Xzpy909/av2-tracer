//! Decodes tiles, the parts of a frame that do not depend on each other.

mod coefficients;
mod filters;
mod modes;
mod palette;
mod partition;
mod residual;
mod transforms;
mod vectors;

use crate::block::{
    BlockInfo, BlockQuantizer, BlockSize, ChromaInfo, Mode, TxInfo, TxSize, TxType,
};
use crate::cdf::Cdfs;
use crate::error::{DecodeError, Result};
use crate::grid::Grid;
use crate::header::{size_in_units, ChromaLayout, FrameHeader, SequenceHeader, Slot};
use crate::motion::{SavedMotion, SavedVectors};
use crate::predict::Prediction;
use crate::symbol::SymbolDecoder;
use filters::FilterBank;
pub(crate) use filters::{count_units, FilterChoices, UnitFilter};
use modes::ChromaFromLuma;
use partition::PartitionState;
use std::ops::Range;
use vectors::VectorBank;

/// The largest block, in units of four samples.
const MAX_BLOCK_UNITS: usize = 32;

/// What all tiles of a frame have in common.
pub(crate) struct FrameContext<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    /// The probabilities for the start of each tile.
    pub cdfs: &'a Cdfs,
}

/// The decoded parts of a frame. Positions are in units of four luma samples, except for planes.
pub(crate) struct Decoded {
    pub planes: Vec<Grid<u16>>,
    pub blocks: Grid<BlockInfo>,
    pub chroma: Grid<ChromaInfo>,
    /// The transforms of luma and of chroma, in units of four samples of these planes.
    pub transforms: [Grid<TxInfo>; 2],
    pub filters: FilterChoices,
    /// The motion in squares of 8x8 luma samples, for later frames.
    pub motion: SavedMotion,
}

impl Decoded {
    pub fn new(sequence: &SequenceHeader, header: &FrameHeader, references: &[Slot]) -> Self {
        // Blocks can reach over the end of the frame, but not over the end of a superblock.
        let units = MAX_BLOCK_UNITS;
        let rows = size_in_units(header.size.height).next_multiple_of(units);
        let columns = size_in_units(header.size.width).next_multiple_of(units);
        let layout = sequence.info.layout;
        let plane = |plane| {
            let (x, y) = if plane > 0 { layout.shifts() } else { (0, 0) };
            Grid::new((4 * rows) >> y, (4 * columns) >> x, 0)
        };
        Decoded {
            planes: (0..layout.planes()).map(plane).collect(),
            blocks: Grid::new(rows, columns, BlockInfo::default()),
            chroma: Grid::new(rows, columns, ChromaInfo::default()),
            transforms: [(0, 0), layout.shifts()]
                .map(|(x, y)| Grid::new(rows >> y, columns >> x, TxInfo::default())),
            filters: FilterChoices::new(sequence, header, references),
            motion: Grid::new(rows / 2, columns / 2, SavedVectors::default()),
        }
    }
}

/// Which planes the current blocks are for. Luma and chroma can be split in different ways.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tree {
    Shared,
    Luma,
    Chroma,
}

/// What later blocks need to know about the blocks along one edge.
struct Edge {
    /// The size of the last block, for luma and for chroma.
    sizes: [Vec<BlockSize>; 2],
    /// The sum of the coefficients, up to a limit, in units of four samples of each plane.
    levels: [Vec<u8>; 3],
    /// The sign of the first coefficient: 0 if it is zero, 1 if negative and 2 if positive.
    dc_signs: [Vec<u8>; 3],
}

impl Edge {
    fn new(length: usize) -> Self {
        let length = length.next_multiple_of(MAX_BLOCK_UNITS);
        Edge {
            sizes: std::array::from_fn(|_| vec![BlockSize::B256X256; length]),
            levels: std::array::from_fn(|_| vec![0; length]),
            dc_signs: std::array::from_fn(|_| vec![0; length]),
        }
    }

    fn clear(&mut self, range: Range<usize>) {
        let range = range.start..range.end.next_multiple_of(MAX_BLOCK_UNITS);
        self.sizes.iter_mut().for_each(|sizes| sizes[range.clone()].fill(BlockSize::B256X256));
        self.levels.iter_mut().for_each(|levels| levels[range.clone()].fill(0));
        self.dc_signs.iter_mut().for_each(|signs| signs[range.clone()].fill(0));
    }
}

/// Which samples around a transform are already there, in units of four samples of a plane. The
/// first row and the lowest bit stand for the units before the superblock.
#[derive(Clone)]
struct DecodedUnits {
    rows: [u128; MAX_BLOCK_UNITS + 2],
}

impl DecodedUnits {
    /// `width` and `height` are the units to the end of the tile, `size` those of a superblock.
    fn new(width: usize, height: usize, size: (usize, usize)) -> Self {
        let mut rows = [0; MAX_BLOCK_UNITS + 2];
        rows[0] = (1 << (width.min(2 * size.0 + 1) + 1)) - 1;
        rows[1..=height.min(size.1)].fill(1);
        DecodedUnits { rows }
    }

    fn mark(&mut self, x: usize, y: usize, columns: usize, rows: usize) {
        let mask = ((1 << columns) - 1) << (x + 1);
        self.rows[y + 1..][..rows].iter_mut().for_each(|row| *row |= mask);
    }

    /// How many units to the right of the row above are there.
    fn top_right(&self, x: usize, y: usize, columns: usize) -> usize {
        let after = self.rows[y] >> (x + columns + 1);
        (after.trailing_ones() as usize).min(columns)
    }

    /// How many units below the column to the left are there.
    fn bottom_left(&self, x: usize, y: usize, rows: usize) -> usize {
        let below = self.rows.get(y + rows + 1..).unwrap_or(&[]);
        below.iter().take(rows).take_while(|&row| row >> x & 1 == 1).count()
    }
}

/// The luma coefficients of a block can be split into several transforms.
#[derive(Clone, Copy, Debug)]
struct TxPart {
    row: usize,
    column: usize,
    size: TxSize,
    /// Parts after the first one do not use samples around their corners.
    after_first: bool,
}

/// How far to go for the difference between neighbors in blocks without loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Accumulate {
    No,
    Vertical,
    Horizontal,
}

/// The block that is being decoded.
#[derive(Clone, Copy)]
struct Block {
    row: usize,
    column: usize,
    size: BlockSize,
    tree: Tree,
    /// Whether samples above and to the left are in the same tile.
    has_above: bool,
    has_left: bool,
    /// The part of the frame whose chroma samples belong to the block, if there is one. It can
    /// be larger than the block, because there are no chroma blocks smaller than 4x4.
    chroma: Option<ChromaBlock>,
    info: BlockInfo,
    lossless: bool,
    /// The distance of the lines with reference samples.
    line: usize,
    /// Whether to use the lines next to the block too.
    second_line: bool,
    accumulate: Accumulate,
    accumulate_chroma: Accumulate,
    chroma_mode: Mode,
    chroma_angle_delta: i8,
    from_luma: Option<ChromaFromLuma>,
    /// Which matrix predicts the block, and whether to swap rows and columns.
    matrix_mode: usize,
    matrix_transposed: bool,
}

#[derive(Clone, Copy)]
struct ChromaBlock {
    row: usize,
    column: usize,
    size: BlockSize,
    /// The size in chroma samples.
    plane_size: BlockSize,
    has_above: bool,
    has_left: bool,
}

/// The coefficients of a transform.
struct Coefficients {
    /// The values in rows of at most 32.
    values: Vec<i32>,
    /// How many there are up to the last one that is not zero, in the order of the stream.
    count: usize,
    kind: TxType,
    /// A second transform for the first coefficients: its set and its number, starting at 1.
    secondary: Option<(usize, usize)>,
}

impl Default for Coefficients {
    fn default() -> Self {
        Coefficients { values: Vec::new(), count: 0, kind: TxType::DctDct, secondary: None }
    }
}

/// The state of decoding a tile.
pub(crate) struct Tile<'a> {
    sequence: &'a SequenceHeader,
    header: &'a FrameHeader,
    layout: ChromaLayout,
    output: &'a mut Decoded,
    symbols: SymbolDecoder<'a>,
    cdfs: Box<Cdfs>,
    /// The part of the frame, in units of four luma samples.
    rows: Range<usize>,
    columns: Range<usize>,
    above: Edge,
    left: Edge,
    decoded_units: [DecodedUnits; 3],
    partition: PartitionState,
    /// The quantizer index, which blocks can change, and whether the next block can.
    quantizer_index: usize,
    index_can_change: bool,
    /// The colors of the blocks above and to the left, if they have some.
    palettes_above: Vec<[u16; 8]>,
    palettes_left: Vec<[u16; 8]>,
    palette: [u16; 8],
    color_map: Box<[u8; 64 * 64]>,
    parts: Vec<TxPart>,
    coefficients: [Coefficients; 3],
    /// How the two chroma planes are mixed, starting at 1, or 0 if they are not.
    chroma_rotation: usize,
    levels: Box<coefficients::Levels>,
    prediction: Box<Prediction>,
    residual: Box<[i32; 32 * 32]>,
    /// The last filters for loop restoration in each plane.
    filter_banks: [FilterBank; 3],
    vector_bank: VectorBank,
}

impl<'a> Tile<'a> {
    pub fn new(
        frame: &'a FrameContext<'a>,
        output: &'a mut Decoded,
        rows: Range<usize>,
        columns: Range<usize>,
        data: &'a [u8],
    ) -> Self {
        let size = &frame.header.size;
        let units = DecodedUnits { rows: [0; MAX_BLOCK_UNITS + 2] };
        Tile {
            sequence: frame.sequence,
            header: frame.header,
            layout: frame.sequence.info.layout,
            output,
            symbols: SymbolDecoder::new(data, frame.header.adapt_cdfs),
            cdfs: Box::new(frame.cdfs.clone()),
            rows,
            columns,
            above: Edge::new(size.columns),
            left: Edge::new(size.rows),
            decoded_units: [units.clone(), units.clone(), units],
            partition: PartitionState::default(),
            quantizer_index: frame.header.quantization.base_index,
            index_can_change: false,
            palettes_above: vec![[0; 8]; size.columns.next_multiple_of(MAX_BLOCK_UNITS)],
            palettes_left: vec![[0; 8]; size.rows.next_multiple_of(MAX_BLOCK_UNITS)],
            palette: [0; 8],
            color_map: Box::new([0; 64 * 64]),
            parts: Vec::new(),
            coefficients: std::array::from_fn(|_| Coefficients {
                values: vec![0; 32 * 32],
                ..Default::default()
            }),
            chroma_rotation: 0,
            levels: Default::default(),
            prediction: Box::new([0; 64 * 64]),
            residual: Box::new([0; 32 * 32]),
            filter_banks: [false, true, true].map(FilterBank::new),
            vector_bank: VectorBank::default(),
        }
    }

    /// Decodes the tile. This gives the probabilities at its end.
    pub fn decode(mut self) -> Result<Box<Cdfs>> {
        let step = self.header.superblock_size / 4;
        let largest = if step == 16 { BlockSize::B64X64 } else { BlockSize::B128X128 };
        let planes = self.layout.planes();
        for row in self.rows.clone().step_by(step) {
            self.left.clear(row..(row + step).min(self.header.size.rows));
            self.vector_bank = VectorBank::default();
            for column in self.columns.clone().step_by(step) {
                self.vector_bank.start_superblock();
                self.index_can_change = self.header.quantization.block_change_shift.is_some();
                for plane in 0..planes {
                    let (x, y) = self.shifts(plane);
                    let width = (self.columns.end - column) >> x;
                    let height = (self.rows.end - row) >> y;
                    let size = (step >> x, step >> y);
                    self.decoded_units[plane] = DecodedUnits::new(width, height, size);
                }
                self.decode_superblock(row, column, largest)?;
            }
        }
        if self.symbols.is_exhausted() {
            return Err(DecodeError::Invalid("a tile is cut off"));
        }
        Ok(self.cdfs)
    }

    /// By how many bits luma positions are shifted for a plane.
    fn shifts(&self, plane: usize) -> (usize, usize) {
        if plane > 0 {
            self.layout.shifts()
        } else {
            (0, 0)
        }
    }

    fn has_rows_from(&self, row: usize) -> bool {
        row < self.header.size.rows
    }

    fn has_columns_from(&self, column: usize) -> bool {
        column < self.header.size.columns
    }

    /// Up to two blocks at the edges of a block that are in the same row of superblocks, in the
    /// order in which they matter for contexts.
    fn neighbors(&self, block: &Block) -> impl Iterator<Item = &BlockInfo> {
        let is_first_row = block.row % (self.header.superblock_size / 4) == 0;
        self.neighbors_with(block, block.has_above && !is_first_row)
    }

    /// Like `neighbors`, but the blocks can be in the row of superblocks above.
    fn all_neighbors(&self, block: &Block) -> impl Iterator<Item = &BlockInfo> {
        self.neighbors_with(block, block.has_above)
    }

    fn neighbors_with(&self, block: &Block, has_above: bool) -> impl Iterator<Item = &BlockInfo> {
        let (row, column) = (block.row, block.column);
        let last_row = row + block.size.rows() - 1;
        let last_column = column + block.size.columns() - 1;
        let positions = [
            (block.has_left && last_row < self.rows.end)
                .then(|| (last_row, column.wrapping_sub(1))),
            (has_above && last_column < self.columns.end)
                .then(|| (row.wrapping_sub(1), last_column)),
            block.has_left.then(|| (row, column.wrapping_sub(1))),
            has_above.then(|| (row.wrapping_sub(1), column)),
        ];
        let blocks = &self.output.blocks;
        positions.into_iter().flatten().take(2).map(|position| &blocks[position])
    }

    /// Decodes a block and stores what later blocks need to know about it.
    fn decode_block(&mut self, mut block: Block) -> Result<()> {
        self.read_modes(&mut block)?;
        let quantizer = self.block_quantizer(&block);
        if block.tree != Tree::Chroma {
            block.info.quantizer = quantizer;
            if block.info.palette_size > 0 {
                self.read_color_map(&block)?;
            }
            self.read_transform_sizes(&block)?;
            self.store_luma_info(&block);
        }
        if let Some(chroma) = block.chroma {
            let info = ChromaInfo {
                is_smooth: block.from_luma.is_none() && block.chroma_mode.is_smooth(),
                from_luma: block.from_luma.is_some(),
                quantizer,
            };
            let rows = chroma.row..chroma.row + chroma.size.rows();
            let columns = chroma.column..chroma.column + chroma.size.columns();
            self.above.sizes[1][columns.clone()].fill(chroma.size);
            self.left.sizes[1][rows.clone()].fill(chroma.size);
            self.output.chroma.fill(rows, columns, info);
        }
        if let Some(vector) = block.info.vector {
            self.predict_copy(&block, vector);
        }
        self.decode_samples(&block);
        if self.sequence.motion.vector_bank && block.tree != Tree::Chroma {
            let place = (block.row, block.column);
            self.vector_bank.add(place, &block.info, self.header.superblock_size);
        }
        Ok(())
    }

    fn block_quantizer(&self, block: &Block) -> BlockQuantizer {
        let index = self.header.quantization.segment_index(
            self.quantizer_index,
            self.sequence,
            &self.header.segmentation,
            block.info.segment,
        );
        BlockQuantizer { index: index as u16, lossless: block.lossless }
    }

    fn store_luma_info(&mut self, block: &Block) {
        let rows = block.row..block.row + block.size.rows();
        let columns = block.column..block.column + block.size.columns();
        self.above.sizes[0][columns.clone()].fill(block.size);
        self.left.sizes[0][rows.clone()].fill(block.size);
        if block.info.palette_size > 0 {
            self.palettes_above[columns.clone()].fill(self.palette);
            self.palettes_left[rows.clone()].fill(self.palette);
        }
        self.output.blocks.fill(rows, columns, block.info);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_around_a_transform() {
        // The tile ends three units to the right of the superblock, and at its last row.
        let mut units = DecodedUnits::new(19, 16, (16, 16));
        assert_eq!(units.top_right(0, 0, 8), 8);
        assert_eq!(units.top_right(8, 0, 8), 3);
        assert_eq!(units.top_right(0, 8, 8), 0);
        assert_eq!(units.bottom_left(0, 0, 8), 8);
        assert_eq!(units.bottom_left(0, 8, 8), 0);
        assert_eq!(units.bottom_left(8, 0, 8), 0);
        units.mark(0, 8, 8, 4);
        assert_eq!(units.bottom_left(8, 0, 8), 4);
        units.mark(8, 0, 4, 8);
        assert_eq!(units.top_right(0, 8, 8), 4);
    }
}
