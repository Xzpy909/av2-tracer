//! Decodes tiles, the parts of a frame that do not depend on each other.

mod candidates;
mod coefficients;
mod compensation;
mod context;
mod filters;
mod inter;
mod modes;
mod palette;
mod partition;
mod recording;
mod residual;
mod saved;
mod transforms;
mod vectors;

use crate::block::{
    reference, BlockInfo, BlockMotion, BlockQuantizer, BlockSize, ChromaInfo, Mode, PartInfo,
    Partition, TxInfo, TxSize, TxType,
};
use crate::cdf::Cdfs;
use crate::error::Result;
use crate::grid::Grid;
use crate::header::{size_in_units, ChromaLayout, FrameHeader, InterHeader, SequenceHeader, Slot};
use crate::matrices::OwnMatrices;
use crate::motion::{MotionField, SavedMotion, SavedVectors};
use crate::predict::{Buffers, Layer, Mask, Prediction, Predictor, Scale, MASK_STRIDE};
use crate::symbol::{SymbolDecoder, Symbols};
use crate::threads::Threads;
pub(crate) use candidates::{KnownChoices, MAX_CANDIDATES};
use candidates::{VectorBank, WarpBank};
pub(crate) use coefficients::{count_class, diagonal_order, Contexts, Order, NEXT_STATE};
use compensation::{RefinedBlock, RefinedVectors};
pub(crate) use context::{keeps_cdfs, start_cdfs, FrameContext};
pub(crate) use filters::{bits_of_coefficient, count_units, FilterBank, FilterChoices, UnitFilter};
use inter::MotionTools;
pub(crate) use modes::{
    choose_chroma_mode, places_of_joint_modes, segment_difference, split_joint_mode,
    ChromaFromLuma, SKIP_CODING_CONTEXTS,
};
pub(crate) use palette::{place_of_color, rank_colors};
pub(crate) use partition::Part;
use partition::PartitionState;
pub(crate) use recording::{Recorder, Replay, Superblock};
pub(crate) use saved::{Area, Border, SavedBlocks, SavedEdges};
use std::ops::Range;
pub(crate) use transforms::{copy_type_context, long_types, TypeChoice};
#[cfg(test)]
pub(crate) use vectors::code_difference;
pub(crate) use vectors::Choice;

/// The largest block, in units of four samples.
const MAX_BLOCK_UNITS: usize = 64;

/// The decoded parts of a frame. Positions are in units of four luma samples, except for planes.
pub(crate) struct Decoded {
    pub planes: Vec<Grid<u16>>,
    pub blocks: Grid<BlockInfo>,
    /// The motion of blocks, which know their numbers. The first one stands for no motion.
    pub motions: Vec<BlockMotion>,
    pub chroma: Grid<ChromaInfo>,
    /// The transforms of luma and of chroma, in units of four samples of these planes.
    pub transforms: [Grid<TxInfo>; 2],
    /// The parts of blocks, in the same units. They are empty if the filters do not use them.
    pub parts: [Grid<PartInfo>; 2],
    pub filters: FilterChoices,
    /// Which superblocks are not just copies of a reference. This is empty if none can be one.
    pub active: Grid<bool>,
    /// The motion in squares of 8x8 luma samples, for later frames.
    pub motion: SavedMotion,
}

impl Decoded {
    pub fn new(sequence: &SequenceHeader, header: &FrameHeader, references: &[Slot]) -> Self {
        Self::with_memory(sequence, header, references, Decoded::empty(), Threads::new(1))
    }

    /// Nothing at all.
    pub fn empty() -> Self {
        Decoded {
            planes: Vec::new(),
            blocks: Grid::default(),
            motions: Vec::new(),
            chroma: Grid::default(),
            transforms: Default::default(),
            parts: Default::default(),
            filters: FilterChoices::none(),
            active: Grid::default(),
            motion: Grid::default(),
        }
    }

    /// Like `new`, in the memory of a frame that is not needed any more.
    pub fn with_memory(
        sequence: &SequenceHeader,
        header: &FrameHeader,
        references: &[Slot],
        old: Decoded,
        threads: Threads,
    ) -> Self {
        /// How many rows of blocks one thread clears at once.
        const PART: usize = 64;
        // Blocks can reach over the end of the frame, but not over the end of a superblock.
        let units = MAX_BLOCK_UNITS;
        let rows = size_in_units(header.size.height).next_multiple_of(units);
        let columns = size_in_units(header.size.width).next_multiple_of(units);
        let layout = sequence.info.layout;
        let plane = |plane| {
            let (x, y) = if plane > 0 { layout.shifts() } else { (0, 0) };
            Grid::new((4 * rows) >> y, (4 * columns) >> x, 0)
        };
        let shifts = [(0, 0), layout.shifts()];
        let Decoded { blocks, mut motions, chroma, transforms: [luma, others], parts, .. } = old;
        motions.clear();
        motions.push(BlockMotion::default());
        let mut blocks = blocks.resized(rows, columns, BlockInfo::default());
        let mut chroma = chroma.resized(rows, columns, ChromaInfo::default());
        let [_, (x, y)] = shifts;
        let mut transforms = [
            luma.resized(rows, columns, TxInfo::default()),
            others.resized(rows >> y, columns >> x, TxInfo::default()),
        ];
        let mut parts = new_parts(header, layout, (rows, columns), parts);
        {
            let ends = |y: usize| (1..=rows / PART).map(move |i| (i * PART) >> y);
            let [luma, others] = &mut transforms;
            let bands = blocks.bands(ends(0)).into_iter().zip(chroma.bands(ends(0)));
            let bands = bands.zip(luma.bands(ends(0)).into_iter().zip(others.bands(ends(y))));
            threads.in_parallel(
                bands.collect(),
                |((mut blocks, mut chroma), (mut luma, mut others))| {
                    blocks.fill(BlockInfo::default());
                    chroma.fill(ChromaInfo::default());
                    luma.fill(TxInfo::default());
                    others.fill(TxInfo::default());
                },
            );
            parts.iter_mut().for_each(|parts| parts.band().fill(PartInfo::default()));
        }
        Decoded {
            planes: (0..layout.planes()).map(plane).collect(),
            blocks,
            motions,
            chroma,
            transforms,
            parts,
            filters: FilterChoices::new(sequence, header, references),
            active: new_active(header),
            motion: Grid::new(rows / 2, columns / 2, SavedVectors::default()),
        }
    }

    /// What reading needs for some rows. This is all that filters get from the symbols, and
    /// nothing that comes from drawing.
    pub fn for_reading(
        sequence: &SequenceHeader,
        header: &FrameHeader,
        references: &[Slot],
        rows: &Range<usize>,
    ) -> Self {
        let count = rows.len().next_multiple_of(MAX_BLOCK_UNITS);
        let columns = size_in_units(header.size.width).next_multiple_of(MAX_BLOCK_UNITS);
        let shifts = [(0, 0), sequence.info.layout.shifts()];
        let mut decoded = Decoded {
            planes: Vec::new(),
            blocks: Grid::new(count, columns, BlockInfo::default()),
            motions: vec![BlockMotion::default()],
            chroma: Grid::new(count, columns, ChromaInfo::default()),
            transforms: shifts.map(|(x, y)| Grid::new(count >> y, columns >> x, TxInfo::default())),
            parts: Default::default(),
            filters: FilterChoices::new(sequence, header, references),
            active: new_active(header),
            motion: Grid::default(),
        };
        decoded.blocks.move_to(rows.start);
        decoded.chroma.move_to(rows.start);
        for (transforms, (_, y)) in decoded.transforms.iter_mut().zip(shifts) {
            transforms.move_to(rows.start >> y);
        }
        decoded
    }

    /// Takes over a tile that was read on its own.
    pub fn take_tile(
        &mut self,
        mut tile: Decoded,
        rows: Range<usize>,
        columns: Range<usize>,
        layout: ChromaLayout,
    ) {
        let first = self.motions.len() as u32 - 1;
        self.motions.extend_from_slice(&tile.motions[1..]);
        for row in rows.clone() {
            for info in tile.blocks.row_mut(row, columns.clone()) {
                info.motion += if info.has_motion() { first } else { 0 };
            }
        }
        self.blocks.band().copy_columns(&tile.blocks, rows.clone(), columns.clone());
        self.chroma.band().copy_columns(&tile.chroma, rows.clone(), columns.clone());
        for (plane, transforms) in self.transforms.iter_mut().enumerate() {
            let (x, y) = if plane > 0 { layout.shifts() } else { (0, 0) };
            let rows = rows.start >> y..rows.end >> y;
            let columns = columns.start >> x..columns.end >> x;
            transforms.band().copy_columns(&tile.transforms[plane], rows, columns);
        }
        self.filters.add(&tile.filters);
        for (is_active, &other) in self.active.values_mut().zip(tile.active.values()) {
            *is_active &= other;
        }
    }

    /// What drawing needs for so many rows in units of four luma samples, without what the filters
    /// get from reading. This can use the memory of an earlier one.
    pub fn for_drawing(
        sequence: &SequenceHeader,
        header: &FrameHeader,
        rows: usize,
        old: Decoded,
    ) -> Self {
        let columns = size_in_units(header.size.width).next_multiple_of(MAX_BLOCK_UNITS);
        let layout = sequence.info.layout;
        let plane = |(plane, old): (usize, Grid<u16>)| {
            let (x, y) = if plane > 0 { layout.shifts() } else { (0, 0) };
            old.resized((4 * rows) >> y, (4 * columns) >> x, 0)
        };
        let planes = old.planes.into_iter().chain(std::iter::repeat_with(Grid::default));
        Decoded {
            planes: planes.take(layout.planes()).enumerate().map(plane).collect(),
            blocks: old.blocks.resized(rows, columns, BlockInfo::default()),
            motions: vec![BlockMotion::default()],
            chroma: old.chroma.resized(rows, columns, ChromaInfo::default()),
            parts: new_parts(header, layout, (rows, columns), old.parts),
            motion: old.motion.resized(rows / 2, columns / 2, SavedVectors::default()),
            ..Decoded::empty()
        }
    }

    /// Some rows of a frame, in units of four luma samples. Encoders work on several of them at the
    /// same time. This can use the memory of earlier ones.
    pub fn for_rows(
        sequence: &SequenceHeader,
        header: &FrameHeader,
        rows: &Range<usize>,
        mut old: Decoded,
    ) -> Self {
        let layout = sequence.info.layout;
        let [luma, chroma] = std::mem::take(&mut old.transforms);
        let mut decoded = Self::for_drawing(sequence, header, rows.len(), old);
        let (columns, (x, y)) = (decoded.blocks.stride(), layout.shifts());
        decoded.transforms = [
            luma.resized(rows.len(), columns, TxInfo::default()),
            chroma.resized(rows.len() >> y, columns >> x, TxInfo::default()),
        ];
        decoded.planes.iter_mut().for_each(|samples| samples.band().fill(0));
        decoded.blocks.band().fill(BlockInfo::default());
        decoded.chroma.band().fill(ChromaInfo::default());
        decoded.transforms.iter_mut().for_each(|sizes| sizes.band().fill(TxInfo::default()));
        decoded.move_to(layout, rows.start);
        decoded
    }

    /// Goes to other rows of the frame, and forgets the parts and the motion there were.
    pub fn move_to(&mut self, layout: ChromaLayout, row: usize) {
        for (plane, samples) in self.planes.iter_mut().enumerate() {
            let y = if plane > 0 { layout.shifts().1 } else { 0 };
            samples.move_to((4 * row) >> y);
        }
        self.blocks.move_to(row);
        self.chroma.move_to(row);
        for (transforms, y) in self.transforms.iter_mut().zip([0, layout.shifts().1]) {
            transforms.move_to(row >> y);
        }
        self.motion.move_to(row / 2);
        self.motion.values_mut().for_each(|motion| *motion = SavedVectors::default());
        for (parts, y) in self.parts.iter_mut().zip([0, layout.shifts().1]) {
            parts.move_to(row >> y);
            parts.values_mut().for_each(|part| *part = PartInfo::default());
        }
    }

    /// Forgets all blocks and their motion.
    pub fn forget_blocks(&mut self) {
        self.blocks.values_mut().for_each(|info| *info = BlockInfo::default());
        self.motions.truncate(1);
    }

    /// Takes over some rows and columns of another frame, which can have only these rows. Blocks
    /// still have the numbers that their motion has there.
    pub fn copy_part(
        &mut self,
        other: &Decoded,
        rows: Range<usize>,
        columns: Range<usize>,
        layout: ChromaLayout,
    ) {
        self.blocks.band().copy_columns(&other.blocks, rows.clone(), columns.clone());
        self.chroma.band().copy_columns(&other.chroma, rows.clone(), columns.clone());
        let shift = |range: &Range<usize>, by: usize| range.start >> by..range.end >> by;
        self.motion.band().copy_columns(&other.motion, shift(&rows, 1), shift(&columns, 1));
        for (plane, (output, samples)) in self.planes.iter_mut().zip(&other.planes).enumerate() {
            let (x, y) = if plane > 0 { layout.shifts() } else { (0, 0) };
            let (rows, columns) = (shift(&rows, y), shift(&columns, x));
            let times_four = |range: &Range<usize>| 4 * range.start..4 * range.end;
            output.band().copy_columns(samples, times_four(&rows), times_four(&columns));
            if let Some(output) = self.transforms.get_mut(plane) {
                let other = &other.transforms[plane];
                output.band().copy_columns(other, rows.clone(), columns.clone());
            }
            if let Some(output) = self.parts.get_mut(plane).filter(|parts| parts.stride() > 0) {
                output.band().copy_columns(&other.parts[plane], rows, columns);
            }
        }
    }

    /// Whether the superblock at a place, in units of four luma samples, is not a copy.
    pub fn is_active(&self, header: &FrameHeader, (row, column): (usize, usize)) -> bool {
        let superblock = header.superblock_size / 4;
        self.active.stride() == 0 || self.active[(row / superblock, column / superblock)]
    }
}

/// Room for the parts of blocks, if the filters use them. The values can be anything.
fn new_parts(
    header: &FrameHeader,
    layout: ChromaLayout,
    (rows, columns): (usize, usize),
    [luma, chroma]: [Grid<PartInfo>; 2],
) -> [Grid<PartInfo>; 2] {
    if !header.filters.deblocks_parts {
        return Default::default();
    }
    let (x, y) = layout.shifts();
    let nothing = PartInfo::default();
    [luma.resized(rows, columns, nothing), chroma.resized(rows >> y, columns >> x, nothing)]
}

/// Which superblocks are not just copies, before any of them was read.
fn new_active(header: &FrameHeader) -> Grid<bool> {
    let count = |length| {
        size_in_units(length).next_multiple_of(MAX_BLOCK_UNITS) / (header.superblock_size / 4)
    };
    match header.inter.as_ref().and_then(InterHeader::copied_reference) {
        Some(_) => Grid::new(count(header.size.height), count(header.size.width), true),
        None => Grid::default(),
    }
}

/// Which planes the current blocks are for. Luma and chroma can be split in different ways.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tree {
    Shared,
    Luma,
    Chroma,
}

/// What later blocks need to know about the blocks along one edge.
pub(crate) struct Edge {
    /// The size of the last block, for luma and for chroma.
    pub sizes: [Vec<BlockSize>; 2],
    /// The sum of the coefficients, up to a limit, in units of four samples of each plane.
    pub levels: [Vec<u8>; 3],
    /// The sign of the first coefficient: 0 if it is zero, 1 if negative and 2 if positive.
    pub dc_signs: [Vec<u8>; 3],
    /// Whether the segments of blocks were the same as in an earlier frame.
    pub known_segments: Vec<u8>,
}

impl Edge {
    fn new(length: usize) -> Self {
        let length = length.next_multiple_of(MAX_BLOCK_UNITS);
        Edge {
            sizes: std::array::from_fn(|_| vec![BlockSize::B256X256; length]),
            levels: std::array::from_fn(|_| vec![0; length]),
            dc_signs: std::array::from_fn(|_| vec![0; length]),
            known_segments: vec![0; length],
        }
    }

    fn clear(&mut self, range: Range<usize>) {
        let range = range.start..range.end.next_multiple_of(MAX_BLOCK_UNITS);
        self.sizes.iter_mut().for_each(|sizes| sizes[range.clone()].fill(BlockSize::B256X256));
        self.levels.iter_mut().for_each(|levels| levels[range.clone()].fill(0));
        self.dc_signs.iter_mut().for_each(|signs| signs[range.clone()].fill(0));
        self.known_segments[range].fill(0);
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
        // Nothing looks farther than this.
        const LAST: usize = 126;
        rows[0] = (1 << (width.min(2 * size.0 + 1).min(LAST) + 1)) - 1;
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
pub(crate) struct TxPart {
    pub row: usize,
    pub column: usize,
    pub size: TxSize,
    /// Parts after the first one do not use samples around their corners.
    pub after_first: bool,
}

/// How far to go for the difference between neighbors in blocks without loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Accumulate {
    No,
    Vertical,
    Horizontal,
}

/// The block that is being decoded.
#[derive(Clone, Copy)]
pub(crate) struct Block {
    pub row: usize,
    pub column: usize,
    pub size: BlockSize,
    pub tree: Tree,
    /// Whether samples above and to the left are in the same tile.
    pub has_above: bool,
    pub has_left: bool,
    /// The part of the frame whose chroma samples belong to the block, if there is one. It can
    /// be larger than the block, because there are no chroma blocks smaller than 4x4.
    pub chroma: Option<ChromaBlock>,
    /// Whether the chroma block also belongs to other blocks.
    pub shares_chroma: bool,
    pub info: BlockInfo,
    pub motion: BlockMotion,
    tools: MotionTools,
    pub lossless: bool,
    /// The distance of the lines with reference samples.
    pub line: usize,
    /// Whether to use the lines next to the block too.
    pub second_line: bool,
    pub accumulate: Accumulate,
    pub accumulate_chroma: Accumulate,
    pub chroma_mode: Mode,
    pub chroma_angle_delta: i8,
    pub from_luma: Option<ChromaFromLuma>,
    /// Which matrix predicts the block, and whether to swap rows and columns.
    pub matrix_mode: usize,
    pub matrix_transposed: bool,
    /// Whether the colors of the samples are stored by columns, if the block has a palette.
    pub colors_by_columns: bool,
    /// Which of the expected vectors the block starts from. Only encoders need this.
    pub choice: Choice,
    /// How the luma coefficients are split into transforms.
    pub tx_partition: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct ChromaBlock {
    pub row: usize,
    pub column: usize,
    pub size: BlockSize,
    /// The size in chroma samples.
    pub plane_size: BlockSize,
    pub has_above: bool,
    pub has_left: bool,
}

/// The coefficients of a transform.
pub(crate) struct Coefficients {
    /// The values in rows of at most 32.
    pub values: Vec<i32>,
    /// How many there are up to the last one that is not zero, in the order of the stream.
    pub count: usize,
    pub kind: TxType,
    /// A second transform for the first coefficients: its set and its number, starting at 1.
    pub secondary: Option<(usize, usize)>,
}

impl Default for Coefficients {
    fn default() -> Self {
        Coefficients { values: Vec::new(), count: 0, kind: TxType::DctDct, secondary: None }
    }
}

/// What goes through a tile: the decoder, or a part of the encoder.
///
/// The encoder tells `Tile` what it has decided about a block before the symbols of the block. The
/// decoder leaves this out, because everything comes from the symbols.
pub(crate) trait Coder: Symbols + Sized {
    /// Whether everything is known before its symbols.
    const IS_ENCODER: bool = false;
    /// Whether the samples of the tile matter.
    const HAS_SAMPLES: bool = true;

    /// How to split a part of a superblock.
    #[inline(always)]
    fn partition(_: &mut Tile<Self>, _: &Part, _: Tree) -> Partition {
        Partition::None
    }

    /// Sets how to predict a block.
    #[inline(always)]
    fn set_modes(_: &mut Tile<Self>, _: &mut Block) {}

    /// Sets the coefficients of a transform in one of the planes, or in both color planes. The
    /// position is in units of four samples of a plane, which has the prediction there.
    #[inline(always)]
    fn set_coefficients(
        _: &mut Tile<Self>,
        _: &Block,
        _planes: &[usize],
        _: (usize, usize),
        _: TxSize,
    ) {
    }

    /// Predicts a block from other frames or the same one. Gives false to leave it to the tile.
    #[inline(always)]
    fn predict(_: &mut Tile<Self>, _: &Block) -> bool {
        false
    }

    /// Gets the coefficients of a transform from somewhere else than the symbols, if this gives
    /// true.
    #[inline(always)]
    fn take_coefficients(_: &mut Tile<Self>, _: &Block, _plane: usize, _: TxSize) -> bool {
        false
    }

    /// Takes note of a coefficient that is not zero.
    #[inline(always)]
    fn keep_coefficient(&mut self, _position: usize, _value: i32) {}

    /// Takes note of a transform, after its coefficients.
    #[inline(always)]
    fn keep_transform(&mut self, _: &Coefficients, _rotation: usize) {}

    /// Takes note of a block, after its transforms.
    #[inline(always)]
    fn keep_block(_: &mut Tile<Self>, _: &Block) {}

    /// What the encoder remembers about the vectors and warps for the current block.
    #[inline(always)]
    fn known_choices(&self) -> Option<&KnownChoices> {
        None
    }

    /// The filters that the encoder has chosen for the parts of the frame.
    #[inline(always)]
    fn chosen_filters(&self) -> Option<&FilterChoices> {
        None
    }

    /// Finds the number of a choice that the encoder has made.
    #[inline(always)]
    fn index_of(count: usize, is_choice: impl Fn(usize) -> bool) -> usize {
        match Self::IS_ENCODER {
            true => (0..count).find(|&index| is_choice(index)).unwrap_or(0),
            false => 0,
        }
    }
}

impl Coder for SymbolDecoder<'_> {}

/// The state of decoding a tile. The encoder goes through its blocks in the same way.
pub(crate) struct Tile<'a, S> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    pub layout: ChromaLayout,
    pub output: &'a mut Decoded,
    pub symbols: S,
    pub cdfs: Box<Cdfs>,
    /// The part of the frame, in units of four luma samples.
    pub rows: Range<usize>,
    pub columns: Range<usize>,
    pub above: Edge,
    pub left: Edge,
    decoded_units: [DecodedUnits; 3],
    pub partition: PartitionState,
    /// The quantizer index, which blocks can change, and whether the next block can.
    quantizer_index: usize,
    index_can_change: bool,
    /// The colors of the blocks above and to the left, if they have some.
    palettes_above: Vec<[u16; 8]>,
    palettes_left: Vec<[u16; 8]>,
    /// The palette of the current block, and the number of the color of each sample in lines of 64.
    pub palette: [u16; 8],
    pub color_map: Box<[u8; 64 * 64]>,
    pub parts: Vec<TxPart>,
    pub coefficients: [Coefficients; 3],
    /// How the two chroma planes are mixed, starting at 1, or 0 if they are not.
    pub chroma_rotation: usize,
    levels: Box<coefficients::Levels>,
    pub prediction: Box<Prediction>,
    pub predictor: Box<Predictor>,
    pub residual: Box<[i32; 32 * 32]>,
    /// The last filters for loop restoration in each plane.
    filter_banks: [FilterBank; 3],
    vector_bank: VectorBank,
    warp_bank: WarpBank,
    references: &'a [Slot],
    scales: &'a [Scale],
    own_matrices: &'a OwnMatrices,
    motion_field: &'a MotionField,
    known_segments: Option<&'a Grid<u8>>,
    /// Whether blocks have no references to other frames, in a frame where others have.
    is_intra_region: bool,
    /// The reference of superblocks that are copied, if there are any.
    copied: Option<i8>,
    /// Whether the current superblock is not a copy.
    is_active: bool,
    /// The predictions from up to two references, before they are put together.
    layers: Box<[Layer; 2]>,
    /// For `interpolate`.
    buffers: Box<Buffers>,
    /// The weights for the first one, for each luma sample of a block.
    mask: Box<Mask>,
    refined: Box<RefinedBlock>,
}

impl<'a, S: Coder> Tile<'a, S> {
    pub fn new(
        frame: &'a FrameContext<'a>,
        output: &'a mut Decoded,
        rows: Range<usize>,
        columns: Range<usize>,
        symbols: S,
    ) -> Self {
        let size = &frame.header.size;
        let units = DecodedUnits { rows: [0; MAX_BLOCK_UNITS + 2] };
        let copied = frame.header.inter.as_ref().and_then(InterHeader::copied_reference);
        Tile {
            sequence: frame.sequence,
            header: frame.header,
            layout: frame.sequence.info.layout,
            output,
            symbols,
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
            predictor: Default::default(),
            residual: Box::new([0; 32 * 32]),
            filter_banks: [false, true, true].map(FilterBank::new),
            vector_bank: VectorBank::default(),
            warp_bank: WarpBank::default(),
            references: frame.references,
            scales: &frame.scales,
            own_matrices: frame.own_matrices,
            motion_field: frame.motion_field,
            known_segments: frame.known_segments,
            is_intra_region: false,
            copied: copied.map(|reference| reference as i8),
            is_active: copied.is_none(),
            layers: Box::new([[0; 64 * 64]; 2]),
            buffers: Default::default(),
            mask: Box::new([0; MASK_STRIDE * MASK_STRIDE]),
            refined: Box::new([[RefinedVectors::default(); 64]; 64]),
        }
    }

    /// Decodes the tile. This gives the probabilities at its end. `has_changes` is false if all
    /// superblocks are copies.
    pub fn decode(mut self, has_changes: bool) -> Result<(Box<Cdfs>, S)> {
        let step = self.header.superblock_size / 4;
        for row in self.rows.clone().step_by(step) {
            self.start_row(row);
            for column in self.columns.clone().step_by(step) {
                self.decode_superblock(row, column, has_changes)?;
            }
        }
        Ok((self.cdfs, self.symbols))
    }

    /// Prepares for a row of superblocks.
    pub fn start_row(&mut self, row: usize) {
        let end = row + self.header.superblock_size / 4;
        self.left.clear(row..end.min(self.header.size.rows));
        self.vector_bank = VectorBank::default();
        self.warp_bank = WarpBank::default();
    }

    pub fn decode_superblock(
        &mut self,
        row: usize,
        column: usize,
        has_changes: bool,
    ) -> Result<()> {
        let units = self.header.superblock_size / 4;
        self.start_banks(row, column);
        self.index_can_change = self.header.quantization.block_change_shift.is_some();
        self.forget_units(row, column);
        if self.copied.is_some() {
            // The number 1 is for copies that filters can use.
            self.is_active = has_changes && self.symbols.symbol(&mut self.cdfs.modes.bru_mode) == 2;
            self.output.active[(row / units, column / units)] = self.is_active;
        }
        self.decode_root(row, column)
    }

    /// Sets which samples around a new superblock are there.
    fn forget_units(&mut self, row: usize, column: usize) {
        let units = self.header.superblock_size / 4;
        for plane in 0..self.layout.planes() {
            let (x, y) = self.shifts(plane);
            let width = (self.columns.end - column) >> x;
            let height = (self.rows.end - row) >> y;
            let size = (units >> x, units >> y);
            self.decoded_units[plane] = DecodedUnits::new(width, height, size);
        }
    }

    /// Whether luma samples in the current superblock are there. The place is in units of four
    /// samples, as seen from the start of the superblock.
    pub fn is_decoded(&self, (row, column): (usize, usize)) -> bool {
        self.decoded_units[0].rows[row + 1] >> (column + 1) & 1 == 1
    }

    /// By how many bits luma positions are shifted for a plane.
    pub fn shifts(&self, plane: usize) -> (usize, usize) {
        if plane > 0 {
            self.layout.shifts()
        } else {
            (0, 0)
        }
    }

    pub fn has_rows_from(&self, row: usize) -> bool {
        row < self.header.size.rows
    }

    pub fn has_columns_from(&self, column: usize) -> bool {
        column < self.header.size.columns
    }

    /// Up to two blocks at the edges of a block that are in the same row of superblocks, in the
    /// order in which they matter for contexts.
    pub fn neighbors(&self, block: &Block) -> impl Iterator<Item = &BlockInfo> {
        self.neighbors_with(block, block.has_above && !self.is_first_row(block))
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

    /// Remembers a part with vectors of its own for the filters.
    fn store_part(
        &mut self,
        plane: usize,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
    ) {
        if self.output.parts[0].stride() == 0 {
            return;
        }
        let info = PartInfo {
            width: width.min(64) as u8,
            height: height.min(64) as u8,
            is_first_row: false,
            is_first_column: false,
        };
        let parts = &mut self.output.parts[usize::from(plane > 0)];
        for i in 0..height / 4 {
            let cells = parts.row_mut(row + i, column..column + width / 4);
            cells.fill(PartInfo { is_first_row: i == 0, ..info });
            cells[0].is_first_column = true;
        }
    }

    /// Decodes a block and stores what later blocks need to know about it.
    pub fn decode_block(&mut self, mut block: Block) -> Result<()> {
        self.read_modes(&mut block)?;
        let has_motion = block.motion.references[0] != reference::NONE;
        if has_motion {
            block.info.motion = self.output.motions.len() as u32;
            self.output.motions.push(block.motion);
        }
        let quantizer = self.block_quantizer(&block);
        if block.tree != Tree::Chroma {
            block.info.quantizer = quantizer;
            if block.info.palette_size > 0 {
                self.read_color_map(&block)?;
            }
            self.read_transform_sizes(&mut block)?;
            self.store_luma_info(&block);
        }
        if let Some(chroma) = block.chroma {
            let rows = chroma.row..chroma.row + chroma.size.rows();
            let columns = chroma.column..chroma.column + chroma.size.columns();
            self.above.sizes[1][columns].fill(chroma.size);
            self.left.sizes[1][rows].fill(chroma.size);
        }
        self.store_chroma_info(&block, quantizer);
        self.store_parts(&block);
        if S::HAS_SAMPLES {
            self.predict_motion(&block);
        }
        if block.info.skip {
            self.clear_levels(&block);
        }
        self.decode_samples(&block);
        if block.motion.kind.is_warp() {
            self.warp_bank.add(&block.motion, 2);
        }
        if self.sequence.motion.vector_bank && block.tree != Tree::Chroma && self.is_active {
            self.vector_bank.add(&block, self.header.superblock_size);
        }
        S::keep_block(self, &block);
        Ok(())
    }

    fn store_chroma_info(&mut self, block: &Block, quantizer: BlockQuantizer) {
        let Some(chroma) = block.chroma else { return };
        let info = ChromaInfo {
            is_smooth: block.from_luma.is_none() && block.chroma_mode.is_smooth(),
            from_luma: block.from_luma.is_some(),
            quantizer,
        };
        let rows = chroma.row..chroma.row + chroma.size.rows();
        let columns = chroma.column..chroma.column + chroma.size.columns();
        self.output.chroma.fill(rows, columns, info);
    }

    /// Remembers the whole block for the filters. Its parts may follow.
    fn store_parts(&mut self, block: &Block) {
        if let Some(chroma) = block.chroma {
            let (shift_x, shift_y) = self.layout.shifts();
            let start = (chroma.row >> shift_y, chroma.column >> shift_x);
            self.store_part(1, start, (chroma.plane_size.width(), chroma.plane_size.height()));
        }
        if block.tree != Tree::Chroma {
            let size = (block.size.width(), block.size.height());
            self.store_part(0, (block.row, block.column), size);
        }
    }

    /// Predicts a block from other blocks, if it is made like that.
    fn predict_motion(&mut self, block: &Block) {
        let has_motion = block.motion.references[0] != reference::NONE;
        let is_copy = block.motion.is_copy();
        if has_motion && !S::predict(self, block) {
            if is_copy {
                self.predict_copy(block);
            } else {
                self.predict_inter(block);
            }
        }
        if block.tree != Tree::Chroma && (is_copy || !has_motion) {
            self.forget_motion(block);
        }
    }

    /// Later blocks see that there are no coefficients in a block.
    fn clear_levels(&mut self, block: &Block) {
        let luma = (block.row, block.column, block.size);
        let chroma = block.chroma.map(|chroma| (chroma.row, chroma.column, chroma.size));
        for plane in 0..3 {
            let Some((row, column, size)) = (if plane == 0 { Some(luma) } else { chroma }) else {
                break;
            };
            let (x, y) = self.shifts(plane);
            let columns = column >> x..(column + size.columns()) >> x;
            let rows = row >> y..(row + size.rows()) >> y;
            for (edge, range) in [(&mut self.above, columns), (&mut self.left, rows)] {
                edge.levels[plane][range.clone()].fill(0);
                edge.dc_signs[plane][range].fill(0);
            }
        }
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
