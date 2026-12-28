//! How superblocks are split into blocks.

use super::{Block, ChromaBlock, Coder, Tile, Tree};
use crate::block::{BlockSize, Partition};
use crate::error::{DecodeError, Result};

/// What a part of a block needs to know about the block around it.
#[derive(Clone, Copy)]
pub(crate) struct Part {
    pub row: usize,
    pub column: usize,
    pub size: BlockSize,
    /// The size of the block around it.
    parent: Option<BlockSize>,
    /// Some of the parts are too small to have their own chroma block, so they share one.
    shares_chroma: bool,
    /// Whether the chroma block belongs to this part. If it is shared, that is the last part.
    has_chroma: bool,
    /// Whether luma and chroma of the part can be split in different ways, without references to
    /// other frames.
    can_be_intra_region: bool,
}

/// What is known about the partitions around the current block.
pub(super) struct PartitionState {
    /// How the luma part of a 64x64 block is split.
    luma: Partition,
    /// Whether the chroma part of the block is split in the same way.
    chroma_follows: bool,
    /// Whether chroma can be predicted from luma if they are split in different ways.
    pub from_luma: bool,
    chroma: (usize, usize, BlockSize),
}

impl Default for PartitionState {
    fn default() -> Self {
        PartitionState {
            luma: Partition::None,
            chroma_follows: false,
            from_luma: false,
            chroma: (0, 0, BlockSize::B4X4),
        }
    }
}

/// Contexts for the first symbols, by block size.
const SIZE_CONTEXTS: [u8; 29] =
    [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 0, 0, 0];
const DIRECTION_CONTEXTS: [u8; 29] = [
    0, 0, 0, 0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 13, 14, 13, 14, 0, 0, 0, 0,
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Horizontal,
    Vertical,
}

impl<S: Coder> Tile<'_, S> {
    pub(super) fn decode_superblock(
        &mut self,
        row: usize,
        column: usize,
        size: BlockSize,
    ) -> Result<()> {
        let part = Part {
            row,
            column,
            size,
            parent: None,
            shares_chroma: false,
            has_chroma: true,
            can_be_intra_region: self.sequence.partition.separate_chroma_inter
                && !self.header.is_intra(),
        };
        self.decode_partition(part, Tree::Shared)
    }

    fn decode_partition(&mut self, part: Part, tree: Tree) -> Result<()> {
        let Part { row, column, size, has_chroma, .. } = part;
        if !self.has_rows_from(row) || !self.has_columns_from(column) {
            return Ok(());
        }
        let is_separate = self.sequence.partition.separate_chroma && self.header.is_intra();
        if is_separate && tree == Tree::Shared && size == BlockSize::B64X64 {
            let part = Part { shares_chroma: false, has_chroma: true, ..part };
            self.decode_partition(part, Tree::Luma)?;
            return self.decode_partition(part, Tree::Chroma);
        }
        if size.width() == self.header.superblock_size && size.width() == size.height() {
            self.read_restoration(row, column, tree);
        }
        let known = S::partition(self, &part, tree);
        let partition = self.read_partition(&part, tree, known);
        let is_region = self.read_region(&part, tree, partition);
        let tree = if is_region { Tree::Luma } else { tree };
        self.is_intra_region |= is_region;
        if self.header.is_intra() {
            self.update_partition_state(&part, tree, partition);
        }

        let mut shares = part.shares_chroma;
        if !shares && has_chroma {
            shares = self.is_chroma_shared(partition, size);
            self.partition.chroma = (row, column, size);
        }
        let invalid = DecodeError::Invalid("a block cannot be split like that");
        let part_size = size.split(partition).ok_or(invalid)?;
        let (rows, columns) = (size.rows(), size.columns());
        let is_large = |size: BlockSize| size.width() > 4 && size.height() > 4;
        let has_middle = matches!(partition, Partition::Horizontal3 | Partition::Vertical3);
        // The first parts have no chroma if they share it with the last one.
        let first = Part {
            size: part_size,
            parent: Some(size),
            shares_chroma: shares,
            has_chroma: has_chroma && !shares,
            can_be_intra_region: part.can_be_intra_region
                && is_large(part_size)
                && (!has_middle || size.split_middle().is_some_and(is_large)),
            ..part
        };
        let last = Part { has_chroma, ..first };
        match partition {
            Partition::None => {
                let block = self.new_block(&part, tree);
                self.decode_block(block)?;
            }
            Partition::Horizontal => {
                self.decode_partition(first, tree)?;
                self.decode_partition(Part { row: row + rows / 2, ..last }, tree)?;
            }
            Partition::Vertical => {
                self.decode_partition(first, tree)?;
                self.decode_partition(Part { column: column + columns / 2, ..last }, tree)?;
            }
            Partition::Horizontal3 | Partition::Vertical3 => {
                let is_horizontal = partition == Partition::Horizontal3;
                let at = |down: usize, right: usize| {
                    // In quarters of the long side, and in halves of the short one.
                    if is_horizontal {
                        (row + down * rows / 4, column + right * columns / 2)
                    } else {
                        (row + right * rows / 2, column + down * columns / 4)
                    }
                };
                self.decode_partition(first, tree)?;
                let middle_size = size.split_middle().ok_or(invalid)?;
                // The middle parts can be small enough to share a chroma block of their own.
                let shifts = self.layout.shifts();
                let shares_middle = has_chroma
                    && if is_horizontal {
                        size == BlockSize::B8X32 && shifts.0 == 1
                    } else {
                        size == BlockSize::B32X8 && shifts.1 == 1
                    };
                let (middle_row, middle_column) = at(1, 0);
                if shares_middle {
                    let half =
                        if is_horizontal { Partition::Horizontal } else { Partition::Vertical };
                    let size = size.split(half).ok_or(invalid)?;
                    self.partition.chroma = (middle_row, middle_column, size);
                }
                let middle =
                    Part { size: middle_size, shares_chroma: shares || shares_middle, ..first };
                self.decode_partition(
                    Part {
                        row: middle_row,
                        column: middle_column,
                        has_chroma: middle.has_chroma && !shares_middle,
                        ..middle
                    },
                    tree,
                )?;
                let (row, column) = at(1, 1);
                self.decode_partition(Part { row, column, ..middle }, tree)?;
                let (row, column) = at(3, 0);
                self.decode_partition(Part { row, column, ..last }, tree)?;
            }
            Partition::Horizontal4A | Partition::Horizontal4B => {
                let large = size.split(Partition::Horizontal).ok_or(invalid)?;
                let medium = large.split(Partition::Horizontal).ok_or(invalid)?;
                let (second, third, middle) = match partition {
                    Partition::Horizontal4A => (medium, large, 3),
                    _ => (large, medium, 5),
                };
                let at = |eighths| row + eighths * rows / 8;
                self.decode_partition(first, tree)?;
                self.decode_partition(Part { row: at(1), size: second, ..first }, tree)?;
                self.decode_partition(Part { row: at(middle), size: third, ..first }, tree)?;
                self.decode_partition(Part { row: at(7), ..last }, tree)?;
            }
            Partition::Vertical4A | Partition::Vertical4B => {
                let large = size.split(Partition::Vertical).ok_or(invalid)?;
                let medium = large.split(Partition::Vertical).ok_or(invalid)?;
                let (second, third, middle) = match partition {
                    Partition::Vertical4A => (medium, large, 3),
                    _ => (large, medium, 5),
                };
                let at = |eighths| column + eighths * columns / 8;
                self.decode_partition(first, tree)?;
                self.decode_partition(Part { column: at(1), size: second, ..first }, tree)?;
                self.decode_partition(Part { column: at(middle), size: third, ..first }, tree)?;
                self.decode_partition(Part { column: at(7), ..last }, tree)?;
            }
            Partition::Split => {
                let part = Part { shares_chroma: false, ..last };
                let (lower, right) = (row + rows / 2, column + columns / 2);
                self.decode_partition(part, tree)?;
                self.decode_partition(Part { column: right, ..part }, tree)?;
                self.decode_partition(Part { row: lower, ..part }, tree)?;
                self.decode_partition(Part { row: lower, column: right, ..part }, tree)?;
            }
        }
        if is_region {
            // All parts have one chroma block together.
            self.partition.chroma = (row, column, size);
            self.partition.from_luma = true;
            let block = self.new_block(&Part { has_chroma: true, ..part }, Tree::Chroma);
            self.decode_block(block)?;
            self.is_intra_region = false;
        }
        Ok(())
    }

    /// Reads whether a part has no references to other frames.
    fn read_region(&mut self, part: &Part, tree: Tree, partition: Partition) -> bool {
        use Partition::*;
        let (width, height) = (part.size.width(), part.size.height());
        let is_possible = part.can_be_intra_region
            && self.is_active
            && tree == Tree::Shared
            && width.max(height) <= 64
            && width.min(height) >= 8
            && width.min(height) < self.header.superblock_size
            && matches!(partition, Horizontal | Vertical | Horizontal3 | Vertical3);
        if !is_possible {
            return false;
        }
        let context = match width * height {
            0..=128 => 0,
            129..=512 => 1,
            513..=1024 => 2,
            _ => 3,
        };
        !self.symbols.flag(&mut self.cdfs.modes.region_type[context])
    }

    fn new_block(&self, part: &Part, tree: Tree) -> Block {
        let &Part { row, column, size, has_chroma, .. } = part;
        let mut chroma = None;
        if has_chroma && self.layout.planes() > 1 && tree != Tree::Luma {
            let (row, column, size) = self.partition.chroma;
            chroma = size.subsampled(self.layout.shifts()).map(|plane_size| ChromaBlock {
                row,
                column,
                size,
                plane_size,
                has_above: row > self.rows.start,
                has_left: column > self.columns.start,
            });
        }
        let has_above = row > self.rows.start;
        let has_left = column > self.columns.start;
        let block = Block::new(row, column, size, tree, has_above, has_left, chroma);
        Block { shares_chroma: part.shares_chroma && tree == Tree::Shared, ..block }
    }

    /// Keeps track of whether chroma has to be split like luma.
    fn update_partition_state(&mut self, part: &Part, tree: Tree, partition: Partition) {
        use Partition::*;
        let state = &mut self.partition;
        let is_whole = part.size == BlockSize::B64X64;
        let top = state.luma;
        match tree {
            Tree::Luma if is_whole => {
                let simple = [None, Horizontal, Horizontal3, Vertical, Vertical3];
                state.chroma_follows = simple.contains(&partition);
                state.luma = partition;
            }
            Tree::Chroma if is_whole => {
                let same_direction = top.is_horizontal() && partition.is_horizontal()
                    || top.is_vertical() && partition.is_vertical();
                state.from_luma = state.chroma_follows || partition == None || same_direction;
            }
            Tree::Luma if part.parent == Some(BlockSize::B64X64) => {
                let again = matches!(top, Horizontal | Horizontal3) && partition.is_horizontal()
                    || matches!(top, Vertical | Vertical3) && partition.is_vertical();
                if partition == None || again {
                    state.chroma_follows = false;
                }
            }
            _ => {}
        }
    }

    fn is_too_small_for_chroma(&self, size: BlockSize) -> bool {
        let (x, y) = self.layout.shifts();
        x == 1 && size.columns() == 1 || y == 1 && size.rows() == 1
    }

    /// Whether some parts are so small that they need to share a chroma block.
    fn is_chroma_shared(&self, partition: Partition, size: BlockSize) -> bool {
        let is_small =
            |size: Option<BlockSize>| size.is_some_and(|size| self.is_too_small_for_chroma(size));
        if is_small(size.split(partition)) {
            return true;
        }
        let shares_middle = size == BlockSize::B8X32 && self.layout.shifts().0 == 1;
        partition == Partition::Horizontal3 && !shares_middle && is_small(size.split_middle())
    }

    fn read_partition(&mut self, part: &Part, tree: Tree, known: Partition) -> Partition {
        use Partition::*;
        let size = part.size;
        let mut allowed = [false; 10];
        for partition in Partition::ALL {
            allowed[partition as usize] = self.is_allowed(part, tree, partition);
        }
        let mut choices = allowed.iter().filter(|&&allowed| allowed).count();
        if choices == 0 {
            allowed[None as usize] = true;
            choices = 1;
        }
        if let Some(partition) = self.implied_partition(part, tree) {
            if allowed[partition as usize] {
                return partition;
            }
        }
        let is_allowed = |partition: Partition| allowed[partition as usize];
        if choices == 1 {
            return Partition::ALL.into_iter().find(|&p| is_allowed(p)).unwrap_or(None);
        }

        if !self.is_active {
            return None;
        }
        let plane = usize::from(tree == Tree::Chroma);
        let (left, above) = (&self.left.sizes[plane], &self.above.sizes[plane]);
        let is_flatter = |row: usize, log2: usize| usize::from(left[row].height_log2() < log2);
        let is_narrower =
            |column: usize, log2: usize| usize::from(above[column].width_log2() < log2);
        let context = 2 * is_flatter(part.row, size.height_log2().max(3))
            + is_narrower(part.column, size.width_log2().max(3));
        let size_context = 4 * usize::from(SIZE_CONTEXTS[size.index()]);
        let cdfs = &mut self.cdfs.modes;
        let cdf = &mut cdfs.do_split[plane][size_context + context];
        if is_allowed(None) && !self.symbols.code_flag(cdf, known != None) {
            return None;
        }
        if is_allowed(Split) {
            let blocks = &self.output.blocks;
            let above = part.row > self.rows.start
                && blocks[(part.row - 1, part.column)].size.width_log2() < size.width_log2();
            let left = part.column > self.columns.start
                && blocks[(part.row, part.column - 1)].size.height_log2() < size.height_log2();
            let whole = if size == BlockSize::B256X256 { 4 } else { 0 };
            let context = whole + 2 * usize::from(left) + usize::from(above);
            let cdf = &mut cdfs.do_square_split[plane][context];
            if self.symbols.code_flag(cdf, known == Split) {
                return Split;
            }
        }
        let some_allowed =
            |choices: &[Partition]| choices.iter().any(|&partition| is_allowed(partition));
        let direction = match implied_direction(size, tree) {
            Some(direction) => direction,
            _ if !some_allowed(&[Horizontal, Horizontal3, Horizontal4A, Horizontal4B]) => {
                Direction::Vertical
            }
            _ if !some_allowed(&[Vertical, Vertical3, Vertical4A, Vertical4B]) => {
                Direction::Horizontal
            }
            _ => {
                let context = 4 * usize::from(DIRECTION_CONTEXTS[size.index()]) + context;
                let cdf = &mut cdfs.rect_type[plane][context];
                match self.symbols.code_flag(cdf, known.is_vertical()) {
                    false => Direction::Horizontal,
                    true => Direction::Vertical,
                }
            }
        };
        let [half, three, four_a, four_b] = match direction {
            Direction::Horizontal => [Horizontal, Horizontal3, Horizontal4A, Horizontal4B],
            Direction::Vertical => [Vertical, Vertical3, Vertical4A, Vertical4B],
        };
        let context = size_context
            + match direction {
                Direction::Horizontal => {
                    let log2 = (size.height_log2() - 1).max(3);
                    2 * is_flatter(part.row, log2) + is_flatter(part.row + size.rows() / 2, log2)
                }
                Direction::Vertical => {
                    let log2 = (size.width_log2() - 1).max(3);
                    2 * is_narrower(part.column, log2)
                        + is_narrower(part.column + size.columns() / 2, log2)
                }
            };
        let (allows_three, allows_four) = (is_allowed(three), some_allowed(&[four_a, four_b]));
        let mut is_extended = allows_three || allows_four;
        if is_extended && is_allowed(half) {
            let cdf = &mut cdfs.do_ext_partition[plane][context];
            is_extended = self.symbols.code_flag(cdf, known != half);
        }
        if !is_extended {
            return half;
        }
        let mut is_uneven = allows_four;
        if allows_three && allows_four {
            let cdf = &mut cdfs.do_uneven_4way[plane][context];
            is_uneven = self.symbols.code_flag(cdf, known != three);
        }
        match is_uneven {
            false => three,
            true if self.symbols.code_bit(known == four_b) => four_b,
            true => four_a,
        }
    }

    fn is_allowed(&self, part: &Part, tree: Tree, partition: Partition) -> bool {
        use Partition::*;
        let size = part.size;
        let Some(part_size) = size.split(partition) else { return false };
        if !self.header.is_intra() && !self.is_intra_region && part_size == BlockSize::B4X4 {
            return false;
        }
        match implied_direction(size, tree) {
            Some(Direction::Vertical) if partition.is_horizontal() => return false,
            Some(Direction::Horizontal) if partition.is_vertical() => return false,
            _ => {}
        }
        let (width, height) = (part_size.width(), part_size.height());
        let ratio = width.max(height) / width.min(height);
        if ratio > self.sequence.partition.max_aspect_ratio && (partition == None || ratio >= 8) {
            return false;
        }

        let has_planes = self.layout.planes() > 1;
        let mut shares = part.shares_chroma;
        if part.has_chroma && tree != Tree::Chroma && !shares {
            shares = self.is_chroma_shared(partition, size);
        }
        let shifts = self.layout.shifts();
        let has_own_chroma = part.has_chroma && !shares && tree != Tree::Luma;
        let will_have_chroma = tree == Tree::Luma
            && size.width() >= 64
            && size.height() >= 64
            && size.subsampled(shifts).is_some();
        if (has_own_chroma || will_have_chroma) && part_size.subsampled(shifts).is_none() {
            return false;
        }

        let tools = &self.sequence.partition;
        let is_long = |long: usize, short: usize| tree != Tree::Chroma || long > 16 && short > 8;
        let is_longest = |long: usize| tree != Tree::Chroma || long == 64;
        let (block_width, block_height) = (size.width(), size.height());
        let is_possible = match partition {
            Horizontal3 => tools.extended && is_long(block_height, block_width),
            Vertical3 => tools.extended && is_long(block_width, block_height),
            Horizontal4A | Horizontal4B => {
                tools.extended
                    && is_long(block_height, block_width)
                    && tools.uneven_4way
                    && is_longest(block_height)
            }
            Vertical4A | Vertical4B => {
                tools.extended
                    && is_long(block_width, block_height)
                    && tools.uneven_4way
                    && is_longest(block_width)
            }
            None => {
                tree == Tree::Chroma && size == BlockSize::B8X8
                    || self.has_rows_from(part.row + size.rows() / 2)
                        && self.has_columns_from(part.column + size.columns() / 2)
            }
            Horizontal | Vertical | Split => true,
        };
        if !is_possible {
            return false;
        }
        if !(part.has_chroma && tree != Tree::Luma && has_planes && shares) {
            return true;
        }
        // The last part has the chroma block, so it must be inside the frame.
        match partition {
            Horizontal => self.has_rows_from(part.row + size.rows() / 2),
            Horizontal3 => self.has_rows_from(part.row + 3 * (size.rows() / 4)),
            Horizontal4A | Horizontal4B => self.has_rows_from(part.row + 7 * part_size.rows()),
            Vertical => self.has_columns_from(part.column + size.columns() / 2),
            Vertical3 => self.has_columns_from(part.column + 3 * (size.columns() / 4)),
            Vertical4A | Vertical4B => self.has_columns_from(part.column + 7 * part_size.columns()),
            None | Split => true,
        }
    }

    /// The partition that the stream leaves out, because there is a reason to expect it.
    fn implied_partition(&self, part: &Part, tree: Tree) -> Option<Partition> {
        let size = part.size;
        if size == BlockSize::B4X4 || size >= BlockSize::B4X32 {
            return Some(Partition::None);
        }
        if tree == Tree::Chroma {
            if size == BlockSize::B8X8 {
                return Some(Partition::None);
            }
            if size == BlockSize::B64X64 && self.partition.chroma_follows {
                return Some(self.partition.luma);
            }
        }
        // At the end of the frame, blocks are split until they fit.
        let (rows, columns) = (size.rows(), size.columns());
        let has_rows = |part_of: usize| self.has_rows_from(part.row + rows / part_of);
        let has_columns = |part_of: usize| self.has_columns_from(part.column + columns / part_of);
        if has_rows(2) && has_columns(2) {
            return None;
        }
        let split_rows = if rows == columns {
            !has_rows(2)
        } else if rows > columns {
            if has_rows(2) && (columns < 4 || has_columns(4)) {
                return None;
            }
            true
        } else {
            if has_columns(2) && (rows < 4 || has_rows(4)) {
                return None;
            }
            false
        };
        Some(if split_rows { Partition::Horizontal } else { Partition::Vertical })
    }
}

/// Narrow blocks can only be split along their long side.
fn implied_direction(size: BlockSize, tree: Tree) -> Option<Direction> {
    match size {
        BlockSize::B4X8 | BlockSize::B64X128 | BlockSize::B128X256 | BlockSize::B4X16 => {
            Some(Direction::Horizontal)
        }
        BlockSize::B8X4 | BlockSize::B128X64 | BlockSize::B256X128 | BlockSize::B16X4 => {
            Some(Direction::Vertical)
        }
        BlockSize::B8X16 | BlockSize::B8X32 if tree == Tree::Chroma => Some(Direction::Horizontal),
        BlockSize::B16X8 | BlockSize::B32X8 if tree == Tree::Chroma => Some(Direction::Vertical),
        _ => None,
    }
}
