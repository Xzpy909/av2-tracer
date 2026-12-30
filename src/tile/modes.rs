//! Reads how blocks are predicted.

use super::{Accumulate, Block, ChromaBlock, Coder, Tile, Tree};
use crate::block::{
    reference, BlockInfo, BlockMotion, BlockSize, InterpolationFilter, Mode, MotionMode, Precision,
};
use crate::error::{DecodeError, Result};
use crate::header::max_index;

/// The number of modes without a direction. In joint modes they come first.
const NON_DIRECTIONAL: usize = 5;
const DIRECTIONAL: usize = 56;
const JOINT_MODES_COUNT: usize = NON_DIRECTIONAL + DIRECTIONAL;

/// The angles of a mode are up to three steps away from the main one, in both directions.
const ANGLES: usize = 7;

const JOINT_MODES: [Mode; 13] = [
    Mode::Dc,
    Mode::Smooth,
    Mode::SmoothVertical,
    Mode::SmoothHorizontal,
    Mode::Paeth,
    Mode::D45,
    Mode::D67,
    Mode::Vertical,
    Mode::D113,
    Mode::D135,
    Mode::D157,
    Mode::Horizontal,
    Mode::D203,
];

/// Directional joint modes, starting with the most common ones.
const COMMON_DIRECTIONS: [u8; DIRECTIONAL] = [
    17, 45, 3, 10, 24, 31, 38, 52, 15, 19, 43, 47, 1, 5, 8, 12, 22, 26, 29, 33, 36, 40, 50, 54, 16,
    18, 44, 46, 2, 4, 9, 11, 23, 25, 30, 32, 37, 39, 51, 53, 14, 20, 42, 48, 0, 6, 7, 13, 21, 27,
    28, 34, 35, 41, 49, 55,
];

const CHROMA_MODES: [Mode; 13] = [
    Mode::Dc,
    Mode::Smooth,
    Mode::SmoothVertical,
    Mode::SmoothHorizontal,
    Mode::Paeth,
    Mode::Vertical,
    Mode::Horizontal,
    Mode::D45,
    Mode::D135,
    Mode::D67,
    Mode::D113,
    Mode::D157,
    Mode::D203,
];

/// Contexts for forward skip coding, by block size.
pub(crate) const SKIP_CODING_CONTEXTS: [u8; 29] =
    [0, 1, 1, 2, 3, 3, 4, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 3, 3, 4, 4, 6, 6, 4, 4, 6, 6];

/// How chroma samples are predicted from the luma samples of the same block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChromaFromLuma {
    /// With these factors for the two planes, in eighths.
    Scaled([i32; 2]),
    /// With factors that the samples around the block give.
    Derived,
    /// With several factors for each sample, which the samples around the block give. The
    /// direction says which samples to use.
    Filtered(usize),
}

impl Block {
    /// A block whose modes are not known yet.
    pub(super) fn new(
        row: usize,
        column: usize,
        size: BlockSize,
        tree: Tree,
        has_above: bool,
        has_left: bool,
        chroma: Option<ChromaBlock>,
    ) -> Self {
        Block {
            row,
            column,
            size,
            tree,
            has_above,
            has_left,
            chroma,
            shares_chroma: false,
            info: BlockInfo { size, row: row as u16, column: column as u16, ..Default::default() },
            motion: BlockMotion {
                size,
                row: row as u32,
                column: column as u32,
                ..Default::default()
            },
            tools: Default::default(),
            lossless: false,
            line: 0,
            second_line: false,
            accumulate: Accumulate::No,
            accumulate_chroma: Accumulate::No,
            chroma_mode: Mode::Dc,
            chroma_angle_delta: 0,
            from_luma: None,
            matrix_mode: 0,
            matrix_transposed: false,
            colors_by_columns: false,
            choice: Default::default(),
            tx_partition: 0,
        }
    }
}

impl<S: Coder> Tile<'_, S> {
    /// Sets the modes of a block that is a copy of a reference.
    fn copy_reference(&mut self, block: &mut Block, reference: i8) {
        block.info.skip = true;
        block.lossless = self.header.quantization.lossless[0];
        block.motion.references = [reference, reference::NONE];
        block.motion.mode = MotionMode::New;
        block.motion.precision = Precision::WHOLE;
        block.motion.filter = InterpolationFilter::Sharp;
        self.quantizer_index = self.header.quantization.base_index;
        self.read_copy_choices(block);
        let columns = block.column..block.column + block.size.columns();
        let rows = block.row..block.row + block.size.rows();
        self.above.known_segments[columns].fill(0);
        self.left.known_segments[rows].fill(0);
    }

    pub(super) fn read_modes(&mut self, block: &mut Block) -> Result<()> {
        S::set_modes(self, block);
        if let Some(reference) = self.copied.filter(|_| !self.is_active) {
            self.copy_reference(block, reference);
            return Ok(());
        }
        let size = block.size;
        let is_luma = block.tree != Tree::Chroma;
        let is_small = size.width() <= 64 && size.height() <= 64;
        if is_luma {
            let comes_first = self.header.segmentation.before_skip;
            let mut is_inter = false;
            if !self.header.is_intra() {
                block.info.segment = self.read_inter_segment(block, true)?;
                block.motion.is_skip_mode = self.read_skip_mode(block);
                is_inter = self.read_is_inter(block);
                if is_inter && self.references.is_empty() {
                    return Err(DecodeError::Invalid("there is nothing to predict a block from"));
                }
            } else if comes_first {
                block.info.segment = self.read_segment(block)?;
            }
            let block_copy = self.header.block_copy.filter(|_| {
                is_small && size != BlockSize::B64X64 && !is_inter && !self.is_intra_region
            });
            let is_copy = block_copy.is_some() && {
                let motions = &self.output.motions;
                let is_copy = |info: &&BlockInfo| motions[info.motion as usize].is_copy();
                let context = self.neighbors(block).filter(is_copy).count();
                self.symbols
                    .code_flag(&mut self.cdfs.modes.intrabc[context], block.motion.is_copy())
            };
            if is_copy || is_inter {
                block.info.skip = self.read_skip(block);
            }
            if !comes_first {
                block.info.segment = match self.header.is_intra() {
                    true => self.read_segment(block)?,
                    false => self.read_inter_segment(block, false)?,
                };
            }
            block.lossless = self.header.quantization.lossless[usize::from(block.info.segment)];
            self.read_filter_choices(block);
            self.read_quantizer_change(block);
            if is_inter {
                self.index_can_change = false;
                self.read_inter_modes(block);
                return Ok(());
            }
            if let Some(settings) = block_copy.filter(|_| is_copy) {
                self.index_can_change = false;
                self.read_block_copy(block, settings);
                self.check_block_copy(block)?;
                return Ok(());
            }
            block.motion.references = [reference::NONE; 2];
            self.read_luma_mode(block);
        } else {
            // The luma part was decoded earlier. It can be a copy, but this part is not.
            let info = self.output.blocks[(block.row, block.column)];
            block.info = BlockInfo { skip: false, motion: 0, ..info };
            block.lossless = self.header.quantization.lossless[usize::from(block.info.segment)];
        }
        self.index_can_change = false;
        if let Some(chroma) = block.chroma {
            self.read_chroma_mode(block, &chroma);
        }
        if is_luma {
            let can_have_palette =
                size >= BlockSize::B8X8 && is_small && self.header.screen_content;
            if can_have_palette && block.info.mode == Mode::Dc {
                self.read_palette(block);
            }
            let is_large_enough = size.width().min(size.height()) > 4
                && size.width() * size.height() >= 128
                && self.sequence.intra.matrix;
            if is_large_enough && block.info.mode == Mode::Dc && block.info.palette_size == 0 {
                let context = self.neighbors(block).filter(|info| info.matrix).count();
                let cdfs = &mut self.cdfs.modes;
                block.info.matrix =
                    self.symbols.code_flag(&mut cdfs.use_dip[context], block.info.matrix);
                if block.info.matrix {
                    block.matrix_transposed = self.symbols.code_bit(block.matrix_transposed);
                    block.matrix_mode = self.symbols.code(&mut cdfs.dip_mode, block.matrix_mode);
                }
            }
        }
        Ok(())
    }

    /// The segment that a block is likely to have, and the context for reading it.
    pub(crate) fn predict_segment(&self, block: &Block) -> (u8, usize) {
        let (row, column) = (block.row, block.column);
        let segment = |row: usize, column: usize| self.output.blocks[(row, column)].segment;
        let above = block.has_above.then(|| segment(row - 1, column));
        let left = block.has_left.then(|| segment(row, column - 1));
        let corner = (block.has_above && block.has_left).then(|| segment(row - 1, column - 1));
        let expected = match (above, left) {
            (Some(above), Some(_)) if corner == Some(above) => above,
            (_, Some(left)) => left,
            (Some(above), None) => above,
            (None, None) => 0,
        };
        let context = match (corner, above, left) {
            (Some(corner), Some(above), Some(left)) => match (corner == above, corner == left) {
                (true, true) => 2,
                (false, false) => usize::from(above == left),
                _ => 1,
            },
            _ => 0,
        };
        (expected, context)
    }

    pub(super) fn read_segment(&mut self, block: &Block) -> Result<u8> {
        let segmentation = &self.header.segmentation;
        if !segmentation.enabled {
            return Ok(0);
        }
        let (expected, context) = self.predict_segment(block);
        if block.info.skip && !self.header.quantization.lossless.contains(&true) {
            return Ok(expected);
        }
        let count = segmentation.last_active + 1;
        // Encoders know the segment.
        let known = match S::IS_ENCODER {
            true => segment_difference(block.info.segment, expected, count),
            false => 0,
        };
        let cdfs = &mut self.cdfs.modes;
        let is_high = self.sequence.max_segments > 8
            && self.symbols.code_flag(&mut cdfs.seg_id_ext_flag[context], known >= 8);
        let difference = if is_high {
            8 + self.symbols.code(&mut cdfs.segment_id_ext[context], known.saturating_sub(8))
        } else {
            self.symbols.code(&mut cdfs.segment_id[context], known)
        };
        let segment = undo_difference(difference, usize::from(expected), count);
        match segment {
            Some(segment) if segment < count => Ok(segment as u8),
            _ => Err(DecodeError::Invalid("a segment does not exist")),
        }
    }

    /// Reads whether a block with motion has no coefficients.
    fn read_skip(&mut self, block: &Block) -> bool {
        let segmentation = &self.header.segmentation;
        if segmentation.before_skip && segmentation.segments[usize::from(block.info.segment)].skip {
            return true;
        }
        let context = self.all_neighbors(block).filter(|info| info.skip).count();
        let context = context + 3 * usize::from(block.motion.is_skip_mode);
        self.symbols.code_flag(&mut self.cdfs.modes.skip[context], block.info.skip)
    }

    fn read_quantizer_change(&mut self, block: &Block) {
        const SMALL: usize = 7;
        let Some(shift) = self.header.quantization.block_change_shift else { return };
        let mut index = self.quantizer_index as i32;
        let is_whole = block.size.width() == self.header.superblock_size
            && block.size.height() == self.header.superblock_size;
        if self.index_can_change && !(is_whole && block.info.skip) {
            let mut size = self.symbols.symbol(&mut self.cdfs.modes.delta_q);
            if size == SMALL {
                let bits = self.symbols.bits(3) + 1;
                size = self.symbols.bits(bits) as usize + (1 << bits) + SMALL - 2;
            }
            if size > 0 {
                let is_negative = self.symbols.bit();
                let change = if is_negative { -(size as i32) } else { size as i32 };
                index += change << shift;
            }
        }
        let max = max_index(self.sequence.info.bit_depth) as i32;
        self.quantizer_index = index.clamp(1, max) as usize;
    }

    fn read_luma_mode(&mut self, block: &mut Block) {
        let size = block.size;
        let can_skip_coding =
            self.sequence.transform.intra_identity && size.width() <= 32 && size.height() <= 32;
        let accumulates = block.accumulate != Accumulate::No;
        let cdfs = &mut self.cdfs.modes;
        if block.lossless && self.symbols.code_flag(&mut cdfs.use_dpcm_y, accumulates) {
            let is_horizontal = block.accumulate == Accumulate::Horizontal;
            if self.symbols.code_flag(&mut cdfs.dpcm_mode_y, is_horizontal) {
                block.info.mode = Mode::Horizontal;
                block.info.joint_mode = 50;
                block.accumulate = Accumulate::Horizontal;
            } else {
                block.info.mode = Mode::Vertical;
                block.info.joint_mode = 22;
                block.accumulate = Accumulate::Vertical;
            }
            if can_skip_coding {
                self.read_skip_coding(block);
            }
            return;
        }

        const FIRST_MODES: usize = 13;
        let (left, above) = self.joint_modes_around(block);
        let context = usize::from(left >= NON_DIRECTIONAL) + usize::from(above >= NON_DIRECTIONAL);
        let known = match S::IS_ENCODER {
            true => {
                let places = places_of_joint_modes(size, [left, above]);
                usize::from(places[usize::from(block.info.joint_mode)])
            }
            false => 0,
        };
        let cdfs = &mut self.cdfs.modes;
        let known_set = (known + 16 - FIRST_MODES) / 16;
        let index = match self.symbols.code(&mut cdfs.y_mode_set, known_set) {
            0 => {
                let index = self.symbols.code(&mut cdfs.y_mode_index[context], known.min(7));
                if index == 7 {
                    let known = known.saturating_sub(7);
                    index + self.symbols.code(&mut cdfs.y_mode_offset[context], known)
                } else {
                    index
                }
            }
            set => {
                let known = known.wrapping_sub(FIRST_MODES) % 16;
                FIRST_MODES + 16 * (set - 1) + self.symbols.code_bits(4, known as u32) as usize
            }
        };
        let joint = choose_joint_mode(size, index, [left, above]);
        block.info.joint_mode = joint as u8;
        (block.info.mode, block.info.angle_delta) = split_joint_mode(joint);
        if can_skip_coding {
            self.read_skip_coding(block);
        }
        if self.sequence.intra.multiple_lines && block.info.mode.is_directional() {
            let context = self.neighbors(block).filter(|info| info.line_kind > 0).count();
            block.line = self.symbols.code(&mut self.cdfs.modes.mrl_index[context], block.line);
            if block.line > 0 {
                let context = self.neighbors(block).filter(|info| info.line_kind == 2).count();
                let cdf = &mut self.cdfs.modes.mrl_sec_index[context];
                block.second_line = self.symbols.code_flag(cdf, block.second_line);
                block.info.line_kind = 1 + u8::from(block.second_line);
            }
        }
    }

    fn read_skip_coding(&mut self, block: &mut Block) {
        let context = if self.header.is_intra() || self.is_intra_region {
            self.neighbors(block).filter(|info| info.skip_coding).count()
        } else {
            3
        };
        let size_context = usize::from(SKIP_CODING_CONTEXTS[block.size.index()]);
        // The last group is for blocks that are too large.
        let Some(cdf) = self.cdfs.modes.fsc_mode[context].get_mut(size_context) else { return };
        block.info.skip_coding = self.symbols.code_flag(cdf, block.info.skip_coding);
    }

    /// The joint modes at the bottom left and at the top right of a block.
    pub fn joint_modes_around(&self, block: &Block) -> (usize, usize) {
        let mode = |row, column| usize::from(self.output.blocks[(row, column)].joint_mode);
        let last_row = block.row + block.size.rows() - 1;
        let last_column = block.column + block.size.columns() - 1;
        let mut modes = (0, 0);
        if block.has_left && last_row < self.rows.end {
            modes.0 = mode(last_row, block.column - 1);
        }
        if block.has_above && last_column < self.columns.end {
            modes.1 = mode(block.row - 1, last_column);
        }
        modes
    }

    fn read_chroma_mode(&mut self, block: &mut Block, chroma: &ChromaBlock) {
        let luma_mode = block.info.mode;
        let accumulates = block.accumulate_chroma != Accumulate::No;
        let cdfs = &mut self.cdfs.modes;
        if block.lossless && self.symbols.code_flag(&mut cdfs.use_dpcm_uv, accumulates) {
            let is_horizontal = block.accumulate_chroma == Accumulate::Horizontal;
            if self.symbols.code_flag(&mut cdfs.dpcm_mode_uv, is_horizontal) {
                block.chroma_mode = Mode::Horizontal;
                block.accumulate_chroma = Accumulate::Horizontal;
            } else {
                block.chroma_mode = Mode::Vertical;
                block.accumulate_chroma = Accumulate::Vertical;
            }
            if block.chroma_mode == luma_mode {
                block.chroma_angle_delta = block.info.angle_delta;
            }
            return;
        }
        let (can_scale, can_filter) = self.can_predict_from_luma(block, chroma);
        if can_scale || can_filter {
            let info = &self.output.chroma;
            let above = chroma.has_above && info[(chroma.row - 1, chroma.column)].from_luma;
            let left = chroma.has_left && info[(chroma.row, chroma.column - 1)].from_luma;
            let context = usize::from(above) + usize::from(left);
            let cdf = &mut self.cdfs.modes.is_cfl[context];
            if self.symbols.code_flag(cdf, block.from_luma.is_some()) {
                block.from_luma = Some(self.read_chroma_from_luma(block, can_filter));
                return;
            }
        }
        let context = usize::from(luma_mode.is_directional());
        let known = S::index_of(CHROMA_MODES.len(), |index| {
            choose_chroma_mode(luma_mode, index) == block.chroma_mode
        });
        let mut index = self.symbols.code(&mut self.cdfs.modes.uv_mode[context], known.min(7));
        if index == 7 {
            index += self.symbols.code_bits(3, known.saturating_sub(7) as u32) as usize;
        }
        block.chroma_mode = choose_chroma_mode(luma_mode, index);
        if block.chroma_mode == luma_mode {
            block.chroma_angle_delta = block.info.angle_delta;
        }
    }

    /// Whether chroma can be predicted by scaling luma, and with a filter.
    pub fn can_predict_from_luma(&self, block: &Block, chroma: &ChromaBlock) -> (bool, bool) {
        let tools = &self.sequence.intra;
        let (width, height) = (chroma.plane_size.width(), chroma.plane_size.height());
        let is_possible = block.tree != Tree::Chroma || self.partition.from_luma;
        let (can_scale, can_filter) = if block.lossless {
            let is_smallest = chroma.plane_size == BlockSize::B4X4;
            (is_smallest, is_smallest)
        } else {
            (width <= 64 && height <= 64, width.max(height) > 4 && width.max(height) <= 32)
        };
        (
            can_scale && is_possible && tools.chroma_from_luma,
            can_filter && is_possible && tools.cross_component,
        )
    }

    fn read_chroma_from_luma(&mut self, block: &Block, can_filter: bool) -> ChromaFromLuma {
        use crate::tables::sizes::SIZE_GROUPS;
        let known = block.from_luma.unwrap_or(ChromaFromLuma::Derived);
        let known_neighbor = match known {
            ChromaFromLuma::Filtered(neighbor) => Some(neighbor),
            _ => None,
        };
        let cdfs = &mut self.cdfs.modes;
        let is_filtered = !self.sequence.intra.chroma_from_luma
            || can_filter && self.symbols.code_flag(&mut cdfs.cfl_mhccp, known_neighbor.is_some());
        if is_filtered {
            let context = usize::from(SIZE_GROUPS[block.size.index()]);
            let cdf = &mut cdfs.cfl_mh_dir[context];
            let neighbor = self.symbols.code(cdf, known_neighbor.unwrap_or(0));
            return ChromaFromLuma::Filtered(neighbor);
        }
        let is_derived = known == ChromaFromLuma::Derived;
        if self.symbols.code_flag(&mut cdfs.cfl_index, is_derived) {
            return ChromaFromLuma::Derived;
        }
        // The signs of both planes: 0 for no prediction, 1 for negative and 2 for positive.
        let known = match known {
            ChromaFromLuma::Scaled(factors) => factors,
            _ => [1; 2],
        };
        let known_signs = known.map(|factor| match factor {
            0 => 0,
            ..0 => 1,
            _ => 2,
        });
        let known_signs = 3 * known_signs[0] + known_signs[1];
        let signs = self.symbols.code(&mut cdfs.cfl_sign, known_signs - 1) + 1;
        let signs = [signs / 3, signs % 3];
        let mut factors = [0; 2];
        for (plane, factor) in factors.iter_mut().enumerate() {
            if signs[plane] > 0 {
                let context = (signs[plane] - 1) * 3 + signs[1 - plane];
                let known = known[plane].unsigned_abs() as usize - 1;
                let size = self.symbols.code(&mut cdfs.cfl_alpha[context], known) as i32 + 1;
                *factor = if signs[plane] == 1 { -size } else { size };
            }
        }
        ChromaFromLuma::Scaled(factors)
    }
}

/// The mode and the change of its angle that a joint mode stands for.
pub(crate) fn split_joint_mode(joint: usize) -> (Mode, i8) {
    match joint.checked_sub(NON_DIRECTIONAL) {
        None => (JOINT_MODES[joint], 0),
        Some(direction) => {
            (JOINT_MODES[NON_DIRECTIONAL + direction / ANGLES], (direction % ANGLES) as i8 - 3)
        }
    }
}

/// Finds a joint mode by its place in a list that starts with the modes around the block.
fn choose_joint_mode(size: BlockSize, index: usize, around: [usize; 2]) -> usize {
    let Some(mut index) = index.checked_sub(NON_DIRECTIONAL) else { return index };
    let mut found = 0;
    list_directions(size, around, |direction| {
        found = direction;
        index = index.wrapping_sub(1);
        index != usize::MAX
    });
    NON_DIRECTIONAL + found
}

/// The place of each joint mode in the list.
pub(crate) fn places_of_joint_modes(
    size: BlockSize,
    around: [usize; 2],
) -> [u8; JOINT_MODES_COUNT] {
    let mut places = std::array::from_fn(|mode| mode as u8);
    let mut next = NON_DIRECTIONAL as u8;
    list_directions(size, around, |direction| {
        places[NON_DIRECTIONAL + direction] = next;
        next += 1;
        true
    });
    places
}

/// Goes through the directional modes, starting with those around the block, until `visit` has
/// seen enough.
fn list_directions(size: BlockSize, around: [usize; 2], mut visit: impl FnMut(usize) -> bool) {
    let mut is_listed = [false; DIRECTIONAL];
    let mut list =
        |direction: usize| !std::mem::replace(&mut is_listed[direction], true) && !visit(direction);
    if size >= BlockSize::B8X8 {
        let directions = around.map(|mode| mode.checked_sub(NON_DIRECTIONAL));
        for direction in directions.into_iter().flatten() {
            if list(direction) {
                return;
            }
        }
        if size.width() * size.height() > 64 {
            let second = directions[1].filter(|_| directions[0] != directions[1]);
            for distance in 1..=4 {
                for direction in [directions[0], second].into_iter().flatten() {
                    if list((direction + DIRECTIONAL - distance) % DIRECTIONAL)
                        || list((direction + distance) % DIRECTIONAL)
                    {
                        return;
                    }
                }
            }
        }
    }
    for direction in COMMON_DIRECTIONS {
        if list(usize::from(direction)) {
            return;
        }
    }
}

/// Finds a chroma mode by its place in a list that starts with the luma mode, if that one has a
/// direction.
pub(crate) fn choose_chroma_mode(luma: Mode, index: usize) -> Mode {
    if !luma.is_directional() {
        return CHROMA_MODES[index.min(CHROMA_MODES.len() - 1)];
    }
    let others = CHROMA_MODES.into_iter().filter(|&mode| mode != luma);
    [luma].into_iter().chain(others).nth(index).unwrap_or(Mode::D203)
}

/// Finds a segment from its difference to the expected one. Small differences come first, and
/// differences in both directions take turns while that is possible.
fn undo_difference(difference: usize, expected: usize, count: usize) -> Option<usize> {
    if expected == 0 {
        return Some(difference);
    }
    if expected >= count - 1 {
        return (count - 1).checked_sub(difference);
    }
    let is_low = 2 * expected < count;
    let both_ways = if is_low { 2 * expected } else { 2 * (count - expected - 1) };
    if difference > both_ways {
        return if is_low { Some(difference) } else { (count - 1).checked_sub(difference) };
    }
    if difference % 2 == 1 {
        Some(expected + difference.div_ceil(2))
    } else {
        expected.checked_sub(difference / 2)
    }
}

/// The opposite, for encoders.
pub(crate) fn segment_difference(segment: u8, expected: u8, count: usize) -> usize {
    let is_right = |&difference: &usize| {
        undo_difference(difference, expected.into(), count) == Some(segment.into())
    };
    (0..count).find(is_right).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_near_the_expected_one() {
        let segments = |expected, count| {
            (0..count).map(|i| undo_difference(i, expected, count).unwrap()).collect::<Vec<_>>()
        };
        assert_eq!(segments(0, 4), [0, 1, 2, 3]);
        assert_eq!(segments(2, 8), [2, 3, 1, 4, 0, 5, 6, 7]);
        assert_eq!(segments(5, 8), [5, 6, 4, 7, 3, 2, 1, 0]);
        assert_eq!(segments(7, 8), [7, 6, 5, 4, 3, 2, 1, 0]);
    }

    #[test]
    fn joint_modes() {
        let modes = |size, around| {
            (0..61).map(|index| choose_joint_mode(size, index, around)).collect::<Vec<_>>()
        };
        assert_eq!(modes(BlockSize::B4X4, [30, 31])[..8], [0, 1, 2, 3, 4, 22, 50, 8]);
        let list = modes(BlockSize::B8X16, [5, 30]);
        assert_eq!(list[5..11], [5, 30, 60, 6, 29, 31]);
        let places = places_of_joint_modes(BlockSize::B8X16, [5, 30]);
        assert!((0..61).all(|i| usize::from(places[list[i]]) == i));
        let mut sorted = list.clone();
        sorted.sort();
        assert!(sorted.into_iter().eq(0..61));
    }

    #[test]
    fn chroma_modes() {
        assert_eq!(choose_chroma_mode(Mode::Dc, 0), Mode::Dc);
        assert_eq!(choose_chroma_mode(Mode::D45, 0), Mode::D45);
        assert_eq!(choose_chroma_mode(Mode::D45, 8), Mode::D135);
        assert_eq!(choose_chroma_mode(Mode::D45, 12), Mode::D203);
    }
}
