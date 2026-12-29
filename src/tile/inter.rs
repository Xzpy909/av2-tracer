//! Reads how blocks are made from those of earlier frames. Encoders know everything about them
//! before.

use super::candidates::{Choices, ModeContext};
use super::vectors::Choice;
use super::{Block, Coder, Tile};
use crate::block::{
    reference, BlockInfo, BlockMotion, BlockSize, InterpolationFilter, Mode, MotionKind,
    MotionMode, Precision, Vector, EQUAL_WEIGHT,
};
use crate::error::Result;
use crate::header::{distance, FrameKind, InterHeader, OpticalFlow, Order, Segment};
use crate::motion::scale;
use crate::tables::sizes::SIZE_GROUPS;
use crate::warp::Warp;
use std::ops::Range;

/// The shape of a mask that divides a block with a line: the angle, and the distance of the line
/// from the center.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Wedge {
    pub angle: usize,
    pub distance: usize,
}

/// How two predictions are put together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Blend {
    #[default]
    Average,
    Wedge {
        wedge: Wedge,
        is_swapped: bool,
    },
    /// The more they differ, the more the first one counts.
    Difference {
        is_swapped: bool,
    },
}

/// An intra prediction that is blended with the one from another frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InterIntra {
    pub mode: Mode,
    pub wedge: Option<Wedge>,
}

/// How to adapt a block to the brightness around it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Brightness {
    /// The factor, in units of 1/256. Otherwise the samples around the block give it.
    pub factor: Option<i32>,
    pub for_chroma: bool,
}

/// What only matters while a block is predicted.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MotionTools {
    pub blend: Blend,
    pub inter_intra: Option<InterIntra>,
    pub brightness: Option<Brightness>,
    /// Whether to refine the vectors with the differences between both references.
    pub has_optical_flow: bool,
    /// Whether to search for better vectors.
    pub is_refined: bool,
}

/// A block next to the current one.
#[derive(Clone, Copy)]
pub(super) struct Near {
    pub info: BlockInfo,
    /// If the block has no motion, the reference is the frame itself.
    pub motion: BlockMotion,
}

/// Up to two blocks next to the current one.
pub(super) struct AllNear {
    blocks: [Near; 2],
    count: usize,
}

impl std::ops::Deref for AllNear {
    type Target = [Near];

    fn deref(&self) -> &[Near] {
        &self.blocks[..self.count]
    }
}

impl AllNear {
    fn count(&self, is_counted: impl Fn(&Near) -> bool) -> usize {
        self.iter().filter(|near| is_counted(near)).count()
    }
}

/// Whether a block has one very short side.
fn is_thin(size: BlockSize) -> bool {
    let (width, height) = (size.width(), size.height());
    width == 4 && height >= 16 || height == 4 && width >= 16
}

/// Whether blocks can have two references.
fn can_be_pair(size: BlockSize) -> bool {
    size.width().min(size.height()) >= 8 || is_thin(size)
}

/// Whether there are masks with a line for blocks of a size.
fn has_wedges(size: BlockSize) -> bool {
    let (width, height) = (size.width(), size.height());
    (8..=64).contains(&width) && (8..=64).contains(&height)
}

const INTER_INTRA_MODES: [Mode; 4] = [Mode::Dc, Mode::Vertical, Mode::Horizontal, Mode::Smooth];

/// The weights that the first of two references can have, for references on different sides of the
/// frame and for those on the same side.
const WEIGHTS: [[i8; 5]; 2] = [[8, 12, 4, 10, 6], [8, 12, 4, 20, -4]];

/// The usual modes for a single reference.
const SINGLE_MODES: [MotionMode; 3] = [MotionMode::Near, MotionMode::Global, MotionMode::New];

/// What an encoder has decided about a block before its symbols. Decoders have something without a
/// meaning here.
struct Known {
    motion: BlockMotion,
    tools: MotionTools,
    choice: Choice,
}

impl<S: Coder> Tile<'_, S> {
    /// The blocks that contexts depend on. Without `with_above_superblock`, they are in the same
    /// row of superblocks.
    pub(super) fn all_near(&self, block: &Block, with_above_superblock: bool) -> AllNear {
        let near = |info: &BlockInfo| Near {
            info: *info,
            motion: self.output.motions[info.motion as usize],
        };
        let mut all = AllNear { blocks: [near(&BlockInfo::default()); 2], count: 0 };
        let has_above = block.has_above && (with_above_superblock || !self.is_first_row(block));
        for info in self.neighbors_with(block, has_above) {
            all.blocks[all.count] = near(info);
            all.count += 1;
        }
        all
    }

    fn segment(&self, block: &Block) -> Segment {
        let segmentation = &self.header.segmentation;
        if segmentation.enabled {
            segmentation.segments[usize::from(block.info.segment)]
        } else {
            Segment::default()
        }
    }

    /// Reads the segment of a block. This is done twice: before it is known whether the block has
    /// coefficients, and after that.
    pub(super) fn read_inter_segment(&mut self, block: &Block, is_early: bool) -> Result<u8> {
        let segmentation = &self.header.segmentation;
        if !segmentation.enabled {
            return Ok(0);
        }
        let rows = block.row..block.row + block.size.rows();
        let columns = block.column..block.column + block.size.columns();
        let known = self.known_segments.map_or(0, |known| {
            let end = columns.end.min(self.header.size.columns);
            let rows = rows.start..rows.end.min(self.header.size.rows);
            let segments = rows.flat_map(|row| known.row(row, columns.start..end));
            segments.copied().min().unwrap_or(0)
        });
        if !segmentation.updates {
            return Ok(known);
        }
        if is_early && !segmentation.before_skip {
            // It comes later. Encoders know it already.
            return Ok(block.info.segment);
        }
        if !is_early && block.info.skip {
            self.above.known_segments[columns].fill(0);
            self.left.known_segments[rows].fill(0);
            return self.read_segment(block);
        }
        if !segmentation.temporal {
            return self.read_segment(block);
        }
        let context =
            self.above.known_segments[columns.start] + self.left.known_segments[rows.start];
        let cdf = &mut self.cdfs.modes.segment_id_predicted[usize::from(context)];
        let is_known = self.symbols.flag(cdf);
        let segment = if is_known { known } else { self.read_segment(block)? };
        self.above.known_segments[columns].fill(u8::from(is_known));
        self.left.known_segments[rows].fill(u8::from(is_known));
        Ok(segment)
    }

    pub(super) fn read_skip_mode(&mut self, block: &Block) -> bool {
        let is_possible = self.header.inter.as_ref().is_some_and(|inter| inter.skip_mode.is_some());
        let segment = self.segment(block);
        if !is_possible
            || segment.skip
            || segment.global_motion
            || self.is_intra_region
            || !can_be_pair(block.size)
        {
            return false;
        }
        let context = self.all_near(block, true).count(|near| near.motion.is_skip_mode);
        let cdf = &mut self.cdfs.modes.skip_mode[context];
        self.symbols.code_flag(cdf, block.motion.is_skip_mode)
    }

    pub(super) fn read_is_inter(&mut self, block: &Block) -> bool {
        if self.is_intra_region {
            return false;
        }
        if block.motion.is_skip_mode || self.segment(block).global_motion || block.shares_chroma {
            return true;
        }
        let near = self.all_near(block, true);
        let intra = near.count(|near| !near.info.has_motion());
        let context = match (near.len(), intra) {
            (2, 2) => 3,
            (1, 1) => 2,
            _ => intra,
        };
        let is_inter = reference::is_other(block.motion.references[0]);
        self.symbols.code_flag(&mut self.cdfs.modes.is_inter[context], is_inter)
    }

    fn order_of(&self, inter: &InterHeader, number: i8) -> Order {
        inter.references[number as usize].order
    }

    /// How many frames the current one is after a reference.
    pub(super) fn frames_since(&self, inter: &InterHeader, number: i8) -> i32 {
        distance(Some(self.header.order), self.order_of(inter, number))
    }

    /// Whether the size of a reference is different. References from before a switch to another
    /// stream count too.
    fn is_unusual(&self, inter: &InterHeader, number: i8) -> bool {
        self.order_of(inter, number).is_none() || !self.scales[number as usize].is_same()
    }

    fn are_usual(&self, inter: &InterHeader, references: [i8; 2]) -> bool {
        self.header.kind != FrameKind::Switch
            && references.iter().all(|&number| !self.is_unusual(inter, number))
    }

    /// Whether the differences between two references can say how things move between them.
    pub(super) fn allows_optical_flow(&self, inter: &InterHeader, references: [i8; 2]) -> bool {
        let [first, second] = references.map(|number| self.frames_since(inter, number));
        self.are_usual(inter, references) && (first <= 0) != (second <= 0)
    }

    /// Whether vectors to two references can be refined with a search.
    pub(super) fn allows_search(&self, inter: &InterHeader, references: [i8; 2]) -> bool {
        let [first, second] = references.map(|number| self.frames_since(inter, number));
        self.are_usual(inter, references) && first != 0 && first == -second
    }

    fn is_same_side(&self, inter: &InterHeader, references: [i8; 2]) -> bool {
        let [first, second] = references.map(|number| inter.references[number as usize].distance);
        first.signum() * second.signum() > 0
    }

    /// Reads everything about the motion of a block with a reference to another frame.
    pub(crate) fn read_inter_modes(&mut self, block: &mut Block) {
        let header = self.header;
        let Some(inter) = &header.inter else { return };
        let tools = &self.sequence.motion;
        let size = block.size;
        let smaller_side = size.width().min(size.height());
        let segment = self.segment(block);
        let is_skip_mode = block.motion.is_skip_mode;
        let is_fixed = segment.skip || segment.global_motion;
        let known = Known { motion: block.motion, tools: block.tools, choice: block.choice };
        block.motion.precision = inter.precision;
        block.motion.references = self.read_references(block, inter, is_fixed);
        let references = block.motion.references;
        let is_pair = block.motion.is_pair();
        let is_interpolated = block.motion.is_interpolated();
        let context = self.mode_context(block);

        if is_skip_mode {
            block.motion.mode = MotionMode::NearNear;
        } else if is_fixed {
            block.motion.mode = MotionMode::Global;
        } else if is_pair {
            self.read_pair_mode(block, inter, &context, &known);
        } else {
            self.read_single_mode(block, inter, &context, &known);
        }
        let mode = block.motion.mode;

        // Two vectors can come from different lists.
        let has_two_lists = matches!(mode, MotionMode::NearNear | MotionMode::NearNew)
            && !is_skip_mode
            && !block.tools.has_optical_flow;
        let wants_warps = !is_skip_mode && !is_pair && !is_interpolated && smaller_side >= 8;
        let mut choices = self.find_candidates(
            block,
            if has_two_lists { [references[0], reference::NONE] } else { references },
            wants_warps,
        );
        if has_two_lists {
            let second = self.find_candidates(block, [references[1], reference::NONE], false);
            for (choice, second) in choices.vectors.iter_mut().zip(second.vectors) {
                choice.vectors[1] = second.vectors[0];
            }
            choices.global[1] = second.global[0];
        }
        self.read_motion_kind(block, inter, &context, is_fixed, &known);
        let mut warp_index = 0;
        if mode == MotionMode::NearWarp || block.motion.kind == MotionKind::DeltaWarp {
            let cdfs = &mut self.cdfs.modes.warp_idx;
            let last = known.choice.warp_index;
            while warp_index < 3 && self.symbols.code_flag(&mut cdfs[warp_index], last > warp_index)
            {
                warp_index += 1;
            }
        }
        let has_difference = mode == MotionMode::NearWarp && warp_index < 2 && {
            let cdf = &mut self.cdfs.modes.warp_with_mvd;
            self.symbols.code_flag(cdf, known.choice.has_difference)
        };
        let mut joint_scale = 0;
        if mode == MotionMode::Joint {
            let cdfs = &mut self.cdfs.modes;
            joint_scale = if block.motion.is_adaptive {
                self.symbols.code(&mut cdfs.jmvd_adaptive_scale_mode, known.choice.joint_scale)
            } else {
                self.symbols.code(&mut cdfs.jmvd_scale_mode, known.choice.joint_scale)
            };
        }
        let mut indices = [0; 2];
        if mode.has_new() || mode.has_near() {
            let bits = inter.vector_bits;
            let last = known.choice.indices;
            let first = self.read_vector_choice(block, context.new, 0..bits, last[0]);
            indices = [first; 2];
            if has_two_lists {
                let skips = references[0] == references[1] && mode == MotionMode::NearNear;
                let start = if skips { first + 1 } else { 0 };
                indices[1] = self.read_vector_choice(block, context.new, start..bits, last[1]);
            }
        }
        self.read_precision(block, inter, &known);
        let choice = Choice { indices, warp_index, has_difference, joint_scale };
        self.read_vectors(block, inter, &choices, &choice, &known);
        self.find_warps(block, &choices, &context, &choice, &known);
        if mode == MotionMode::NearWarp && size.width() <= 64 && size.height() <= 64 {
            let cdf = &mut self.cdfs.modes.warp_inter_intra[usize::from(SIZE_GROUPS[size.index()])];
            if self.symbols.code_flag(cdf, known.tools.inter_intra.is_some()) {
                self.read_inter_intra(block, &known);
            }
        }

        let mut was_refined = false;
        if is_pair {
            self.read_refinement(block, inter, &known);
            was_refined = block.tools.is_refined;
            self.read_blend(block, inter, &known);
        }
        let is_refined = block.tools.is_refined;
        if tools.weights && is_pair {
            if is_skip_mode {
                block.motion.weight = choices.vectors[indices[0]].weight;
            } else if !is_refined
                && block.tools.blend == Blend::Average
                && block.motion.kind == MotionKind::Simple
                && !block.tools.has_optical_flow
                && (mode == MotionMode::NearNear || mode == MotionMode::Joint && joint_scale == 0)
            {
                let is_same_side = self.is_same_side(inter, references);
                let weights = WEIGHTS[usize::from(is_same_side)];
                let last = S::index_of(weights.len(), |i| weights[i] == known.motion.weight);
                let cdfs = &mut self.cdfs.modes.cwp_idx;
                let mut index = 0;
                while index < 4 && self.symbols.code_flag(&mut cdfs[index], last > index) {
                    index += 1;
                }
                block.motion.weight = weights[index];
            }
        }
        if is_pair
            && inter.optical_flow == OpticalFlow::All
            && block.tools.blend == Blend::Average
            && mode != MotionMode::GlobalGlobal
            && !is_skip_mode
            && block.motion.weight == EQUAL_WEIGHT
            && smaller_side >= 8
            && self.allows_optical_flow(inter, references)
        {
            block.tools.has_optical_flow = true;
        }
        let is_sharp =
            is_skip_mode || block.tools.has_optical_flow || was_refined || is_interpolated;
        let is_plain = block.motion.kind.is_warp() || smaller_side >= 8 && mode.is_global();
        block.motion.filter = match inter.filter {
            _ if is_sharp => InterpolationFilter::Sharp,
            Some(filter) => filter,
            None if is_plain => InterpolationFilter::Regular,
            None => self.read_filter(block, known.motion.filter),
        };
    }

    fn read_references(&mut self, block: &Block, inter: &InterHeader, is_fixed: bool) -> [i8; 2] {
        let near = self.all_near(block, true);
        let size = block.size;
        if block.motion.is_skip_mode {
            for near in near.iter() {
                let references = near.motion.references;
                if near.motion.is_interpolated() {
                    if let Some(pair) = self.motion_field.pair {
                        let (past, future) = (pair.past as i8, pair.future as i8);
                        return [past.min(future), past.max(future)];
                    }
                }
                if near.motion.is_pair() {
                    return references;
                }
                if reference::is_other(references[0]) {
                    break;
                }
            }
            return inter.skip_mode.unwrap_or_default().map(|number| number as i8);
        }
        let is_large = size.width().min(size.height()) >= 8;
        if inter.interpolation.is_some() && is_large && !block.shares_chroma {
            let context = near.count(|near| near.motion.is_interpolated());
            let cdf = &mut self.cdfs.modes.tip_mode[context];
            if self.symbols.code_flag(cdf, block.motion.is_interpolated()) {
                return [reference::INTERPOLATED, reference::NONE];
            }
        }
        if is_fixed {
            return [inter.segment_reference as i8, reference::NONE];
        }

        let count = inter.references.len();
        let uses = |number: usize| {
            let references = near.iter().flat_map(|near| near.motion.references);
            references.filter(|&other| other == number as i8).count()
        };
        // Whether the neighbors use a reference more often than those after it.
        let popularity = |number: usize| {
            let later = (number + 1..count).map(uses).sum::<usize>();
            match uses(number).cmp(&later) {
                std::cmp::Ordering::Less => 0,
                std::cmp::Ordering::Equal => 1,
                std::cmp::Ordering::Greater => 2,
            }
        };
        let known = block.motion.references;
        let is_pair = inter.pairs && can_be_pair(size) && {
            let context = pair_context(inter, &near);
            self.symbols.code_flag(&mut self.cdfs.modes.comp_mode[context], block.motion.is_pair())
        };
        if !is_pair {
            let mut number = 0;
            while number + 1 < count {
                let cdf = &mut self.cdfs.modes.single_ref[popularity(number)][number];
                if self.symbols.code_flag(cdf, known[0] == number as i8) {
                    break;
                }
                number += 1;
            }
            return [number as i8, reference::NONE];
        }
        let mut found = [count as i8 - 1; 2];
        let mut found_count = 0;
        let mut number = 0;
        while number + 1 < count && found_count < 2 {
            let is_last = number + 2 == count && number + 1 >= inter.same_reference_pairs;
            let is_known = known[found_count] == number as i8;
            let is_used = if found_count == 0 {
                number == 2 || is_last || {
                    let cdf = &mut self.cdfs.modes.comp_ref0[popularity(number)][number];
                    self.symbols.code_flag(cdf, is_known)
                }
            } else {
                let is_past = |number: usize| inter.references[number].distance >= 0;
                let is_across = is_past(found[0] as usize) != is_past(number);
                let cdfs = &mut self.cdfs.modes.comp_ref1[popularity(number)];
                self.symbols.code_flag(&mut cdfs[usize::from(is_across)][number], is_known)
            };
            if is_used {
                found[found_count] = number as i8;
                found_count += 1;
            }
            // The same reference can be used twice.
            if !is_used || number >= inter.same_reference_pairs {
                number += 1;
            }
        }
        found
    }

    fn read_pair_mode(
        &mut self,
        block: &mut Block,
        inter: &InterHeader,
        context: &ModeContext,
        known: &Known,
    ) {
        let references = block.motion.references;
        let smaller_side = block.size.width().min(block.size.height());
        let known_mode = known.motion.mode;
        let number = S::index_of(MotionMode::PAIRS.len(), |i| MotionMode::PAIRS[i] == known_mode);
        block.motion.mode = if references[0] == references[1] {
            let cdf = &mut self.cdfs.modes.compound_mode_same_refs[context.new];
            let number = self.symbols.code(cdf, if number < 2 { number } else { number - 1 });
            MotionMode::PAIRS[if number < 2 { number } else { number + 1 }]
        } else {
            let [first, second] = references.map(|number| self.frames_since(inter, number).abs());
            let [first_order, second_order] = references.map(|number| self.order_of(inter, number));
            let is_uneven = self.is_same_side(inter, references)
                || first != second
                || first_order.is_none() != second_order.is_none();
            let cdfs = &mut self.cdfs.modes;
            let cdf = &mut cdfs.is_joint[usize::from(is_uneven)];
            if self.symbols.code_flag(cdf, known_mode == MotionMode::Joint) {
                MotionMode::Joint
            } else {
                let cdf = &mut cdfs.compound_mode_non_joint[context.new];
                MotionMode::PAIRS[self.symbols.code(cdf, number)]
            }
        };
        let mode = block.motion.mode;
        if inter.optical_flow == OpticalFlow::PerBlock
            && smaller_side >= 8
            && mode != MotionMode::GlobalGlobal
            && self.allows_optical_flow(inter, references)
        {
            let cdf = &mut self.cdfs.modes.use_optflow[usize::from(mode != MotionMode::NearNear)];
            block.tools.has_optical_flow =
                self.symbols.code_flag(cdf, known.tools.has_optical_flow);
        }
        self.read_adaptive(block, known);
    }

    /// Reads whether there are only a few choices for the difference of a vector.
    fn read_adaptive(&mut self, block: &mut Block, known: &Known) {
        let has_flow = usize::from(block.tools.has_optical_flow);
        let index = match block.motion.mode {
            MotionMode::NearNew => 2 * has_flow,
            MotionMode::NewNear => 1 + 2 * has_flow,
            MotionMode::New => 4,
            MotionMode::Joint => 5 + has_flow,
            MotionMode::NewNew => 7 + has_flow,
            _ => return,
        };
        if self.sequence.motion.adaptive_differences {
            let wanted = block.motion.references[0];
            let context = self
                .all_near(block, true)
                .count(|near| near.motion.references[0] == wanted && near.motion.is_adaptive);
            let cdf = &mut self.cdfs.modes.use_amvd[index][context];
            block.motion.is_adaptive = self.symbols.code_flag(cdf, known.motion.is_adaptive);
        }
    }

    fn read_single_mode(
        &mut self,
        block: &mut Block,
        inter: &InterHeader,
        context: &ModeContext,
        known: &Known,
    ) {
        let is_large = block.size.width().min(block.size.height()) >= 8;
        let known_mode = known.motion.mode;
        let cdfs = &mut self.cdfs.modes;
        if block.motion.is_interpolated() {
            let is_new =
                self.symbols.code_flag(&mut cdfs.tip_pred_mode, known_mode == MotionMode::New);
            block.motion.mode = if is_new { MotionMode::New } else { MotionMode::Near };
            self.read_adaptive(block, known);
            return;
        }
        let is_near = known_mode == MotionMode::NearWarp;
        let is_warp = is_near || known_mode == MotionMode::NewWarp;
        if inter.warp_vectors
            && is_large
            && self.symbols.code_flag(&mut cdfs.is_warp[context.warps], is_warp)
        {
            let is_near =
                self.header.whole_vectors || self.symbols.code_flag(&mut cdfs.warp_mv, is_near);
            block.motion.mode = if is_near { MotionMode::NearWarp } else { MotionMode::NewWarp };
            return;
        }
        let number = S::index_of(SINGLE_MODES.len(), |number| SINGLE_MODES[number] == known_mode);
        let number = self.symbols.code(&mut cdfs.single_mode[context.new], number);
        block.motion.mode = SINGLE_MODES[number];
        self.read_adaptive(block, known);
        let mode = block.motion.mode;
        let number = block.motion.references[0];
        if !inter.adapted_brightness
            || !is_large
            || mode == MotionMode::Global
            || !self.are_usual(inter, [number; 2])
        {
            return;
        }
        let cdfs = &mut self.cdfs.modes;
        let known = known.tools.brightness;
        if !self.symbols.code_flag(&mut cdfs.use_bawp, known.is_some()) {
            return;
        }
        let kind = match mode {
            MotionMode::Near => 0,
            _ if block.motion.is_adaptive => 1,
            _ => 2,
        };
        let mut factor = None;
        let known_factor = known.and_then(|known| known.factor);
        if self.symbols.code_flag(&mut cdfs.explicit_bawp[kind], known_factor.is_some()) {
            let is_brighter = known_factor.is_some_and(|factor| factor > 256);
            let is_brighter = self.symbols.code_flag(&mut cdfs.explicit_bawp_scale, is_brighter);
            let is_far =
                distance(self.header_order(), inter.references[number as usize].order).abs() > 4;
            let steps = 1 + kind as i32 + i32::from(is_far);
            factor = Some(256 + 16 * if is_brighter { steps } else { -steps });
        }
        let cdf = &mut self.cdfs.modes.use_bawp_chroma;
        let for_chroma = known.is_some_and(|known| known.for_chroma);
        let for_chroma = block.chroma.is_some() && self.symbols.code_flag(cdf, for_chroma);
        block.tools.brightness = Some(Brightness { factor, for_chroma });
    }

    fn header_order(&self) -> Order {
        Some(self.header.order)
    }

    fn read_motion_kind(
        &mut self,
        block: &mut Block,
        inter: &InterHeader,
        context: &ModeContext,
        is_fixed: bool,
        known: &Known,
    ) {
        let known_kind = known.motion.kind;
        let size = block.size;
        let mode = block.motion.mode;
        let near = self.all_near(block, false);
        let warps = near.count(|near| near.motion.kind.is_warp());
        let local = near.count(|near| near.motion.kind == MotionKind::LocalWarp);
        let local_context = local + usize::from(warps > 0);
        let is_warp = matches!(mode, MotionMode::NearWarp | MotionMode::NewWarp);
        if is_warp {
            block.motion.kind = MotionKind::DeltaWarp;
            if mode == MotionMode::NewWarp && context.has_samples[0] {
                let cdfs = &mut self.cdfs.modes;
                let is_extended = known_kind == MotionKind::ExtendedWarp;
                let is_local = known_kind == MotionKind::LocalWarp;
                if inter.modes.extended_warp
                    && self.symbols.code_flag(&mut cdfs.use_extend_warp[warps], is_extended)
                {
                    block.motion.kind = MotionKind::ExtendedWarp;
                } else if inter.modes.local_warp
                    && self.symbols.code_flag(&mut cdfs.use_local_warp[local_context], is_local)
                {
                    block.motion.kind = MotionKind::LocalWarp;
                }
            }
            return;
        }
        if block.motion.is_skip_mode
            || block.tools.brightness.is_some()
            || block.motion.is_interpolated()
            || is_fixed
        {
            return;
        }
        let (width, height) = (size.width(), size.height());
        let is_pair = block.motion.is_pair();
        if inter.modes.inter_intra
            && !is_pair
            && size >= BlockSize::B8X8
            && width <= 64
            && height <= 64
        {
            let cdf = &mut self.cdfs.modes.inter_intra[usize::from(SIZE_GROUPS[size.index()])];
            if self.symbols.code_flag(cdf, known_kind == MotionKind::InterIntra) {
                self.read_inter_intra(block, known);
                block.motion.kind = MotionKind::InterIntra;
                return;
            }
        }
        if inter.modes.local_warp
            && is_pair
            && block.motion.references[0] != block.motion.references[1]
            && width.min(height) >= 8
            && !self.header.whole_vectors
            && mode == MotionMode::NewNew
            && !block.tools.has_optical_flow
            && inter.optical_flow != OpticalFlow::All
            && context.has_samples == [true; 2]
        {
            let cdf = &mut self.cdfs.modes.use_local_warp[local_context];
            if self.symbols.code_flag(cdf, known_kind == MotionKind::LocalWarp) {
                block.motion.kind = MotionKind::LocalWarp;
            }
        }
    }

    fn read_inter_intra(&mut self, block: &mut Block, known: &Known) {
        let known = known.tools.inter_intra;
        let cdfs = &mut self.cdfs.modes;
        let number = S::index_of(INTER_INTRA_MODES.len(), |number| {
            known.is_some_and(|known| known.mode == INTER_INTRA_MODES[number])
        });
        let cdf = &mut cdfs.inter_intra_mode[usize::from(SIZE_GROUPS[block.size.index()])];
        let mode = INTER_INTRA_MODES[self.symbols.code(cdf, number)];
        block.motion.references[1] = reference::SAME_FRAME;
        let known = known.and_then(|known| known.wedge);
        let mut wedge = None;
        if has_wedges(block.size)
            && self.symbols.code_flag(&mut cdfs.wedge_inter_intra, known.is_some())
        {
            wedge = Some(self.read_wedge(known.unwrap_or_default()));
        }
        block.tools.inter_intra = Some(InterIntra { mode, wedge });
    }

    fn read_wedge(&mut self, known: Wedge) -> Wedge {
        const ANGLES: usize = 5;
        let cdfs = &mut self.cdfs.modes;
        let quadrant = self.symbols.code(&mut cdfs.wedge_quad, known.angle / ANGLES);
        let angle = self.symbols.code(&mut cdfs.wedge_angle[quadrant], known.angle % ANGLES);
        let angle = ANGLES * quadrant + angle;
        // Lines through the center are only there once, and not at all for straight ones.
        let distance = if angle >= 10 || angle % ANGLES == 0 {
            self.symbols.code(&mut cdfs.wedge_dist2, known.distance.saturating_sub(1)) + 1
        } else {
            self.symbols.code(&mut cdfs.wedge_dist1, known.distance)
        };
        Wedge { angle, distance }
    }

    fn read_vector_choice(
        &mut self,
        block: &Block,
        context: usize,
        bits: Range<usize>,
        known: usize,
    ) -> usize {
        let cdfs = &mut self.cdfs.modes;
        let mut index = bits.start;
        while index < bits.end {
            let step = index.min(2);
            let cdf = if block.motion.is_interpolated() {
                &mut cdfs.tip_drl_mode[step]
            } else if block.motion.is_skip_mode {
                &mut cdfs.skip_drl_mode[step]
            } else {
                &mut cdfs.drl_mode[step][context]
            };
            if !self.symbols.code_flag(cdf, known > index) {
                break;
            }
            index += 1;
        }
        index
    }

    fn read_precision(&mut self, block: &mut Block, inter: &InterHeader, known: &Known) {
        block.motion.has_likely_precision = true;
        if block.motion.is_adaptive || !inter.block_precision || !block.motion.mode.has_new() {
            return;
        }
        let near = self.all_near(block, false);
        let context = near.count(|near| near.motion.has_likely_precision);
        let cdfs = &mut self.cdfs.modes;
        let known = known.motion.precision;
        let is_likely = known == inter.precision;
        if self.symbols.code_flag(&mut cdfs.use_most_probable_precision[context], is_likely) {
            return;
        }
        block.motion.has_likely_precision = false;
        let is_low = |near: &Near| near.motion.precision < inter.precision;
        let context = usize::from(near.iter().any(is_low));
        let index = usize::from(inter.precision.0 - Precision::HALF.0);
        let highest = Precision::WHOLE.0.max(inter.precision.0 - 2);
        let precision_of = |lower: usize| {
            let precision = highest.saturating_sub(lower as u8);
            Precision(if precision <= 2 { precision.saturating_sub(1) } else { precision })
        };
        let lower = S::index_of(3, |lower| precision_of(lower) == known);
        let lower = self.symbols.code(&mut cdfs.pb_mv_precision[context][index], lower);
        block.motion.precision = precision_of(lower);
    }

    /// Finds the warps of a block. Some of them have differences in the stream.
    fn find_warps(
        &mut self,
        block: &mut Block,
        choices: &Choices,
        context: &ModeContext,
        choice: &Choice,
        known: &Known,
    ) {
        match block.motion.kind {
            MotionKind::DeltaWarp => {
                let known = known.motion.warps[0];
                let warp = choices.warps[choice.warp_index];
                let warp = self.read_warp(block, warp, choice.warp_index, known);
                let vector = block.motion.vectors[0];
                block.motion.warps[0] = warp.reduced().through(block.center(), vector);
            }
            MotionKind::LocalWarp => {
                for list in 0..if block.motion.is_pair() { 2 } else { 1 } {
                    let movements = self.movements_around(block, list);
                    let warp = Warp::fit(&movements, block.movement(list));
                    let vector = block.motion.vectors[list];
                    block.motion.warps[list] = warp.through(block.center(), vector);
                }
            }
            MotionKind::ExtendedWarp => {
                let mut place = choices.vectors[choice.indices[0]].place;
                if place.0 != -1 && place.1 != -1 {
                    place = context.first_sample;
                }
                block.motion.warps[0] = self.extended_warp(block, place).unwrap_or_default();
            }
            _ => {}
        }
    }

    fn read_warp(&mut self, block: &Block, mut warp: Warp, index: usize, known: Warp) -> Warp {
        let has_six = self.sequence.motion.six_parameters && index == 1;
        if block.motion.mode != MotionMode::NewWarp || !(has_six || index == 0) {
            return warp;
        }
        let cdfs = &mut self.cdfs.modes;
        let symbols = &mut self.symbols;
        // What encoders want to add to each number
        let differences: [i32; 6] = match S::IS_ENCODER {
            true => std::array::from_fn(|i| known.0[i] - warp.0[i]),
            false => [0; 6],
        };
        let differences = &differences[2..if has_six { 6 } else { 4 }];
        let is_fine = differences.iter().any(|difference| difference >> 10 & 1 == 1);
        let is_precise = symbols.code_flag(&mut cdfs.warp_precision[block.size.index()], is_fine);
        let mut read = |i: usize, is_side: bool| {
            const MAX_LOW: usize = 7;
            let side = usize::from(is_side);
            let shift = if is_precise { 10 } else { 11 };
            let known = differences[i - 2];
            let size = (known.unsigned_abs() >> shift) as usize;
            let mut value = symbols.code_up_to(&mut cdfs.warp_delta_param_low[side], size);
            if is_precise && value == MAX_LOW {
                let more = size.saturating_sub(MAX_LOW);
                value += symbols.code_up_to(&mut cdfs.warp_delta_param_high[side], more);
            }
            let value = (value as i32) << shift;
            if value != 0 && symbols.code_flag(&mut cdfs.warp_delta_param_sign, known < 0) {
                -value
            } else {
                value
            }
        };
        warp.0[2] += read(2, false);
        warp.0[3] += read(3, true);
        if has_six {
            warp.0[4] += read(4, true);
            warp.0[5] += read(5, false);
        } else {
            warp.0[4] = -warp.0[3];
            warp.0[5] = warp.0[2];
        }
        warp
    }

    /// Whether blocks can say that their vectors are not refined.
    pub(super) fn has_refinement_choice(&self, block: &Block, inter: &InterHeader) -> bool {
        !(block.motion.mode == MotionMode::NearNear
            || block.motion.mode == MotionMode::Joint
                && block.tools.has_optical_flow
                && inter.optical_flow == OpticalFlow::PerBlock)
    }

    fn read_refinement(&mut self, block: &mut Block, inter: &InterHeader, known: &Known) {
        let mode = block.motion.mode;
        let (width, height) = (block.size.width(), block.size.height());
        let has_flow = block.tools.has_optical_flow;
        let is_possible = self.sequence.motion.refinement
            && width.max(height) >= 16
            && width.min(height) >= 8
            && !block.motion.is_skip_mode
            && mode != MotionMode::GlobalGlobal
            && block.motion.kind == MotionKind::Simple
            && !(inter.optical_flow == OpticalFlow::PerBlock && mode.has_new() && !has_flow)
            && self.allows_search(inter, block.motion.references);
        if !is_possible {
            return;
        }
        block.tools.is_refined = !self.has_refinement_choice(block, inter) || {
            let number = mode as usize - MotionMode::NearNear as usize;
            let mut context = 1 + number + 6 * usize::from(has_flow);
            if has_flow && mode > MotionMode::GlobalGlobal {
                context -= 1;
            }
            let cdf = &mut self.cdfs.modes.use_refinemv[context];
            self.symbols.code_flag(cdf, known.tools.is_refined)
        };
    }

    /// Reads how the predictions from two references are put together.
    fn read_blend(&mut self, block: &mut Block, inter: &InterHeader, known: &Known) {
        let has_no_choice = block.motion.is_skip_mode
            || block.tools.has_optical_flow
            || block.motion.mode == MotionMode::Joint && block.motion.is_adaptive
            || block.tools.is_refined && self.has_refinement_choice(block, inter);
        if has_no_choice || !self.sequence.motion.masks || is_thin(block.size) {
            return;
        }
        let [first, second] =
            block.motion.references.map(|number| self.frames_since(inter, number).abs());
        let mut contexts = [0; 2];
        for (context, near) in contexts.iter_mut().zip(self.all_near(block, true).iter()) {
            let furthest = inter.furthest_future.map(|number| number as i8);
            if near.motion.is_pair() {
                *context = usize::from(near.motion.has_mask);
            } else if Some(near.motion.references[0]) == furthest {
                *context = 2;
            }
        }
        let both = usize::from(contexts[0].min(contexts[1]) > 0);
        let context = contexts[0] + contexts[1] + both + 6 * usize::from(first == second);
        let cdfs = &mut self.cdfs.modes;
        let known = known.tools.blend;
        block.motion.has_mask =
            self.symbols.code_flag(&mut cdfs.comp_group_idx[context], known != Blend::Average);
        if !block.motion.has_mask {
            return;
        }
        block.tools.is_refined = false;
        let (known_wedge, known_order) = match known {
            Blend::Average => (None, false),
            Blend::Wedge { wedge, is_swapped } => (Some(wedge), is_swapped),
            Blend::Difference { is_swapped } => (None, is_swapped),
        };
        let is_wedge = has_wedges(block.size)
            && !self.symbols.code_flag(&mut cdfs.compound_type, known_wedge.is_none());
        block.tools.blend = if is_wedge {
            let wedge = self.read_wedge(known_wedge.unwrap_or_default());
            Blend::Wedge { wedge, is_swapped: self.symbols.code_bit(known_order) }
        } else {
            Blend::Difference { is_swapped: self.symbols.code_bit(known_order) }
        };
    }

    /// The context for the filter of a block.
    fn filter_context(&self, block: &Block) -> usize {
        const ANY: usize = 3;
        let near = self.all_near(block, false);
        let wanted = block.motion.references[0];
        let filter = |index: usize| match near.get(index) {
            Some(near) if near.motion.references.contains(&wanted) => near.motion.filter as usize,
            _ => ANY,
        };
        let context = match (filter(0), filter(1)) {
            (first, second) if first == second => first,
            (ANY, other) | (other, ANY) => other,
            _ => ANY,
        };
        context + 4 * usize::from(block.motion.is_pair())
    }

    fn read_filter(&mut self, block: &Block, known: InterpolationFilter) -> InterpolationFilter {
        let context = self.filter_context(block);
        let cdf = &mut self.cdfs.modes.interp_filter[context];
        // Blocks cannot choose the bilinear filter.
        match self.symbols.code_up_to(cdf, known as usize) {
            0 => InterpolationFilter::Regular,
            1 => InterpolationFilter::Smooth,
            _ => InterpolationFilter::Sharp,
        }
    }

    /// Reads the vectors of a block.
    fn read_vectors(
        &mut self,
        block: &mut Block,
        inter: &InterHeader,
        choices: &Choices,
        choice: &Choice,
        known: &Known,
    ) {
        let mode = block.motion.mode;
        let references = block.motion.references;
        let precision = block.motion.precision;
        let count = if block.motion.is_pair() { 2 } else { 1 };
        // The reference that the difference is for, if there is one for both.
        let mut base = 0;
        let mut distances = [0; 2];
        if mode == MotionMode::Joint {
            distances = references.map(|number| self.frames_since(inter, number).abs());
            let is_unknown = references.map(|number| self.order_of(inter, number).is_none());
            if distances[0] < distances[1] || is_unknown == [false, true] {
                base = 1;
                distances.swap(0, 1);
            }
            if !self.is_same_side(inter, references) {
                distances[1] = -distances[1];
            }
        }
        let is_new = |list: usize| match mode {
            MotionMode::Joint => list == base,
            MotionMode::NewWarp => true,
            MotionMode::NearWarp => choice.has_difference,
            _ => mode.is_new_for(list),
        };
        let mut expected = [Vector::default(); 2];
        let mut known_differences = [Vector::default(); 2];
        let mut differences = [Vector::default(); 2];
        for list in 0..count {
            let candidate = &choices.vectors[choice.indices[list]];
            expected[list] = match mode {
                MotionMode::Global | MotionMode::GlobalGlobal => choices.global[list],
                MotionMode::NearWarp => {
                    let precision =
                        if choice.has_difference { inter.precision } else { Precision::EIGHTH };
                    self.warp_vector(block, &choices.warps[choice.warp_index], precision)
                }
                _ => candidate.vectors[list],
            };
            if is_new(list) {
                if !choice.has_difference
                    && precision < Precision::HALF
                    && !block.motion.is_adaptive
                {
                    expected[list] = expected[list].rounded(precision);
                }
                if S::IS_ENCODER {
                    known_differences[list] = known.motion.vectors[list] + -expected[list];
                }
                let known = known_differences[list];
                differences[list] = if block.motion.is_adaptive {
                    self.read_adaptive_difference(known)
                } else {
                    self.read_difference(precision, known)
                };
            }
        }
        self.read_signs(block, inter, &mut differences[..count], choice, &known_differences);

        if mode == MotionMode::Joint {
            let mut other = scale(differences[base], distances[1], distances[0]);
            let change =
                |value: i32, is_larger: bool| if is_larger { 2 * value } else { value / 2 };
            match (block.motion.is_adaptive, choice.joint_scale) {
                (_, 0) => {}
                (true, step) => other = other.map(|value| change(value, step == 1)),
                (false, step @ (1 | 3)) => other.y = change(other.y, step == 1),
                (false, step) => other.x = change(other.x, step == 2),
            }
            differences[1 - base] = other;
        }
        for list in 0..count {
            block.motion.vectors[list] = expected[list].plus(differences[list]);
        }
    }

    /// Reads whether the parts of the differences are negative. The last sign can follow from the
    /// other numbers.
    fn read_signs(
        &mut self,
        block: &Block,
        inter: &InterHeader,
        differences: &mut [Vector],
        choice: &Choice,
        known: &[Vector; 2],
    ) {
        let motion = &block.motion;
        let precision = motion.precision;
        let is_derived = self.sequence.motion.derived_signs
            && motion.kind == MotionKind::Simple
            && !motion.is_adaptive
            && !motion.is_skip_mode
            && !self.header.screen_content
            && inter.precision <= Precision::QUARTER
            && precision < Precision::QUARTER
            && !motion.mode.has_near()
            && (differences.len() == 1 || choice.indices[0] == 0);
        let enough = if motion.mode == MotionMode::NewNew { 4 } else { 1 };
        let parts = differences.iter().flat_map(|vector| [vector.y, vector.x]);
        let count = parts.clone().filter(|&part| part != 0).count();
        let sum = parts.map(|part| part >> precision.zero_bits()).sum::<i32>();
        let mut number = 0;
        for (difference, known) in differences.iter_mut().zip(known) {
            for (part, known) in [(&mut difference.y, known.y), (&mut difference.x, known.x)] {
                if *part == 0 {
                    continue;
                }
                number += 1;
                let is_negative = if is_derived && count >= enough && number == count {
                    sum & 1 == 1
                } else {
                    self.symbols.code_bit(known < 0)
                };
                if is_negative {
                    *part = -*part;
                }
            }
        }
    }
}

/// The context for whether there are two references.
fn pair_context(inter: &InterHeader, near: &[Near]) -> usize {
    let is_future = |near: &Near| {
        let number = near.motion.references[0];
        near.motion.is_interpolated()
            || reference::is_other(number) && inter.references[number as usize].distance < 0
    };
    let is_single = |near: &Near| !near.motion.is_pair();
    match near {
        [first, second] => match (is_single(first), is_single(second)) {
            (true, true) => usize::from(is_future(first) != is_future(second)),
            (true, false) => 2 + usize::from(is_future(first) || !first.info.has_motion()),
            (false, true) => 2 + usize::from(is_future(second) || !second.info.has_motion()),
            (false, false) => 4,
        },
        [only] if is_single(only) => usize::from(is_future(only)),
        [_] => 3,
        _ => 1,
    }
}
