//! Predicts blocks from other frames.

use super::inter::{Blend, InterIntra};
use super::{Block, Coder, Tile};
use crate::block::{
    reference, BlockMotion, BlockSize, InterpolationFilter, MotionKind, MotionMode, TxSize, Vector,
    EQUAL_WEIGHT,
};
use crate::header::{distance, InterHeader, OpticalFlow};
use crate::motion::{scale, SavedVectors, MAX_SAVED};
use crate::predict::{
    self, adapt_brightness, average_blocks, compare, fill_difference, fill_wedge, interpolate,
    intra_weight, mix_layers, mix_samples, store_layer, warp_small_square, warp_square, weight_at,
    Area, Changes, Filter, Gradients, Output, Precision, Source, Surroundings, MASK_STRIDE,
    PAIR_BITS, PAIR_OFFSET,
};
use crate::warp::Warp;
use std::ops::Range;

/// Large blocks are predicted in parts of this size.
const STRIDE: usize = 64;

/// The largest part whose vectors are refined at once.
const REFINED: usize = 16;

/// The number of the bilinear filter.
const BILINEAR: usize = InterpolationFilter::Bilinear as usize;

/// A search also compares as many samples around each part.
const MARGIN: usize = 2;

/// The distance of samples in references of the same size.
const UNSCALED: (i32, i32) = (1 << 10, 1 << 10);

/// The weights of the first reference for interpolated pictures. The sum of both is 16.
const INTERPOLATION_WEIGHTS: [i32; 8] = [8, 12, 16, 18, 20, 4, 6, -4];

/// A part of a plane.
#[derive(Clone, Copy, Debug)]
struct Part {
    plane: usize,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

/// Vectors that were changed after comparing the predictions from both references.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RefinedVectors {
    /// The vectors before that.
    expected: [Vector; 2],
    /// The best ones after a search.
    pub vectors: [Vector; 2],
    /// The best ones with the optical flow, in sixteenths of a sample.
    precise: [Vector; 2],
    /// How much the optical flow changed them.
    pub changes: Changes,
}

impl RefinedVectors {
    fn new(expected: [Vector; 2]) -> Self {
        let precise = expected.map(to_precise);
        RefinedVectors { expected, vectors: expected, precise, changes: Changes::default() }
    }

    fn is_unchanged(&self) -> bool {
        self.precise == self.expected.map(to_precise)
    }
}

/// A vector in sixteenths of a sample.
fn to_precise(vector: Vector) -> Vector {
    vector.map(|value| 2 * value)
}

/// The refined vectors of each square of 4x4 luma samples in a block.
pub(super) type RefinedBlock = [[RefinedVectors; STRIDE]; STRIDE];

/// How to predict a block.
#[derive(Clone, Copy, Debug)]
struct Plan {
    references: [i8; 2],
    is_pair: bool,
    /// The weight of the first reference, if there are two. The sum of both is 16.
    weight: i32,
    /// Whether samples outside the frame do not count if the other reference has better ones.
    ignores_outside: bool,
    blend: Blend,
    filter: usize,
    warps: [Option<Warp>; 2],
    /// Whether the block is part of a picture between two references.
    is_interpolated: bool,
    /// Whether this is done for the whole frame, and not for a block.
    is_whole_frame: bool,
    is_refined: bool,
    has_luma_flow: bool,
    /// Whether the vectors can also stay the same after a search.
    can_stay: bool,
    /// The place of the block in luma samples, and its size.
    start: (usize, usize),
    size: BlockSize,
}

impl Plan {
    fn new(motion: &BlockMotion) -> Self {
        Plan {
            references: motion.references,
            is_pair: motion.is_pair(),
            weight: i32::from(motion.weight),
            ignores_outside: false,
            blend: Blend::Average,
            filter: motion.filter as usize,
            warps: [None; 2],
            is_interpolated: false,
            is_whole_frame: false,
            is_refined: false,
            has_luma_flow: false,
            can_stay: false,
            start: (4 * motion.column as usize, 4 * motion.row as usize),
            size: motion.size,
        }
    }

    fn has_flow(&self, plane: usize) -> bool {
        self.has_luma_flow && (plane == 0 || !self.is_between())
    }

    /// Whether the picture is one between two references, for a block or for the whole frame.
    fn is_between(&self) -> bool {
        self.is_interpolated || self.is_whole_frame
    }
}

/// The vectors to both references and what comes with them.
#[derive(Clone, Copy)]
struct Vectors {
    vectors: [Vector; 2],
    /// Whether they are in sixteenths of a sample, and not in eighths.
    is_precise: bool,
    /// The parts of the references that can be used, if they are limited.
    areas: Option<[Area; 2]>,
    /// Where simple predictions with these vectors are in the layers, if they are there.
    places: Option<[usize; 2]>,
}

/// Squares in a part of up to 64x64 samples, by row and column.
type Squares = [[bool; 8]; 8];

/// Finds the next squares that are not done yet and can be predicted at once, and marks them as
/// done. They are some rows and columns of squares. `is_same` compares squares.
fn next_region(
    done: &mut Squares,
    (rows, columns): (usize, usize),
    is_same: impl Fn((usize, usize), (usize, usize)) -> bool,
) -> Option<(Range<usize>, Range<usize>)> {
    let mut places = (0..rows).flat_map(|row| (0..columns).map(move |column| (row, column)));
    let first = places.find(|&(row, column)| !done[row][column])?;
    let fits = |row: usize, column: usize| !done[row][column] && is_same(first, (row, column));
    let end = (first.1 + 1..columns).find(|&column| !fits(first.0, column)).unwrap_or(columns);
    let has_others = |&row: &usize| !(first.1..end).all(|column| fits(row, column));
    let last = (first.0 + 1..rows).find(has_others).unwrap_or(rows);
    for row in &mut done[first.0..last] {
        row[first.1..end].fill(true);
    }
    Some((first.0..last, first.1..end))
}

impl Vectors {
    fn new(vectors: [Vector; 2]) -> Self {
        Vectors { vectors, is_precise: false, areas: None, places: None }
    }
}

/// Whether vectors are so large that a search could go too far.
fn is_near_limit(vectors: [Vector; 2]) -> bool {
    let is_near = |value: i32| value - 4 * 8 < -Vector::MAX || value + 2 * 8 > Vector::MAX;
    vectors.iter().any(|vector| is_near(vector.y) || is_near(vector.x))
}

impl<'a, S: Coder> Tile<'a, S> {
    /// Predicts all planes of a block with references to other frames.
    pub(super) fn predict_inter(&mut self, block: &Block) {
        let header = self.header;
        let Some(inter) = &header.inter else { return };
        let mut brightness = None;
        let size = block.size;
        let luma = Part {
            plane: 0,
            x: 4 * block.column,
            y: 4 * block.row,
            width: size.width(),
            height: size.height(),
        };
        if let Blend::Wedge { wedge, is_swapped } = block.tools.blend {
            fill_wedge(&mut self.mask, size, wedge.angle, wedge.distance, is_swapped);
        }
        let plan = self.plan(block, inter);
        self.predict_plane(block, &plan, luma, &mut brightness);
        self.store_motion(&block.motion, &plan);
        let Some(chroma) = block.chroma else { return };
        let (shift_x, shift_y) = self.layout.shifts();
        let part = Part {
            plane: 1,
            x: (4 * chroma.column) >> shift_x,
            y: (4 * chroma.row) >> shift_y,
            width: chroma.plane_size.width(),
            height: chroma.plane_size.height(),
        };
        if block.shares_chroma {
            self.predict_shared_chroma(chroma.row, chroma.column, part);
            return;
        }
        let mut plan = plan;
        if size.width().min(size.height()) == 4 && !plan.is_interpolated {
            plan.is_pair &= size.width().max(size.height()) < 16;
        }
        for plane in 1..3 {
            self.predict_plane(block, &plan, Part { plane, ..part }, &mut brightness);
        }
    }

    /// Predicts the chroma samples of several small luma blocks, each one with its own vector.
    fn predict_shared_chroma(&mut self, row: usize, column: usize, part: Part) {
        let (shift_x, shift_y) = self.layout.shifts();
        let size = &self.header.size;
        let rows = row..(row + (part.height << shift_y) / 4).min(size.rows);
        let columns = column..(column + (part.width << shift_x) / 4).min(size.columns);
        for (row, column) in rows.flat_map(|row| columns.clone().map(move |column| (row, column))) {
            let info = self.output.blocks[(row, column)];
            if (usize::from(info.row), usize::from(info.column)) != (row, column) {
                continue;
            }
            let motion = self.output.motions[info.motion as usize];
            if !reference::is_other(motion.references[0]) {
                continue;
            }
            let plan = Plan { is_pair: false, ..Plan::new(&motion) };
            let part = Part {
                plane: 1,
                x: (4 * column) >> shift_x,
                y: (4 * row) >> shift_y,
                width: info.size.width() >> shift_x,
                height: info.size.height() >> shift_y,
            };
            let vectors = Vectors::new(motion.vectors);
            for plane in 1..3 {
                self.predict_part(&plan, Part { plane, ..part }, vectors);
            }
        }
    }

    /// Makes a whole frame from two references, as if it had only interpolated blocks.
    pub fn interpolate_frame(&mut self) {
        let Some(inter) = &self.header.inter else { return };
        let (Some(interpolation), Some(pair)) = (inter.interpolation, self.motion_field.pair)
        else {
            return;
        };
        let tools = &self.sequence.motion;
        let length = inter.interpolated_part_size(tools);
        let size = if length == 8 { BlockSize::B8X8 } else { BlockSize::B16X16 };
        let mut references = [pair.past as i8, pair.future as i8];
        let weight = INTERPOLATION_WEIGHTS[interpolation.weights];
        if weight == 16 {
            references[1] = reference::NONE;
        }
        let is_sharp =
            tools.refines_interpolation && interpolation.filter == InterpolationFilter::Sharp;
        let has_flow = is_sharp
            && weight != 16
            && inter.optical_flow != OpticalFlow::Off
            && self.allows_optical_flow(inter, references);
        // Color planes only use samples near those that luma uses.
        let is_limited = is_sharp && inter.has_both_sides();
        let first = Plan {
            references,
            is_pair: weight != 16,
            weight,
            filter: interpolation.filter as usize,
            is_whole_frame: true,
            has_luma_flow: has_flow,
            ignores_outside: tools.implicit_masks
                && weight == i32::from(EQUAL_WEIGHT)
                && self.are_unscaled(references),
            size,
            ..Plan::new(&BlockMotion::default())
        };
        let (rows, columns) = (self.header.size.rows, self.header.size.columns);
        let (shift_x, shift_y) = self.layout.shifts();
        let vectors_at = |tile: &Self, (row, column): (usize, usize)| {
            let place = ((row / 2).min(rows / 2 - 1), (column / 2).min(columns / 2 - 1));
            match tile.motion_field.vectors[place].get() {
                Some((vector, _)) => pair
                    .distances
                    .map(|distance| scale(vector, distance, pair.between) + interpolation.vector),
                None => [interpolation.vector; 2],
            }
        };
        if self.allows_squares(&first, length) {
            const UNITS: usize = STRIDE / 4;
            for row in (0..rows).step_by(UNITS) {
                for column in (0..columns).step_by(UNITS) {
                    let size = BlockSize::B64X64;
                    let (row_, column_) = (row as u32, column as u32);
                    let motion = BlockMotion {
                        references,
                        row: row_,
                        column: column_,
                        size,
                        ..BlockMotion::default()
                    };
                    let plan = Plan { start: (4 * column, 4 * row), size, ..first };
                    // Not more than what is in the frame.
                    let width = (4 * (columns - column)).next_multiple_of(length).min(STRIDE);
                    let height = (4 * (rows - row)).next_multiple_of(length).min(STRIDE);
                    for plane in 0..self.layout.planes() {
                        let (shift_x, shift_y) = self.shifts(plane);
                        let part = Part {
                            plane,
                            x: (4 * column) >> shift_x,
                            y: (4 * row) >> shift_y,
                            width: width >> shift_x,
                            height: height >> shift_y,
                        };
                        self.predict_squares(&plan, part, length, false, vectors_at);
                    }
                    self.store_motion(&motion, &plan);
                }
            }
            return;
        }
        for row in (0..self.header.size.rows).step_by(length / 4) {
            for column in (0..self.header.size.columns).step_by(length / 4) {
                let vectors = vectors_at(self, (row, column));
                let motion = BlockMotion {
                    references,
                    vectors,
                    row: row as u32,
                    column: column as u32,
                    size,
                    ..BlockMotion::default()
                };
                let plan = Plan { start: (4 * column, 4 * row), ..first };
                for row in &mut self.refined[..length / 4] {
                    row[..length / 4].fill(RefinedVectors::new(vectors));
                }
                for plane in 0..self.layout.planes() {
                    let (shift_x, shift_y) = if plane > 0 { (shift_x, shift_y) } else { (0, 0) };
                    let part = Part {
                        plane,
                        x: (4 * column) >> shift_x,
                        y: (4 * row) >> shift_y,
                        width: length >> shift_x,
                        height: length >> shift_y,
                    };
                    let areas = (plane > 0 && is_limited).then(|| self.areas(&plan, part, vectors));
                    self.predict_vectors(&plan, part, Vectors { areas, ..Vectors::new(vectors) });
                }
                self.store_motion(&motion, &plan);
            }
        }
    }

    fn are_unscaled(&self, references: [i8; 2]) -> bool {
        let mut scales = references.iter().map(|&number| self.scales.get(number as usize));
        scales.all(|scale| scale.is_some_and(|scale| scale.is_same()))
    }

    fn plan(&self, block: &Block, inter: &InterHeader) -> Plan {
        let motion = &block.motion;
        let tools = &self.sequence.motion;
        let mut plan = Plan { blend: block.tools.blend, ..Plan::new(motion) };
        if let (true, Some(pair)) = (motion.is_interpolated(), self.motion_field.pair) {
            let number = inter.interpolation.map_or(0, |interpolation| interpolation.weights);
            plan.weight = INTERPOLATION_WEIGHTS[number];
            plan.references = [pair.past as i8, pair.future as i8];
            if plan.weight == 16 {
                plan.references[1] = reference::NONE;
            }
            plan.is_interpolated = true;
            plan.can_stay = true;
            plan.filter = InterpolationFilter::Sharp as usize;
            plan.is_refined =
                inter.has_both_sides() && tools.refinement && tools.refines_interpolation;
            // The second reference counts even if it has no weight.
            plan.is_pair = plan.is_refined || plan.weight != 16;
            plan.has_luma_flow = inter.optical_flow != OpticalFlow::Off
                && i32::from(EQUAL_WEIGHT) == plan.weight
                && tools.refines_interpolation
                && self.allows_optical_flow(inter, plan.references)
                && self.interpolation_step(motion) == 8;
        } else {
            plan.is_refined = block.tools.is_refined;
            plan.can_stay = !self.has_refinement_choice(block, inter);
            plan.has_luma_flow =
                block.tools.has_optical_flow && self.allows_optical_flow(inter, plan.references);
        }
        let has_warps = !plan.is_interpolated
            && !plan.is_refined
            && !plan.has_luma_flow
            && !self.header.whole_vectors;
        if has_warps && motion.kind.is_warp() {
            plan.warps = motion.warps.map(Some);
        } else if has_warps && motion.is_large_global() {
            plan.warps = motion.references.map(|number| {
                let warp = usize::try_from(number).ok().and_then(|i| inter.global_motion.get(i));
                warp.copied().filter(|&warp| warp != Warp::IDENTITY)
            });
        }
        let is_warped_pair =
            motion.mode == MotionMode::NewNew && motion.kind == MotionKind::LocalWarp;
        plan.ignores_outside = tools.implicit_masks
            && plan.weight == i32::from(EQUAL_WEIGHT)
            && motion.mode != MotionMode::GlobalGlobal
            && !is_warped_pair
            && self.are_unscaled(plan.references);
        plan
    }

    /// The size of the parts of an interpolated block that have their own vectors.
    fn interpolation_step(&self, motion: &BlockMotion) -> usize {
        let (width, height) = (motion.size.width(), motion.size.height());
        let has_large_parts = if self.sequence.motion.refines_interpolation {
            width == 256 && height == 256
        } else {
            width >= 16 && height >= 16
        };
        if has_large_parts {
            16
        } else {
            8
        }
    }

    fn predict_plane(
        &mut self,
        block: &Block,
        plan: &Plan,
        part: Part,
        brightness: &mut Option<i64>,
    ) {
        let intra = block.tools.inter_intra.map(|inter_intra| {
            self.predict_intra_part(block, inter_intra, part);
            (inter_intra, self.prediction.clone())
        });
        self.predict_whole(&block.motion, plan, part);
        if let Some(settings) = block.tools.brightness {
            if part.plane == 0 || settings.for_chroma {
                let known = match part.plane {
                    0 => settings.factor.map(i64::from),
                    _ => *brightness,
                };
                let factor = self.adapt_part(block, part, known);
                if part.plane == 0 {
                    *brightness = Some(factor);
                }
            }
        }
        if let Some((inter_intra, samples)) = intra {
            self.blend_intra(block, inter_intra, part, &samples[..]);
        }
    }

    fn predict_whole(&mut self, motion: &BlockMotion, plan: &Plan, part: Part) {
        let (shift_x, shift_y) = self.shifts(part.plane);
        let vectors = Vectors::new(motion.vectors);
        let step = if plan.is_interpolated {
            self.interpolation_step(motion)
        } else if plan.is_refined {
            REFINED
        } else {
            self.predict_vectors(plan, part, vectors);
            return;
        };
        let is_searched = plan.is_interpolated
            && plan.is_refined
            && plan.references[1] >= 0
            && self
                .header
                .inter
                .as_ref()
                .is_some_and(|inter| self.allows_search(inter, plan.references));
        if plan.is_interpolated && self.allows_squares(plan, step) {
            let vectors_at = |tile: &Self, place| tile.interpolation_vectors(motion, place);
            self.predict_squares(plan, part, step, is_searched, vectors_at);
            return;
        }
        let (width, height) = (part.width.min(step >> shift_x), part.height.min(step >> shift_y));
        for i in (0..part.height).step_by(height) {
            for j in (0..part.width).step_by(width) {
                let part = Part { x: part.x + j, y: part.y + i, width, height, ..part };
                if !plan.is_interpolated {
                    self.predict_refined(plan, part, motion.vectors, true);
                    continue;
                }
                let place = ((part.y << shift_y) / 4, (part.x << shift_x) / 4);
                let vectors = self.interpolation_vectors(motion, place);
                if part.plane == 0 {
                    self.store_refined(plan, part, |refined| {
                        *refined = RefinedVectors::new(vectors);
                    });
                }
                if plan.is_refined {
                    self.predict_refined(plan, part, vectors, is_searched);
                } else {
                    self.predict_vectors(plan, part, Vectors::new(vectors));
                }
            }
        }
    }

    /// Whether `predict_squares` can be used for squares of this size.
    fn allows_squares(&self, plan: &Plan, length: usize) -> bool {
        plan.is_pair
            && self.are_unscaled(plan.references)
            // Color planes only use some of the vectors for larger squares.
            && (length == 8 || !plan.has_luma_flow)
    }

    /// Predicts a plane of a picture between two references. The motion is known for each square of
    /// some luma samples. Those next to each other often move in the same way, and then it is
    /// faster to predict them at once.
    fn predict_squares(
        &mut self,
        plan: &Plan,
        part: Part,
        length: usize,
        is_searched: bool,
        vectors_at: impl Fn(&Self, (usize, usize)) -> [Vector; 2],
    ) {
        let (shift_x, shift_y) = self.shifts(part.plane);
        let square = (length >> shift_x, length >> shift_y);
        let has_parts = plan.is_interpolated && square != (part.width, part.height);
        for y in (0..part.height).step_by(square.1) {
            for x in (0..part.width).step_by(square.0) {
                let (width, height) = square;
                let part = Part { x: part.x + x, y: part.y + y, width, height, ..part };
                if has_parts {
                    self.store_part(part.plane, (part.y / 4, part.x / 4), square);
                }
                if part.plane == 0 {
                    let expected = vectors_at(self, (part.y / 4, part.x / 4));
                    self.store_refined(plan, part, |refined| {
                        *refined = RefinedVectors::new(expected);
                    });
                }
            }
        }
        for y in (0..part.height).step_by(STRIDE >> shift_y) {
            for x in (0..part.width).step_by(STRIDE >> shift_x) {
                let part = Part {
                    x: part.x + x,
                    y: part.y + y,
                    width: part.width.min(STRIDE >> shift_x),
                    height: part.height.min(STRIDE >> shift_y),
                    ..part
                };
                let mut done = Squares::default();
                if part.plane == 0 && (is_searched || plan.has_luma_flow) {
                    self.refine_squares(plan, part, length, is_searched, &mut done);
                }
                self.predict_similar_squares(plan, part, square, &mut done);
            }
        }
    }

    /// Looks for better vectors for squares in a part of up to 64x64 luma samples. Those that a
    /// search changes are predicted here, too.
    fn refine_squares(
        &mut self,
        plan: &Plan,
        part: Part,
        length: usize,
        is_searched: bool,
        done: &mut Squares,
    ) {
        let bit_depth = self.sequence.info.bit_depth;
        let at = |(row, column): (usize, usize)| Part {
            x: part.x + length * column,
            y: part.y + length * row,
            width: length,
            height: length,
            ..part
        };
        let counts = (part.height / length, part.width / length);
        let mut compared = Squares::default();
        let mut searched = Squares::default();
        // The samples around a region have to fit into the layers, too.
        let most = if is_searched { STRIDE / 2 / length } else { STRIDE / length };
        loop {
            let expected = |place| self.refined_at(plan, at(place)).expected;
            let is_same = |first: (usize, usize), other: (usize, usize)| {
                let is_near = first.0 / most == other.0 / most && first.1 / most == other.1 / most;
                is_near && expected(first) == expected(other)
            };
            let Some((rows, columns)) = next_region(&mut compared, counts, is_same) else { break };
            let (width, height) = (length * columns.len(), length * rows.len());
            let region = Part { width, height, ..at((rows.start, columns.start)) };
            let vectors = self.refined_at(plan, region).expected;
            let margin = if is_searched { MARGIN } else { 0 };
            let all = Part { width: width + 2 * margin, height: height + 2 * margin, ..region };
            self.predict_simply(plan, all, margin, vectors, None);
            let is_searched = is_searched && !is_near_limit(vectors);
            for row in rows.clone() {
                for column in columns.clone() {
                    let first = length * ((row - rows.start) * STRIDE + column - columns.start)
                        + margin * (STRIDE + 1);
                    let places = [first; 2];
                    if is_searched && !self.stays(places, (length, length)).0 {
                        searched[row][column] = true;
                    } else if plan.has_luma_flow
                        && !self.are_layers_similar(places, (length, length))
                    {
                        let part = at((row, column));
                        self.find_flow(plan, part, length, vectors, places, bit_depth);
                    }
                }
            }
        }
        for row in 0..counts.0 {
            for column in (0..counts.1).filter(|&column| searched[row][column]) {
                let part = at((row, column));
                let expected = self.refined_at(plan, part).expected;
                self.predict_refined(plan, part, expected, true);
                if !plan.has_luma_flow {
                    self.store_refined(plan, part, |refined| {
                        refined.precise = refined.vectors.map(to_precise);
                    });
                }
                done[row][column] = true;
            }
        }
    }

    /// Predicts the squares of a part that are not done yet, those with the same motion at once.
    fn predict_similar_squares(
        &mut self,
        plan: &Plan,
        part: Part,
        (width, height): (usize, usize),
        done: &mut Squares,
    ) {
        let at = |(row, column): (usize, usize)| Part {
            x: part.x + width * column,
            y: part.y + height * row,
            width,
            height,
            ..part
        };
        let counts = (part.height / height, part.width / width);
        loop {
            let is_same = |first, other| {
                let first = self.refined_at(plan, at(first));
                let other = self.refined_at(plan, at(other));
                first.precise == other.precise && first.is_unchanged() && other.is_unchanged()
            };
            let Some((rows, columns)) = next_region(done, counts, is_same) else { break };
            let first = at((rows.start, columns.start));
            let region =
                Part { width: width * columns.len(), height: height * rows.len(), ..first };
            let refined = *self.refined_at(plan, first);
            // Each square only uses samples around the expected place. That makes a difference
            // only if it moved.
            let areas =
                (!refined.is_unchanged()).then(|| self.areas(plan, first, refined.expected));
            let vectors = Vectors { is_precise: true, areas, ..Vectors::new(refined.precise) };
            self.predict_region(plan, region, (width, height), vectors);
        }
    }

    /// Changes the refined vectors of all squares in a luma part.
    fn store_refined(&mut self, plan: &Plan, part: Part, change: impl Fn(&mut RefinedVectors)) {
        let (x, y) = ((part.x - plan.start.0) / 4, (part.y - plan.start.1) / 4);
        for row in &mut self.refined[y..y + part.height / 4] {
            row[x..x + part.width / 4].iter_mut().for_each(&change);
        }
    }

    /// The refined vectors at the start of a part.
    fn refined_at(&self, plan: &Plan, part: Part) -> &RefinedVectors {
        let (shift_x, shift_y) = self.shifts(part.plane);
        let (x, y) = ((part.x << shift_x) - plan.start.0, (part.y << shift_y) - plan.start.1);
        &self.refined[y / 4][x / 4]
    }

    /// Predicts a part after looking for better vectors. The color planes use those that were
    /// found for luma.
    fn predict_refined(
        &mut self,
        plan: &Plan,
        part: Part,
        expected: [Vector; 2],
        is_searched: bool,
    ) {
        let is_limited =
            !plan.is_interpolated || is_searched || part.plane > 0 && plan.has_luma_flow;
        let areas = is_limited.then(|| self.areas(plan, part, expected));
        let mut places = None;
        let vectors = if part.plane == 0 {
            let change = match areas {
                Some(areas) if is_searched && !is_near_limit(expected) => {
                    let (change, found) = self.search(plan, part, expected, areas);
                    places = Some(found);
                    change
                }
                _ => Vector::default(),
            };
            let vectors = [expected[0] + change, expected[1] + -change];
            self.store_refined(plan, part, |refined| refined.vectors = vectors);
            vectors
        } else {
            self.refined_at(plan, part).vectors
        };
        self.predict_vectors(plan, part, Vectors { areas, places, ..Vectors::new(vectors) });
    }

    /// The parts of both references that are near a block.
    fn areas(&self, plan: &Plan, part: Part, vectors: [Vector; 2]) -> [Area; 2] {
        let area = |list: usize| {
            let Ok(number) = usize::try_from(plan.references[list]) else {
                return Area { columns: (0, 0), rows: (0, 0) };
            };
            let area = self.source(number, part.plane).area;
            let start = self.start(number, part, vectors[list], false);
            area.around(start, self.scales[number].step(), (part.width, part.height))
        };
        [area(0), area(1)]
    }

    fn source(&self, number: usize, plane: usize) -> Source<'a> {
        let (shift_x, shift_y) = self.shifts(plane);
        let picture = &self.references[number].frame.picture;
        Source {
            plane: &picture.planes[plane],
            area: Area {
                columns: (0, ((4 * picture.size.columns) >> shift_x) as i32 - 1),
                rows: (0, ((4 * picture.size.rows) >> shift_y) as i32 - 1),
            },
            bit_depth: self.sequence.info.bit_depth,
        }
    }

    /// Where a part is in a reference.
    fn start(&self, number: usize, part: Part, vector: Vector, is_precise: bool) -> (i32, i32) {
        let (shift_x, shift_y) = self.shifts(part.plane);
        let distance = |value: i32, shift: usize| match is_precise {
            true => crate::warp::round(i64::from(value), shift as u32) as i32,
            false => (2 * value) >> shift,
        };
        let distance = (distance(vector.x, shift_x), distance(vector.y, shift_y));
        let above = (4 * self.place.first_row) >> shift_y;
        self.scales[number].start((part.x, part.y + above), distance)
    }

    /// Predicts a part of a plane from another frame, without a block that has this motion.
    /// Encoders do this to compare vectors. The place is a column and a row of the plane. The
    /// samples are written in rows of 64.
    pub(crate) fn preview(
        &mut self,
        (plane, (x, y)): (usize, (usize, usize)),
        (width, height): (usize, usize),
        (number, vector, filter): (i8, Vector, InterpolationFilter),
        output: &mut [u16],
    ) {
        let part = Part { plane, x, y, width, height };
        let number = number as usize;
        let source = self.source(number, plane);
        let step = self.scales[number].step();
        let start = self.start(number, part, vector, false);
        let buffers = (&mut *self.buffers, &mut self.layers[0]);
        interpolate(
            &source,
            start,
            step,
            (width, height),
            Filter { number: filter as usize, lengths: (width, height) },
            Precision::Single,
            buffers,
        );
        let max = (1 << self.sequence.info.bit_depth) - 1;
        let rows = output.chunks_mut(STRIDE).zip(self.layers[0].chunks_exact(STRIDE));
        for (output, layer) in rows.take(height) {
            for (sample, &value) in output[..width].iter_mut().zip(layer) {
                *sample = i32::from(value).clamp(0, max) as u16;
            }
        }
    }

    /// Predicts a luma part from both references with the bilinear filter, to compare them. It
    /// starts some rows and columns before the place of `part`.
    fn predict_simply(
        &mut self,
        plan: &Plan,
        part: Part,
        before: usize,
        vectors: [Vector; 2],
        areas: Option<[Area; 2]>,
    ) {
        let before = (before as i32) << 10;
        for list in 0..2 {
            let number = plan.references[list] as usize;
            let mut source = self.source(number, 0);
            if let Some(areas) = areas {
                source.area = areas[list];
            }
            let start = self.start(number, part, vectors[list], false);
            let start = (start.0 - before, start.1 - before);
            let size = (part.width, part.height);
            let filter = Filter { number: BILINEAR, lengths: size };
            let buffers = (&mut *self.buffers, &mut self.layers[list]);
            interpolate(&source, start, UNSCALED, size, filter, Precision::Single, buffers);
        }
    }

    /// The difference between the simple predictions of a part and the samples around it, without
    /// every second row. The places are those of the part in the layers. The sum is that for 8 bits.
    fn compare_around(&self, places: [usize; 2], (width, height): (usize, usize)) -> u32 {
        let [first, second] = places.map(|place| place - MARGIN * (STRIDE + 1));
        let layers = [&self.layers[0][first..], &self.layers[1][second..]];
        let size = (width + 2 * MARGIN, height / 2 + MARGIN);
        compare(layers, size, 2) >> (self.sequence.info.bit_depth - 8)
    }

    /// Whether the predictions are so similar that a search would change nothing, and their
    /// difference. That is a bit smaller than for other vectors.
    fn stays(&self, places: [usize; 2], (width, height): (usize, usize)) -> (bool, u32) {
        let difference = self.compare_around(places, (width, height));
        let difference = difference - (difference >> 3);
        let limit = 2 * (width + 2 * MARGIN) * (height + 2 * MARGIN);
        ((difference as usize) < limit, difference)
    }

    /// Looks for a change of the vectors by whole samples that makes the predictions from both
    /// references more similar. The second vector changes in the opposite direction. This also
    /// gives the places of the best predictions in the layers.
    fn search(
        &mut self,
        plan: &Plan,
        part: Part,
        expected: [Vector; 2],
        areas: [Area; 2],
    ) -> (Vector, [usize; 2]) {
        /// The search goes this far in each direction.
        const RANGE: i32 = 2;
        /// How many samples before the part the predictions start.
        const BEFORE: usize = RANGE as usize + MARGIN;
        // All the predictions are parts of a larger one.
        let size = (part.width, part.height);
        let all = Part {
            x: part.x,
            y: part.y,
            width: part.width + 2 * BEFORE,
            height: part.height + 2 * BEFORE,
            ..part
        };
        self.predict_simply(plan, all, BEFORE, expected, Some(areas));
        let places = |y: i32, x: i32| {
            let center = (BEFORE * (STRIDE + 1)) as i32;
            let change = y * STRIDE as i32 + x;
            [(center + change) as usize, (center - change) as usize]
        };
        let mut best = (0, 0);
        let mut least = u32::MAX;
        if plan.can_stay {
            let (stays, difference) = self.stays(places(0, 0), size);
            if stays {
                return (Vector::default(), places(0, 0));
            }
            least = difference;
        }
        for y in -RANGE..=RANGE {
            for x in -RANGE..=RANGE {
                if (y, x) == (0, 0) {
                    continue;
                }
                let sum = self.compare_around(places(y, x), size);
                if sum < least {
                    (best, least) = ((y, x), sum);
                }
            }
        }
        // Vectors are in eighths of a sample.
        (Vector { y: 8 * best.0, x: 8 * best.1 }, places(best.0, best.1))
    }

    /// Predicts a part from both references, and changes the vectors a bit if the optical flow is
    /// used.
    fn predict_vectors(&mut self, plan: &Plan, part: Part, mut given: Vectors) {
        if plan.has_flow(part.plane) {
            if part.plane == 0 {
                let precise = given.vectors.map(|vector| vector.map(|value| 2 * value));
                self.store_refined(plan, part, |refined| {
                    refined.precise = precise;
                    refined.changes = Changes::default();
                });
            }
            for i in (0..part.height).step_by(STRIDE) {
                for j in (0..part.width).step_by(STRIDE) {
                    let inner = Part {
                        x: part.x + j,
                        y: part.y + i,
                        width: part.width.min(STRIDE),
                        height: part.height.min(STRIDE),
                        ..part
                    };
                    self.predict_flow(plan, inner, given);
                }
            }
            return;
        }
        if part.plane > 0 && plan.has_luma_flow {
            if given.areas.is_none() {
                given.areas = Some(self.areas(plan, part, given.vectors));
            }
            let vectors = self.refined_at(plan, part).precise;
            self.predict_part(plan, part, Vectors { vectors, is_precise: true, ..given });
            return;
        }
        self.predict_part(plan, part, given);
    }

    /// Predicts a part in small squares, whose vectors are refined with the differences between
    /// both references.
    fn predict_flow(&mut self, plan: &Plan, part: Part, mut given: Vectors) {
        let (shift_x, shift_y) = self.shifts(part.plane);
        let Part { width, height, .. } = part;
        let is_small = width << shift_x <= 8 && height << shift_y <= 8 && !plan.is_between();
        let length = if is_small { 4 } else { 8 };
        if part.plane == 0 {
            let bit_depth = self.sequence.info.bit_depth;
            let places = given.places.unwrap_or_else(|| {
                self.predict_simply(plan, part, 0, given.vectors, given.areas);
                [0; 2]
            });
            if plan.is_between() && self.are_layers_similar(places, (width, height)) {
                self.predict_part(plan, part, given);
                return;
            }
            self.find_flow(plan, part, length, given.vectors, places, bit_depth);
        }
        if given.areas.is_none() && plan.is_between() && (plan.is_refined || plan.is_whole_frame) {
            given.areas = Some(self.areas(plan, part, given.vectors));
        }
        let (width, height) = ((length >> shift_x).max(4), (length >> shift_y).max(4));
        let has_own_areas = given.areas.is_none()
            && !plan.is_whole_frame
            && (plan.is_interpolated || part.plane > 0 || (width, height) == (8, 8));
        for i in (0..part.height).step_by(height) {
            for j in (0..part.width).step_by(width) {
                let part = Part { x: part.x + j, y: part.y + i, width, height, ..part };
                let areas = match has_own_areas {
                    true => Some(self.areas(plan, part, given.vectors)),
                    false => given.areas,
                };
                let vectors = self.refined_at(plan, part).precise;
                let vectors = Vectors { is_precise: true, areas, ..Vectors::new(vectors) };
                self.predict_part(plan, part, vectors);
            }
        }
    }

    /// Whether the predictions from both references are almost the same.
    fn are_layers_similar(&self, places: [usize; 2], size: (usize, usize)) -> bool {
        let layers = [&self.layers[0][places[0]..], &self.layers[1][places[1]..]];
        let is_whole = self.header.inter.as_ref().is_some_and(InterHeader::is_interpolated);
        let limit = if is_whole { 15 } else { 6 };
        compare(layers, size, 1) >> (self.sequence.info.bit_depth - 8) < limit
    }

    /// Finds the refined vectors for each small square of a part.
    fn find_flow(
        &mut self,
        plan: &Plan,
        part: Part,
        length: usize,
        vectors: [Vector; 2],
        places: [usize; 2],
        bit_depth: u8,
    ) {
        const MAX: i32 = 1 << 17;
        let Some(inter) = &self.header.inter else { return };
        let distances = plan.references.map(|number| self.frames_since(inter, number));
        if distances.contains(&0) {
            return;
        }
        let size = (part.width.min(REFINED), part.height.min(REFINED));
        for i in (0..part.height).step_by(length) {
            for j in (0..part.width).step_by(length) {
                let (y, x) = (i % REFINED, j % REFINED);
                if (y, x) != (0, 0) {
                    continue;
                }
                let first = places.map(|place| place + i * STRIDE + j);
                let gradients = Gradients::new(&self.layers, first, size, distances, bit_depth);
                for y in (0..size.1).step_by(length) {
                    for x in (0..size.0).step_by(length) {
                        let Some(changes) = gradients.changes((x, y), length) else { continue };
                        let part = Part {
                            x: part.x + j + x,
                            y: part.y + i + y,
                            width: length,
                            height: length,
                            ..part
                        };
                        let precise = [0, 1].map(|list| {
                            let double = vectors[list].map(|value| 2 * value);
                            (double + changes[list]).map(|value| value.clamp(-MAX, MAX - 1))
                        });
                        self.store_refined(plan, part, |refined| {
                            refined.precise = precise;
                            refined.changes = changes;
                        });
                    }
                }
            }
        }
    }

    /// Gets the samples of a part from its references and puts them together.
    fn predict_part(&mut self, plan: &Plan, part: Part, given: Vectors) {
        let (shift_x, shift_y) = self.shifts(part.plane);
        if (part.width << shift_x) < plan.size.width()
            || (part.height << shift_y) < plan.size.height()
        {
            self.store_part(part.plane, (part.y / 4, part.x / 4), (part.width, part.height));
        }
        self.predict_region(plan, part, (part.width, part.height), given);
    }

    /// Does the same as `predict_region` if it takes only samples of the references without any
    /// filters. This is often so, and then it is faster.
    fn copy_region(&mut self, plan: &Plan, part: Part, given: Vectors) -> bool {
        let count = if plan.is_pair { 2 } else { 1 };
        let is_simple = (!plan.is_pair
            || plan.blend == Blend::Average && plan.weight == i32::from(EQUAL_WEIGHT))
            && plan.warps[..count].iter().all(Option::is_none);
        let output = &self.output.planes[part.plane];
        let (stride, size) = (output.stride(), (part.width, part.height));
        let mut blocks: [&[u16]; 2] = [&[]; 2];
        for (list, block) in blocks[..count].iter_mut().enumerate() {
            let Ok(number) = usize::try_from(plan.references[list]) else { return false };
            if !is_simple || !self.scales[number].is_same() {
                return false;
            }
            let mut source = self.source(number, part.plane);
            if let Some(areas) = given.areas {
                source.area = areas[list];
            }
            let start = self.start(number, part, given.vectors[list], given.is_precise);
            match source.block(start, size) {
                Some(samples) if source.plane.stride() == stride => *block = samples,
                _ => return false,
            }
        }
        let samples = self.output.planes[part.plane].tail_mut(part.y, part.x);
        if plan.is_pair {
            average_blocks(
                blocks,
                Output { samples, stride, width: part.width, height: part.height },
            );
        } else {
            let rows = samples.chunks_mut(stride).zip(blocks[0].chunks(stride));
            for (output, row) in rows.take(part.height) {
                output[..part.width].copy_from_slice(&row[..part.width]);
            }
        }
        true
    }

    /// Gets the samples of some parts of the same size that move in the same way.
    fn predict_region(&mut self, plan: &Plan, part: Part, lengths: (usize, usize), given: Vectors) {
        let (shift_x, shift_y) = self.shifts(part.plane);
        let filter = Filter { number: plan.filter, lengths };
        let bit_depth = self.sequence.info.bit_depth;
        let precision = if plan.is_pair { Precision::Pair } else { Precision::Single };
        let count = if plan.is_pair { 2 } else { 1 };
        if self.copy_region(plan, part, given) {
            return;
        }
        let mut starts = [(0, 0); 2];
        for i in (0..part.height).step_by(STRIDE) {
            for j in (0..part.width).step_by(STRIDE) {
                let inner = Part {
                    x: part.x + j,
                    y: part.y + i,
                    width: part.width.min(STRIDE),
                    height: part.height.min(STRIDE),
                    ..part
                };
                for list in 0..count {
                    let Ok(number) = usize::try_from(plan.references[list]) else {
                        self.layers[list].fill(-PAIR_OFFSET as i16);
                        continue;
                    };
                    let mut source = self.source(number, part.plane);
                    if let Some(areas) = given.areas {
                        source.area = areas[list];
                    }
                    let scale = self.scales[number];
                    let step = scale.step();
                    // The place in the reference follows from that of the whole part.
                    let first = self.start(number, part, given.vectors[list], given.is_precise);
                    starts[list] = (first.0 >> 10, first.1 >> 10);
                    if let Some(warp) = &plan.warps[list] {
                        let is_large = part.width >= 8 && part.height >= 8;
                        self.warp_part(plan, inner, list, warp, (number, is_large, precision));
                        continue;
                    }
                    let start = (first.0 + j as i32 * step.0, first.1 + i as i32 * step.1);
                    let size = (inner.width, inner.height);
                    let buffers = (&mut *self.buffers, &mut self.layers[list]);
                    interpolate(&source, start, step, size, filter, precision, buffers);
                }

                let max = (1 << bit_depth) - 1;
                let columns = inner.x..inner.x + inner.width;
                if part.plane == 0 {
                    if let Blend::Difference { is_swapped } = plan.blend {
                        let mask = &mut self.mask[i * MASK_STRIDE + j..];
                        let size = (inner.width, inner.height);
                        let shift = u32::from(bit_depth) - 8 + PAIR_BITS;
                        fill_difference(mask, &self.layers, size, is_swapped, shift);
                    }
                }
                let mask = &self.mask[(i << shift_y) * MASK_STRIDE + (j << shift_x)..];
                let last_column = ((4 * self.header.size.columns) >> shift_x) as i32;
                let last_row = ((4 * self.place.rows) >> shift_y) as i32;
                let is_outside = |list: usize, x: usize, y: usize| {
                    let (start_x, start_y): (i32, i32) = starts[list];
                    let (x, y) = (start_x + (j + x) as i32, start_y + (i + y) as i32);
                    !(0..last_column).contains(&x) || !(0..last_row).contains(&y)
                };
                let can_be_outside = plan.is_pair
                    && plan.ignores_outside
                    && [0, 1].into_iter().any(|list| {
                        is_outside(list, 0, 0)
                            || is_outside(list, inner.width - 1, inner.height - 1)
                    });
                let has_weights = plan.blend != Blend::Average || can_be_outside;
                let plane = &mut self.output.planes[part.plane];
                if !plan.is_pair || !has_weights {
                    let stride = plane.stride();
                    let samples = plane.tail_mut(inner.y, inner.x);
                    let Part { width, height, .. } = inner;
                    let output = Output { samples, stride, width, height };
                    if plan.is_pair {
                        let weights = (plan.weight as i16, 16 - plan.weight as i16);
                        mix_layers(&self.layers, weights, max, output);
                    } else {
                        store_layer(&self.layers[0], max, output);
                    }
                    continue;
                }
                let mut weights = [0; STRIDE];
                for y in 0..inner.height {
                    let bits = if plan.blend != Blend::Average {
                        for (x, weight) in weights[..inner.width].iter_mut().enumerate() {
                            *weight = weight_at(mask, x, y, (shift_x, shift_y)) as i16;
                        }
                        6
                    } else {
                        for (x, weight) in weights[..inner.width].iter_mut().enumerate() {
                            *weight = match (is_outside(0, x, y), is_outside(1, x, y)) {
                                (false, true) => 2,
                                (true, false) => 0,
                                _ => 1,
                            };
                        }
                        1
                    };
                    let [first, second] = &*self.layers;
                    let layers = [first, second].map(|layer| {
                        layer[y * STRIDE..].first_chunk().expect("layers have that many rows")
                    });
                    let row = plane.row_mut(inner.y + y, columns.clone());
                    mix_samples(layers, &weights, bits, max, row);
                }
            }
        }
    }

    /// Gets the samples of a part through a warp.
    fn warp_part(
        &mut self,
        plan: &Plan,
        part: Part,
        list: usize,
        warp: &Warp,
        (number, is_large, precision): (usize, bool, Precision),
    ) {
        let shifts = self.shifts(part.plane);
        let source = self.source(number, part.plane);
        let scale = self.scales[number];
        let shear = warp.shear().filter(|_| is_large && scale.is_same());
        for i in (0..part.height).step_by(8) {
            for j in (0..part.width).step_by(8) {
                let place = (part.x + j, part.y + i);
                if let Some(shear) = &shear {
                    let output = &mut self.layers[list][i * STRIDE + j..];
                    warp_square(&source, (warp, shear), place, shifts, precision, output);
                    continue;
                }
                let (width, height) = (part.width.min(8), part.height.min(8));
                let center = |place: usize, length: usize, shift| (place + length / 2) << shift;
                let vector = warp.vector_below(
                    center(place.0, width, shifts.0),
                    center(place.1, height, shifts.1),
                );
                let vector = self.limited_at(plan.start, plan.size, vector);
                let square = Part { x: place.0, y: place.1, width, height, ..part };
                let start = self.start(number, square, vector, false);
                let area = source.area.around_square(start, scale.step(), (width, height));
                let source = Source { area, ..source };
                for y in (0..height).step_by(4) {
                    for x in (0..width).step_by(4) {
                        let output = &mut self.layers[list][(i + y) * STRIDE + j + x..];
                        let place = (place.0 + x, place.1 + y);
                        warp_small_square(&source, warp, scale, place, shifts, precision, output);
                    }
                }
            }
        }
    }

    /// Adapts a part to the brightness of the samples around it. This gives the factor.
    fn adapt_part(&mut self, block: &Block, part: Part, known: Option<i64>) -> i64 {
        let (shift_x, shift_y) = self.shifts(part.plane);
        let number = block.motion.references[0] as usize;
        let source = self.source(number, part.plane);
        let vector = block.motion.vectors[0].to_whole();
        let start = |place: usize, distance: i32, shift: usize| {
            ((place << shift) as i32 + distance) >> shift
        };
        let size = &self.header.size;
        let area = source.area;
        let has_edges = match block.chroma {
            Some(chroma) if part.plane > 0 => (chroma.has_above, chroma.has_left),
            _ => (block.has_above, block.has_left),
        };
        let around = Surroundings {
            x: part.x,
            y: part.y,
            width: part.width,
            height: part.height,
            source: Some(source.plane),
            start: (start(part.x, vector.x, shift_x), start(part.y, vector.y, shift_y)),
            plane_size: ((4 * size.columns) >> shift_x, (4 * size.rows) >> shift_y),
            source_size: (area.columns.1 as usize + 1, area.rows.1 as usize + 1),
            has_above: has_edges.0,
            has_left: has_edges.1,
            is_luma: part.plane == 0,
        };
        let bit_depth = self.sequence.info.bit_depth;
        adapt_brightness(&mut self.output.planes[part.plane], &around, known, bit_depth)
    }

    /// Predicts a part from the samples around it.
    fn predict_intra_part(&mut self, block: &Block, inter_intra: InterIntra, part: Part) {
        let size = TxSize::new(part.width.ilog2() as usize, part.height.ilog2() as usize);
        let has_edges = match block.chroma {
            Some(chroma) if part.plane > 0 => (chroma.has_above, chroma.has_left),
            _ => (block.has_above, block.has_left),
        };
        let place = (part.x / 4, part.y / 4);
        let around = self.around(part.plane, place, size, has_edges.0, has_edges.1, true);
        let method = self.plain_method(inter_intra.mode, size, part.plane == 0);
        let bit_depth = self.sequence.info.bit_depth;
        let plane = &mut self.output.planes[part.plane];
        predict::predict(
            plane,
            &around,
            method,
            bit_depth,
            &mut self.predictor,
            &mut self.prediction,
        );
    }

    /// Mixes a part with samples that were predicted in another way.
    fn blend_intra(&mut self, block: &Block, inter_intra: InterIntra, part: Part, samples: &[u16]) {
        let shifts = self.shifts(part.plane);
        if let (Some(wedge), 0) = (inter_intra.wedge, part.plane) {
            fill_wedge(&mut self.mask, block.size, wedge.angle, wedge.distance, false);
        }
        let longer_side = part.width.max(part.height);
        let plane = &mut self.output.planes[part.plane];
        for y in 0..part.height {
            let row = plane.row_mut(part.y + y, part.x..part.x + part.width);
            for (x, (sample, &intra)) in row.iter_mut().zip(&samples[y * STRIDE..]).enumerate() {
                let weight = match inter_intra.wedge {
                    Some(_) => weight_at(&self.mask[..], x, y, shifts),
                    None => intra_weight(inter_intra.mode, (x, y), longer_side),
                };
                let sum = weight * i32::from(intra) + (64 - weight) * i32::from(*sample);
                *sample = ((sum + 32) >> 6) as u16;
            }
        }
    }

    /// How many rows and columns of 8x8 samples a block has inside the frame.
    fn motion_squares(&self, (row, column): (usize, usize), size: BlockSize) -> (usize, usize) {
        let frame = &self.header.size;
        let rows = size.rows().min(frame.rows - row).div_ceil(2);
        let columns = size.columns().min(frame.columns - column).div_ceil(2);
        (rows, columns)
    }

    /// Replaces the stored motion of smaller blocks at the same place by nothing.
    pub(super) fn forget_motion(&mut self, block: &Block) {
        if self.header.inter.is_some() {
            let (rows, columns) = self.motion_squares((block.row, block.column), block.size);
            let (row, column) = (block.row / 2, block.column / 2);
            let nothing = SavedVectors::default();
            self.output.motion.fill(row..row + rows, column..column + columns, nothing);
        }
    }

    /// Stores the vectors of a block for later frames.
    fn store_motion(&mut self, motion: &BlockMotion, plan: &Plan) {
        /// Vectors only count if they are for almost all samples of a square.
        const ENOUGH: usize = 60;
        if !self.sequence.motion.temporal_vectors {
            return;
        }
        let Some(inter) = &self.header.inter else { return };
        let start = (motion.row as usize, motion.column as usize);
        let (rows, columns) = self.motion_squares(start, motion.size);
        let mut references = motion.references;
        let mut uses_refined = plan.is_refined || plan.has_luma_flow;
        if plan.is_interpolated {
            let Some(pair) = self.motion_field.pair else { return };
            references = [pair.past as i8, pair.future as i8];
            if plan.weight == 16 {
                references[1] = reference::NONE;
            }
        }
        if plan.is_between() {
            uses_refined = plan.weight == i32::from(EQUAL_WEIGHT)
                && self.sequence.motion.refines_interpolation
                && inter.has_both_sides();
        }
        let is_small = motion.size.columns() <= 2 && motion.size.rows() <= 2 && !plan.is_between();
        for i in 0..rows {
            for j in 0..columns {
                let (row, column) = (start.0 + 2 * i, start.1 + 2 * j);
                let mut vectors = if uses_refined {
                    self.refined_vectors((2 * i, 2 * j), plan, motion, is_small)
                } else if plan.is_between() {
                    self.refined[2 * i][2 * j].expected
                } else {
                    [0, 1].map(|list| match &plan.warps[list] {
                        Some(warp) => warp.vector_at(4 * column + 4, 4 * row + 4),
                        None => motion.vectors[list],
                    })
                };
                let mut is_used = [true; 2];
                if matches!(plan.blend, Blend::Wedge { .. }) {
                    let first = 8 * (i * MASK_STRIDE + j);
                    let count = |is_counted: fn(u8) -> bool| {
                        let rows = self.mask[first..].chunks(MASK_STRIDE).take(8);
                        rows.flat_map(|row| &row[..8]).filter(|&&weight| is_counted(weight)).count()
                    };
                    if count(|weight| weight > 60) >= ENOUGH {
                        is_used[1] = false;
                    } else if count(|weight| weight < 4) >= ENOUGH {
                        is_used[0] = false;
                    }
                }
                let mut saved = references;
                for list in 0..2 {
                    let vector = vectors[list];
                    let is_large = vector.y.abs() > MAX_SAVED || vector.x.abs() > MAX_SAVED;
                    if !reference::is_other(saved[list]) || is_large || !is_used[list] {
                        saved[list] = reference::NONE;
                    }
                }
                match saved {
                    [reference::NONE, reference::NONE] => vectors = Default::default(),
                    [_, reference::NONE] => (saved[1], vectors[1]) = (saved[0], vectors[0]),
                    [reference::NONE, _] => (saved[0], vectors[0]) = (saved[1], vectors[1]),
                    [first, second] => {
                        let first_distance = -self.frames_since(inter, first);
                        let second_distance = -self.frames_since(inter, second);
                        let orders = [first, second].map(|i| inter.references[i as usize].order);
                        let is_same_side = first_distance.signum() * second_distance.signum() > 0;
                        let is_swapped = if is_same_side {
                            distance(orders[0], orders[1]) < 0
                        } else {
                            first_distance > 0 && second_distance < 0
                        };
                        if is_swapped {
                            saved.swap(0, 1);
                            vectors.swap(0, 1);
                        }
                    }
                }
                self.output.motion[(start.0 / 2 + i, start.1 / 2 + j)] =
                    SavedVectors::new(saved, vectors);
            }
        }
    }

    /// The vectors of a square of 8x8 samples after they were refined, in eighths of a sample.
    fn refined_vectors(
        &self,
        (row, column): (usize, usize),
        plan: &Plan,
        motion: &BlockMotion,
        is_small: bool,
    ) -> [Vector; 2] {
        let round = |value: i32, bits: u32| crate::warp::round(i64::from(value), bits) as i32;
        let refined = &self.refined[row][column];
        let is_changed = plan.is_refined || plan.is_between();
        let vectors = if is_changed { refined.vectors } else { motion.vectors };
        if !plan.has_luma_flow {
            return vectors;
        }
        let changed = |list: usize| {
            let change = if is_small {
                let squares = [(0, 0), (0, 1), (1, 0), (1, 1)];
                let changes = squares.map(|(i, j)| self.refined[i][j].changes[list]);
                let sum = changes.into_iter().fold(Vector::default(), |sum, change| sum + change);
                sum.map(|value| round(value, 3))
            } else {
                refined.changes[list].map(|value| round(value, 1))
            };
            vectors[list] + change
        };
        [changed(0), changed(1)]
    }
}
