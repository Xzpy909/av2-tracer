//! Finds the best way to encode a superblock without any loss.
//!
//! What a decoder has around a block is the same as in the source, so it is known before anything
//! is encoded. And all transforms have 4x4 samples. So each square of that size is predicted in all
//! ways only once, and a block costs as much as its squares together.

use super::blocks::{corners, Node, UNITS};
use super::chroma::{find_factors, ModeBits as ChromaBits};
use super::costs::{CountCosts, LUMA_MODES, TOO_MUCH};
use super::directions::{Directions, FIRST_DIRECTION};
use super::levels::bits_of_square;
use super::{try_block, Search};
use crate::block::{BlockSize, Mode, TxSize};
use crate::encode::plan::Modes;
use crate::encode::symbol::bits_of;
use crate::encode::transform::transform_lossless;
use crate::predict::{Around, Method};
use crate::tile::{
    choose_chroma_mode, places_of_joint_modes, split_joint_mode, Accumulate, Block, ChromaBlock,
    ChromaFromLuma, Part, Tile, Tree,
};

/// The ways to predict a square: all joint modes, and those where each sample follows from the one
/// above it or on its left.
const WAYS: usize = 64;
const DOWN: usize = LUMA_MODES;
const RIGHT: usize = LUMA_MODES + 1;

/// The joint modes for the directions down and to the right.
const JOINT_DOWN: u8 = 22;
const JOINT_RIGHT: u8 = 50;

/// What the differences in the squares of a superblock cost.
#[derive(Default)]
pub struct Squares {
    luma: Vec<[f32; WAYS]>,
    /// Those of both color planes together.
    chroma: Vec<[f32; WAYS]>,
    /// The best predictions from luma, with all their bits.
    from_luma: Vec<(f32, ChromaFromLuma)>,
    /// How to predict each possible block, by its number.
    modes: Vec<Modes>,
}

/// A square of 4x4 samples in one of the planes.
struct Square {
    plane: usize,
    block: Block,
    around: Around,
}

impl Square {
    /// The differences between the source and what the last method has predicted.
    fn differences(&self, tile: &Tile<Search>) -> [i32; 16] {
        let source = &tile.symbols.source[self.plane];
        let mut differences = [0; 16];
        for (y, row) in differences.chunks_exact_mut(4).enumerate() {
            let source = source.row(self.around.y + y, self.around.x..self.around.x + 4);
            let predicted = &tile.prediction[64 * y..][..4];
            for i in 0..4 {
                row[i] = i32::from(source[i]) - i32::from(predicted[i]);
            }
        }
        differences
    }

    /// The same for what is in the output now. Puts the source there again.
    fn take_differences(&self, tile: &mut Tile<Search>) -> [i32; 16] {
        let source = &tile.symbols.source[self.plane];
        let mut differences = [0; 16];
        for (y, row) in differences.chunks_exact_mut(4).enumerate() {
            let columns = self.around.x..self.around.x + 4;
            let source = source.row(self.around.y + y, columns.clone());
            let output = tile.output.planes[self.plane].row_mut(self.around.y + y, columns);
            for i in 0..4 {
                row[i] = i32::from(source[i]) - i32::from(output[i]);
                output[i] = source[i];
            }
        }
        differences
    }
}

/// The bits for the coefficients of a square.
struct SquareCosts {
    counts: CountCosts,
    /// Without and with any coefficients
    zero_bits: [f32; 2],
}

impl SquareCosts {
    fn new(tile: &Tile<Search>, plane: usize) -> Self {
        let cdfs = &tile.cdfs.coeffs;
        // Most often there are coefficients all around if there are some, and else there are none.
        let [without, with] = match plane {
            0 => [&cdfs.txb_skip[0][0][1], &cdfs.txb_skip[0][0][5]],
            1 => [&cdfs.txb_skip[0][0][6], &cdfs.txb_skip[0][0][8]],
            _ => [&cdfs.v_txb_skip[0], &cdfs.v_txb_skip[8]],
        };
        SquareCosts {
            counts: tile.symbols.costs().0.for_counts(plane > 0, TxSize::T4X4),
            zero_bits: [bits_of(without, 1), bits_of(with, 0)],
        }
    }

    fn of(&self, tile: &Tile<Search>, plane: usize, differences: &[i32; 16]) -> f32 {
        let values = transform_lossless(differences);
        bits_of_square(&values, plane, &tile.symbols.costs().0, &self.counts, self.zero_bits)
    }
}

/// Turns differences into those that decoders add up in a direction.
pub fn undo_sums(differences: &mut [i32; 16], accumulate: Accumulate) {
    let (step, limit) = match accumulate {
        Accumulate::No => return,
        Accumulate::Vertical => (4, 0),
        Accumulate::Horizontal => (1, 3),
    };
    for i in (step..16).rev().filter(|i| i & limit != 0 || limit == 0) {
        differences[i] -= differences[i - step];
    }
}

impl Squares {
    /// Predicts all squares of a superblock. The output has to be the same as the source there.
    pub fn measure(&mut self, tile: &mut Tile<Search>, root: &Part, directions: &Directions) {
        let count = tile.symbols.effort.directions;
        for costs in [&mut self.luma, &mut self.chroma] {
            costs.clear();
            costs.resize(UNITS * UNITS, [0.0; WAYS]);
        }
        self.from_luma.clear();
        self.from_luma.resize(UNITS * UNITS, (TOO_MUCH, ChromaFromLuma::Derived));
        for plane in 0..tile.layout.planes() {
            let costs = SquareCosts::new(tile, plane);
            let (shift_x, shift_y) = tile.shifts(plane);
            for row in 0..UNITS >> shift_y {
                for column in 0..UNITS >> shift_x {
                    let Some(square) = find_square(tile, root, plane, (row, column)) else {
                        continue;
                    };
                    let list = if plane == 0 { &mut self.luma } else { &mut self.chroma };
                    let mut is_measured = [false; LUMA_MODES];
                    is_measured[..FIRST_DIRECTION].fill(true);
                    is_measured[usize::from(JOINT_DOWN)] = true;
                    is_measured[usize::from(JOINT_RIGHT)] = true;
                    let (y, x) = (row << shift_y, column << shift_x);
                    directions.choose(
                        (y..y + (1 << shift_y), x..x + (1 << shift_x)),
                        count,
                        &mut is_measured,
                    );
                    measure_square(
                        tile,
                        &square,
                        &costs,
                        &is_measured,
                        &mut list[row * UNITS + column],
                    );
                }
            }
        }
        if tile.layout.planes() == 1 || !tile.sequence.intra.chroma_from_luma {
            return;
        }
        let costs = [1, 2].map(|plane| SquareCosts::new(tile, plane));
        let (shift_x, shift_y) = tile.shifts(1);
        for row in 0..UNITS >> shift_y {
            for column in 0..UNITS >> shift_x {
                let squares = [1, 2].map(|plane| find_square(tile, root, plane, (row, column)));
                let [Some(u), Some(v)] = squares else { continue };
                self.from_luma[row * UNITS + column] = predict_from_luma(tile, &[u, v], &costs);
            }
        }
    }

    /// Finds the best modes for a block from the costs of its squares. The modes around it are
    /// known. Gives the cost.
    pub fn choose(
        &mut self,
        tile: &Tile<Search>,
        block: &Block,
        (number, node): (usize, &Node),
        around: [usize; 2],
    ) -> f32 {
        let cdfs = &tile.cdfs.modes;
        let bits_of_flag = |cdf: &[u16; 3]| [bits_of(cdf, 0), bits_of(cdf, 1)];
        let context = around.iter().filter(|&&mode| mode >= FIRST_DIRECTION).count();
        let sums = add_up(&self.luma, node, (0, 0));
        let places = places_of_joint_modes(node.size, around);
        let mode_bits = &tile.symbols.costs().1.luma[context];
        let is_simple = bits_of_flag(&cdfs.use_dpcm_y);
        let mut best = (TOO_MUCH, 0);
        for (mode, (&sum, &place)) in sums.iter().zip(&places).enumerate() {
            let cost = sum + mode_bits[usize::from(place)];
            if cost < best.0 {
                best = (cost, mode);
            }
        }
        best.0 += is_simple[0];
        for (i, bits) in bits_of_flag(&cdfs.dpcm_mode_y).into_iter().enumerate() {
            let cost = sums[DOWN + i] + is_simple[1] + bits;
            if cost < best.0 {
                best = (cost, DOWN + i);
            }
        }
        let (mut cost, way) = best;
        let (joint_mode, accumulate) = match way {
            DOWN => (JOINT_DOWN, Accumulate::Vertical),
            RIGHT => (JOINT_RIGHT, Accumulate::Horizontal),
            _ => (way as u8, Accumulate::No),
        };
        let mut modes = Modes { joint_mode, accumulate, tx_partition: 1, ..Modes::default() };
        if let Some(chroma) = &block.chroma {
            cost += self.choose_chroma(tile, (block, chroma), node, &mut modes);
        }
        if self.modes.len() <= number {
            self.modes.resize(number + 1, modes);
        }
        self.modes[number] = modes;
        cost
    }

    /// Finds the best modes for the color planes of a block. Gives their cost.
    fn choose_chroma(
        &self,
        tile: &Tile<Search>,
        (block, chroma): (&Block, &ChromaBlock),
        node: &Node,
        modes: &mut Modes,
    ) -> f32 {
        let cdfs = &tile.cdfs.modes;
        let bits_of_flag = |cdf: &[u16; 3]| [bits_of(cdf, 0), bits_of(cdf, 1)];
        let sums = add_up(&self.chroma, node, tile.layout.shifts());
        let luma = split_joint_mode(modes.joint_mode.into());
        let bits = ChromaBits::new(tile, block, chroma, luma.0);
        let is_simple = bits_of_flag(&cdfs.use_dpcm_uv);
        let mut best = (TOO_MUCH, Modes::default());
        for index in 0..13 {
            let chroma_mode = choose_chroma_mode(luma.0, index);
            let delta = if chroma_mode == luma.0 { luma.1 } else { 0 };
            let choice = Modes { chroma_mode, ..*modes };
            let cost = sums[joint_mode(chroma_mode, delta)] + bits.of(luma.0, &choice);
            if cost < best.0 {
                best = (cost, choice);
            }
        }
        let can_scale = tile.can_predict_from_luma(block, chroma).0;
        if can_scale {
            let (x, y) = tile.layout.shifts();
            let (cost, from_luma) = self.from_luma[(node.row >> y) * UNITS + (node.column >> x)];
            let choice = Modes { from_luma: Some(from_luma), ..*modes };
            let cost = cost + bits.of(luma.0, &choice);
            if cost < best.0 {
                best = (cost, choice);
            }
        }
        best.0 += is_simple[0];
        let ways =
            [(Mode::Vertical, Accumulate::Vertical), (Mode::Horizontal, Accumulate::Horizontal)];
        for (i, (chroma_mode, accumulate_chroma)) in ways.into_iter().enumerate() {
            let cost = sums[DOWN + i] + is_simple[1] + bits_of_flag(&cdfs.dpcm_mode_uv)[i];
            // If luma has the same direction, but not exactly, then so has chroma.
            if cost < best.0 && (chroma_mode != luma.0 || luma.1 == 0) {
                best = (cost, Modes { chroma_mode, accumulate_chroma, ..*modes });
            }
        }
        *modes = best.1;
        best.0
    }

    /// The modes that were chosen for a block.
    pub fn modes(&self, number: usize) -> Modes {
        self.modes[number]
    }
}

/// The joint mode that consists of a mode and the change of its angle.
fn joint_mode(mode: Mode, delta: i8) -> usize {
    (0..LUMA_MODES).find(|&joint| split_joint_mode(joint) == (mode, delta)).unwrap_or(0)
}

/// Adds up the costs of the squares in a block. The size of the plane is that of luma, divided by
/// powers of two.
fn add_up(costs: &[[f32; WAYS]], node: &Node, (shift_x, shift_y): (usize, usize)) -> [f32; WAYS] {
    let mut sums = [0.0; WAYS];
    let rows = node.row >> shift_y..(node.row + node.size.rows()) >> shift_y;
    let columns = node.column >> shift_x..(node.column + node.size.columns()) >> shift_x;
    for row in rows {
        for costs in &costs[row * UNITS..][columns.clone()] {
            for i in 0..WAYS {
                sums[i] += costs[i];
            }
        }
    }
    sums
}

/// Finds out about a square, if it is inside the frame.
fn find_square(
    tile: &Tile<Search>,
    root: &Part,
    plane: usize,
    (row, column): (usize, usize),
) -> Option<Square> {
    let (shift_x, shift_y) = tile.shifts(plane);
    // The place and size in units of four luma samples
    let (row, column) = (row << shift_y, column << shift_x);
    let size = match (shift_x, shift_y) {
        (0, _) => BlockSize::B4X4,
        (_, 0) => BlockSize::B8X4,
        _ => BlockSize::B8X8,
    };
    let place = (root.row + row, root.column + column);
    let part = Part::for_draft(place, size);
    if !tile.is_visible(&part) {
        return None;
    }
    let tree = if plane > 0 { Tree::Chroma } else { Tree::Luma };
    let mut block = tile.new_block(&part, tree);
    block.lossless = true;
    let (top_right, bottom_left) = corners(row, column, (size.rows(), size.columns()));
    let frame = &tile.header.size;
    let around = Around {
        x: (4 * place.1) >> shift_x,
        y: (4 * place.0) >> shift_y,
        width: 4,
        height: 4,
        has_above: block.has_above,
        has_left: block.has_left,
        top_right: (4 * top_right) >> shift_x,
        bottom_left: (4 * bottom_left) >> shift_y,
        plane_size: ((4 * frame.columns) >> shift_x, (4 * frame.rows) >> shift_y),
        line: 0,
        line_above: 0,
    };
    Some(Square { plane, block, around })
}

/// Adds the costs of all ways to predict a square, but those from luma.
fn measure_square(
    tile: &mut Tile<Search>,
    square: &Square,
    costs: &SquareCosts,
    is_measured: &[bool; LUMA_MODES],
    output: &mut [f32; WAYS],
) {
    let plane = square.plane;
    let bit_depth = tile.sequence.info.bit_depth;
    let mut block = square.block;
    let method = Method::Dc { skip_samples: false, blend: false };
    tile.predictor.collect(&tile.output.planes[plane], &square.around, method, bit_depth);
    let mut highest: f32 = 0.0;
    for way in (0..LUMA_MODES).filter(|&way| is_measured[way]) {
        let (mode, delta) = split_joint_mode(way);
        let method = match &block.chroma {
            Some(chroma) if plane > 0 => {
                let chroma = *chroma;
                (block.chroma_mode, block.chroma_angle_delta) = (mode, delta);
                tile.chroma_method(&block, &chroma, TxSize::T4X4)
            }
            _ => {
                (block.info.mode, block.info.angle_delta) = (mode, delta);
                tile.luma_method(&block, TxSize::T4X4)
            }
        };
        tile.predictor.predict(&tile.output.planes[plane], method, &mut tile.prediction);
        let differences = square.differences(tile);
        let cost = costs.of(tile, plane, &differences);
        highest = highest.max(cost);
        output[way] += cost;
        let ways = [
            (JOINT_DOWN, DOWN, Accumulate::Vertical),
            (JOINT_RIGHT, RIGHT, Accumulate::Horizontal),
        ];
        for (joint_mode, other, accumulate) in ways {
            if way == usize::from(joint_mode) {
                let mut differences = differences;
                undo_sums(&mut differences, accumulate);
                output[other] += costs.of(tile, plane, &differences);
            }
        }
    }
    for way in (0..LUMA_MODES).filter(|&way| !is_measured[way]) {
        output[way] += highest;
    }
}

/// Finds the best way to predict the color of a square from luma. Gives the cost without the bits
/// of the mode.
fn predict_from_luma(
    tile: &mut Tile<Search>,
    squares: &[Square; 2],
    costs: &[SquareCosts; 2],
) -> (f32, ChromaFromLuma) {
    let Some(chroma) = squares[0].block.chroma else { return (TOO_MUCH, ChromaFromLuma::Derived) };
    let cost_of = |tile: &mut Tile<Search>, i: usize, from_luma: ChromaFromLuma| {
        let square = &squares[i];
        let mut block = square.block;
        block.from_luma = Some(from_luma);
        tile.predict_chroma_from(&block, &chroma, square.plane, &square.around, TxSize::T4X4);
        let differences = square.take_differences(tile);
        costs[i].of(tile, square.plane, &differences)
    };
    let mut best = (TOO_MUCH, ChromaFromLuma::Derived);
    let factors = find_factors(tile, &squares[0].block, &squares[0].around).unwrap_or_default();
    let factors = [0, 1].map(|i| {
        let mut best = (TOO_MUCH, 0);
        for factor in (factors[i] - 1).max(-8)..=(factors[i] + 1).min(8) {
            let mut factors = [0; 2];
            factors[i] = factor;
            let cost = cost_of(tile, i, ChromaFromLuma::Scaled(factors));
            if cost < best.0 {
                best = (cost, factor);
            }
        }
        best
    });
    if factors.iter().any(|&(_, factor)| factor != 0) {
        best = (
            factors[0].0 + factors[1].0,
            ChromaFromLuma::Scaled(factors.map(|(_, factor)| factor)),
        );
    }
    let others = [ChromaFromLuma::Derived].into_iter().chain((0..3).map(ChromaFromLuma::Filtered));
    let can_filter = tile.sequence.intra.cross_component;
    for from_luma in others.take(if can_filter { 4 } else { 1 }) {
        let cost = cost_of(tile, 0, from_luma) + cost_of(tile, 1, from_luma);
        if cost < best.0 {
            best = (cost, from_luma);
        }
    }
    best
}

/// Encodes a block with the modes that were chosen for it. Gives its cost.
pub fn encode_block(tile: &mut Tile<Search>, block: &Block) -> f32 {
    let modes = tile.symbols.draft.lossless_modes(block);
    try_block(tile, block, modes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_can_be_undone() {
        let start: [i32; 16] = std::array::from_fn(|i| (i * i * 7 % 23) as i32 - 10);
        for (accumulate, step) in [(Accumulate::Vertical, 4), (Accumulate::Horizontal, 1)] {
            let mut values = start;
            undo_sums(&mut values, accumulate);
            for i in step..16 {
                if step == 4 || i % 4 > 0 {
                    values[i] += values[i - step];
                }
            }
            assert_eq!(values, start);
        }
    }
}
