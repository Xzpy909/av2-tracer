//! Finds the best way to encode a superblock without any loss.
//!
//! What a decoder has around a block is the same as in the source, so it is known before anything
//! is encoded. And all transforms have 4x4 samples. So each square of that size is predicted in all
//! ways only once, and a block costs as much as its squares together.
//!
//! Screenshots and drawings can also do without a transform. Then the differences are written as they
//! are, which is good for sharp edges. Many of their blocks have few colors, or are the same as others
//! before them.

use super::blocks::{corners, Node, UNITS};
use super::chroma::{find_factors, ModeBits as ChromaBits};
use super::comparison::Comparison;
use super::costs::{CountCosts, LUMA_MODES, TOO_MUCH};
use super::directions::{Directions, FIRST_DIRECTION};
use super::levels::bits_of_square;
use super::{copies, palettes, samples, try_block, Search};
use crate::block::{BlockSize, Mode, TxSize, TxType};
use crate::encode::copies::Offset;
use crate::encode::plan::Modes;
use crate::encode::symbol::bits_of;
use crate::encode::transform::transform_lossless;
use crate::predict::{Around, Method};
use crate::tables::sizes::SIZE_GROUPS;
use crate::tile::{
    choose_chroma_mode, places_of_joint_modes, split_joint_mode, Accumulate, Block, ChromaFromLuma,
    Part, Tile, Tree, SKIP_CODING_CONTEXTS,
};

/// The ways to predict a square: all joint modes, and those where each sample follows from the one
/// above it or on its left.
const WAYS: usize = 64;
const DOWN: usize = LUMA_MODES;
const RIGHT: usize = LUMA_MODES + 1;

/// The joint modes for the directions down and to the right.
const JOINT_DOWN: u8 = 22;
const JOINT_RIGHT: u8 = 50;

/// Down and to the right: the ways where each sample follows from the one before it.
const STEPS: [(u8, Mode, Accumulate); 2] = [
    (JOINT_DOWN, Mode::Vertical, Accumulate::Vertical),
    (JOINT_RIGHT, Mode::Horizontal, Accumulate::Horizontal),
];

/// What the differences in the squares of a superblock cost.
#[derive(Default)]
pub struct Squares {
    luma: Vec<[f32; WAYS]>,
    /// Those of both color planes together.
    chroma: Vec<[f32; WAYS]>,
    /// The best predictions from luma, with all their bits.
    from_luma: Vec<(f32, ChromaFromLuma)>,
    /// The same without transforms. For luma, these are only the ways where each sample follows from
    /// the one before it, and how many differences are not zero.
    plain_luma: Vec<[(f32, usize); 2]>,
    plain_chroma: Vec<[f32; WAYS]>,
    /// How to predict each possible block, by its number: with transforms, and without them.
    choices: Vec<[Choice; 2]>,
}

/// A way to encode a block, and what it costs.
#[derive(Clone, Copy, Default)]
pub struct Choice {
    pub cost: f32,
    pub modes: Modes,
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
            counts: tile.symbols.costs().0.for_counts(if plane > 0 { 2 } else { 0 }, TxSize::T4X4),
            zero_bits: [bits_of(without, 1), bits_of(with, 0)],
        }
    }

    fn of(&self, tile: &Tile<Search>, plane: usize, differences: &[i32; 16]) -> f32 {
        self.of_plain(tile, plane, &transform_lossless(differences))
    }

    /// The same without a transform.
    fn of_plain(&self, tile: &Tile<Search>, plane: usize, values: &[i32; 16]) -> f32 {
        bits_of_square(values, plane, &tile.symbols.costs().0, &self.counts, self.zero_bits)
    }
}

/// Turns differences into those that decoders add up in a direction. There are `width` of them in
/// each row.
pub fn undo_sums(differences: &mut [i32], width: usize, accumulate: Accumulate) {
    let step = match accumulate {
        Accumulate::No => return,
        Accumulate::Vertical => width,
        Accumulate::Horizontal => 1,
    };
    for i in (step..differences.len()).rev().filter(|i| step > 1 || i % width != 0) {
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
        let can_be_plain = tile.sequence.transform.skip_coding;
        self.plain_chroma.clear();
        self.plain_chroma.resize(UNITS * UNITS, [0.0; WAYS]);
        if can_be_plain {
            self.measure_steps(tile, root);
        }
        for plane in 0..tile.layout.planes() {
            let costs = SquareCosts::new(tile, plane);
            let (shift_x, shift_y) = tile.shifts(plane);
            for row in 0..UNITS >> shift_y {
                for column in 0..UNITS >> shift_x {
                    let Some(square) = find_square(tile, root, plane, (row, column)) else {
                        continue;
                    };
                    let place = row * UNITS + column;
                    let (output, plain) = match plane {
                        0 => (&mut self.luma[place], None),
                        _ => (&mut self.chroma[place], Some(&mut self.plain_chroma[place])),
                    };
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
                        output,
                        plain.filter(|_| can_be_plain),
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

    /// Measures what luma samples cost without a transform, if each one follows from the one above it
    /// or on its left.
    fn measure_steps(&mut self, tile: &Tile<Search>, root: &Part) {
        const SIDE: usize = 4 * UNITS;
        self.plain_luma.clear();
        self.plain_luma.resize(UNITS * UNITS, [(0.0, 0); 2]);
        let source = &tile.symbols.source[0];
        let costs = &tile.symbols.costs().0.samples;
        let (first_y, first_x) = (4 * root.row, 4 * root.column);
        let columns = first_x..first_x + SIDE;
        // The differences in the last line, after a zero
        let mut last = [[0; SIDE + 1]; 2];
        for y in 0..SIDE {
            let line = source.row(first_y + y, columns.clone());
            let above = source.row((first_y + y).saturating_sub(1), columns.clone());
            let mut left = source[(first_y + y, first_x.saturating_sub(1))];
            let mut levels = [[0; SIDE + 1]; 2];
            for x in 0..SIDE {
                levels[0][x + 1] = line[x].abs_diff(above[x]);
                levels[1][x + 1] = line[x].abs_diff(left);
                left = line[x];
            }
            for (way, levels) in levels.iter().enumerate() {
                for x in 0..SIDE {
                    let level = levels[x + 1];
                    let sum = &mut self.plain_luma[y / 4 * UNITS + x / 4][way];
                    sum.0 += costs.of_level(level, [last[way][x + 1], levels[x]]);
                    sum.1 += usize::from(level > 0);
                }
            }
            last = levels;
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
        cost += self.choose_chroma(tile, block, node, &mut modes);
        let usual = Choice { cost: cost + bits_of_plain(tile, node.size)[0], modes };
        let plain = self.choose_plain(tile, block, node);
        if self.choices.len() <= number {
            self.choices.resize(number + 1, Default::default());
        }
        self.choices[number] = [usual, plain];
        usual.cost.min(plain.cost)
    }

    /// The same without a transform.
    fn choose_plain(&self, tile: &Tile<Search>, block: &Block, node: &Node) -> Choice {
        if !can_be_plain(tile, node.size) {
            return Choice { cost: TOO_MUCH, modes: Modes::default() };
        }
        let mut sums = [(0.0, 0); 2];
        for row in node.row..node.row + node.size.rows() {
            for squares in &self.plain_luma[row * UNITS + node.column..][..node.size.columns()] {
                for (sum, square) in sums.iter_mut().zip(squares) {
                    *sum = (sum.0 + square.0, sum.1 + square.1);
                }
            }
        }
        let cdfs = &tile.cdfs.modes;
        let bits = SampleBits::new(tile, node.size, false);
        let costs = sums.map(|(sum, count)| match count {
            0 => bits.nothing,
            _ => bits.something + bits.counts.get(node.size.width() * node.size.height()) + sum,
        });
        let costs = [0, 1].map(|way| costs[way] + bits_of(&cdfs.dpcm_mode_y, way));
        let way = usize::from(costs[1] < costs[0]);
        let (joint_mode, _, accumulate) = STEPS[way];
        let mut modes = Modes { joint_mode, accumulate, skip_coding: true, ..Modes::default() };
        let cost = costs[way]
            + bits_of(&cdfs.use_dpcm_y, 1)
            + bits_of_plain(tile, node.size)[1]
            + self.choose_chroma(tile, block, node, &mut modes);
        Choice { cost, modes }
    }

    /// Finds the best modes for the color planes of a block, if it has them. The other modes are
    /// already there. Gives the cost.
    pub fn choose_chroma(
        &self,
        tile: &Tile<Search>,
        block: &Block,
        node: &Node,
        modes: &mut Modes,
    ) -> f32 {
        let Some(chroma) = &block.chroma else { return 0.0 };
        let cdfs = &tile.cdfs.modes;
        let bits_of_flag = |cdf: &[u16; 3]| [bits_of(cdf, 0), bits_of(cdf, 1)];
        let is_plain = modes.skip_coding;
        let squares = if is_plain { &self.plain_chroma } else { &self.chroma };
        let sums = add_up(squares, node, tile.layout.shifts());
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
        let can_scale = tile.can_predict_from_luma(block, chroma).0 && !is_plain;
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
        for (i, (_, chroma_mode, accumulate_chroma)) in STEPS.into_iter().enumerate() {
            let cost = sums[DOWN + i] + is_simple[1] + bits_of_flag(&cdfs.dpcm_mode_uv)[i];
            // If luma has the same direction, but not exactly, then so has chroma.
            if cost < best.0 && (chroma_mode != luma.0 || luma.1 == 0) {
                best = (cost, Modes { chroma_mode, accumulate_chroma, ..*modes });
            }
        }
        *modes = best.1;
        best.0
    }

    /// The best ways to encode a block: with transforms, and without them.
    pub fn choices(&self, number: usize) -> [Choice; 2] {
        self.choices[number]
    }
}

/// Whether the differences of a block that is not copied can be written without a transform.
fn can_be_plain(tile: &Tile<Search>, size: BlockSize) -> bool {
    tile.sequence.transform.skip_coding && size.width() <= 32 && size.height() <= 32
}

/// The bits for whether there is a transform, first for yes and then for no. With one, luma has
/// squares of 4x4 samples, and else this is for the whole block at once.
fn bits_of_plain(tile: &Tile<Search>, size: BlockSize) -> [f32; 2] {
    if !can_be_plain(tile, size) {
        return [0.0, TOO_MUCH];
    }
    let cdfs = &tile.cdfs.modes;
    let context = usize::from(SKIP_CODING_CONTEXTS[size.index()]);
    let whole = match size.index() {
        0 => 0.0,
        _ => bits_of(&cdfs.lossless_tx_size[usize::from(SIZE_GROUPS[size.index()])][0], 1),
    };
    // Most often, the blocks around are of the same kind.
    [bits_of(&cdfs.fsc_mode[0][context], 0), bits_of(&cdfs.fsc_mode[2][context], 1) + whole]
}

/// The bits for luma samples that are written without a transform, as if there was one with some size.
struct SampleBits {
    size: TxSize,
    size_context: usize,
    /// If there are no differences, or some
    nothing: f32,
    something: f32,
    counts: CountCosts,
}

impl SampleBits {
    fn new(tile: &Tile<Search>, size: BlockSize, is_copy: bool) -> Self {
        let transform = size.largest_transform();
        let size = transform.coded();
        let size_context = (size.inner_square() + size.outer_square() + 1) >> 1;
        let context = match (is_copy, size == transform) {
            (true, true) => 0,
            (true, false) => 2,
            _ => 9,
        };
        let zero = &tile.cdfs.coeffs.txb_skip[1][size_context][context];
        SampleBits {
            size,
            size_context,
            nothing: bits_of(zero, 1),
            something: bits_of(zero, 0),
            counts: tile.symbols.costs().0.for_counts(usize::from(is_copy), size),
        }
    }

    /// The bits for the differences in `shrunk`.
    fn of(&self, search: &mut Search) -> f32 {
        let values = &search.shrunk[..self.size.width() * self.size.height()];
        if values.iter().all(|&value| value == 0.0) {
            return self.nothing;
        }
        let costs = &search.costs.as_ref().expect("the costs are known").0;
        let &SampleBits { size, size_context, .. } = self;
        let task = samples::Task { values, size, size_context, weight: 0.0 };
        self.something + search.samples.take(&task, &costs.samples, &self.counts).cost
    }
}

/// The differences between a block and its prediction, by row and column.
pub type Differences = [[i16; 4 * UNITS]; 4 * UNITS];

/// Computes how many bits the differences of a block in a plane take without a transform.
pub fn cost_of_differences(
    tile: &mut Tile<Search>,
    plane: usize,
    size: BlockSize,
    is_copy: bool,
    differences: &Differences,
) -> f32 {
    let (width, height) = (size.width(), size.height());
    if plane > 0 {
        let costs = SquareCosts::new(tile, plane);
        let places =
            (0..height).step_by(4).flat_map(|y| (0..width).step_by(4).map(move |x| (y, x)));
        let bits = places.map(|(y, x)| {
            let values = std::array::from_fn(|i| differences[y + i / 4][x + i % 4].into());
            costs.of_plain(tile, plane, &values)
        });
        return bits.sum();
    }
    let bits = SampleBits::new(tile, size, is_copy);
    let (step_x, step_y) = (bits.size.width(), bits.size.height());
    let mut sum = 0.0;
    for (y, x) in
        (0..height).step_by(step_y).flat_map(|y| (0..width).step_by(step_x).map(move |x| (y, x)))
    {
        let values = tile.symbols.shrunk.chunks_exact_mut(step_x).take(step_y);
        for (values, line) in values.zip(&differences[y..]) {
            for (value, &difference) in values.iter_mut().zip(&line[x..]) {
                *value = f32::from(difference);
            }
        }
        sum += bits.of(&mut tile.symbols);
    }
    sum
}

/// Whether a square of a copied block is better off with a transform. The differences are in
/// `whole`.
pub fn choose_type(tile: &mut Tile<Search>) -> TxType {
    if !tile.sequence.transform.skip_coding {
        return TxType::DctDct;
    }
    let cdf = &tile.cdfs.modes.lossless_inter_tx_type;
    let bits = [bits_of(cdf, 0), bits_of(cdf, 1)];
    let plain = SampleBits::new(tile, BlockSize::B4X4, true);
    let search = &mut tile.symbols;
    search.shrunk[..16].copy_from_slice(&search.whole[..16]);
    let plain = plain.of(search);
    let differences = std::array::from_fn(|i| search.whole[i] as i32);
    let usual = SquareCosts::new(tile, 0).of(tile, 0, &differences);
    if plain + bits[1] < usual + bits[0] {
        TxType::Identity
    } else {
        TxType::DctDct
    }
}

/// What a sample costs that is not the same as in the place that a block is copied from.
pub const COST_OF_DIFFERENCE: f32 = 6.0;

/// Finds the best place to copy a block from, and what that costs. The places come with the bits to
/// say where they are.
pub fn estimate_copy(
    tile: &mut Tile<Search>,
    place: (usize, usize),
    size: BlockSize,
    planes: usize,
    places: impl Iterator<Item = (Offset, f32)>,
) -> Option<(f32, Offset)> {
    let (y, x) = (4 * place.0, 4 * place.1);
    let (width, height) = (size.width(), size.height());
    let mut best: Option<(f32, f32, Offset)> = None;
    let mut line = [0; 4 * UNITS];
    let line = &mut line[..width];
    for (offset, bits) in places {
        let limit = best.map_or(TOO_MUCH, |best| best.0);
        let mut cost = bits;
        for (plane, i) in (0..planes).flat_map(|plane| (0..height).map(move |i| (plane, i))) {
            copies::load(tile, plane, (y + i, x), offset, line);
            let own = tile.symbols.source[plane].row(y + i, x..x + width);
            let count = own.iter().zip(&*line).filter(|(a, b)| a != b).count();
            cost += COST_OF_DIFFERENCE * count as f32;
            if cost >= limit {
                break;
            }
        }
        if cost < limit {
            best = Some((cost, bits, offset));
        }
    }
    let (cost, bits, offset) = best?;
    if cost == bits {
        return Some((bits, offset));
    }
    let mut sum = bits;
    let mut differences = [[0; 4 * UNITS]; 4 * UNITS];
    for plane in 0..planes {
        for (i, differences) in differences.iter_mut().enumerate().take(height) {
            copies::load(tile, plane, (y + i, x), offset, line);
            let own = tile.symbols.source[plane].row(y + i, x..x + width);
            for ((difference, &own), &other) in differences.iter_mut().zip(own).zip(&*line) {
                *difference = own as i16 - other as i16;
            }
        }
        sum += cost_of_differences(tile, plane, size, true, &differences);
    }
    Some((sum, offset))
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
    mut plain: Option<&mut [f32; WAYS]>,
) {
    let plane = square.plane;
    let bit_depth = tile.sequence.info.bit_depth;
    let mut block = square.block;
    let method = Method::Dc { skip_samples: false, blend: false };
    tile.predictor.collect(&tile.output.planes[plane], &square.around, method, bit_depth);
    let mut highest = [0.0f32; 2];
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
        let mut add = |way: usize, differences: &[i32; 16]| {
            let cost = costs.of(tile, plane, differences);
            output[way] += cost;
            highest[0] = highest[0].max(cost);
            if let Some(plain) = &mut plain {
                let cost = costs.of_plain(tile, plane, differences);
                plain[way] += cost;
                highest[1] = highest[1].max(cost);
            }
        };
        add(way, &differences);
        for (i, (joint_mode, _, accumulate)) in STEPS.into_iter().enumerate() {
            if way == usize::from(joint_mode) {
                let mut differences = differences;
                undo_sums(&mut differences, 4, accumulate);
                add(DOWN + i, &differences);
            }
        }
    }
    for way in (0..LUMA_MODES).filter(|&way| !is_measured[way]) {
        output[way] += highest[0];
        if let Some(plain) = &mut plain {
            plain[way] += highest[1];
        }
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

/// If the estimate for a way to encode a block is so many bits higher than that for another one, it
/// is not tried.
const MAX_SLACK: f32 = 20.0;

/// Finds the best way to encode a block, and gives its cost.
pub fn search_block(tile: &mut Tile<Search>, block: &Block, limit: f32) -> f32 {
    let (number, found) = tile.symbols.draft.lossless(block);
    let (copy, palette) = (found.copy, found.palette);
    let choices = tile.symbols.draft.squares.choices(number);
    let estimates = [choices[0].cost, choices[1].cost]
        .into_iter()
        .chain(copy.map(|copy| copy.0))
        .chain(palette.map(|palette| palette.0));
    let highest = MAX_SLACK + estimates.fold(TOO_MUCH, f32::min);
    let mut comparison = Comparison::new(tile, block.area(), limit);
    let mut attempt = |tile: &mut Tile<Search>, modes: Modes| {
        comparison.start(tile);
        let cost = try_block(tile, block, modes);
        comparison.finish(cost);
        cost
    };
    let mut lowest = TOO_MUCH;
    if tile.symbols.sources.is_some() && block.size != BlockSize::B64X64 {
        let offset = copy.map(|copy| copy.1);
        let ways = copies::find(tile, block, offset.into_iter());
        for way in ways.iter().take(tile.symbols.effort.copies) {
            if way.errors == 0.0 {
                lowest = lowest.min(attempt(tile, way.modes(true)));
            } else if way.cost < 2.0 * highest {
                for tx_partition in 0..2 {
                    let modes = Modes { tx_partition, ..way.modes(false) };
                    lowest = lowest.min(attempt(tile, modes));
                }
            }
        }
    }
    if let Some((_, way)) = palette.filter(|palette| palette.0 < highest.max(lowest)) {
        for (skip_coding, tx_partition) in [(true, 0), (true, 1), (false, 1)] {
            if skip_coding && !can_be_plain(tile, block.size) {
                continue;
            }
            let Some(modes) = palettes::prepare(tile, block, &way.palette) else { break };
            let mut modes = Modes { skip_coding, tx_partition, ..modes };
            let draft = &tile.symbols.draft;
            draft.squares.choose_chroma(tile, block, draft.node(number), &mut modes);
            lowest = lowest.min(attempt(tile, modes));
        }
    }
    let [usual, plain] = choices;
    if plain.cost < highest.max(lowest) {
        for tx_partition in 0..2 {
            lowest = lowest.min(attempt(tile, Modes { tx_partition, ..plain.modes }));
        }
    }
    if usual.cost < highest.max(lowest) {
        attempt(tile, usual.modes);
    }
    comparison.settle(tile)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_can_be_undone() {
        let start: [i32; 16] = std::array::from_fn(|i| (i * i * 7 % 23) as i32 - 10);
        for (accumulate, step) in [(Accumulate::Vertical, 4), (Accumulate::Horizontal, 1)] {
            let mut values = start;
            undo_sums(&mut values, 4, accumulate);
            for i in step..16 {
                if step == 4 || i % 4 > 0 {
                    values[i] += values[i - step];
                }
            }
            assert_eq!(values, start);
        }
    }
}
