//! Estimates what all possible blocks of a superblock cost, before any of them is encoded.
//!
//! The samples that predict a block belong to other blocks, which are not decided yet. This takes
//! samples that are similar to those that a decoder will have. So every block can be looked at
//! alone, and only once for all the ways to split the superblock that contain it.

use super::blocks::{Blocks, DetailCheck, Node, UNITS};
use super::costs::{LUMA_MODES, TOO_MUCH};
use super::directions::{Directions, FIRST_DIRECTION};
use super::estimate::{cost_of_coefficients, cost_of_visible, LOG_FACTOR};
use super::lossless::Squares;
use super::transforms::{choose_type, Types};
use super::Search;
use crate::block::{BlockSize, Partition, TxSize, TxType};
use crate::encode::plan::Modes;
use crate::encode::symbol::bits_of;
use crate::encode::transform::{invert_square, transform};
use crate::grid::Grid;
use crate::predict::{Around, Method, Prediction};
use crate::tile::{places_of_joint_modes, split_joint_mode, Block, Contexts, Part, Tile, Tree};

/// How many modes are remembered for a block.
pub const CANDIDATES: usize = 12;

/// What was found out about a block.
#[derive(Clone)]
pub struct Found {
    /// The estimated costs of the ways to split it, by partition.
    pub costs: [f32; 10],
    /// What the partition itself costs. This is part of `costs`.
    partition_bits: [f32; 10],
    /// The lowest of the costs.
    best: f32,
    /// The best modes, starting with the best one, and how many there are.
    pub modes: [u8; CANDIDATES],
    pub count: usize,
    /// The bits for the first modes.
    mode_bits: [f32; CLOSER],
    /// What the coefficients cost with the first modes. These are estimates or exact costs.
    mode_costs: [f32; CLOSER],
    is_exact: [bool; CLOSER],
}

/// Up to how many modes of a block are looked at closely.
const CLOSER: usize = 4;

/// How many bits must have exact costs until half of the correction for other blocks comes from
/// those with the same size.
const TRUST: f32 = 200.0;

impl Default for Found {
    fn default() -> Self {
        Found {
            costs: [TOO_MUCH; 10],
            partition_bits: [0.0; 10],
            best: 0.0,
            modes: [0; CANDIDATES],
            count: 0,
            mode_bits: [0.0; CLOSER],
            mode_costs: [TOO_MUCH; CLOSER],
            is_exact: [false; CLOSER],
        }
    }
}

impl Found {
    /// The costs of the block with its first modes, where estimates are multiplied with `scale`.
    #[inline(always)]
    fn costs_of_modes(&self, scale: f32) -> [f32; CLOSER] {
        let mut costs = self.mode_costs;
        for i in 0..CLOSER {
            costs[i] = costs[i] * if self.is_exact[i] { 1.0 } else { scale } + self.mode_bits[i];
        }
        costs
    }
}

/// Estimates for all blocks of a superblock.
#[derive(Default)]
pub struct Draft {
    blocks: Blocks,
    details: DetailCheck,
    found: Vec<Found>,
    directions: Directions,
    /// The modes of the best blocks so far, with those above and on the left at index 0.
    modes: [[u8; UNITS + 1]; UNITS + 1],
    /// Only for images without any loss.
    squares: Squares,
}

impl Draft {
    /// Finds the block with a place in the superblock and a size.
    pub fn find(&self, row: usize, column: usize, size: BlockSize) -> Option<&Found> {
        self.found.get(self.blocks.find(row, column, size)?)
    }

    /// How to encode a block without any loss.
    pub fn lossless_modes(&self, block: &Block) -> Modes {
        let number = self.blocks.find(block.row, block.column, block.size);
        self.squares.modes(number.expect("the draft has all blocks that are tried"))
    }
}

/// A superblock whose blocks are estimated.
struct Drafter<'a, 'b, 'c> {
    tile: &'a mut Tile<'b, Search<'c>>,
    draft: &'a mut Draft,
    root: Part,
    tree: Tree,
}

/// Looks at all blocks of a superblock.
pub fn draft_luma(tile: &mut Tile<Search>, root: &Part, tree: Tree) {
    let mut draft = std::mem::take(&mut tile.symbols.draft);
    let is_lossless = tile.header.quantization.all_lossless;
    if draft.found.is_empty() {
        let tools = &tile.sequence.partition;
        let count = if tools.extended { 5 } else { 3 };
        let effort = &tile.symbols.effort;
        let (min_side, strictness) = match is_lossless {
            // No blocks that share their color with others
            true => (if tile.layout.shifts() == (0, 0) { 4 } else { 8 }, 0.0),
            false => (effort.min_side, effort.strictness),
        };
        draft.blocks = Blocks::new(&Partition::ALL[1..count], tools.max_aspect_ratio, min_side);
        draft.details = DetailCheck::new(&draft.blocks, (0, 0), strictness);
        let count = draft.blocks.nodes.len();
        draft.found = vec![Found::default(); count];
    }
    let mut drafter = Drafter { tile, draft: &mut draft, root: *root, tree };
    drafter.prepare();
    if is_lossless {
        let Draft { squares, directions, .. } = &mut *drafter.draft;
        squares.measure(drafter.tile, root, directions);
    }
    for number in 0..drafter.draft.blocks.nodes.len() {
        drafter.visit(number);
    }
    if drafter.tile.symbols.effort.draft_types > 0 && !is_lossless {
        drafter.look_closer();
    }
    tile.symbols.draft = draft;
}

impl Drafter<'_, '_, '_> {
    /// Collects what the blocks have in common.
    fn prepare(&mut self) {
        let Drafter { tile, draft, root, tree } = self;
        let (x, y) = (4 * root.column, 4 * root.row);
        let frame = &tile.header.size;
        let columns = x..(x + 4 * UNITS).min(4 * frame.columns);
        let rows = y..(y + 4 * UNITS).min(4 * frame.rows);
        let planes = if *tree == Tree::Shared { tile.layout.planes() } else { 1 };
        for plane in 0..planes {
            let (shift_x, shift_y) = tile.shifts(plane);
            let columns = columns.start >> shift_x..columns.end >> shift_x;
            for y in rows.start >> shift_y..rows.end >> shift_y {
                let row = tile.symbols.rough[plane].row(y, columns.clone());
                tile.output.planes[plane].row_mut(y, columns.clone()).copy_from_slice(row);
            }
        }
        let search = &tile.symbols;
        draft.directions.find(&search.source[0], (rows, columns));
        let details = &search.details[0];
        let (row, column) = (root.row / 2, root.column / 2);
        draft
            .details
            .start(|inner_row, inner_column| details[(row + inner_row, column + inner_column)]);
        // The modes around the superblock are known.
        draft.modes = [[0; UNITS + 1]; UNITS + 1];
        let mode = |row: usize, column: usize| tile.output.blocks[(row, column)].joint_mode;
        for i in 0..UNITS {
            if root.row > tile.rows.start && root.column + i < tile.columns.end {
                draft.modes[0][i + 1] = mode(root.row - 1, root.column + i);
            }
            if root.column > tile.columns.start && root.row + i < tile.rows.end {
                draft.modes[i + 1][0] = mode(root.row + i, root.column - 1);
            }
        }
    }

    /// Estimates the costs of a block and of the ways to split it.
    fn visit(&mut self, number: usize) {
        let node = &self.draft.blocks.nodes[number];
        let (row, column, size) = (node.row, node.column, node.size);
        let part = Part::for_draft((self.root.row + row, self.root.column + column), size);
        let mut found = Found::default();
        if !self.tile.is_visible(&part) {
            self.draft.found[number] = found;
            return;
        }
        let allowed = self.tile.allowed_partitions(&part, self.tree);
        let is_certain = allowed.iter().filter(|&&is_allowed| is_allowed).count() == 1;
        let bits_of_partition = |tile: &mut Tile<Search>, partition: Partition| {
            if is_certain {
                return 0.0;
            }
            tile.symbols.counter.take();
            tile.read_partition(&part, self.tree, partition);
            tile.symbols.counter.take()
        };
        for way in self.draft.blocks.ways(number) {
            if allowed[way.partition as usize] {
                let sum: f32 = way.parts().map(|part| self.draft.found[part].best).sum();
                let bits = bits_of_partition(self.tile, way.partition);
                found.partition_bits[way.partition as usize] = bits;
                found.costs[way.partition as usize] = sum + bits;
            }
        }
        let best_split = found.costs.iter().copied().fold(TOO_MUCH, f32::min);
        if allowed[Partition::None as usize] && self.draft.details.fits(number, node) {
            found.partition_bits[0] = bits_of_partition(self.tile, Partition::None);
            self.tile.symbols.start_draft((part.row, part.column), size);
            let cost = match self.tile.header.quantization.all_lossless {
                true => self.choose_lossless(number, &mut found),
                false => self.estimate_block(number, &mut found),
            };
            found.costs[0] = found.partition_bits[0] + cost;
            if found.costs[0] < best_split {
                for modes in &mut self.draft.modes[row + 1..][..size.rows()] {
                    modes[column + 1..][..size.columns()].fill(found.modes[0]);
                }
            }
        }
        found.best = best_split.min(found.costs[0]);
        self.draft.found[number] = found;
    }

    /// The modes at the bottom left and at the top right of a block.
    fn modes_around(&self, number: usize) -> [usize; 2] {
        let &Node { row, column, size, .. } = &self.draft.blocks.nodes[number];
        let modes = &self.draft.modes;
        [modes[row + size.rows()][column], modes[row][column + size.columns()]].map(usize::from)
    }

    /// Finds the best mode for a block without any loss, and gives its cost.
    fn choose_lossless(&mut self, number: usize, found: &mut Found) -> f32 {
        let around = self.modes_around(number);
        let node = &self.draft.blocks.nodes[number];
        let place = (self.root.row + node.row, self.root.column + node.column);
        let mut block = self.tile.new_block(&Part::for_draft(place, node.size), self.tree);
        block.lossless = true;
        let cost = self.draft.squares.choose(self.tile, &block, (number, node), around);
        found.modes[0] = self.draft.squares.modes(number).joint_mode;
        found.count = 1;
        cost
    }

    /// Finds the best mode for a block, and gives its cost.
    fn estimate_block(&mut self, number: usize, found: &mut Found) -> f32 {
        let around = self.modes_around(number);
        let node = &self.draft.blocks.nodes[number];
        let (row, column) = (node.row, node.column);
        let size = node.size.largest_transform();
        let (rows, columns) = (node.size.rows(), node.size.columns());
        let context = around.iter().filter(|&&mode| mode >= FIRST_DIRECTION).count();
        let places = places_of_joint_modes(node.size, around);

        // Collects the modes that could be good.
        let mut is_candidate = [false; LUMA_MODES];
        is_candidate[..FIRST_DIRECTION].fill(true);
        is_candidate[around[0]] = true;
        is_candidate[around[1]] = true;
        for way in self.draft.blocks.ways(number) {
            for part in way.parts() {
                let found = &self.draft.found[part];
                if found.count > 0 {
                    is_candidate[usize::from(found.modes[0])] = true;
                }
            }
        }
        self.draft.directions.choose(
            (row..row + rows, column..column + columns),
            self.tile.symbols.effort.directions,
            &mut is_candidate,
        );

        self.collect(number);
        let mut ranking = [(TOO_MUCH, 0u8); LUMA_MODES];
        let mut count = 0;
        let factor = self.tile.symbols.scales[0].log_factor;
        for mode in (0..LUMA_MODES).filter(|&mode| is_candidate[mode]) {
            let (area, lost) = self.predict(number, mode);
            let search = &mut self.tile.symbols;
            let output = &mut search.coefficients[0];
            transform(
                size,
                TxType::DctDct,
                &search.shrunk[..],
                &mut output[..],
                &mut search.buffers,
            );
            let bits = search.costs().1.luma[context][usize::from(places[mode])];
            let matrix = search.matrix(0, size, TxType::DctDct);
            let cost = cost_of_visible(&search.coefficients[0][..area], matrix, factor) + lost;
            ranking[count] = (cost + bits, mode as u8);
            count += 1;
        }
        ranking[..count].sort_by(|a, b| a.0.total_cmp(&b.0));
        found.count = count.min(CANDIDATES);
        for (mode, best) in found.modes.iter_mut().zip(&ranking[..count]) {
            *mode = best.1;
        }

        for (i, &(cost, mode)) in ranking[..count.min(CLOSER)].iter().enumerate() {
            let bits =
                self.tile.symbols.costs().1.luma[context][usize::from(places[usize::from(mode)])];
            found.mode_bits[i] = bits;
            if i < self.tile.symbols.effort.draft_modes {
                found.mode_costs[i] = adjust(cost - bits, size);
            }
        }
        let bits = found.mode_bits[0];
        bits + adjust(ranking[0].0 - bits, size)
    }

    /// Computes exact costs instead of estimates, until all blocks of the best way to split the
    /// superblock have them.
    fn look_closer(&mut self) {
        let last = self.draft.blocks.nodes.len() - 1;
        let mut waiting = Vec::new();
        // The sums of estimates and of exact costs for the same blocks, by size.
        let mut sums = [[0.0f32; 2]; 9];
        let effort = self.tile.symbols.effort;
        loop {
            let all = sums.iter().fold([TRUST; 2], |all, sum| [all[0] + sum[0], all[1] + sum[1]]);
            let all = all[1] / all[0];
            let scales =
                sums.map(|sum| (1.0 - effort.margin) * (sum[1] + TRUST * all) / (sum[0] + TRUST));
            for number in 0..=last {
                self.update(number, &scales);
            }
            let mut is_done = true;
            waiting.push(last);
            while let Some(number) = waiting.pop() {
                let found = &self.draft.found[number];
                if found.count == 0 && found.best == 0.0 {
                    // This is outside the frame.
                    continue;
                }
                let partition = lowest(&found.costs);
                if partition > 0 {
                    let mut ways = self.draft.blocks.ways(number).iter();
                    let way = ways.find(|way| way.partition as usize == partition);
                    waiting.extend(way.into_iter().flat_map(|way| way.parts()));
                    continue;
                }
                let class = self.draft.blocks.nodes[number].class();
                let i = lowest(&found.costs_of_modes(scales[class]));
                if !found.is_exact[i] {
                    let cost = self.cost_of_transform(number, found.modes[i].into());
                    let found = &mut self.draft.found[number];
                    sums[class][0] += found.mode_costs[i];
                    sums[class][1] += cost;
                    found.mode_costs[i] = cost;
                    found.is_exact[i] = true;
                    is_done = false;
                }
            }
            if is_done {
                break;
            }
        }
        // The best modes come first.
        for found in &mut self.draft.found {
            let i = lowest(&found.costs_of_modes(1.0));
            found.modes[..=i].rotate_right(1);
        }
    }

    /// Computes the costs of the ways to split a block again. Estimates are multiplied with a
    /// number that depends on the size.
    fn update(&mut self, number: usize, scales: &[f32; 9]) {
        for way in self.draft.blocks.ways(number) {
            let partition = way.partition as usize;
            if self.draft.found[number].costs[partition] < TOO_MUCH {
                let sum: f32 = way.parts().map(|part| self.draft.found[part].best).sum();
                let found = &mut self.draft.found[number];
                found.costs[partition] = found.partition_bits[partition] + sum;
            }
        }
        let found = &mut self.draft.found[number];
        if found.count > 0 {
            let costs = found.costs_of_modes(scales[self.draft.blocks.nodes[number].class()]);
            found.costs[0] = found.partition_bits[0] + costs[lowest(&costs)];
        }
        if found.count > 0 || found.best > 0.0 {
            found.best = found.costs[lowest(&found.costs)];
        }
    }

    /// Where the samples around a block are.
    fn around(&self, number: usize) -> Around {
        let node = &self.draft.blocks.nodes[number];
        let (row, column) = (self.root.row + node.row, self.root.column + node.column);
        let frame = &self.tile.header.size;
        Around {
            x: 4 * column,
            y: 4 * row,
            width: node.size.width(),
            height: node.size.height(),
            has_above: row > self.tile.rows.start,
            has_left: column > self.tile.columns.start,
            top_right: 4 * node.top_right,
            bottom_left: 4 * node.bottom_left,
            plane_size: (4 * frame.columns, 4 * frame.rows),
            line: 0,
            line_above: 0,
        }
    }

    /// Prepares to predict a block with several modes.
    fn collect(&mut self, number: usize) {
        let around = self.around(number);
        let tile = &mut *self.tile;
        let method = Method::Dc { skip_samples: false, blend: false };
        let bit_depth = tile.sequence.info.bit_depth;
        tile.predictor.collect(&tile.output.planes[0], &around, method, bit_depth);
    }

    /// A block for the functions of the tile.
    fn block(&self, number: usize, mode: usize) -> Block {
        let node = &self.draft.blocks.nodes[number];
        let place = (self.root.row + node.row, self.root.column + node.column);
        let mut block = self.tile.new_block(&Part::for_draft(place, node.size), Tree::Luma);
        (block.info.mode, block.info.angle_delta) = split_joint_mode(mode);
        block
    }

    /// Puts the differences to a prediction into `shrunk`. Gives the number of values, and the cost
    /// of what is lost there.
    fn predict(&mut self, number: usize, mode: usize) -> (usize, f32) {
        let size = self.draft.blocks.nodes[number].size.largest_transform();
        let block = self.block(number, mode);
        let method = self.tile.luma_method(&block, size);
        let tile = &mut *self.tile;
        tile.predictor.predict(&tile.output.planes[0], method, &mut tile.prediction);
        let search = &mut tile.symbols;
        let (x, y) = (4 * block.column, 4 * block.row);
        let is_long = size.width().max(size.height()) > 32;
        let output = if is_long { &mut search.whole[..] } else { &mut search.shrunk[..] };
        subtract(&search.source[0], (x, y), &tile.prediction, size, output);
        let area = size.coded().width() * size.coded().height();
        if !is_long {
            return (area, 0.0);
        }
        (area, search.shrink(size, 0))
    }

    /// Estimates what the coefficients of a block cost if it has a single transform.
    fn cost_of_transform(&mut self, number: usize, mode: usize) -> f32 {
        let node = &self.draft.blocks.nodes[number];
        let place = (self.root.row + node.row, self.root.column + node.column);
        self.tile.symbols.start_draft(place, node.size);
        let size = node.size.largest_transform();
        self.collect(number);
        let block = self.block(number, mode);
        let (_, lost) = self.predict(number, mode);
        let types = Types::new(self.tile, &block, size);
        let contexts = Contexts::for_draft(size);
        let zero = &self.tile.cdfs.coeffs.txb_skip[0][contexts.all_zero.size][0];
        let zero_bits = [bits_of(zero, 1), bits_of(zero, 0)];
        let count = self.tile.symbols.effort.draft_types;
        let has_states = self.tile.header.quantization.trellis;
        let search = &mut self.tile.symbols;
        lost + choose_type(search, &types, size, &contexts, zero_bits, has_states, count, None).all
    }
}

/// Makes a quick estimate for the coefficients of a transform similar to what they really cost.
fn adjust(estimate: f32, size: TxSize) -> f32 {
    /// By the base two logarithm of the number of samples, starting at 4.
    const EXTRA: [f32; 9] = [2.95, 4.0, 5.2, 7.3, 10.0, 14.5, 24.0, 30.0, 40.0];
    0.96 * estimate + EXTRA[size.width_log2() + size.height_log2() - 4]
}

/// The place of the lowest number.
fn lowest<const N: usize>(costs: &[f32; N]) -> usize {
    let mut best = 0;
    for i in 1..N {
        if costs[i] < costs[best] {
            best = i;
        }
    }
    best
}

/// The differences between samples and their prediction.
pub fn subtract(
    source: &Grid<u16>,
    (x, y): (usize, usize),
    prediction: &Prediction,
    size: TxSize,
    output: &mut [f32],
) {
    let width = size.width();
    let rows = output.chunks_exact_mut(width).zip(prediction.chunks_exact(64));
    for (i, (output, prediction)) in rows.enumerate().take(size.height()) {
        let source = source.row(y + i, x..x + width);
        for ((output, &source), &predicted) in output.iter_mut().zip(source).zip(prediction) {
            *output = f32::from(source as i16 - predicted as i16);
        }
    }
}

/// Makes a plane similar to what decoders get, by transforming and rounding squares of 8x8 samples.
/// Also estimates how many bits the details in each of them take. `step_of` gives the step for the
/// row and column of a square.
pub fn roughen(
    source: &Grid<u16>,
    rows: usize,
    step_of: impl Fn(usize, usize) -> f32,
    max: i32,
) -> (Grid<u16>, Grid<f32>) {
    let mut output = source.clone();
    let columns = source.stride();
    let mut details = Grid::new(rows / 8, columns / 8, 0.0);
    let mut buffers = Default::default();
    let mut samples = [0.0; 64];
    let mut coefficients = [0.0; 64];
    for y in (0..rows).step_by(8) {
        for x in (0..columns).step_by(8) {
            let step = step_of(y / 8, x / 8);
            for (i, row) in samples.chunks_exact_mut(8).enumerate() {
                for (value, &sample) in row.iter_mut().zip(source.row(y + i, x..x + 8)) {
                    *value = f32::from(sample as i16);
                }
            }
            let size = TxSize::new(3, 3);
            transform(size, TxType::DctDct, &samples, &mut coefficients, &mut buffers);
            let mean = std::mem::take(&mut coefficients[0]);
            details[(y / 8, x / 8)] = cost_of_coefficients(&coefficients, LOG_FACTOR / step);
            coefficients[0] = mean;
            for value in &mut coefficients {
                let level = (value.abs() / step + 0.35) as i32;
                *value = (level as f32 * step).copysign(*value);
            }
            invert_square(&mut coefficients);
            for (i, row) in coefficients.chunks_exact(8).enumerate() {
                for (sample, &value) in output.row_mut(y + i, x..x + 8).iter_mut().zip(row) {
                    *sample = ((value + 0.5) as i32).clamp(0, max) as u16;
                }
            }
        }
    }
    (output, details)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    #[test]
    fn only_strong_details_stay() {
        // A flat square, one with weak noise, and one with strong noise
        let mut random = Random::new(7);
        let mut source = Grid::new(8, 24, 100);
        for (y, x) in (0..8).flat_map(|y| (8..24).map(move |x| (y, x))) {
            source[(y, x)] += random.below(if x < 16 { 3 } else { 100 }) as u16;
        }
        let (rough, details) = roughen(&source, 8, |_, _| 12.0, 255);
        let samples = |plane: &Grid<u16>, square: usize| -> Vec<u16> {
            let columns = 8 * square..8 * (square + 1);
            (0..8).flat_map(|y| plane.row(y, columns.clone()).to_vec()).collect()
        };
        for (square, limit) in [1, 3, 20].into_iter().enumerate() {
            let (before, after) = (samples(&source, square), samples(&rough, square));
            let is_close = |(a, b): (&u16, &u16)| a.abs_diff(*b) <= limit;
            assert!(before.iter().zip(&after).all(is_close), "{before:?} {after:?}");
            let is_flat = after.iter().all(|&sample| sample == after[0]);
            assert_eq!(is_flat, square < 2, "{after:?}");
        }
        let details = [0, 1, 2].map(|square| details[(0, square)]);
        assert!(details[0] < 1.0 && details[1] < 10.0 && details[2] > 100.0, "{details:?}");
    }
}
