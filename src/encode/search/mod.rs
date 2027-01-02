//! Finds the best way to encode the blocks of a tile, by comparing what the choices cost.

mod blocks;
mod chroma;
mod colors;
mod comparison;
mod copies;
mod costs;
mod directions;
pub(super) mod draft;
mod errors;
pub(super) mod estimate;
mod inter;
mod levels;
mod lossless;
mod luma;
mod motion;
mod motion_costs;
mod neighbors;
mod pairs;
mod palettes;
mod previews;
mod ranking;
mod samples;
mod secondary;
mod still;
mod survey;
mod transforms;
mod trellis;

use super::effort::Effort;
use super::plan::{Modes, Plan, PlanReader};
use super::progress::ImageProgress;
use super::quality::{bit_price, Segments, Weights};
use super::symbol::{bits_of, BitCounter};
use super::transform::{shrink, Buffers};
use super::visibility::WEIGHT_SIZE;
use crate::block::{BlockSize, Partition, TxClass, TxSize, TxType};
use crate::grid::Grid;
use crate::symbol::Symbols;
use crate::tile::{
    segment_difference, Area, Block, Coder, KnownChoices, Part, SavedEdges, Tile, Tree,
};
use comparison::{Comparison, Slot};
pub(super) use copies::Sources;
use costs::{CoefficientCosts, ModeCosts, TOO_MUCH};
use estimate::{energy, LOG_FACTOR};
use inter::MotionDraft;
use levels::{LevelChooser, MAX_COUNT};
pub(super) use motion::{MotionSources, SearchedReference};
use palettes::PaletteCosts;
use samples::SampleChooser;
use transforms::Costs;

/// How errors of a block count in a plane.
#[derive(Clone, Copy, Default)]
struct PlaneScale {
    /// One divided by the step between the levels of coefficients. These have the same scale as
    /// samples.
    inverse_step: f32,
    /// How many bits a squared error of one is worth.
    weight: f32,
    /// The same for places where errors count as usual, which have a weight of one.
    usual_weight: f32,
    /// How many bits a squared error of one step is worth.
    step_weight: f32,
    /// What `cost_of_coefficients` needs.
    log_factor: f32,
}

/// What the search is doing at the moment.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// Tries choices. They are appended to the plan.
    Trying,
    /// Goes through the best choices again, like a decoder. The probabilities adapt to them.
    Following,
}

/// How many bits some coefficients should take.
struct ExpectedBits {
    /// The number of bits before them.
    start: f32,
    bits: f32,
    tolerance: f32,
}

/// Goes through a tile and decides about its blocks. This also gives the samples that a decoder
/// gets, before the filters.
pub(super) struct Search<'a> {
    source: &'a [Grid<u16>],
    /// Samples that are similar to those that a decoder has.
    rough: &'a [Grid<u16>],
    /// About how many bits the details in each square of 8x8 samples take, by plane.
    details: &'a [Grid<f32>],
    /// How much errors count in each square of 8x8 luma samples.
    weights: &'a Weights,
    segments: &'a Segments,
    /// The number of the segment of the current block.
    segment: u8,
    draft: draft::Draft,
    chroma_draft: chroma::Draft,
    /// To check the search, what the last coefficients should take.
    expected: Option<ExpectedBits>,
    scales: [PlaneScale; 3],
    /// What the errors of the current block are worth so far, in bits.
    error_cost: f32,
    /// If blocks can be copied from others.
    pub sources: Option<Sources<'a>>,
    /// If blocks can be predicted from other frames.
    pub motion_sources: Option<&'a MotionSources<'a>>,
    motion: Option<Box<MotionDraft>>,
    known_choices: KnownChoices,
    progress: &'a ImageProgress,
    counter: BitCounter,
    stage: Stage,
    pub plan: Plan,
    reader: PlanReader,
    /// How to predict the next block.
    modes: Modes,
    effort: Effort,
    costs: Option<Box<(CoefficientCosts, ModeCosts, PaletteCosts)>>,
    chooser: LevelChooser,
    samples: SampleChooser,
    /// What finished comparisons leave behind, so that new ones do not have to allocate memory.
    slots: Vec<Slot>,
    /// The differences between the source and the prediction.
    whole: Box<[f32; 64 * 64]>,
    /// The same for a transform, which has less of them if a side has 64 samples.
    shrunk: Box<[f32; MAX_COUNT]>,
    /// Lists of coefficients, for each type of transform.
    coefficients: Vec<Box<[f32; MAX_COUNT]>>,
    /// Coefficients in units of the step.
    scaled: Box<[f32; MAX_COUNT]>,
    buffers: Box<Buffers>,
}

impl<'a> Search<'a> {
    pub fn new(
        source: &'a [Grid<u16>],
        rough: &'a [Grid<u16>],
        details: &'a [Grid<f32>],
        weights: &'a Weights,
        segments: &'a Segments,
        effort: &Effort,
        progress: &'a ImageProgress,
    ) -> Self {
        Search {
            source,
            rough,
            details,
            weights,
            segments,
            segment: 0,
            draft: Default::default(),
            chroma_draft: Default::default(),
            expected: None,
            scales: Default::default(),
            error_cost: 0.0,
            sources: None,
            motion_sources: None,
            motion: None,
            known_choices: KnownChoices::default(),
            progress,
            counter: BitCounter::default(),
            stage: Stage::Following,
            plan: Plan::default(),
            reader: PlanReader::default(),
            modes: Modes::default(),
            effort: *effort,
            costs: None,
            chooser: LevelChooser::default(),
            samples: SampleChooser::default(),
            slots: Vec::new(),
            whole: Box::new([0.0; 64 * 64]),
            shrunk: Box::new([0.0; MAX_COUNT]),
            coefficients: (0..8).map(|_| Box::new([0.0; MAX_COUNT])).collect(),
            scaled: Box::new([0.0; MAX_COUNT]),
            buffers: Box::default(),
        }
    }

    /// The average of what a grid has for each 8x8 luma samples of a block.
    fn average(grid: &Grid<f32>, (row, column): (usize, usize), size: BlockSize) -> f32 {
        const UNITS: usize = WEIGHT_SIZE / 4;
        let rows = row / UNITS..(row + size.rows()).div_ceil(UNITS);
        let columns = column / UNITS..(column + size.columns()).div_ceil(UNITS);
        let count = rows.len() * columns.len();
        let sums = rows.map(|row| grid.row(row, columns.clone()).iter().sum::<f32>());
        sums.sum::<f32>() / count as f32
    }

    /// The average weight of the part of a block that is inside of the frame. Only there, weights
    /// are more than 0.
    fn average_weight(grid: &Grid<f32>, place: (usize, usize), size: BlockSize) -> f32 {
        const UNITS: usize = WEIGHT_SIZE / 4;
        let rows = place.0 / UNITS..(place.0 + size.rows()).div_ceil(UNITS);
        let columns = place.1 / UNITS..(place.1 + size.columns()).div_ceil(UNITS);
        let weights = rows.flat_map(|row| grid.row(row, columns.clone()));
        let (mut sum, mut count) = (0.0, 0);
        for &weight in weights.filter(|&&weight| weight > 0.0) {
            (sum, count) = (sum + weight, count + 1);
        }
        sum / count.max(1) as f32
    }

    /// Prepares for a block without knowing the segments of the blocks around it.
    fn start_draft(&mut self, place: (usize, usize), size: BlockSize) {
        let weight = Self::average_weight(&self.weights.luma, place, size);
        self.start_block(place, size, self.segments.find(weight) as u8);
    }

    /// Prepares for a block in a certain segment: finds out how much its errors count.
    fn start_block(&mut self, place: (usize, usize), size: BlockSize, segment: u8) {
        let weight = Self::average_weight(&self.weights.luma, place, size);
        self.segment = segment;
        let steps = self.segments.steps[usize::from(self.segment)];
        let price = bit_price(self.motion_sources.is_some());
        for (plane, scale) in self.scales.iter_mut().enumerate() {
            let (step, usual) = (steps[plane], self.segments.usual_steps[plane]);
            let weight = match &self.weights.color {
                Some(color) if plane > 0 => Self::average_weight(&color[plane - 1], place, size),
                _ => weight,
            };
            let root = weight.sqrt();
            let usual_weight = 1.0 / (price * usual * usual);
            let weight = weight * usual_weight;
            *scale = PlaneScale {
                inverse_step: 1.0 / step,
                weight,
                usual_weight,
                step_weight: weight * step * step,
                log_factor: LOG_FACTOR * root / usual,
            };
        }
    }

    /// The matrix for a transform of the current block, if the type has one.
    fn matrix(&self, plane: usize, size: TxSize, kind: TxType) -> Option<&'a [f32]> {
        let has_one = kind != TxType::Identity && kind.class() == TxClass::TwoD;
        self.segments.matrix(self.segment, plane, size).filter(|_| has_one)
    }

    /// Prepares the differences in `whole` for a transform, which makes 32 values out of 64 samples
    /// in a row. Gives what the details cost that get lost.
    fn shrink(&mut self, size: TxSize, plane: usize) -> f32 {
        shrink(size, &self.whole[..], &mut self.shrunk[..]);
        let coded = size.coded();
        if coded == size {
            return 0.0;
        }
        let whole = energy(&self.whole[..size.width() * size.height()]);
        let coded = energy(&self.shrunk[..coded.width() * coded.height()]);
        // These have even higher frequencies than the last coefficient.
        let matrix = self.matrix(plane, size, TxType::DctDct);
        let factor = matrix.and_then(|matrix| matrix.last()).map_or(1.0, |last| last * last);
        factor * (whole - coded).max(0.0) * self.scales[plane].weight
    }

    /// Makes sure that the coefficients that come next take as many bits as they should. `rounded`
    /// is the number of coefficients if their costs are whole numbers of units.
    fn expect_bits(&mut self, costs: Costs, rounded: Option<usize>) {
        let bits = costs.all - costs.errors;
        // Large numbers are not exact.
        let mut tolerance = 0.1 + 1e-6 * costs.errors;
        if let Some(count) = rounded {
            // The costs of large levels are only close then.
            tolerance += count as f32 / costs::UNITS + 1.0 + 0.06 * bits;
        }
        self.expected = Some(ExpectedBits { start: self.counter.peek(), bits, tolerance });
    }

    /// Checks the last coefficients.
    fn check_bits(&mut self) {
        if let Some(expected) = self.expected.take() {
            let bits = self.counter.peek() - expected.start;
            let limit = expected.tolerance + 0.002 * bits;
            let expected = expected.bits;
            assert!((bits - expected).abs() < limit, "{bits} bits instead of {expected}");
        }
    }

    fn costs(&self) -> &(CoefficientCosts, ModeCosts, PaletteCosts) {
        self.costs.as_ref().expect("the costs are known since the first superblock")
    }
}

/// Nothing is written yet. This counts how many bits it would take.
impl Symbols for Search<'_> {
    #[inline(always)]
    fn code<const N: usize>(&mut self, cdf: &mut [u16; N], known: usize) -> usize {
        self.counter.code(cdf, known)
    }

    #[inline(always)]
    fn code_bit(&mut self, known: bool) -> bool {
        self.counter.code_bit(known)
    }

    #[inline(always)]
    fn code_bits(&mut self, count: u32, known: u32) -> u32 {
        self.counter.code_bits(count, known)
    }
}

impl Coder for Search<'_> {
    const IS_ENCODER: bool = true;

    fn known_choices(&self) -> Option<&KnownChoices> {
        Some(&self.known_choices)
    }

    fn predict(tile: &mut Tile<Self>, block: &Block) -> bool {
        let is_copy = block.motion.is_copy();
        if is_copy {
            copies::predict(tile, block);
        }
        is_copy
    }

    fn partition(tile: &mut Tile<Self>, part: &Part, tree: Tree) -> Partition {
        if part.is_root() {
            search_tree(tile, part, tree);
        }
        let search = &mut tile.symbols;
        search.reader.partition(&search.plan)
    }

    fn set_modes(tile: &mut Tile<Self>, block: &mut Block) {
        let search = &mut tile.symbols;
        match search.stage {
            Stage::Following => {
                let modes = search.reader.modes(&search.plan);
                modes.apply(block);
                if modes.palette_size > 0 {
                    let map = &mut tile.color_map[..];
                    tile.palette = search.reader.palette(&search.plan, block.size, map);
                }
            }
            Stage::Trying => {
                search.modes.apply(block);
                search.plan.modes.push(search.modes);
                if search.modes.palette_size > 0 {
                    // The palette was chosen just before.
                    search.plan.add_palette(tile.palette, &tile.color_map[..], block.size);
                }
            }
        }
    }

    fn set_coefficients(
        tile: &mut Tile<Self>,
        block: &Block,
        planes: &[usize],
        place: (usize, usize),
        size: TxSize,
    ) {
        if tile.symbols.stage == Stage::Following {
            let search = &mut tile.symbols;
            search.reader.transforms(&search.plan, planes, size, &mut tile.coefficients);
            tile.chroma_rotation = search.reader.rotation;
            return;
        }
        tile.symbols.check_bits();
        if planes[0] == 0 {
            transforms::choose_luma(tile, block, place, size);
        } else {
            transforms::choose_chroma(tile, block, planes, place, size);
        }
        for (i, &plane) in planes.iter().enumerate() {
            let rotation = if i == 0 { tile.chroma_rotation } else { 0 };
            tile.symbols.plan.add(&tile.coefficients[plane], rotation, size);
        }
    }
}

/// Decides about all blocks of a superblock, for luma, chroma or both.
fn search_tree(tile: &mut Tile<Search>, root: &Part, tree: Tree) {
    let motion_count = tile.output.motions.len();
    let search = &mut tile.symbols;
    if tree != Tree::Chroma {
        search.progress.add_superblock();
    }
    search.stage = Stage::Trying;
    search.counter.adapts = false;
    let area = Area::new((root.row, root.column), root.size, tree);
    let mut before = SavedEdges::default();
    tile.save_edges(&area, &mut before);
    if tree != Tree::Shared || !still::take_whole(tile, root) {
        let modes = &tile.cdfs.modes;
        let costs = CoefficientCosts::new(&tile.cdfs.coeffs);
        let costs = (costs, ModeCosts::new(modes), PaletteCosts::new(modes));
        tile.symbols.costs = Some(Box::new(costs));
        match tree {
            Tree::Chroma => chroma::draft_chroma(tile, root),
            _ => draft::draft_luma(tile, root, tree),
        }
        let Effort { slack, chroma_slack, .. } = tile.symbols.effort;
        let slack = if tree == Tree::Chroma { chroma_slack } else { slack };
        let cost = search_part(tile, root, tree, slack, TOO_MUCH);
        debug_assert!(cost < TOO_MUCH);
    }
    tile.restore_edges(&area, &before);
    tile.output.motions.truncate(motion_count);
    let search = &mut tile.symbols;
    search.stage = Stage::Following;
    search.counter.adapts = true;
}

/// Finds the best way to encode a part, if it costs less than `limit`. This only looks at ways
/// whose estimated costs are up to `slack` higher than the lowest one. Gives the cost: the bits,
/// and what the errors are worth.
fn search_part(tile: &mut Tile<Search>, part: &Part, tree: Tree, slack: f32, limit: f32) -> f32 {
    if !tile.is_visible(part) {
        return 0.0;
    }
    let allowed = tile.allowed_partitions(part, tree);
    let search = &tile.symbols;
    let mut costs = [0.0; 10];
    if tree == Tree::Chroma {
        if let Some(found) = search.chroma_draft.find(part.row, part.column, part.size) {
            // All parts are predicted from luma, or none of them.
            let is_possible = part.is_root() || tile.partition.from_luma;
            costs = found.costs[usize::from(!is_possible)];
        }
    } else if let Some(found) = search.draft.find(part.row, part.column, part.size) {
        costs = found.costs;
    }
    let lowest = costs.iter().copied().fold(TOO_MUCH, f32::min);
    let area = Area::new((part.row, part.column), part.size, tree);
    let mut comparison = Comparison::new(tile, area, limit);
    // It is hard to tell from the estimates whether a block with motion should be split.
    let doubt = if tile.header.inter.is_some() { tile.symbols.effort.doubt } else { 0.0 };
    let highest = (1.0 + doubt) * lowest;
    let best_split = costs[1..].iter().copied().fold(TOO_MUCH, f32::min);
    for partition in Partition::ALL.into_iter().filter(|&p| allowed[p as usize]) {
        let cost = costs[partition as usize];
        let mut rest = slack - (cost - lowest);
        if cost < highest && (partition == Partition::None || cost == best_split) {
            rest = rest.max(0.0);
        }
        if rest >= 0.0 {
            comparison.start(tile);
            let cost = try_partition(tile, part, tree, partition, rest, comparison.best());
            comparison.finish(cost);
        }
    }
    comparison.settle(tile)
}

/// Splits a part in one way.
fn try_partition(
    tile: &mut Tile<Search>,
    part: &Part,
    tree: Tree,
    partition: Partition,
    slack: f32,
    limit: f32,
) -> f32 {
    tile.symbols.counter.take();
    tile.read_partition(part, tree, partition);
    let mut cost = tile.symbols.counter.take();
    tile.symbols.plan.partitions.push(partition);
    if tree == Tree::Chroma {
        tile.update_partition_state(part, tree, partition);
    }
    if partition == Partition::None {
        let mut block = tile.new_block(part, tree);
        block.lossless = tile.header.quantization.all_lossless;
        let place = (part.row, part.column);
        // Blocks of the color planes have the segment of a luma block.
        let segment = match tree {
            Tree::Chroma => tile.output.blocks[place].segment,
            _ => choose_segment(tile, &block),
        };
        tile.symbols.start_block(place, part.size, segment);
        return cost
            + match tree {
                Tree::Chroma => chroma::search_block(tile, &block, limit - cost),
                _ => luma::search_block(tile, &block, limit - cost),
            };
    }
    let Ok(parts) = tile.split_part(part, partition) else { return TOO_MUCH };
    for part in parts.iter() {
        cost += search_part(tile, part, tree, slack, limit - cost);
        if cost >= limit {
            return TOO_MUCH;
        }
    }
    cost
}

/// Chooses the segment of a block. Its steps should go with how well people see errors in the
/// block, but the choice should not take many bits.
fn choose_segment(tile: &Tile<Search>, block: &Block) -> u8 {
    let search = &tile.symbols;
    let place = (block.row, block.column);
    let weight = Search::average_weight(&search.weights.luma, place, block.size);
    let best = search.segments.find(weight) as u8;
    let (expected, context) = tile.predict_segment(block);
    if best == expected {
        return best;
    }
    let details = Search::average(&search.details[0], place, block.size)
        * (block.size.width() * block.size.height()) as f32
        / (WEIGHT_SIZE * WEIGHT_SIZE) as f32;
    let count = search.segments.steps.len();
    let cost = |segment: u8| {
        let difference = segment_difference(segment, expected, count);
        let bits = bits_of(&tile.cdfs.modes.segment_id[context], difference);
        bits + details * search.segments.mismatch(segment.into(), weight)
    };
    let mut best = (cost(best), best);
    for segment in best.1.min(expected)..=best.1.max(expected) {
        let cost = cost(segment);
        if cost < best.0 {
            best = (cost, segment);
        }
    }
    best.1
}

/// Encodes a block with modes that are already chosen, and gives its cost.
fn try_block(tile: &mut Tile<Search>, block: &Block, modes: Modes) -> f32 {
    tile.symbols.modes = Modes { segment: tile.symbols.segment, ..modes };
    tile.symbols.error_cost = 0.0;
    tile.symbols.counter.take();
    tile.decode_block(*block).expect("the modes of the block are possible");
    tile.symbols.check_bits();
    let has_motion = tile.symbols.motion_sources.is_some();
    if let Some(cost) = has_motion.then(|| errors::cost_of_block(tile, block)).flatten() {
        tile.symbols.error_cost = cost;
    } else if modes.skip {
        tile.symbols.error_cost += copies::cost_of_block(tile, block);
    }
    tile.symbols.counter.take() + tile.symbols.error_cost
}
