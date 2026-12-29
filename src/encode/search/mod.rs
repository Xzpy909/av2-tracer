//! Finds the best way to encode the blocks of a tile, by comparing what the choices cost.

mod blocks;
mod chroma;
mod comparison;
mod costs;
mod directions;
pub(super) mod draft;
mod estimate;
mod levels;
mod lossless;
mod luma;
mod secondary;
mod transforms;

use super::effort::Effort;
use super::plan::{Modes, Plan, PlanReader};
use super::progress::ImageProgress;
use super::symbol::BitCounter;
use super::transform::{shrink, Buffers};
use super::BIT_PRICE;
use crate::block::{Partition, TxSize};
use crate::grid::Grid;
use crate::symbol::Symbols;
use crate::tile::{Area, Block, Coder, Part, SavedEdges, Tile, Tree};
use comparison::{Comparison, Slot};
use costs::{CoefficientCosts, ModeCosts, TOO_MUCH};
use estimate::energy;
use levels::{LevelChooser, MAX_COUNT};

/// How errors in a plane count.
#[derive(Clone, Copy, Default)]
struct PlaneScale {
    /// One divided by the step between the levels of coefficients. These have the same scale as
    /// samples.
    inverse_step: f32,
    /// How many bits a squared error of one is worth.
    weight: f32,
    /// How many bits a squared error of one step is worth.
    step_weight: f32,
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
    draft: draft::Draft,
    chroma_draft: chroma::Draft,
    /// To check the search, what the last coefficients should take.
    expected: Option<ExpectedBits>,
    scales: [PlaneScale; 3],
    progress: &'a ImageProgress,
    counter: BitCounter,
    stage: Stage,
    pub plan: Plan,
    reader: PlanReader,
    /// How to predict the next block.
    modes: Modes,
    effort: Effort,
    costs: Option<Box<(CoefficientCosts, ModeCosts)>>,
    chooser: LevelChooser,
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
    /// The steps are those between coefficients in each plane, for coefficients of the size that
    /// `transform` gives them.
    pub fn new(
        source: &'a [Grid<u16>],
        rough: &'a [Grid<u16>],
        details: &'a [Grid<f32>],
        steps: [f32; 3],
        effort: &Effort,
        progress: &'a ImageProgress,
    ) -> Self {
        let scales = steps.map(|step| PlaneScale {
            inverse_step: 1.0 / step,
            weight: 1.0 / (BIT_PRICE * step * step),
            step_weight: 1.0 / BIT_PRICE,
        });
        Search {
            source,
            rough,
            details,
            draft: Default::default(),
            chroma_draft: Default::default(),
            expected: None,
            scales,
            progress,
            counter: BitCounter::default(),
            stage: Stage::Following,
            plan: Plan::default(),
            reader: PlanReader::default(),
            modes: Modes::default(),
            effort: *effort,
            costs: None,
            chooser: LevelChooser::default(),
            slots: Vec::new(),
            whole: Box::new([0.0; 64 * 64]),
            shrunk: Box::new([0.0; MAX_COUNT]),
            coefficients: (0..8).map(|_| Box::new([0.0; MAX_COUNT])).collect(),
            scaled: Box::new([0.0; MAX_COUNT]),
            buffers: Box::default(),
        }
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
        (whole - coded).max(0.0) * self.scales[plane].weight
    }

    /// Makes sure that the coefficients that come next take as many bits as they should. Their cost
    /// also contains what their errors are worth.
    fn expect_bits(&mut self, cost: f32, errors: f32) {
        // Large numbers are not exact.
        let tolerance = 0.1 + 1e-6 * errors;
        self.expected =
            Some(ExpectedBits { start: self.counter.peek(), bits: cost - errors, tolerance });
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

    fn costs(&self) -> &(CoefficientCosts, ModeCosts) {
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
            Stage::Following => search.reader.modes(&search.plan).apply(block),
            Stage::Trying => {
                search.modes.apply(block);
                search.plan.modes.push(search.modes);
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
    let costs = (CoefficientCosts::new(&tile.cdfs.coeffs), ModeCosts::new(&tile.cdfs.modes));
    let search = &mut tile.symbols;
    if tree != Tree::Chroma {
        search.progress.add_superblock();
    }
    search.costs = Some(Box::new(costs));
    search.stage = Stage::Trying;
    search.counter.adapts = false;
    let area = Area::new((root.row, root.column), root.size, tree);
    let mut before = SavedEdges::default();
    tile.save_edges(&area, &mut before);
    match tree {
        Tree::Chroma => chroma::draft_chroma(tile, root),
        _ => draft::draft_luma(tile, root, tree),
    }
    let Effort { slack, chroma_slack, .. } = tile.symbols.effort;
    let slack = if tree == Tree::Chroma { chroma_slack } else { slack };
    let cost = search_part(tile, root, tree, slack, TOO_MUCH);
    debug_assert!(cost < TOO_MUCH);
    tile.restore_edges(&area, &before);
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
    for partition in Partition::ALL.into_iter().filter(|&p| allowed[p as usize]) {
        let rest = slack - (costs[partition as usize] - lowest);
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
        let result = cost
            + match tree {
                Tree::Chroma => chroma::search_block(tile, &block, limit - cost),
                _ => luma::search_block(tile, &block, limit - cost),
            };
        return result;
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

/// Encodes a block with modes that are already chosen, and gives its cost.
fn try_block(tile: &mut Tile<Search>, block: &Block, modes: Modes) -> f32 {
    tile.symbols.modes = modes;
    tile.symbols.counter.take();
    tile.decode_block(*block).expect("the modes of the block are possible");
    tile.symbols.check_bits();
    let bits = tile.symbols.counter.take();
    let error = cost_of_errors(tile, block);
    bits + error
}

/// What the differences between a block and its source are worth, in bits.
fn cost_of_errors(tile: &Tile<Search>, block: &Block) -> f32 {
    let frame = &tile.header.size;
    let mut cost = 0.0;
    for plane in 0..tile.layout.planes() {
        let (row, column, size) = match (plane, block.tree, &block.chroma) {
            (0, Tree::Luma | Tree::Shared, _) => (block.row, block.column, block.size),
            (1.., _, Some(chroma)) => (chroma.row, chroma.column, chroma.size),
            _ => continue,
        };
        let (x, y) = tile.shifts(plane);
        // Only what is inside the frame counts.
        let end =
            |end: usize, limit: usize, shift: usize| (4 * end).min(limit).div_ceil(1 << shift);
        let rows = (4 * row) >> y..end(row + size.rows(), frame.height, y);
        let columns = (4 * column) >> x..end(column + size.columns(), frame.width, x);
        let mut sum = 0u64;
        for y in rows {
            let a = tile.symbols.source[plane].row(y, columns.clone());
            let b = tile.output.planes[plane].row(y, columns.clone());
            sum += u64::from(squared_error(a, b));
        }
        cost += sum as f32 * tile.symbols.scales[plane].weight;
    }
    cost
}

/// The sum of the squared differences between two rows of samples.
#[inline]
fn squared_error(a: &[u16], b: &[u16]) -> u32 {
    let differences = a.iter().zip(b).map(|(&a, &b)| i32::from(a as i16 - b as i16));
    differences.map(|difference| (difference * difference) as u32).sum()
}
