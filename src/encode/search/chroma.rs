//! Finds the best way to predict a block of the color planes, and to split them into blocks.
//!
//! Like for luma, all possible blocks of a superblock are estimated first. The luma samples are
//! known at that time.

use super::blocks::{Blocks, DetailCheck};
use super::comparison::Comparison;
use super::costs::TOO_MUCH;
use super::estimate::cost_of_visible;
use super::transforms::cost_of_chroma;
use super::{try_block, Search};
use crate::block::{BlockSize, Mode, Partition, TxSize, TxType};
use crate::encode::plan::Modes;
use crate::encode::symbol::bits_of;
use crate::encode::transform::transform;
use crate::predict::Around;
use crate::tile::{choose_chroma_mode, Block, ChromaBlock, ChromaFromLuma, Part, Tile, Tree};

/// What was found out about a block. The second values are for blocks that cannot be predicted from
/// luma.
#[derive(Clone)]
pub struct Found {
    /// The estimated costs of the ways to split it, by partition.
    pub costs: [[f32; 10]; 2],
    /// The lowest of them.
    best: [f32; 2],
}

/// Estimates for all blocks of a superblock.
#[derive(Default)]
pub struct Draft {
    blocks: Blocks,
    details: DetailCheck,
    found: Vec<Found>,
}

impl Draft {
    /// Finds the block with a place in the superblock and a size.
    pub fn find(&self, row: usize, column: usize, size: BlockSize) -> Option<&Found> {
        self.found.get(self.blocks.find(row, column, size)?)
    }
}

/// What the choices for the prediction of a block cost.
pub struct ModeBits {
    /// By the place of the mode in the list.
    modes: [f32; 13],
    /// Without and with a prediction from luma. Both are zero if that is not possible.
    from_luma: [f32; 2],
    /// Without and with a filter.
    filtered: [f32; 2],
    neighbors: [f32; 3],
    derived: f32,
    scaled: f32,
    signs: [f32; 8],
    factors: [[f32; 8]; 6],
}

impl ModeBits {
    pub fn new(tile: &Tile<Search>, block: &Block, chroma: &ChromaBlock, luma_mode: Mode) -> Self {
        use crate::tables::sizes::SIZE_GROUPS;
        let (can_scale, can_filter) = tile.can_predict_from_luma(block, chroma);
        let info = &tile.output.chroma;
        let above = chroma.has_above && info[(chroma.row - 1, chroma.column)].from_luma;
        let left = chroma.has_left && info[(chroma.row, chroma.column - 1)].from_luma;
        let cdfs = &tile.cdfs.modes;
        let is_from_luma = &cdfs.is_cfl[usize::from(above) + usize::from(left)];
        let pair = |cdf: &[u16; 3], is_possible: bool| match is_possible {
            true => [bits_of(cdf, 0), bits_of(cdf, 1)],
            false => [0.0; 2],
        };
        let neighbors = &cdfs.cfl_mh_dir[usize::from(SIZE_GROUPS[block.size.index()])];
        ModeBits {
            modes: tile.symbols.costs().1.chroma[usize::from(luma_mode.is_directional())],
            from_luma: pair(is_from_luma, can_scale || can_filter),
            filtered: pair(&cdfs.cfl_mhccp, can_filter),
            neighbors: std::array::from_fn(|i| bits_of(neighbors, i)),
            derived: bits_of(&cdfs.cfl_index, 1),
            scaled: bits_of(&cdfs.cfl_index, 0),
            signs: std::array::from_fn(|i| bits_of(&cdfs.cfl_sign, i)),
            factors: std::array::from_fn(|context| {
                std::array::from_fn(|i| bits_of(&cdfs.cfl_alpha[context], i))
            }),
        }
    }

    /// The bits for the modes of a block.
    pub fn of(&self, luma_mode: Mode, modes: &Modes) -> f32 {
        let Some(from_luma) = modes.from_luma else {
            let is_same =
                |&index: &usize| choose_chroma_mode(luma_mode, index) == modes.chroma_mode;
            let index = (0..13).find(is_same).unwrap_or(12);
            return self.from_luma[0] + self.modes[index];
        };
        self.from_luma[1]
            + match from_luma {
                ChromaFromLuma::Filtered(neighbor) => self.filtered[1] + self.neighbors[neighbor],
                ChromaFromLuma::Derived => self.filtered[0] + self.derived,
                ChromaFromLuma::Scaled(factors) => {
                    let signs = factors.map(|factor: i32| match factor {
                        0 => 0,
                        ..0 => 1,
                        _ => 2,
                    });
                    let mut bits = self.signs[3 * signs[0] + signs[1] - 1];
                    for (i, factor) in factors.into_iter().enumerate().filter(|(_, f)| *f != 0) {
                        let context = (signs[i] - 1) * 3 + signs[1 - i];
                        bits += self.factors[context][factor.unsigned_abs() as usize - 1];
                    }
                    self.filtered[0] + self.scaled + bits
                }
            }
    }
}

/// The luma mode at the place of a block, and the change of its angle.
fn luma_mode(tile: &Tile<Search>, block: &Block) -> (Mode, i8) {
    let info = &tile.output.blocks[(block.row, block.column)];
    (info.mode, info.angle_delta)
}

/// A block that is predicted in some way.
fn with_modes(block: &Block, luma: (Mode, i8), modes: &Modes) -> Block {
    let mut block = *block;
    modes.apply(&mut block);
    block.chroma_angle_delta = if modes.chroma_mode == luma.0 { luma.1 } else { 0 };
    block
}

/// A block whose ways to predict it are compared.
struct Estimator {
    block: Block,
    chroma: ChromaBlock,
    luma: (Mode, i8),
    size: TxSize,
    around: Around,
    bits: ModeBits,
}

impl Estimator {
    /// Predicts the block in both planes, and transforms the differences. The result is in the
    /// first two lists of coefficients. Gives an estimate of what they cost, and all other costs.
    fn estimate(&self, tile: &mut Tile<Search>, modes: &Modes) -> (f32, f32) {
        let size = self.size;
        let block = with_modes(&self.block, self.luma, modes);
        let area = size.coded().width() * size.coded().height();
        let mut estimate = 0.0;
        let mut rest = self.bits.of(self.luma.0, modes);
        for plane in 1..3 {
            tile.predict_chroma_from(&block, &self.chroma, plane, &self.around, size);
            self.subtract(tile, plane);
            let search = &mut tile.symbols;
            rest += search.shrink(size, plane);
            let output = &mut search.coefficients[plane - 1][..];
            transform(size, TxType::DctDct, &search.shrunk[..], output, &mut search.buffers);
            let factor = search.scales[plane].log_factor;
            let matrix = search.segments.matrix(search.segment, plane, size);
            estimate += cost_of_visible(&output[..area], matrix, factor);
        }
        (estimate, rest)
    }

    /// Puts the differences between the source and the prediction in a plane into `whole`.
    fn subtract(&self, tile: &mut Tile<Search>, plane: usize) {
        let Around { x, y, width, height, .. } = self.around;
        let search = &mut tile.symbols;
        let rows = search.whole.chunks_exact_mut(width).take(height);
        for (i, row) in rows.enumerate() {
            let source = search.source[plane].row(y + i, x..x + width);
            let predicted = tile.output.planes[plane].row(y + i, x..x + width);
            for ((difference, &source), &predicted) in row.iter_mut().zip(source).zip(predicted) {
                *difference = f32::from(source as i16 - predicted as i16);
            }
        }
    }
}

/// Finds the best factors for a prediction from luma. Gives nothing if none of the factors helps.
pub fn find_factors(tile: &Tile<Search>, block: &Block, around: &Around) -> Option<[i32; 2]> {
    let &Around { x, y, width, height, .. } = around;
    let reference = tile.luma_reference(block, &tile.output.planes[0]);
    let mut sums = [0; 3];
    let mut squares = 0;
    let mut products = [0; 2];
    let mut luma = [0; 64];
    for i in 0..height {
        reference.reduce_row(around, i, &mut luma);
        let luma = &luma[..width];
        let (mut sum, mut square) = (0, 0u32);
        for &value in luma {
            sum += i32::from(value);
            square += (i32::from(value) * i32::from(value)) as u32;
        }
        sums[0] += i64::from(sum);
        squares += i64::from(square);
        for plane in 0..2 {
            let source = tile.symbols.source[plane + 1].row(y + i, x..x + width);
            let (mut sum, mut product) = (0, 0);
            for (&value, &luma) in source.iter().zip(luma) {
                sum += i32::from(value);
                product += i32::from(value as i16) * i32::from(luma);
            }
            sums[plane + 1] += i64::from(sum);
            products[plane] += i64::from(product);
        }
    }
    let area = (width * height) as i64;
    let variance = squares * area - sums[0] * sums[0];
    if variance <= 0 {
        return None;
    }
    let factors = [0, 1].map(|plane| {
        let shared = products[plane] * area - sums[0] * sums[plane + 1];
        // The luma values are eight times as large, and so is the unit of the factors.
        (64.0 * shared as f64 / variance as f64).round().clamp(-8.0, 8.0) as i32
    });
    (factors != [0; 2]).then_some(factors)
}

/// Looks at all blocks of the color planes in a superblock.
pub fn draft_chroma(tile: &mut Tile<Search>, root: &Part) {
    let mut draft = std::mem::take(&mut tile.symbols.chroma_draft);
    if draft.found.is_empty() {
        let tools = &tile.sequence.partition;
        let count = if tools.extended { 5 } else { 3 };
        draft.blocks = Blocks::new(&Partition::ALL[1..count], tools.max_aspect_ratio, 8);
        let strictness = tile.symbols.effort.chroma_strictness;
        draft.details = DetailCheck::new(&draft.blocks, tile.layout.shifts(), strictness);
        let found = Found { costs: [[TOO_MUCH; 10]; 2], best: [TOO_MUCH; 2] };
        draft.found = vec![found; draft.blocks.nodes.len()];
    }
    copy_rough_samples(tile, (root.row, root.column), root.size);
    let details = &tile.symbols.details[1..3];
    let (shift_x, shift_y) = tile.layout.shifts();
    let (row, column) = ((root.row / 2) >> shift_y, (root.column / 2) >> shift_x);
    draft.details.start(|inner_row, inner_column| {
        details.iter().map(|details| details[(row + inner_row, column + inner_column)]).sum()
    });
    // Whether this is really possible depends on how the superblock is split.
    tile.partition.from_luma = true;
    for number in 0..draft.blocks.nodes.len() {
        visit(tile, &mut draft, root, number);
    }
    tile.symbols.chroma_draft = draft;
}

/// Puts samples that are similar to those of a decoder into a part of the color planes.
pub fn copy_rough_samples(tile: &mut Tile<Search>, (row, column): (usize, usize), size: BlockSize) {
    let (shift_x, shift_y) = tile.layout.shifts();
    let frame = &tile.header.size;
    let columns =
        (4 * column) >> shift_x..(4 * (column + size.columns()).min(frame.columns)) >> shift_x;
    let rows = (4 * row) >> shift_y..(4 * (row + size.rows()).min(frame.rows)) >> shift_y;
    for plane in 1..3 {
        for y in rows.clone() {
            let row = tile.symbols.rough[plane].row(y, columns.clone());
            tile.output.planes[plane].row_mut(y, columns.clone()).copy_from_slice(row);
        }
    }
}

/// Estimates the costs of a block and of the ways to split it.
fn visit(tile: &mut Tile<Search>, draft: &mut Draft, root: &Part, number: usize) {
    let node = &draft.blocks.nodes[number];
    let part = Part::for_draft((root.row + node.row, root.column + node.column), node.size);
    draft.found[number].best = [0.0; 2];
    if !tile.is_visible(&part) {
        return;
    }
    let allowed = tile.allowed_partitions(&part, Tree::Chroma);
    let is_certain = allowed.iter().filter(|&&is_allowed| is_allowed).count() == 1;
    let bits_of_partition = |tile: &mut Tile<Search>, partition: Partition| {
        if is_certain {
            return 0.0;
        }
        tile.symbols.counter.take();
        tile.read_partition(&part, Tree::Chroma, partition);
        tile.symbols.counter.take()
    };
    let mut costs = [[TOO_MUCH; 10]; 2];
    for way in draft.blocks.ways(number) {
        if allowed[way.partition as usize] {
            let bits = bits_of_partition(tile, way.partition);
            let is_whole = node.size == BlockSize::B64X64;
            let allows_from_luma = !is_whole || tile.partition.allows_from_luma(way.partition);
            for (i, costs) in costs.iter_mut().enumerate() {
                let i = if allows_from_luma { i } else { 1 };
                let sum: f32 = way.parts().map(|part| draft.found[part].best[i]).sum();
                costs[way.partition as usize] = sum + bits;
            }
        }
    }
    let is_useful = draft.details.fits(number, node) || ends_early(tile, &part);
    if allowed[Partition::None as usize] && is_useful {
        let bits = bits_of_partition(tile, Partition::None);
        let around = Around {
            top_right: (4 * node.top_right) >> tile.layout.shifts().0,
            bottom_left: (4 * node.bottom_left) >> tile.layout.shifts().1,
            ..Default::default()
        };
        let info = &tile.output.blocks[(part.row, part.column)];
        let (luma, segment) = ((info.mode, info.angle_delta), info.segment);
        tile.symbols.start_block((part.row, part.column), part.size, segment);
        let result = estimate_block(tile, &part, around, luma);
        costs[0][0] = bits + result[0];
        costs[1][0] = bits + result[1];
    }
    let found = &mut draft.found[number];
    found.best = costs.map(|costs| costs.into_iter().fold(TOO_MUCH, f32::min));
    found.costs = costs;
}

/// Whether the frame ends after a small block, so that it cannot be a part of a larger one.
fn ends_early(tile: &Tile<Search>, part: &Part) -> bool {
    let frame = &tile.header.size;
    let is_last = |start, size, end| size == 2 && start % 4 == 0 && start + size >= end;
    is_last(part.row, part.size.rows(), frame.rows)
        || is_last(part.column, part.size.columns(), frame.columns)
}

/// Estimates the cost of a block, and what it is without a prediction from luma.
pub fn estimate_block(
    tile: &mut Tile<Search>,
    part: &Part,
    corners: Around,
    luma: (Mode, i8),
) -> [f32; 2] {
    let block = tile.new_block(part, Tree::Chroma);
    let Some(chroma) = block.chroma else { return [0.0; 2] };
    let (shift_x, shift_y) = tile.layout.shifts();
    let frame = &tile.header.size;
    let size = chroma.plane_size.largest_transform();
    let around = Around {
        x: (4 * chroma.column) >> shift_x,
        y: (4 * chroma.row) >> shift_y,
        width: size.width(),
        height: size.height(),
        has_above: chroma.has_above,
        has_left: chroma.has_left,
        plane_size: ((4 * frame.columns) >> shift_x, (4 * frame.rows) >> shift_y),
        line: 0,
        line_above: 0,
        ..corners
    };
    let bits = ModeBits::new(tile, &block, &chroma, luma.0);
    let estimator = Estimator { block, chroma, luma, size, around, bits };

    let estimate = |tile: &mut Tile<Search>, modes: &Modes| {
        let (estimate, rest) = estimator.estimate(tile, modes);
        estimate + rest
    };
    // Of the other modes, only the most likely one is tried.
    let usual = Modes { chroma_mode: choose_chroma_mode(luma.0, 0), ..Default::default() };
    let mut best = (estimate(tile, &usual), None);
    if tile.sequence.intra.chroma_from_luma && size.width().max(size.height()) <= 64 {
        let factors = find_factors(tile, &estimator.block, &estimator.around);
        let scaled = factors.map(ChromaFromLuma::Scaled);
        for from_luma in scaled.into_iter().chain([ChromaFromLuma::Derived]) {
            let modes = Modes { from_luma: Some(from_luma), ..Default::default() };
            let cost = estimate(tile, &modes);
            if cost < best.0 {
                best = (cost, Some(modes));
            }
        }
    }

    // Looks closer at both.
    let cost_of = |tile: &mut Tile<Search>, modes: &Modes| {
        let (_, rest) = estimator.estimate(tile, modes);
        rest + cost_of_chroma(tile, size)
    };
    let without = cost_of(tile, &usual);
    let with = best.1.map_or(TOO_MUCH, |modes| cost_of(tile, &modes));
    // There is no symbol for this if it is not possible.
    let result = [with.min(without), without - estimator.bits.from_luma[0]];
    copy_rough_samples(tile, (part.row, part.column), part.size);
    result
}

/// Sorts the ways to predict the color planes of a block by an estimate of their costs. The luma
/// samples and the luma mode with the change of its angle are known.
pub fn rank_modes(tile: &mut Tile<Search>, block: &Block, luma: (Mode, i8)) -> Vec<(f32, Modes)> {
    let Some(chroma) = block.chroma else { return Vec::new() };
    let (can_scale, can_filter) = tile.can_predict_from_luma(block, &chroma);
    let size = chroma.plane_size.largest_transform();
    let (shift_x, shift_y) = tile.layout.shifts();
    let place = (chroma.column >> shift_x, chroma.row >> shift_y);
    let around = tile.around(1, place, size, chroma.has_above, chroma.has_left, true);
    let bits = ModeBits::new(tile, block, &chroma, luma.0);
    let estimator = Estimator { block: *block, chroma, luma, size, around, bits };

    let mut ranking: Vec<(f32, Modes)> = Vec::with_capacity(20);
    let mut try_modes = |tile: &mut Tile<Search>, modes: Modes| {
        let (estimate, rest) = estimator.estimate(tile, &modes);
        ranking.push((estimate + rest, modes));
    };
    for index in 0..13 {
        let chroma_mode = choose_chroma_mode(luma.0, index);
        try_modes(tile, Modes { chroma_mode, ..Default::default() });
    }
    if can_scale {
        if let Some(factors) = find_factors(tile, &estimator.block, &estimator.around) {
            let from_luma = Some(ChromaFromLuma::Scaled(factors));
            try_modes(tile, Modes { from_luma, ..Default::default() });
        }
        let from_luma = Some(ChromaFromLuma::Derived);
        try_modes(tile, Modes { from_luma, ..Default::default() });
    }
    if can_filter {
        for neighbor in 0..3 {
            let from_luma = Some(ChromaFromLuma::Filtered(neighbor));
            try_modes(tile, Modes { from_luma, ..Default::default() });
        }
    }
    ranking.sort_by(|a, b| a.0.total_cmp(&b.0));
    ranking
}

/// Finds the best modes for a block of the color planes and encodes it. Gives its cost.
pub fn search_block(tile: &mut Tile<Search>, block: &Block, limit: f32) -> f32 {
    if block.chroma.is_none() {
        return 0.0;
    }
    let luma = luma_mode(tile, block);
    let ranking = rank_modes(tile, block, luma);
    let count = (tile.symbols.effort.chroma_modes).min(ranking.len());
    let mut comparison = Comparison::new(tile, block.area(), limit);
    for &(_, modes) in &ranking[..count] {
        comparison.start(tile);
        let cost = try_block(tile, block, modes);
        comparison.finish(cost);
    }
    comparison.settle(tile)
}
