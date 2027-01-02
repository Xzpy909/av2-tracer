//! Estimates what all possible blocks of a superblock cost, before any of them is encoded.
//!
//! The samples that predict a block belong to other blocks, which are not decided yet. This takes
//! samples that are similar to those that a decoder will have. So every block can be looked at
//! alone, and only once for all the ways to split the superblock that contain it.

use super::blocks::{Blocks, DetailCheck, Node, UNITS};
use super::colors::MAX_COLORS;
use super::costs::{LUMA_MODES, TOO_MUCH};
use super::directions::{Directions, FIRST_DIRECTION};
use super::estimate::{cost_of_coefficients, cost_of_visible, LOG_FACTOR};
use super::inter::{MotionDraft, MovedBlock};
use super::lossless::Squares;
use super::survey::Survey;
use super::transforms::{choose_type, Types};
use super::{chroma, copies, estimate, lossless, palettes, Search};
use crate::block::{BlockSize, Partition, TxSize, TxType};
use crate::encode::copies::Offset;
use crate::encode::plan::Modes;
use crate::encode::symbol::bits_of;
use crate::encode::transform::{invert_square, transform};
use crate::grid::Grid;
use crate::predict::{Around, Method};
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
    /// The best place to copy the block from, and the best palette, with their costs. Those of the
    /// palette are only for luma.
    pub copy: Option<(f32, Offset)>,
    pub palette: Option<(f32, palettes::Way)>,
    /// How to predict the block from other frames.
    pub motion: Option<MovedBlock>,
    /// The cost of the color planes if the block is not a copy, as far as they belong to it.
    pub chroma: f32,
}

/// Up to how many modes of a block are looked at closely.
const CLOSER: usize = 4;

/// Intra modes are only looked at if the best prediction from another frame costs more than this: a
/// part of the bits for the details in the block, and some more bits.
const INTRA_DETAILS: f32 = 0.5;
const INTRA_BITS: f32 = 12.0;

/// Without other frames, blocks seem to cost this much before they get a closer look.
const GUESS_DETAILS: f32 = 2.0;
const GUESS_BITS: f32 = 12.0;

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
            copy: None,
            palette: None,
            motion: None,
            chroma: 0.0,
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

    /// The lowest cost of the block with one of its first modes.
    pub fn cost_of_modes(&self) -> f32 {
        let costs = self.costs_of_modes(1.0);
        if self.count > 0 {
            costs[lowest(&costs)] + self.chroma
        } else {
            TOO_MUCH
        }
    }

    /// The lowest cost of the block with a palette.
    pub fn cost_of_palette(&self) -> f32 {
        self.palette.map_or(TOO_MUCH, |palette| palette.0 + self.chroma)
    }

    /// The lowest cost of a copy, a palette, or a prediction from another frame.
    fn special(&self) -> f32 {
        let copy = self.copy.map_or(TOO_MUCH, |copy| copy.0);
        let moved = self.motion.map_or(copy, |motion| motion.cost().min(copy));
        self.cost_of_palette().min(moved)
    }
}

/// Estimates for all blocks of a superblock.
#[derive(Default)]
pub struct Draft {
    blocks: Blocks,
    details: DetailCheck,
    found: Vec<Found>,
    directions: Directions,
    survey: Survey,
    /// The modes of the best blocks so far, with those above and on the left at index 0.
    modes: [[u8; UNITS + 1]; UNITS + 1],
    /// Only for images without any loss.
    pub squares: Squares,
    palettes: palettes::Work,
}

impl Draft {
    /// Finds the block with a place in the superblock and a size.
    pub fn find(&self, row: usize, column: usize, size: BlockSize) -> Option<&Found> {
        self.found.get(self.blocks.find(row, column, size)?)
    }

    /// The number of such a block.
    pub fn number(&self, row: usize, column: usize, size: BlockSize) -> Option<usize> {
        self.blocks.find(row, column, size)
    }

    /// What is known about a block that loses nothing, and its number.
    pub fn lossless(&self, block: &Block) -> (usize, &Found) {
        let number = self.blocks.find(block.row, block.column, block.size);
        let number = number.expect("the draft has all blocks that are tried");
        (number, &self.found[number])
    }

    /// How a block can come from other frames.
    pub fn motion(&self, number: usize) -> Option<MovedBlock> {
        self.found[number].motion
    }

    /// The place and size of a block with some number.
    pub fn node(&self, number: usize) -> &Node {
        &self.blocks.nodes[number]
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
        let has_small_color =
            tree == Tree::Shared && tile.layout.planes() > 1 && tile.layout.shifts() != (0, 0);
        // No blocks that share their color with others, and no tiny ones with motion
        let lowest = if has_small_color || tile.header.inter.is_some() { 8 } else { 4 };
        let (min_side, strictness) = match is_lossless {
            true => (lowest, 0.0),
            false => (effort.min_side.max(lowest), effort.strictness),
        };
        draft.blocks = Blocks::new(&Partition::ALL[1..count], tools.max_aspect_ratio, min_side);
        draft.details = DetailCheck::new(&draft.blocks, (0, 0), strictness);
        let count = draft.blocks.nodes.len();
        draft.found = vec![Found::default(); count];
    }
    if tile.header.inter.is_some() {
        let mut motion = tile.symbols.motion.take().unwrap_or_default();
        motion.prepare(tile, root, &draft.blocks);
        tile.symbols.motion = Some(motion);
    }
    let mut drafter = Drafter { tile, draft: &mut draft, root: *root, tree };
    drafter.prepare();
    if is_lossless {
        let Draft { squares, directions, .. } = &mut *drafter.draft;
        directions.prepare(&drafter.tile.symbols.source[0]);
        squares.measure(drafter.tile, root, directions);
    }
    drafter.survey();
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
        draft.directions.start(rows, columns);
        if tile.header.screen_content {
            draft.palettes.start(&search.source[0], (root.row, root.column));
        }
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

    /// A block as part of the frame.
    fn part(&self, number: usize) -> Part {
        let node = &self.draft.blocks.nodes[number];
        Part::for_draft((self.root.row + node.row, self.root.column + node.column), node.size)
    }

    /// Finds out what it costs to split blocks, and which of them are worth a closer look.
    fn survey(&mut self) {
        let mut survey = std::mem::take(&mut self.draft.survey);
        survey.clear();
        let header = self.tile.header;
        // Copies can have any size, no matter how much detail they have.
        let can_be_copied = header.screen_content || header.inter.is_some();
        for (number, node) in self.draft.blocks.nodes.iter().enumerate() {
            let part = self.part(number);
            if !self.tile.is_visible(&part) {
                survey.add(None, false);
                continue;
            }
            let allowed = self.tile.allowed_partitions(&part, self.tree);
            let is_certain = allowed.iter().filter(|&&is_allowed| is_allowed).count() == 1;
            let mut bits = [TOO_MUCH; 10];
            let ways = self.draft.blocks.ways(number).iter().map(|way| way.partition);
            for partition in ways.chain([Partition::None]).filter(|&way| allowed[way as usize]) {
                self.tile.symbols.counter.take();
                if !is_certain {
                    self.tile.read_partition(&part, self.tree, partition);
                }
                bits[partition as usize] = self.tile.symbols.counter.take();
            }
            let fits = can_be_copied || self.draft.details.fits(number, node);
            survey.add(Some(bits), allowed[Partition::None as usize] && fits);
        }
        if let Some(mut motion) = self.tile.symbols.motion.take() {
            self.compare_motion(&mut survey, &mut motion);
            self.tile.symbols.motion = Some(motion);
        }
        self.draft.survey = survey;
    }

    /// Compares what blocks cost that come from other frames, and lists ways to predict those that
    /// may be good. There is only a rough guess for intra modes.
    fn compare_motion(&mut self, survey: &mut Survey, motion: &mut MotionDraft) {
        let Draft { blocks, details, .. } = &*self.draft;
        let without_motion = |number: usize, node: &Node| match details.fits(number, node) {
            true => GUESS_DETAILS * details.sum(node) + GUESS_BITS,
            false => TOO_MUCH,
        };
        let mut margins = self.tile.symbols.effort.margins;
        if self.tile.header.screen_content {
            // Where there are only a few large differences, they say less about the costs.
            margins = margins.map(|(share, bits)| (2.5 * share, 4.0 * bits));
        }
        let [first, second] = margins;
        for (number, node) in blocks.nodes.iter().enumerate() {
            let cost = motion.cost_of_new_vector((number, node));
            survey.compare(blocks, cost.min(without_motion(number, node)));
        }
        survey.select(blocks, first);
        let root = (self.root.row, self.root.column);
        for (number, node) in blocks.nodes.iter().enumerate() {
            if !survey.is_needed[number] {
                survey.compare(blocks, TOO_MUCH);
                continue;
            }
            let cost = motion.list(self.tile, root, (number, node));
            if survey.compare(blocks, cost.min(without_motion(number, node))) {
                motion.remember_first(number, node);
            }
        }
        survey.select(blocks, second);
    }

    /// Estimates the costs of a block and of the ways to split it.
    fn visit(&mut self, number: usize) {
        let mut found = Found::default();
        if let Some(bits) = self.draft.survey.bits[number] {
            found.partition_bits = bits;
            for way in self.draft.blocks.ways(number) {
                let sum: f32 = way.parts().map(|part| self.draft.found[part].best).sum();
                let partition = way.partition as usize;
                found.costs[partition] = (sum + found.partition_bits[partition]).min(TOO_MUCH);
            }
            found.best = found.costs.iter().copied().fold(TOO_MUCH, f32::min);
            if self.draft.survey.is_needed[number] {
                self.look_at(number, &mut found);
            }
        }
        self.draft.found[number] = found;
    }

    /// Estimates the cost of a block that is not split.
    fn look_at(&mut self, number: usize, found: &mut Found) {
        let node = &self.draft.blocks.nodes[number];
        let (row, column, size) = (node.row, node.column, node.size);
        let fits = self.draft.details.fits(number, node);
        self.tile.symbols.start_draft((self.root.row + row, self.root.column + column), size);
        let is_lossless = self.tile.header.quantization.all_lossless;
        found.motion = self.estimate_motion(number);
        // Most blocks do not need intra modes if there is motion.
        let details = self.draft.details.sum(&self.draft.blocks.nodes[number]);
        let limit = INTRA_DETAILS * details + INTRA_BITS;
        let needs_modes = !found.motion.is_some_and(|motion| motion.cost() < limit);
        let mut cost = match (fits && needs_modes, is_lossless) {
            (false, _) => TOO_MUCH,
            (_, true) => self.choose_lossless(number, found),
            (_, false) => self.estimate_block(number, found),
        };
        let motion = self.tile.symbols.motion.as_ref();
        let node = &self.draft.blocks.nodes[number];
        let intra_bits = motion.map_or(0.0, |motion| motion.bits_of_intra(node));
        if cost < TOO_MUCH {
            found.mode_bits.iter_mut().for_each(|mode_bits| *mode_bits += intra_bits);
            cost += intra_bits;
        }
        if self.tile.header.screen_content && is_lossless {
            self.look_for_repeats(number, found);
        } else if self.tile.header.screen_content {
            if size != BlockSize::B64X64 {
                found.copy = self.estimate_copy(number);
            }
            if needs_modes {
                let palette = self.estimate_palette(number);
                found.palette = palette.map(|(cost, way)| (cost + intra_bits, way));
            }
        }
        if self.has_color() && (found.palette.is_some() || cost < TOO_MUCH) {
            // Blocks with a palette have the first mode.
            let mode = if cost < TOO_MUCH { found.modes[0] } else { 0 };
            found.chroma = self.estimate_chroma(number, mode.into());
        }
        cost = (cost + found.chroma).min(found.special());
        found.costs[0] = found.partition_bits[0] + cost;
        if found.costs[0] < found.best {
            found.best = found.costs[0];
            for modes in &mut self.draft.modes[row + 1..][..size.rows()] {
                modes[column + 1..][..size.columns()].fill(found.modes[0]);
            }
            if let Some(draft) = &mut self.tile.symbols.motion {
                let moved = found.motion.filter(|motion| motion.cost() <= cost);
                draft.remember(&self.draft.blocks.nodes[number], moved.as_ref());
            }
        }
    }

    /// Finds out how a block can be predicted from other frames, if there are any.
    fn estimate_motion(&mut self, number: usize) -> Option<MovedBlock> {
        let mut motion = self.tile.symbols.motion.take()?;
        let node = &self.draft.blocks.nodes[number];
        let root = (self.root.row, self.root.column);
        let found = motion.estimate(self.tile, root, (number, node));
        self.tile.symbols.motion = Some(motion);
        found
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
        let [usual, plain] = self.draft.squares.choices(number);
        let modes = if plain.cost < usual.cost { plain.modes } else { usual.modes };
        found.modes[0] = modes.joint_mode;
        found.count = 1;
        cost
    }

    /// Looks for a place to copy a block from and for a palette, if nothing may get lost.
    fn look_for_repeats(&mut self, number: usize, found: &mut Found) {
        let node = &self.draft.blocks.nodes[number];
        let (size, own) = (node.size, (node.row, node.column));
        let place = (self.root.row + own.0, self.root.column + own.1);
        let planes = self.planes();
        if size != BlockSize::B64X64 && self.tile.symbols.sources.is_some() {
            let places = self.places_to_copy(number);
            found.copy =
                lossless::estimate_copy(self.tile, place, size, planes, places.into_iter());
        }
        if size.width().min(size.height()) < 8 {
            return;
        }
        let work = &mut self.draft.palettes;
        let Some(colors) = work.colors(own, size).filter(|colors| colors.count() > 1) else {
            return;
        };
        let mut block = self.tile.new_block(&Part::for_draft(place, size), self.tree);
        block.lossless = true;
        let Some(way) = palettes::estimate_exact(self.tile, &block, &colors, &mut work.map) else {
            return;
        };
        let node = &self.draft.blocks.nodes[number];
        let mut modes = Modes {
            palette_size: 2,
            skip_coding: size.width().max(size.height()) <= 32,
            ..Default::default()
        };
        let chroma = self.draft.squares.choose_chroma(self.tile, &block, node, &mut modes);
        found.palette = Some((way.cost + self.bits_of_first_mode(number) + chroma, way));
    }

    /// The bits for the first mode.
    fn bits_of_first_mode(&self, number: usize) -> f32 {
        let around = self.modes_around(number);
        let context = around.iter().filter(|&&mode| mode >= FIRST_DIRECTION).count();
        let places = places_of_joint_modes(self.draft.blocks.nodes[number].size, around);
        self.tile.symbols.costs().1.luma[context][usize::from(places[0])]
    }

    /// The number of planes that belong to the blocks.
    fn planes(&self) -> usize {
        if self.tree == Tree::Shared {
            self.tile.layout.planes()
        } else {
            1
        }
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
        self.draft.directions.prepare(&self.tile.symbols.source[0]);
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
                let costs = found.costs_of_modes(scales[class]);
                let i = lowest(&costs);
                if found.special() < costs[i] + found.chroma {
                    continue;
                }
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
        if found.count > 0 || found.motion.is_some() {
            let costs = found.costs_of_modes(scales[self.draft.blocks.nodes[number].class()]);
            let cost = (costs[lowest(&costs)] + found.chroma).min(found.special());
            found.costs[0] = found.partition_bits[0] + cost;
        }
        if found.count > 0 || found.motion.is_some() || found.best > 0.0 {
            found.best = found.costs[lowest(&found.costs)];
        }
    }

    /// Whether the color planes are encoded together with luma, and belong to the draft.
    fn has_color(&self) -> bool {
        let is_lossless = self.tile.header.quantization.all_lossless;
        self.tree == Tree::Shared && self.tile.layout.planes() > 1 && !is_lossless
    }

    /// Estimates the cost of the color planes of a block with some luma mode.
    fn estimate_chroma(&mut self, number: usize, mode: usize) -> f32 {
        let node = &self.draft.blocks.nodes[number];
        let place = (self.root.row + node.row, self.root.column + node.column);
        let part = Part::for_draft(place, node.size);
        let (shift_x, shift_y) = self.tile.layout.shifts();
        let around = Around {
            top_right: (4 * node.top_right) >> shift_x,
            bottom_left: (4 * node.bottom_left) >> shift_y,
            ..Default::default()
        };
        self.tile.partition.from_luma = true;
        chroma::estimate_block(self.tile, &part, around, split_joint_mode(mode))[0]
    }

    /// Estimates the cost of the differences in `shrunk` that a prediction leaves in a plane.
    fn estimate_differences(&mut self, plane: usize, size: TxSize, lost: f32) -> f32 {
        let search = &mut self.tile.symbols;
        let area = size.coded().width() * size.coded().height();
        let factor = search.scales[plane].log_factor;
        // Sharp shapes are often better off without a transform.
        let plain = match size.coded() == size {
            true => cost_of_coefficients(&search.shrunk[..area], factor),
            false => TOO_MUCH,
        };
        let output = &mut search.coefficients[0];
        transform(size, TxType::DctDct, &search.shrunk[..], &mut output[..], &mut search.buffers);
        let matrix = search.matrix(plane, size, TxType::DctDct);
        let cost = cost_of_visible(&search.coefficients[0][..area], matrix, factor);
        let cost = cost.min(plain) + lost;
        if plane == 0 {
            adjust(cost, size)
        } else {
            cost
        }
    }

    /// Puts the differences to the samples in `prediction` into `shrunk`. Gives the cost of what is
    /// lost there.
    fn subtract(&mut self, plane: usize, number: usize) -> f32 {
        let node = &self.draft.blocks.nodes[number];
        let (row, column) = (self.root.row + node.row, self.root.column + node.column);
        let size = node.size.largest_transform();
        let tile = &mut *self.tile;
        let search = &mut tile.symbols;
        let is_long = size.width().max(size.height()) > 32;
        let output = if is_long { &mut search.whole[..] } else { &mut search.shrunk[..] };
        subtract(&search.source[plane], (4 * column, 4 * row), &tile.prediction[..], size, output);
        if is_long {
            search.shrink(size, plane)
        } else {
            0.0
        }
    }

    /// Places that a block could be copied from, with the bits to say where they are.
    fn places_to_copy(&self, number: usize) -> Vec<(Offset, f32)> {
        /// Up to so many places are compared for each block.
        const MAX_PLACES: usize = 16;
        let node = &self.draft.blocks.nodes[number];
        let place = (self.root.row + node.row, self.root.column + node.column);
        let size = node.size;
        let tile = &*self.tile;
        let Some(sources) = &tile.symbols.sources else { return Vec::new() };
        let (y, x) = (4 * place.0, 4 * place.1);
        let (width, height) = (size.width(), size.height());
        let mut offsets: Vec<(Offset, usize)> = Vec::new();
        for offset in sources.repeats.offsets((y, x), (width, height)) {
            match offsets.iter_mut().find(|other| other.0 == offset) {
                Some(entry) => entry.1 += 1,
                None => offsets.push((offset, 1)),
            }
        }
        offsets.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
        // The places that the squares next to the block come from.
        let mut near: [Option<Offset>; 4] = [None; 4];
        let mut before = Vec::with_capacity(4);
        if y > 0 {
            before.extend(sources.repeats.offsets((y - 1, x), (1, 1)));
        }
        if x > 0 {
            before.extend(sources.repeats.offsets((y, x - 1), (1, 1)));
        }
        for (near, offset) in near.iter_mut().zip(before) {
            *near = Some(offset);
        }
        let offsets = offsets.into_iter().take(MAX_PLACES).map(|(offset, _)| offset);
        let offsets =
            offsets.filter(|&offset| copies::is_likely_allowed(tile, place, size, offset));
        let bits = |offset: Offset| match near.contains(&Some(offset)) {
            true => 2.5,
            false => copies::bits_of_offset(offset),
        };
        offsets.map(|offset| (offset, bits(offset))).collect()
    }

    /// Finds the best place to copy a block from, and estimates what that costs.
    fn estimate_copy(&mut self, number: usize) -> Option<(f32, Offset)> {
        let node = &self.draft.blocks.nodes[number];
        let place = (4 * (self.root.row + node.row), 4 * (self.root.column + node.column));
        let size = node.size;
        let (width, height) = (size.width(), size.height());
        let planes = self.planes();
        let mut best: Option<(f32, f32, Offset)> = None;
        for (offset, bits) in self.places_to_copy(number) {
            let tile = &*self.tile;
            let limit = best.map_or(TOO_MUCH, |best| best.0);
            let mut cost = bits;
            for plane in 0..planes {
                let weight = tile.symbols.scales[plane].weight;
                let mut sum = 0;
                for i in 0..height {
                    let mut line = [0; 64];
                    let line = &mut line[..width];
                    copies::load(tile, plane, (place.0 + i, place.1), offset, line);
                    let own = tile.symbols.source[plane].row(place.0 + i, place.1..place.1 + width);
                    sum += copies::squared_error(own, line);
                    if cost + sum as f32 * weight >= limit {
                        break;
                    }
                }
                cost += sum as f32 * weight;
            }
            if cost < limit {
                best = Some((cost, bits, offset));
            }
        }
        let (cost, bits, offset) = best?;
        // It can also be better to encode the differences.
        let transform = size.largest_transform();
        let mut with_differences = bits;
        for plane in 0..planes {
            let mut lines = [[0; 64]; 64];
            for (i, line) in lines.iter_mut().enumerate().take(height) {
                copies::load(self.tile, plane, (place.0 + i, place.1), offset, &mut line[..width]);
            }
            let rows = self.tile.prediction.chunks_exact_mut(64).zip(&lines);
            rows.take(height).for_each(|(row, line)| row[..width].copy_from_slice(&line[..width]));
            let lost = self.subtract(plane, number);
            with_differences += self.estimate_differences(plane, transform, lost);
        }
        Some((cost.min(with_differences), offset))
    }

    /// Finds the best palette for a block, and estimates what that costs.
    fn estimate_palette(&mut self, number: usize) -> Option<(f32, palettes::Way)> {
        let mode_bits = self.bits_of_first_mode(number);
        let node = &self.draft.blocks.nodes[number];
        let size = node.size;
        if size.width().min(size.height()) < 8 {
            return None;
        }
        let work = &mut self.draft.palettes;
        let colors = work.colors((node.row, node.column), size)?;
        if colors.count() < 2 {
            return None;
        }
        let place = (self.root.row + node.row, self.root.column + node.column);
        let block = self.tile.new_block(&Part::for_draft(place, size), self.tree);
        let way = palettes::estimate(self.tile, &block, &colors, &mut work.map)?;
        // It can also be better to encode the differences.
        for (line, map) in self
            .tile
            .prediction
            .chunks_exact_mut(64)
            .zip(work.map.chunks_exact(64))
            .take(size.height())
        {
            for (sample, &color) in line.iter_mut().zip(map) {
                *sample = way.palette.list[usize::from(color) % MAX_COLORS];
            }
        }
        let lost = self.subtract(0, number);
        let rest = self.estimate_differences(0, size.largest_transform(), lost);
        Some((mode_bits + way.cost.min(way.bits + rest), way))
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
        subtract(&search.source[0], (x, y), &tile.prediction[..], size, output);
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
pub fn adjust(estimate: f32, size: TxSize) -> f32 {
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

/// The differences between samples and their prediction, which has rows of 64. The place is a column
/// and a row.
pub fn subtract(
    source: &Grid<u16>,
    (x, y): (usize, usize),
    prediction: &[u16],
    size: TxSize,
    output: &mut [f32],
) {
    let (width, height) = (size.width(), size.height());
    let source = (source.tail(y, x), source.stride());
    estimate::subtract(source, (prediction, 64), width, &mut output[..width * height]);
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
