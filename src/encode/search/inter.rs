//! Finds the best way to predict blocks from other frames.

use super::blocks::{Blocks, Node, UNITS};
use super::comparison::Comparison;
use super::draft::{adjust, subtract};
use super::estimate::{cost_of_coefficients, cost_of_visible, energy};
use super::motion::{Field, Limits, MotionSearch, MotionSources, SearchedReference, SQUARES};
use super::motion_costs::{Kind, MotionCosts};
use super::previews::{Origin, Previews};
use super::{try_block, Search, TOO_MUCH};
use crate::block::{reference, BlockSize, InterpolationFilter, MotionMode, TxSize, TxType, Vector};
use crate::encode::plan::{Modes, Motion};
use crate::encode::transform::transform;
use crate::motion::scale;
use crate::tile::{Block, Choice, Part, Tile, Tree};

/// The most ways that are remembered for a block.
pub const MOST_WAYS: usize = 4;

/// The filters that a block can choose from.
const FILTERS: [InterpolationFilter; 3] =
    [InterpolationFilter::Regular, InterpolationFilter::Smooth, InterpolationFilter::Sharp];

/// A way to predict a block from another frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Way {
    pub reference: i8,
    pub vector: Vector,
    /// Whether the vector is not that of a block nearby.
    is_new: bool,
    /// What it takes to say all this, and the estimated cost of the block.
    bits: f32,
    cost: f32,
}

/// What was found out about the motion of a block.
#[derive(Clone, Copy, Debug)]
pub struct MovedBlock {
    /// The best ways first.
    pub ways: [Way; MOST_WAYS],
    pub count: usize,
    /// The cost of the block with the first way if it has no coefficients.
    plain: f32,
    /// The cost of luma with coefficients, and of everything else then.
    luma: f32,
    rest: f32,
}

impl MovedBlock {
    /// The lowest cost of the block.
    pub fn cost(&self) -> f32 {
        self.plain.min(self.luma + self.rest)
    }
}

/// What is known about 8x8 samples in or around the superblock.
#[derive(Clone, Copy, Debug)]
struct Cell {
    /// Whether they are in the same tile.
    exists: bool,
    /// The number of the reference, or a negative number without motion.
    reference: i8,
    vector: Vector,
    is_new: bool,
    /// Whether the block has no coefficients.
    is_plain: bool,
}

const OUTSIDE: Cell = Cell {
    exists: false,
    reference: reference::NONE,
    vector: Vector { y: 0, x: 0 },
    is_new: false,
    is_plain: false,
};

/// The estimates for the motion of a superblock, and what they need.
pub struct MotionDraft {
    search: MotionSearch,
    /// What was found for each of the references.
    fields: Vec<Field>,
    previews: Previews,
    costs: Option<MotionCosts>,
    /// The best blocks so far, with those above and on the left at index 0.
    cells: [[Cell; SQUARES + 1]; SQUARES + 1],
    ways: Vec<Way>,
    /// Room for the samples of a color plane.
    color: Box<[u16; 64 * 64]>,
}

impl Default for MotionDraft {
    fn default() -> Self {
        MotionDraft {
            search: MotionSearch::default(),
            fields: Vec::new(),
            previews: Previews::default(),
            costs: None,
            cells: [[OUTSIDE; SQUARES + 1]; SQUARES + 1],
            ways: Vec::new(),
            color: Box::new([0; 64 * 64]),
        }
    }
}

/// Vectors that a block can take from others nearby.
struct NearVectors {
    list: [Vector; 6],
    count: usize,
    /// The context for the symbols that say how the vector is given.
    context: usize,
}

impl NearVectors {
    fn add(&mut self, vector: Vector, most: usize) {
        if self.count < most && !self.list[..self.count].contains(&vector) {
            self.list[self.count] = vector;
            self.count += 1;
        }
    }
}

/// How much one absolute difference between samples costs compared to the step between levels.
const DIFFERENCE_PRICE: f32 = 3.0;

fn sources<'a>(tile: &Tile<Search<'a>>) -> &'a MotionSources<'a> {
    tile.symbols.motion_sources.expect("there are references")
}

impl MotionDraft {
    /// Finds vectors for all blocks of a superblock.
    pub fn prepare(&mut self, tile: &mut Tile<Search>, root: &Part, blocks: &Blocks) {
        let sources = sources(tile);
        if self.fields.is_empty() {
            self.search = MotionSearch::new(blocks);
            self.fields.resize_with(sources.references.len(), Field::default);
        }
        let costs = self.costs.insert(MotionCosts::new(&tile.cdfs));
        self.previews.start();
        load_cells(&mut self.cells, tile, root);

        let place = (4 * (root.row + tile.place.first_row), 4 * root.column);
        let search = &mut self.search;
        search.start(sources.current, place);
        let bit_depth = tile.sequence.info.bit_depth;
        let step = tile.symbols.segments.usual_steps[0] / f32::from(1u16 << (bit_depth - 8));
        search.prices.clear();
        search.prices.extend(blocks.nodes.iter().map(|node| {
            let place = (root.row + node.row, root.column + node.column);
            if !tile.is_visible(&Part::for_draft(place, node.size)) {
                return 0.0;
            }
            let weight = Search::average(tile.symbols.weights, place, node.size);
            DIFFERENCE_PRICE * weight.sqrt() / step
        }));

        let effort = &tile.symbols.effort;
        let limits = Limits { whole: effort.vectors, centers: effort.centers };
        let largest = blocks.nodes.len() - 1;
        for (i, reference) in sources.references.iter().enumerate() {
            let mut starts = vec![Vector::default()];
            let mut add = |vector: Vector| {
                if !starts.contains(&vector) {
                    starts.push(vector);
                }
            };
            let cells = &self.cells;
            let around = || cells[0].iter().chain(cells[1..].iter().map(|row| &row[0]));
            let is_same = |cell: &&Cell| cell.reference == reference.number;
            around().filter(is_same).for_each(|cell| add(cell.vector));
            search.expected.clone_from(&starts);
            search.expected.truncate(8);
            let mut add = |vector: Vector| {
                if !starts.contains(&vector) {
                    starts.push(vector);
                }
            };
            for cell in around().filter(|cell| cell.reference >= 0 && !is_same(cell)) {
                let find = |other: &&SearchedReference| other.number == cell.reference;
                if let Some(other) = sources.references.iter().find(find) {
                    add(scale(cell.vector, reference.distance, other.distance));
                }
            }
            for (field, other) in self.fields[..i].iter().zip(&sources.references) {
                for node in largest.saturating_sub(16)..=largest {
                    if let Some(&vector) = field.vectors.get(usize::from(field.best[node])) {
                        add(scale(vector, reference.distance, other.distance));
                    }
                }
            }
            let field = &mut self.fields[i];
            search.run(reference, &costs.vectors, field, starts.into_iter(), limits);
        }
    }

    /// Estimates what a block costs that comes from another frame. Its cost with an intra mode
    /// does not matter here.
    pub fn estimate(
        &mut self,
        tile: &mut Tile<Search>,
        root: (usize, usize),
        (number, node): (usize, &Node),
    ) -> Option<MovedBlock> {
        let sources = sources(tile);
        let count = tile.header.inter.as_ref()?.references.len();
        let last = tile.header.inter.as_ref()?.vector_bits;
        let mut ways = std::mem::take(&mut self.ways);
        ways.clear();
        let near = self.cells_around(node);
        let place = ((node.row, node.column), (node.size.rows(), node.size.columns()));
        for (i, reference) in sources.references.iter().enumerate() {
            let vectors = self.near_vectors(&near, sources, i, last + 1);
            let costs = self.costs.as_ref()?;
            let uses = |number: usize| {
                near.iter().flatten().take(2).filter(|cell| cell.reference == number as i8).count()
            };
            let reference_bits = costs.of_reference(reference.number as usize, count, uses);
            let known = &vectors.list[..vectors.count];
            for (index, &vector) in known.iter().enumerate() {
                let bits = reference_bits + costs.of_kind(vectors.context, Kind::Near(index), last);
                let nearest = nearest_quarter(vector);
                let field = &mut self.fields[i];
                let found = self.search.attempt(reference.samples, &costs.vectors, field, nearest);
                let Some(found) = found else { continue };
                let differences = &self.fields[i].differences[found];
                let cost = bits + self.search.cost_of(differences, number, place.0, place.1);
                let reference = reference.number;
                ways.push(Way { reference, vector, is_new: false, bits, cost });
            }
            let field = &self.fields[i];
            let Some(&vector) = field.vectors.get(usize::from(field.best[number])) else {
                continue;
            };
            if known.contains(&vector) {
                continue;
            }
            let bits_from = |(index, &expected): (usize, &Vector)| {
                costs.vectors.bits(vector + -expected)
                    + costs.of_kind(vectors.context, Kind::New(index), last)
            };
            let bits = known.iter().enumerate().map(bits_from).fold(TOO_MUCH, f32::min);
            let bits = reference_bits + bits;
            let differences = &field.differences[usize::from(field.best[number])];
            let cost = bits + self.search.cost_of(differences, number, place.0, place.1);
            ways.push(Way { reference: reference.number, vector, is_new: true, bits, cost });
        }

        let costs = self.costs.as_ref()?;
        let context = near.iter().flatten().take(2).filter(|cell| cell.is_plain).count();
        let flags = costs.skip[context];
        let intra = near.iter().flatten().take(2).filter(|cell| cell.reference < 0).count();
        let context = match (near.iter().flatten().take(2).count(), intra) {
            (2, 2) => 3,
            (1, 1) => 2,
            _ => intra,
        };
        let flag = costs.is_inter[context][1];
        ways.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        ways.truncate(tile.symbols.effort.motions);
        let place = (root.0 + node.row, root.1 + node.column);
        let mut best: Option<(f32, Estimate)> = None;
        for way in &mut ways {
            let origin = (way.reference, way.vector, InterpolationFilter::Regular);
            let estimate = self.estimate_luma(tile, place, node.size, origin);
            way.cost = way.bits + (estimate.coded + flags[0]).min(estimate.plain + flags[1]);
            if !best.is_some_and(|best| best.0 <= way.cost) {
                best = Some((way.cost, estimate));
            }
        }
        ways.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        let (_, luma) = best?;
        let way = ways[0];
        let origin = (way.reference, way.vector, InterpolationFilter::Regular);
        let color = self.estimate_color(tile, place, node.size, origin);
        let bits = way.bits + flag;
        let mut found = MovedBlock {
            ways: [Way::default(); MOST_WAYS],
            count: ways.len().min(MOST_WAYS),
            plain: bits + flags[1] + luma.plain + color.plain,
            luma: luma.coded,
            rest: bits + flags[0] + color.coded,
        };
        for (output, way) in found.ways.iter_mut().zip(&ways) {
            *output = *way;
        }
        self.ways = ways;
        Some(found)
    }

    /// Remembers that a block is the best choice for its place so far.
    pub fn remember(&mut self, node: &Node, found: Option<&MovedBlock>) {
        let cell = match found {
            Some(found) => Cell {
                exists: true,
                reference: found.ways[0].reference,
                vector: found.ways[0].vector,
                is_new: found.ways[0].is_new,
                is_plain: found.plain < found.luma + found.rest,
            },
            None => Cell { exists: true, ..OUTSIDE },
        };
        let columns = node.column / 2 + 1..(node.column + node.size.columns()) / 2 + 1;
        for row in &mut self.cells[node.row / 2 + 1..(node.row + node.size.rows()) / 2 + 1] {
            row[columns.clone()].fill(cell);
        }
    }

    /// The cells next to a block, in the order in which they matter.
    fn cells_around(&self, node: &Node) -> [Option<Cell>; 4] {
        let (row, column) = (node.row / 2, node.column / 2);
        let (rows, columns) = (node.size.rows() / 2, node.size.columns() / 2);
        let cells = [
            self.cells[row + rows][column],
            self.cells[row][column + columns],
            self.cells[row + 1][column],
            self.cells[row][column + 1],
        ];
        let mut near = [None; 4];
        let existing = cells.into_iter().filter(|cell| cell.exists);
        near.iter_mut().zip(existing).for_each(|(near, cell)| *near = Some(cell));
        near
    }

    /// Vectors that a block with some reference will likely be able to take from others.
    fn near_vectors(
        &self,
        near: &[Option<Cell>; 4],
        sources: &MotionSources,
        number: usize,
        most: usize,
    ) -> NearVectors {
        let own = &sources.references[number];
        let mut vectors = NearVectors { list: [Vector::default(); 6], count: 0, context: 0 };
        let mut has_new = false;
        let mut same = 0;
        for cell in near.iter().flatten().filter(|cell| cell.reference == own.number) {
            vectors.add(cell.vector, most);
            has_new |= cell.is_new;
            same += 1;
        }
        vectors.context = (same as usize).div_ceil(2) + 2 * usize::from(has_new);
        for cell in near.iter().flatten() {
            let is_other = |other: &&SearchedReference| {
                other.number == cell.reference && other.number != own.number
            };
            if let Some(other) = sources.references.iter().find(is_other) {
                vectors.add(scale(cell.vector, own.distance, other.distance), most);
            }
        }
        vectors.add(Vector::default(), most);
        vectors
    }

    /// Estimates what luma costs for a block with some motion.
    fn estimate_luma(
        &mut self,
        tile: &mut Tile<Search>,
        place: (usize, usize),
        size: BlockSize,
        origin: Origin,
    ) -> Estimate {
        let samples = self.previews.get(tile, place, size, origin);
        let size = size.largest_transform();
        let mut estimate = compare(&mut tile.symbols, 0, (4 * place.1, 4 * place.0), size, samples);
        estimate.coded = adjust(estimate.coded, size);
        estimate
    }

    /// The same for the color planes.
    fn estimate_color(
        &mut self,
        tile: &mut Tile<Search>,
        (row, column): (usize, usize),
        size: BlockSize,
        origin: Origin,
    ) -> Estimate {
        let mut sum = Estimate::default();
        let (shift_x, shift_y) = tile.layout.shifts();
        let size = TxSize::new(
            size.largest_transform().width_log2() - shift_x,
            size.largest_transform().height_log2() - shift_y,
        );
        let place = ((4 * column) >> shift_x, (4 * row) >> shift_y);
        for plane in 1..tile.layout.planes() {
            let sides = (size.width(), size.height());
            tile.preview((plane, place), sides, origin, &mut self.color[..]);
            let estimate = compare(&mut tile.symbols, plane, place, size, &self.color[..]);
            sum.coded += estimate.coded.min(estimate.plain) + 1.0;
            sum.plain += estimate.plain;
        }
        sum
    }

    /// Finds ways to predict a block whose neighbors are known, starting with the best one.
    fn rank(&mut self, tile: &mut Tile<Search>, block: &Block) -> Vec<(f32, Motion)> {
        let effort = tile.symbols.effort;
        let sources = sources(tile);
        let Some(inter) = &tile.header.inter else { return Vec::new() };
        let last = inter.vector_bits;
        let place = (block.row, block.column);
        let Some(number) = tile.symbols.draft.number(block.row, block.column, block.size) else {
            return Vec::new();
        };
        let found = tile.symbols.draft.find(block.row, block.column, block.size);
        let Some(found) = found.and_then(|found| found.motion) else { return Vec::new() };
        let found = &found.ways[..found.count];
        let mut numbers: Vec<i8> = Vec::with_capacity(4);
        for way in found {
            if !numbers.contains(&way.reference) {
                numbers.push(way.reference);
            }
        }
        for info in tile.neighbors(block) {
            let number = tile.output.motions[info.motion as usize].references[0];
            let is_searched = sources.references.iter().any(|other| other.number == number);
            if is_searched && !numbers.contains(&number) {
                numbers.push(number);
            }
        }

        let mut ways: Vec<(f32, f32, Motion)> = Vec::with_capacity(16);
        let node_place = (block.row % UNITS, block.column % UNITS);
        let sides = (block.size.rows(), block.size.columns());
        for reference in numbers {
            let index = sources.references.iter().position(|other| other.number == reference);
            let Some(index) = index else { continue };
            let expected = tile.expected_vectors(block, reference);
            let expected = &expected[..=last];
            let mut add = |tile: &mut Tile<Search>, motion: Motion| {
                let vector = nearest_quarter(motion.vectors[0]);
                let costs = self.costs.as_ref()?;
                let field = &mut self.fields[index];
                let samples = sources.references[index].samples;
                let found = self.search.attempt(samples, &costs.vectors, field, vector)?;
                let bits = bits_of_motion(tile, block, motion);
                let differences = &self.fields[index].differences[found];
                let cost = bits + self.search.cost_of(differences, number, node_place, sides);
                ways.push((cost, bits, motion));
                Some(())
            };
            let motion_of = |vector: Vector, mode: MotionMode, index: usize| Motion {
                references: [reference, reference::NONE],
                vectors: [vector, Vector::default()],
                mode,
                filter: InterpolationFilter::Regular,
                choice: Choice { indices: [index, 0], ..Choice::default() },
            };
            for (i, &vector) in expected.iter().enumerate() {
                if !expected[..i].contains(&vector) {
                    add(tile, motion_of(vector, MotionMode::Near, i));
                }
            }
            if expected[0] != Vector::default() {
                add(tile, motion_of(Vector::default(), MotionMode::Global, 0));
            }
            for way in found.iter().filter(|way| way.reference == reference) {
                if expected.contains(&way.vector) {
                    continue;
                }
                let costs = self.costs.as_ref().expect("the costs are known");
                let bits = |&index: &usize| {
                    costs.vectors.bits(way.vector + -expected[index]) + index as f32
                };
                let index = (0..expected.len()).min_by(|a, b| bits(a).total_cmp(&bits(b)));
                let index = index.unwrap_or(0);
                // Differences have a precision of a quarter of a sample.
                let difference = way.vector + -expected[index];
                let vector = expected[index] + difference.map(|value| value / 2 * 2);
                add(tile, motion_of(vector, MotionMode::New, index));
            }
        }
        ways.sort_by(|a, b| a.0.total_cmp(&b.0));
        ways.truncate(effort.motions);
        let mut ranking: Vec<(f32, Motion)> = Vec::with_capacity(ways.len() + 2);
        let mut estimate = |tile: &mut Tile<Search>, bits: f32, motion: Motion| {
            let origin = (motion.references[0], motion.vectors[0], motion.filter);
            let luma = self.estimate_luma(tile, place, block.size, origin);
            let color = match block.chroma {
                Some(_) => self.estimate_color(tile, place, block.size, origin),
                None => Estimate::default(),
            };
            bits + (luma.coded + color.coded).min(luma.plain + color.plain)
        };
        for &(_, bits, motion) in &ways {
            let cost = estimate(tile, bits, motion);
            ranking.push((cost, motion));
        }
        ranking.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let Some(&(_, motion)) = ranking.first().filter(|_| effort.motion_filters) {
            if motion.mode != MotionMode::Global {
                for filter in FILTERS.into_iter().skip(1) {
                    let motion = Motion { filter, ..motion };
                    let bits = bits_of_motion(tile, block, motion);
                    let cost = estimate(tile, bits, motion);
                    ranking.push((cost, motion));
                }
                ranking.sort_by(|a, b| a.0.total_cmp(&b.0));
            }
        }
        ranking
    }
}

/// The nearest vector with a precision of a quarter of a sample.
fn nearest_quarter(vector: Vector) -> Vector {
    vector.map(|value| value / 2 * 2)
}

/// Loads the blocks above and on the left of a superblock.
fn load_cells(cells: &mut [[Cell; SQUARES + 1]; SQUARES + 1], tile: &Tile<Search>, root: &Part) {
    *cells = [[OUTSIDE; SQUARES + 1]; SQUARES + 1];
    let cell = |row: usize, column: usize| {
        let info = &tile.output.blocks[(row, column)];
        let motion = &tile.output.motions[info.motion as usize];
        Cell {
            exists: true,
            reference: if info.has_motion() { motion.references[0] } else { reference::NONE },
            vector: motion.vectors[0],
            is_new: motion.mode == MotionMode::New,
            is_plain: info.skip,
        }
    };
    for i in 0..SQUARES {
        if root.row > tile.rows.start && root.column + 2 * i < tile.columns.end {
            cells[0][i + 1] = cell(root.row - 1, root.column + 2 * i);
        }
        if root.column > tile.columns.start && root.row + 2 * i < tile.rows.end {
            cells[i + 1][0] = cell(root.row + 2 * i, root.column - 1);
        }
    }
}

/// The bits that it takes to write the motion of a block.
fn bits_of_motion(tile: &mut Tile<Search>, block: &Block, motion: Motion) -> f32 {
    let mut block = *block;
    Modes { motion: Some(motion), ..Default::default() }.apply(&mut block);
    tile.symbols.counter.take();
    tile.read_inter_modes(&mut block);
    debug_assert_eq!(block.motion.vectors[0], motion.vectors[0]);
    tile.symbols.counter.take()
}

/// What a plane of a block costs with coefficients, and without any.
#[derive(Clone, Copy, Debug, Default)]
struct Estimate {
    coded: f32,
    plain: f32,
}

/// Compares the prediction of a block with the source. The place is a column and a row.
fn compare(
    search: &mut Search,
    plane: usize,
    place: (usize, usize),
    size: TxSize,
    samples: &[u16],
) -> Estimate {
    let is_long = size.width().max(size.height()) > 32;
    let output = if is_long { &mut search.whole[..] } else { &mut search.shrunk[..] };
    subtract(&search.source[plane], place, samples, size, output);
    let plain = energy(&output[..size.width() * size.height()]) * search.scales[plane].weight;
    let lost = if is_long { search.shrink(size, plane) } else { 0.0 };
    let area = size.coded().width() * size.coded().height();
    let factor = search.scales[plane].log_factor;
    // Sharp shapes are often better off without a transform.
    let direct = match is_long {
        true => TOO_MUCH,
        false => cost_of_coefficients(&search.shrunk[..area], factor),
    };
    let output = &mut search.coefficients[0];
    transform(size, TxType::DctDct, &search.shrunk[..], &mut output[..], &mut search.buffers);
    let matrix = search.matrix(plane, size, TxType::DctDct);
    let coded = cost_of_visible(&search.coefficients[0][..area], matrix, factor);
    Estimate { coded: coded.min(direct) + lost, plain }
}

/// Tries to predict a block from other frames. Gives the lowest cost.
pub fn search_block(tile: &mut Tile<Search>, block: &Block, comparison: &mut Comparison) -> f32 {
    debug_assert_eq!(block.tree, Tree::Shared);
    let Some(mut draft) = tile.symbols.motion.take() else { return TOO_MUCH };
    let ways = draft.rank(tile, block);
    tile.symbols.motion = Some(draft);
    let mut best = TOO_MUCH;
    for &(_, motion) in ways.iter().take(tile.symbols.effort.tried_motions) {
        for skip in [false, true] {
            comparison.start(tile);
            let modes = Modes { motion: Some(motion), skip, ..Default::default() };
            let cost = try_block(tile, block, modes);
            comparison.finish(cost);
            best = best.min(cost);
        }
    }
    best
}
