//! Finds the best way to predict blocks from other frames.

use super::blocks::{Blocks, Node};
use super::comparison::Comparison;
use super::draft::{adjust, subtract};
use super::errors::Parts;
use super::estimate::{cost_of_coefficients, cost_of_visible, energy};
use super::luma::tx_partitions;
use super::motion::{Field, Limits, MotionSearch, MotionSources, Target};
use super::motion_costs::{Kind, MotionCosts};
use super::neighbors::{Cell, Cells, KnownVectors, Neighbors};
use super::pairs::PairSearch;
use super::previews::{Origin, Previews};
use super::ranking::keep_best;
use super::{try_block, Search, TOO_MUCH};
use crate::block::{reference, BlockSize, InterpolationFilter, TxSize, TxType, Vector};
use crate::encode::plan::{Modes, Motion};
use crate::encode::transform::transform;
use crate::encode::visibility::WEIGHT_SIZE;
use crate::tile::{Block, Part, Tile, Tree};

/// The most ways that are remembered for a block.
pub const MOST_WAYS: usize = 4;

/// The most ways that are looked at closely before that.
const MOST_LISTED: usize = 6;

/// A way to predict a block from one or two other frames.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    /// The second one is `reference::NONE` if there is only one.
    pub references: [i8; 2],
    pub vectors: [Vector; 2],
    /// Which of the vectors are not those of a block nearby.
    pub is_new: [bool; 2],
    /// What it takes to say all this, and the estimated cost of the block.
    pub bits: f32,
    pub cost: f32,
}

impl Default for Way {
    fn default() -> Self {
        Way {
            references: [reference::NONE; 2],
            vectors: [Vector::default(); 2],
            is_new: [false; 2],
            bits: 0.0,
            cost: TOO_MUCH,
        }
    }
}

/// What was found out about the motion of a block.
#[derive(Clone, Copy, Debug)]
pub struct MovedBlock {
    /// The best ways first.
    ways: [Way; MOST_WAYS],
    count: usize,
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

    pub fn ways(&self) -> &[Way] {
        &self.ways[..self.count]
    }
}

/// Where the samples of a block come from: one place in another frame, or two.
pub type Origins = (Origin, Option<Origin>);

pub fn origins(references: [i8; 2], vectors: [Vector; 2], filter: InterpolationFilter) -> Origins {
    let origin = |list: usize| (references[list], vectors[list], filter);
    (origin(0), reference::is_other(references[1]).then(|| origin(1)))
}

/// What a plane of a block costs with coefficients, and without any.
#[derive(Clone, Copy, Debug, Default)]
pub struct Estimate {
    pub coded: f32,
    pub plain: f32,
}

/// The estimates for the motion of a superblock, and what they need.
pub struct MotionDraft {
    pub(super) search: MotionSearch,
    /// What was found for each of the references.
    pub(super) fields: Vec<Field>,
    previews: Previews,
    pub(super) costs: Option<MotionCosts>,
    cells: Cells,
    ways: Vec<Way>,
    /// The best ways to predict each block, and how many there are.
    lists: Vec<([Way; MOST_LISTED], usize)>,
    /// Room for the samples of a plane, and of the second prediction for it.
    mixed: Box<[u16; 64 * 64]>,
    second: Box<[u16; 64 * 64]>,
    /// The differences of a block before they are split.
    differences: Vec<f32>,
}

impl Default for MotionDraft {
    fn default() -> Self {
        MotionDraft {
            search: MotionSearch::default(),
            fields: Vec::new(),
            previews: Previews::default(),
            costs: None,
            cells: Cells::default(),
            ways: Vec::new(),
            lists: Vec::new(),
            mixed: Box::new([0; 64 * 64]),
            second: Box::new([0; 64 * 64]),
            differences: Vec::new(),
        }
    }
}

/// How much one absolute difference between samples costs compared to the step between levels.
const DIFFERENCE_PRICE: f32 = 3.0;

/// How many bits a block with a new vector takes about, besides those for the vector.
const OTHER_BITS: f32 = 2.0;

/// Many blocks find a vector that takes fewer bits. This is about their share on average.
const VECTOR_SHARE: f32 = 0.65;

/// The vectors of so many blocks with one reference are tried with the next one, starting with the
/// largest.
const LARGE_BLOCKS: usize = 17;

pub fn sources<'a>(tile: &Tile<Search<'a>>) -> &'a MotionSources<'a> {
    tile.symbols.motion_sources.expect("there are references")
}

impl MotionDraft {
    /// Finds vectors for all blocks of a superblock.
    pub fn prepare(&mut self, tile: &mut Tile<Search>, root: &Part, blocks: &Blocks) {
        let sources = sources(tile);
        if self.fields.is_empty() {
            self.search = MotionSearch::new(blocks);
            self.fields.resize_with(sources.references.len(), Field::default);
            self.lists.resize(blocks.nodes.len(), Default::default());
        }
        self.costs = Some(MotionCosts::new(&tile.cdfs));
        self.previews.start();
        self.cells.load(tile, root);

        let size = (tile.header.size.rows, tile.header.size.columns);
        self.search.start(sources.current, (root.row, root.column), size);
        let bit_depth = tile.sequence.info.bit_depth;
        let step = tile.symbols.segments.usual_steps[0] / f32::from(1u16 << (bit_depth - 8));
        self.search.prices.clear();
        self.search.prices.extend(blocks.nodes.iter().map(|node| {
            let place = (root.row + node.row, root.column + node.column);
            if !tile.is_visible(&Part::for_draft(place, node.size)) {
                return 0.0;
            }
            let weight = Search::average_weight(&tile.symbols.weights.luma, place, node.size);
            DIFFERENCE_PRICE * weight.sqrt() / step
        }));
        let effort = &tile.symbols.effort;
        let limits = Limits { whole: effort.vectors, centers: effort.centers };
        for number in 0..sources.references.len() {
            self.search_reference(sources, number, limits);
        }
    }

    /// Finds vectors to one of the references. Those for the ones before it are known.
    fn search_reference(&mut self, sources: &MotionSources, number: usize, limits: Limits) {
        let reference = &sources.references[number];
        let mut starts = vec![Vector::default()];
        let mut add = |vector: Vector| {
            if !starts.contains(&vector) {
                starts.push(vector);
            }
        };
        let outside = || self.cells.motions_outside();
        outside().filter(|motion| motion.0 == reference.number).for_each(|motion| add(motion.1));
        self.search.expected.clear();
        self.search.expected.extend(starts.iter().take(8));
        // Most things move evenly.
        let mut add = |vector: Vector| {
            if !starts.contains(&vector) {
                starts.push(vector);
            }
        };
        for (other, vector) in outside().filter(|motion| motion.0 != reference.number) {
            if let Some(other) = sources.find(other) {
                add(reference.derive(vector, other));
            }
        }
        for (field, other) in self.fields[..number].iter().zip(&sources.references) {
            for &best in &field.best[field.best.len().saturating_sub(LARGE_BLOCKS)..] {
                if let Some(&vector) = field.vectors.get(usize::from(best)) {
                    add(reference.derive(vector, other));
                }
            }
        }
        let Some(costs) = &self.costs else { return };
        let field = &mut self.fields[number];
        self.search.run(reference, &costs.vectors, field, starts.into_iter(), limits);
    }

    /// About the lowest cost of a block with a new vector, which comes from the differences between
    /// the samples.
    pub fn cost_of_new_vector(&self, (number, node): (usize, &Node)) -> f32 {
        let block = Target::new(number, node);
        let costs = self.fields.iter().filter_map(|field| {
            let (_, differences) = field.best_for(block)?;
            let bits = field.costs[number] - self.search.cost_of(differences, block);
            Some(VECTOR_SHARE * bits + self.search.cost_of_block(differences, block))
        });
        costs.fold(TOO_MUCH, f32::min) + OTHER_BITS
    }

    /// Lists the best ways to predict a block for `estimate`. They are compared by the differences
    /// between the samples. Gives about the lowest cost.
    pub fn list(
        &mut self,
        tile: &mut Tile<Search>,
        root: (usize, usize),
        (number, node): (usize, &Node),
    ) -> f32 {
        tile.symbols.start_draft((root.0 + node.row, root.1 + node.column), node.size);
        let near = self.cells.around(node);
        let mut ways = std::mem::take(&mut self.ways);
        ways.clear();
        self.list_ways(tile, Target::new(number, node), &near, &mut ways);
        ways.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        let (list, count) = &mut self.lists[number];
        *count = ways.len().min(tile.symbols.effort.motions).min(MOST_LISTED);
        keep_best(&mut ways, *count, |way| way.bits);
        list[..*count].copy_from_slice(&ways);
        self.ways = ways;
        let Some(best) = list[..*count].first() else { return TOO_MUCH };
        let sources = sources(tile);
        let ends = best.references.map(|number| sources.find(number));
        let vectors = best.vectors.map(nearest_quarter);
        let block = Target::new(number, node);
        let cost = match ends {
            [Some(first), Some(second)] => {
                let places = [(first.samples, vectors[0]), (second.samples, vectors[1])];
                self.search.cost_of_block_with_pair(places, block)
            }
            _ => {
                let place =
                    sources.references.iter().position(|end| end.number == best.references[0]);
                let field = place.map(|place| &self.fields[place]);
                let differences = field.and_then(|field| field.differences_for(vectors[0]));
                differences.map(|differences| self.search.cost_of_block(differences, block))
            }
        };
        let flag =
            self.costs.as_ref().map_or(0.0, |costs| costs.is_inter[near.context_of_inter()][1]);
        best.bits + cost.unwrap_or(TOO_MUCH) + flag
    }

    /// Lets the blocks after this one use the best way in its list.
    pub fn remember_first(&mut self, number: usize, node: &Node) {
        let Way { references, vectors, is_new, .. } = self.lists[number].0[0];
        self.cells.fill(node, Cell { references, vectors, is_new, is_plain: false });
    }

    /// Estimates what a block costs that comes from other frames, after the ways to predict it were
    /// listed. Its cost with an intra mode does not matter here.
    pub fn estimate(
        &mut self,
        tile: &mut Tile<Search>,
        root: (usize, usize),
        (number, node): (usize, &Node),
    ) -> Option<MovedBlock> {
        let near = self.cells.around(node);
        let (mut ways, count) = self.lists[number];
        let ways = &mut ways[..count];
        let costs = self.costs.as_ref()?;
        let flag = costs.is_inter[near.context_of_inter()][1];
        let [coded, plain] = costs.skip[near.context_of_skip()];
        let place = (root.0 + node.row, root.1 + node.column);
        let mut best: Option<(f32, Estimate)> = None;
        for way in &mut *ways {
            let origins = origins(way.references, way.vectors, InterpolationFilter::Regular);
            let estimate = self.estimate_luma(tile, place, node.size, origins);
            way.cost = way.bits + (estimate.coded + coded).min(estimate.plain + plain);
            if !best.is_some_and(|best| best.0 <= way.cost) {
                best = Some((way.cost, estimate));
            }
        }
        ways.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        let (_, luma) = best?;
        let way = &ways[0];
        let origins = origins(way.references, way.vectors, InterpolationFilter::Regular);
        let color = self.estimate_color(tile, place, node.size, origins);
        let bits = way.bits + flag;
        let mut found = MovedBlock {
            ways: [Way::default(); MOST_WAYS],
            count: ways.len().min(MOST_WAYS),
            plain: bits + plain + luma.plain + color.plain,
            luma: luma.coded,
            rest: bits + coded + color.coded,
        };
        for (output, way) in found.ways.iter_mut().zip(ways) {
            *output = *way;
        }
        Some(found)
    }

    /// Lists ways to predict a block of the draft, with costs that come from the differences
    /// between the samples.
    fn list_ways(
        &mut self,
        tile: &Tile<Search>,
        block: Target,
        near: &Neighbors,
        ways: &mut Vec<Way>,
    ) {
        let sources = sources(tile);
        let (Some(inter), Some(costs)) = (&tile.header.inter, &self.costs) else { return };
        let (count, last) = (inter.references.len(), inter.vector_bits);
        let popularity = near.popularity(count);
        let is_later = |number: usize| inter.references[number].distance < 0;
        let pair_flags = match inter.pairs {
            true => costs.is_pair[near.context_of_pair(is_later)],
            false => [0.0; 2],
        };

        // For each reference, the vectors of other blocks, and the best new one
        let mut options: Vec<(KnownVectors, Option<Vector>)> = Vec::with_capacity(8);
        for (i, reference) in sources.references.iter().enumerate() {
            let known = near.vectors_to(reference, sources, last + 1);
            let bits =
                pair_flags[0] + costs.of_reference(&popularity, reference.number as usize, count);
            let way = |vector: Vector, is_new: bool, bits: f32, cost: f32| Way {
                references: [reference.number, reference::NONE],
                vectors: [vector, Vector::default()],
                is_new: [is_new, false],
                bits,
                cost: bits + cost,
            };
            let field = &mut self.fields[i];
            for (index, &vector) in known.all().iter().enumerate() {
                let bits = bits + costs.of_kind(known.context, Kind::Near(index), last);
                let nearest = nearest_quarter(vector);
                let found = self.search.attempt(reference.samples, &costs.vectors, field, nearest);
                if let Some(found) = found {
                    let cost = self.search.cost_of(&field.differences[found], block);
                    ways.push(way(vector, false, bits, cost));
                }
            }
            let new = field.best_for(block).filter(|(vector, _)| !known.all().contains(vector));
            if let Some((vector, differences)) = new {
                let bits_from = |(index, &other): (usize, &Vector)| {
                    costs.vectors.bits(vector + -other)
                        + costs.of_kind(known.context, Kind::New(index), last)
                };
                let lowest = known.all().iter().enumerate().map(bits_from);
                let bits = bits + lowest.fold(TOO_MUCH, f32::min);
                ways.push(way(vector, true, bits, self.search.cost_of(differences, block)));
            }
            options.push((known, new.map(|(vector, _)| vector)));
        }
        if !inter.pairs {
            return;
        }
        // The first one must be one of the first three in the header.
        for (i, first) in sources.references.iter().enumerate().take(3) {
            for (j, second) in sources.references.iter().enumerate().skip(i + 1) {
                let numbers = [first.number, second.number];
                let indices = numbers.map(|number| number as usize);
                let is_across = |number: usize| is_later(number) != is_later(indices[0]);
                let bits = costs.of_references(&popularity, indices, count, is_across);
                let search = PairSearch {
                    search: &self.search,
                    costs,
                    block,
                    references: [first, second],
                    bits: pair_flags[1] + bits,
                    known: [options[i].0.all(), options[j].0.all()],
                    new: [options[i].1, options[j].1],
                    context: near.context_of_pair_mode(numbers),
                    last,
                };
                if let Some(way) = search.run() {
                    ways.extend(search.run_joint(&way));
                    ways.extend(search.expected().filter(|other| other.vectors != way.vectors));
                    ways.push(way);
                }
            }
        }
    }

    /// The bits to say that a block of the draft does not come from other frames.
    pub fn bits_of_intra(&self, node: &Node) -> f32 {
        let context = self.cells.around(node).context_of_inter();
        self.costs.as_ref().map_or(0.0, |costs| costs.is_inter[context][0])
    }

    /// Remembers that a block is the best choice for its place so far.
    pub fn remember(&mut self, node: &Node, found: Option<&MovedBlock>) {
        let cell = found.map_or(Cell::STILL, |found| Cell {
            references: found.ways[0].references,
            vectors: found.ways[0].vectors,
            is_new: found.ways[0].is_new,
            is_plain: found.plain < found.luma + found.rest,
        });
        self.cells.fill(node, cell);
    }

    /// Estimates what luma costs for a block with some motion.
    pub(super) fn estimate_luma(
        &mut self,
        tile: &mut Tile<Search>,
        place: (usize, usize),
        size: BlockSize,
        origins: Origins,
    ) -> Estimate {
        let samples = self.predict_luma(tile, place, size, origins);
        let parts = Parts::new(tile, 0, place, size);
        let size = size.largest_transform();
        let place = (4 * place.1, 4 * place.0);
        let estimate = compare(&mut tile.symbols, 0, (place, parts), size, samples);
        Estimate { coded: adjust(estimate.coded, size), ..estimate }
    }

    /// Predicts the luma samples of a block, in rows of 64.
    fn predict_luma(
        &mut self,
        tile: &mut Tile<Search>,
        place: (usize, usize),
        size: BlockSize,
        (first, second): Origins,
    ) -> &[u16] {
        let Some(second) = second else { return self.previews.get(tile, place, size, first) };
        let sides = (size.width(), size.height());
        let samples = self.previews.get(tile, place, size, first);
        copy_rows(&mut self.mixed[..], samples, sides);
        mix(&mut self.mixed[..], self.previews.get(tile, place, size, second), sides);
        &self.mixed[..]
    }

    /// Estimates what the luma coefficients of a block with some motion cost: first for a single
    /// transform, and then for the next ways to split it, if they are possible.
    fn estimate_splits(
        &mut self,
        tile: &mut Tile<Search>,
        block: &Block,
        motion: &Motion,
        is_possible: [bool; SPLITS],
    ) -> [f32; 1 + SPLITS] {
        let origins = origins(motion.references, motion.vectors, motion.filter);
        let mut all = std::mem::take(&mut self.differences);
        let samples = self.predict_luma(tile, (block.row, block.column), block.size, origins);
        let size = block.size.largest_transform();
        let (width, height) = (size.width(), size.height());
        let search = &mut tile.symbols;
        let place = (4 * block.column, 4 * block.row);
        all.resize(width * height, 0.0);
        subtract(&search.source[0], place, samples, size, &mut all);
        let factor = search.scales[0].log_factor;
        let mut costs = [TOO_MUCH; 1 + SPLITS];
        for (number, cost) in costs.iter_mut().enumerate() {
            if number > 0 && !is_possible[number - 1] {
                continue;
            }
            // How many parts are next to each other, and how many there are from top to bottom.
            let (across, down) = [(1, 1), (2, 2), (1, 2), (2, 1)][number];
            let part = TxSize::new(size.width_log2() + 1 - across, size.height_log2() + 1 - down);
            let (part_width, part_height) = (part.width(), part.height());
            let area = part.coded().width() * part.coded().height();
            *cost = 0.0;
            for i in 0..across * down {
                let first = i / across * part_height * width + i % across * part_width;
                let rows = all[first..].chunks(width).take(part_height);
                for (output, row) in search.whole.chunks_exact_mut(part_width).zip(rows) {
                    output.copy_from_slice(&row[..part_width]);
                }
                let lost = search.shrink(part, 0);
                let output = &mut search.coefficients[0][..];
                transform(part, TxType::DctDct, &search.shrunk[..], output, &mut search.buffers);
                let matrix = search.matrix(0, part, TxType::DctDct);
                let coded = cost_of_visible(&search.coefficients[0][..area], matrix, factor);
                *cost += adjust(coded, part) + lost;
            }
        }
        self.differences = all;
        costs
    }

    /// The same for the color planes.
    pub(super) fn estimate_color(
        &mut self,
        tile: &mut Tile<Search>,
        (row, column): (usize, usize),
        size: BlockSize,
        origins: Origins,
    ) -> Estimate {
        let mut sum = Estimate::default();
        let (shift_x, shift_y) = tile.layout.shifts();
        let block_size = size;
        let size = transform_in_plane(size, (shift_x, shift_y));
        let place = ((4 * column) >> shift_x, (4 * row) >> shift_y);
        for plane in 1..tile.layout.planes() {
            let parts = Parts::new(tile, plane, (row, column), block_size);
            let samples = self.predict_color(tile, (plane, place), size, origins);
            let estimate = compare(&mut tile.symbols, plane, (place, parts), size, samples);
            sum.coded += estimate.coded.min(estimate.plain) + 1.0;
            sum.plain += estimate.plain;
        }
        sum
    }

    /// Predicts the samples of a color plane for a block, in rows of 64. The place is a column and
    /// a row there.
    fn predict_color(
        &mut self,
        tile: &mut Tile<Search>,
        place: (usize, (usize, usize)),
        size: TxSize,
        (first, second): Origins,
    ) -> &[u16] {
        let sides = (size.width(), size.height());
        tile.preview(place, sides, first, &mut self.mixed[..]);
        if let Some(second) = second {
            tile.preview(place, sides, second, &mut self.second[..]);
            mix(&mut self.mixed[..], &self.second[..], sides);
        }
        &self.mixed[..]
    }

    /// What the errors of a block cost with some motion and without coefficients. This stops if it
    /// is more than `limit`. The block must have whole parts.
    pub(super) fn cost_of_errors(
        &mut self,
        tile: &mut Tile<Search>,
        block: &Block,
        origins: Origins,
        limit: f32,
    ) -> f32 {
        let place = (block.row, block.column);
        let mut cost = 0.0;
        for plane in 0..tile.layout.planes() {
            let Some(parts) = Parts::new(tile, plane, place, block.size) else { return TOO_MUCH };
            let (shift_x, shift_y) = tile.shifts(plane);
            let size = transform_in_plane(block.size, (shift_x, shift_y));
            let place = ((4 * block.column) >> shift_x, (4 * block.row) >> shift_y);
            let samples = match plane {
                0 => self.predict_luma(tile, (block.row, block.column), block.size, origins),
                _ => self.predict_color(tile, (plane, place), size, origins),
            };
            let Search { source, whole, weights, scales, .. } = &mut tile.symbols;
            subtract(&source[plane], place, samples, size, &mut whole[..]);
            cost += parts.energy(weights.of(plane), &whole[..]) * scales[plane].usual_weight;
            if cost >= limit {
                break;
            }
        }
        cost
    }

    /// How much the errors of a single coefficient cost at most if a block has some motion, but no
    /// coefficients. This looks at transforms with 8x8 samples and at the largest ones. It stops if
    /// it finds more than `limit`.
    pub(super) fn largest_error(
        &mut self,
        tile: &mut Tile<Search>,
        block: &Block,
        origins: Origins,
        limit: f32,
    ) -> f32 {
        let mut largest = 0.0f32;
        for plane in 0..tile.layout.planes() {
            let (shift_x, shift_y) = tile.shifts(plane);
            let size = transform_in_plane(block.size, (shift_x, shift_y));
            let (width, height) = (size.width(), size.height());
            let place = ((4 * block.column) >> shift_x, (4 * block.row) >> shift_y);
            let samples = match plane {
                0 => self.predict_luma(tile, (block.row, block.column), block.size, origins),
                _ => self.predict_color(tile, (plane, place), size, origins),
            };
            let search = &mut tile.symbols;
            subtract(&search.source[plane], place, samples, size, &mut search.whole[..]);
            search.shrink(size, plane);
            let area = size.coded().width() * size.coded().height();
            let output = &mut search.coefficients[0][..];
            transform(size, TxType::DctDct, &search.shrunk[..], output, &mut search.buffers);
            let weight = search.scales[plane].weight;
            largest = largest.max(largest_square(&output[..area]) * weight);

            let weights = search.weights.of(plane);
            let usual_weight = search.scales[plane].usual_weight;
            let mut samples = [0.0; 64];
            for i in 0..width * height / 64 {
                let (row, column) = (8 * (i / (width / 8)), 8 * (i % (width / 8)));
                let place = ((place.1 + row) << shift_y, (place.0 + column) << shift_x);
                let weight = weights[(place.0 / WEIGHT_SIZE, place.1 / WEIGHT_SIZE)];
                if weight == 0.0 {
                    continue;
                }
                let rows = search.whole[row * width + column..].chunks(width);
                for (samples, row) in samples.chunks_exact_mut(8).zip(rows) {
                    samples.copy_from_slice(&row[..8]);
                }
                transform(TxSize::new(3, 3), TxType::DctDct, &samples, output, &mut search.buffers);
                largest = largest.max(largest_square(&output[..64]) * weight * usual_weight);
                if largest > limit {
                    return largest;
                }
            }
        }
        largest
    }

    /// Forgets the predictions for the last superblock.
    pub(super) fn start_previews(&mut self) {
        self.previews.start();
    }
}

/// The square of the largest coefficient.
fn largest_square(coefficients: &[f32]) -> f32 {
    let larger = |largest: f32, &value: &f32| {
        let square = value * value;
        if square > largest {
            square
        } else {
            largest
        }
    };
    coefficients.iter().fold(0.0, larger)
}

/// The largest transform of a block in a plane.
fn transform_in_plane(size: BlockSize, (shift_x, shift_y): (usize, usize)) -> TxSize {
    let size = size.largest_transform();
    TxSize::new(size.width_log2() - shift_x, size.height_log2() - shift_y)
}

/// Copies samples from rows of 64 to others.
fn copy_rows(output: &mut [u16], samples: &[u16], (width, height): (usize, usize)) {
    for (output, samples) in output.chunks_mut(64).zip(samples.chunks(64)).take(height) {
        output[..width].copy_from_slice(&samples[..width]);
    }
}

/// Replaces samples in rows of 64 by the average of them and others.
fn mix(output: &mut [u16], samples: &[u16], (width, height): (usize, usize)) {
    for (output, samples) in output.chunks_mut(64).zip(samples.chunks(64)).take(height) {
        for (output, &sample) in output[..width].iter_mut().zip(&samples[..width]) {
            *output = (*output + sample + 1) >> 1;
        }
    }
}

/// The nearest vector with a precision of a quarter of a sample.
pub fn nearest_quarter(vector: Vector) -> Vector {
    vector.map(|value| value / 2 * 2)
}

/// Compares the prediction of a block with the source. The place is a column and a row, and the parts
/// are those of the block if it has whole ones.
fn compare(
    search: &mut Search,
    plane: usize,
    (place, parts): ((usize, usize), Option<Parts>),
    size: TxSize,
    samples: &[u16],
) -> Estimate {
    let is_long = size.width().max(size.height()) > 32;
    let output = if is_long { &mut search.whole[..] } else { &mut search.shrunk[..] };
    subtract(&search.source[plane], place, samples, size, output);
    let differences = &output[..size.width() * size.height()];
    let scale = &search.scales[plane];
    let average = energy(differences) * scale.weight;
    let plain = match parts {
        Some(parts) => parts.energy(search.weights.of(plane), differences) * scale.usual_weight,
        None => average,
    };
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
    let coded = coded.min(direct) + lost;
    if average == 0.0 {
        return Estimate { coded, plain };
    }
    // This is for the average weight too. The fewer coefficients there are, the more errors stay
    // where they are.
    let share = (1.2 * coded / average).min(1.0);
    Estimate { coded: coded * (1.0 + share * (plain / average - 1.0)), plain }
}

/// How much more another way than the best one may seem to cost, as a part of the cost and in bits,
/// so that it is tried too.
const CLOSE_SHARE: f32 = 0.01;
const CLOSE_BITS: f32 = 3.0;

/// A block is also tried without coefficients if this seems to cost less than so many times as much
/// as with them.
const DOUBTFUL: f32 = 1.5;

/// How many ways to split the transform of a block with motion there are, and how many of them are
/// tried.
const SPLITS: usize = 3;
const TRIED_SPLITS: usize = 2;

/// How much higher than without a split the estimates may be for these ways, so that they are tried.
/// This is a part of what the whole block costs.
const SPLIT_SHARES: [f32; SPLITS] = [0.02, 0.01, 0.01];

/// The best ways to split the transform of a block with motion, as far as estimates can tell, and how
/// much more they cost than no split.
fn splits(tile: &mut Tile<Search>, block: &Block, modes: &Modes) -> Vec<(usize, f32)> {
    let all = tx_partitions(block, tile.sequence.transform.reduced_partitions);
    let count = tile.symbols.effort.motion_transforms;
    let is_possible: [bool; SPLITS] = std::array::from_fn(|i| all[1 + i] && i < count);
    if !is_possible.contains(&true) {
        return Vec::new();
    }
    let Some(motion) = &modes.motion else { return Vec::new() };
    let Some(mut draft) = tile.symbols.motion.take() else { return Vec::new() };
    let costs = draft.estimate_splits(tile, block, motion, is_possible);
    tile.symbols.motion = Some(draft);
    let ways = (1..=SPLITS).filter(|&partition| is_possible[partition - 1]);
    let mut ways: Vec<_> = ways.map(|partition| (partition, costs[partition] - costs[0])).collect();
    ways.sort_by(|a, b| a.1.total_cmp(&b.1));
    ways.truncate(TRIED_SPLITS);
    ways
}

/// Tries to predict a block from other frames. Gives the lowest cost.
pub fn search_block(tile: &mut Tile<Search>, block: &Block, comparison: &mut Comparison) -> f32 {
    debug_assert_eq!(block.tree, Tree::Shared);
    tile.symbols.known_choices.start();
    let cost = try_motions(tile, block, comparison);
    tile.symbols.known_choices.stop();
    cost
}

fn try_motions(tile: &mut Tile<Search>, block: &Block, comparison: &mut Comparison) -> f32 {
    let Some(mut draft) = tile.symbols.motion.take() else { return TOO_MUCH };
    let candidates = draft.rank(tile, block);
    tile.symbols.motion = Some(draft);
    let mut best = (TOO_MUCH, Modes::default());
    let mut attempt = |tile: &mut Tile<Search>, modes: Modes, best: &mut (f32, Modes)| {
        comparison.start(tile);
        let cost = try_block(tile, block, modes);
        comparison.finish(cost);
        if cost < best.0 {
            *best = (cost, modes);
        }
    };
    let lowest = candidates.first().map_or(0.0, |candidate| candidate.cost());
    for candidate in candidates.iter().take(tile.symbols.effort.tried_motions) {
        if candidate.cost() > (1.0 + CLOSE_SHARE) * lowest + CLOSE_BITS {
            break;
        }
        let modes = Modes { motion: Some(candidate.motion), ..Default::default() };
        // The estimates tell quite well whether it is worth it to have coefficients.
        if candidate.coded <= candidate.plain {
            attempt(tile, modes, &mut best);
        }
        if candidate.plain < DOUBTFUL * candidate.coded {
            attempt(tile, Modes { skip: true, ..modes }, &mut best);
        }
    }
    let modes = best.1;
    if best.0 < TOO_MUCH && !modes.skip {
        let whole_cost = best.0;
        for (tx_partition, difference) in splits(tile, block, &modes) {
            if difference <= SPLIT_SHARES[tx_partition - 1] * whole_cost {
                attempt(tile, Modes { tx_partition, ..modes }, &mut best);
            }
        }
    }
    best.0
}
