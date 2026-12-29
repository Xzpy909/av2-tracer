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
use super::{try_block, Search, TOO_MUCH};
use crate::block::{reference, BlockSize, InterpolationFilter, TxSize, TxType, Vector};
use crate::encode::plan::Modes;
use crate::encode::transform::transform;
use crate::tile::{Block, Part, Tile, Tree};

/// The most ways that are remembered for a block.
pub const MOST_WAYS: usize = 4;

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
    /// Room for the samples of a plane, and of the second prediction for it.
    mixed: Box<[u16; 64 * 64]>,
    second: Box<[u16; 64 * 64]>,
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
            mixed: Box::new([0; 64 * 64]),
            second: Box::new([0; 64 * 64]),
        }
    }
}

/// How much one absolute difference between samples costs compared to the step between levels.
const DIFFERENCE_PRICE: f32 = 3.0;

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
        }
        self.costs = Some(MotionCosts::new(&tile.cdfs));
        self.previews.start();
        self.cells.load(tile, root);

        let place = (4 * (root.row + tile.place.first_row), 4 * root.column);
        self.search.start(sources.current, place);
        let bit_depth = tile.sequence.info.bit_depth;
        let step = tile.symbols.segments.usual_steps[0] / f32::from(1u16 << (bit_depth - 8));
        self.search.prices.clear();
        self.search.prices.extend(blocks.nodes.iter().map(|node| {
            let place = (root.row + node.row, root.column + node.column);
            if !tile.is_visible(&Part::for_draft(place, node.size)) {
                return 0.0;
            }
            let weight = Search::average(tile.symbols.weights, place, node.size);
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

    /// Estimates what a block costs that comes from other frames. Its cost with an intra mode does
    /// not matter here.
    pub fn estimate(
        &mut self,
        tile: &mut Tile<Search>,
        root: (usize, usize),
        (number, node): (usize, &Node),
    ) -> Option<MovedBlock> {
        let near = self.cells.around(node);
        let mut ways = std::mem::take(&mut self.ways);
        ways.clear();
        self.list_ways(tile, Target::new(number, node), &near, &mut ways);
        ways.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        ways.truncate(tile.symbols.effort.motions);

        let costs = self.costs.as_ref()?;
        let flag = costs.is_inter[near.context_of_inter()][1];
        let [coded, plain] = costs.skip[near.context_of_skip()];
        let place = (root.0 + node.row, root.1 + node.column);
        let mut best: Option<(f32, Estimate)> = None;
        for way in &mut ways {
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
        for (output, way) in found.ways.iter_mut().zip(&ways) {
            *output = *way;
        }
        self.ways = ways;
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
        (first, second): Origins,
    ) -> Estimate {
        let samples = match second {
            Some(second) => {
                let sides = (size.width(), size.height());
                let samples = self.previews.get(tile, place, size, first);
                copy_rows(&mut self.mixed[..], samples, sides);
                mix(&mut self.mixed[..], self.previews.get(tile, place, size, second), sides);
                &self.mixed[..]
            }
            None => self.previews.get(tile, place, size, first),
        };
        let parts = Parts::new(tile, 0, place, size);
        let size = size.largest_transform();
        let place = (4 * place.1, 4 * place.0);
        let estimate = compare(&mut tile.symbols, 0, (place, parts), size, samples);
        Estimate { coded: adjust(estimate.coded, size), ..estimate }
    }

    /// The same for the color planes.
    pub(super) fn estimate_color(
        &mut self,
        tile: &mut Tile<Search>,
        (row, column): (usize, usize),
        size: BlockSize,
        (first, second): Origins,
    ) -> Estimate {
        let mut sum = Estimate::default();
        let (shift_x, shift_y) = tile.layout.shifts();
        let block_size = size;
        let size = TxSize::new(
            size.largest_transform().width_log2() - shift_x,
            size.largest_transform().height_log2() - shift_y,
        );
        let place = ((4 * column) >> shift_x, (4 * row) >> shift_y);
        for plane in 1..tile.layout.planes() {
            let sides = (size.width(), size.height());
            tile.preview((plane, place), sides, first, &mut self.mixed[..]);
            if let Some(second) = second {
                tile.preview((plane, place), sides, second, &mut self.second[..]);
                mix(&mut self.mixed[..], &self.second[..], sides);
            }
            let parts = Parts::new(tile, plane, (row, column), block_size);
            let samples = &self.mixed[..];
            let estimate = compare(&mut tile.symbols, plane, (place, parts), size, samples);
            sum.coded += estimate.coded.min(estimate.plain) + 1.0;
            sum.plain += estimate.plain;
        }
        sum
    }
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
        Some(parts) => parts.energy(search.weights, differences) * scale.usual_weight,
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

/// Tries to predict a block from other frames. Gives the lowest cost.
pub fn search_block(tile: &mut Tile<Search>, block: &Block, comparison: &mut Comparison) -> f32 {
    debug_assert_eq!(block.tree, Tree::Shared);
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
        let partitions = tx_partitions(block, tile.sequence.transform.reduced_partitions);
        let count = tile.symbols.effort.motion_transforms;
        for tx_partition in (1..=count).filter(|&partition| partitions[partition]) {
            attempt(tile, Modes { tx_partition, ..modes }, &mut best);
        }
    }
    best.0
}
