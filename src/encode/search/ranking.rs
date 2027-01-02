//! Ranks the ways to predict a block from other frames, once it is known what is around it.

use super::inter::{nearest_quarter, origins, sources, Estimate, MotionDraft, Way};
use super::motion::Target;
use super::pairs::base_of;
use super::Search;
use crate::block::{reference, InterpolationFilter, MotionMode, Vector};
use crate::encode::plan::{Modes, Motion};
use crate::tile::{Block, Choice, Tile};

/// The filters that are only tried for the best motion of a block.
const OTHER_FILTERS: [InterpolationFilter; 2] =
    [InterpolationFilter::Smooth, InterpolationFilter::Sharp];

/// A way to predict a block, with estimates for its cost.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub motion: Motion,
    /// The cost with coefficients, and without any.
    pub coded: f32,
    pub plain: f32,
}

impl Candidate {
    pub fn cost(&self) -> f32 {
        self.coded.min(self.plain)
    }
}

impl MotionDraft {
    /// Finds ways to predict a block from other frames, starting with the best one.
    pub fn rank(&mut self, tile: &mut Tile<Search>, block: &Block) -> Vec<Candidate> {
        let effort = tile.symbols.effort;
        let draft = &tile.symbols.draft;
        let Some(number) = draft.number(block.row, block.column, block.size) else {
            return Vec::new();
        };
        let target = Target::new(number, draft.node(number));
        let Some(found) = draft.motion(number) else { return Vec::new() };
        let motions = self.list_motions(tile, block, found.ways());

        // First compares the samples, then looks closely at the best ways.
        let mut ways: Vec<(f32, f32, Motion)> = Vec::with_capacity(motions.len());
        for mut motion in motions {
            let bits = bits_of_motion(tile, block, &mut motion);
            if let Some(cost) = self.cost_of_differences(tile, target, &motion) {
                ways.push((bits + cost, bits, motion));
            }
        }
        ways.sort_by(|a, b| a.0.total_cmp(&b.0));
        keep_best(&mut ways, effort.motions, |way| way.1);
        let mut ranking = Vec::with_capacity(ways.len() + OTHER_FILTERS.len());
        for (_, bits, motion) in ways {
            ranking.push(self.look_at(tile, block, bits, motion));
        }
        ranking.sort_by(|a, b| a.cost().total_cmp(&b.cost()));
        let best = ranking.first().map(|best| best.motion);
        // Blocks with the motion of the whole frame have no choice.
        if let Some(best) = best.filter(|best| effort.motion_filters && !best.mode.is_global()) {
            for filter in OTHER_FILTERS {
                let mut motion = Motion { filter, ..best };
                let bits = bits_of_motion(tile, block, &mut motion);
                ranking.push(self.look_at(tile, block, bits, motion));
            }
            ranking.sort_by(|a, b| a.cost().total_cmp(&b.cost()));
        }
        ranking
    }

    /// What the differences between a block and its prediction cost, if they are compared without a
    /// transform.
    fn cost_of_differences(
        &mut self,
        tile: &Tile<Search>,
        block: Target,
        motion: &Motion,
    ) -> Option<f32> {
        let sources = &sources(tile).references;
        let [first, second] =
            motion.references.map(|number| sources.iter().position(|other| other.number == number));
        let vectors = motion.vectors.map(nearest_quarter);
        let first = first?;
        let samples = sources[first].samples;
        if let Some(second) = second {
            let sources = [(samples, vectors[0]), (sources[second].samples, vectors[1])];
            return self.search.cost_of_pair(sources, block);
        }
        let (field, costs) = (&mut self.fields[first], self.costs.as_ref()?);
        let found = self.search.attempt(samples, &costs.vectors, field, vectors[0])?;
        Some(self.search.cost_of(&field.differences[found], block))
    }

    /// Estimates what a block costs if it takes some bits to write its motion.
    fn look_at(
        &mut self,
        tile: &mut Tile<Search>,
        block: &Block,
        bits: f32,
        motion: Motion,
    ) -> Candidate {
        let origins = origins(motion.references, motion.vectors, motion.filter);
        let place = (block.row, block.column);
        let luma = self.estimate_luma(tile, place, block.size, origins);
        let color = match block.chroma {
            Some(_) => self.estimate_color(tile, place, block.size, origins),
            None => Estimate::default(),
        };
        let (coded, plain) = (bits + luma.coded + color.coded, bits + luma.plain + color.plain);
        Candidate { motion, coded, plain }
    }

    /// Lists all ways that make sense, given those that were found in the draft.
    pub fn list_motions(&self, tile: &Tile<Search>, block: &Block, found: &[Way]) -> Vec<Motion> {
        // The references of these ways, and those of the blocks around
        let mut wanted: Vec<[i8; 2]> = Vec::with_capacity(8);
        let mut add = |references: [i8; 2]| {
            if !wanted.contains(&references) {
                wanted.push(references);
            }
        };
        found.iter().for_each(|way| add(way.references));
        let is_searched = |number: i8| sources(tile).find(number).is_some();
        for info in tile.neighbors(block) {
            let references = tile.output.motions[info.motion as usize].references;
            if is_searched(references[0])
                && (references[1] == reference::NONE || is_searched(references[1]))
            {
                add(references);
            }
        }
        let mut motions = Vec::with_capacity(32);
        for references in wanted {
            let ways = found.iter().filter(|way| way.references == references);
            if reference::is_other(references[1]) {
                self.list_pairs(tile, block, references, ways, &mut motions);
            } else {
                self.list_singles(tile, block, references[0], ways, &mut motions);
            }
        }
        motions
    }

    /// Lists the ways to give the motion of a block with one reference: the vectors of other
    /// blocks, and those that were found in the draft.
    fn list_singles<'a>(
        &self,
        tile: &Tile<Search>,
        block: &Block,
        number: i8,
        found: impl Iterator<Item = &'a Way>,
        motions: &mut Vec<Motion>,
    ) {
        let expected = tile.expected_vectors(block, number);
        let expected = &expected[..=last_candidate(tile)];
        let references = [number, reference::NONE];
        let motion_of = |vector: Vector, mode: MotionMode, index: usize| {
            motion_of(references, [vector, Vector::default()], mode, [index, 0])
        };
        for (i, vector) in different(expected) {
            motions.push(motion_of(vector, MotionMode::Near, i));
        }
        if expected[0] != Vector::default() {
            motions.push(motion_of(Vector::default(), MotionMode::Global, 0));
        }
        for way in found.filter(|way| !expected.contains(&way.vectors[0])) {
            let (vector, index) = self.find_nearest(way.vectors[0], expected);
            motions.push(motion_of(vector, MotionMode::New, index));
        }
    }

    /// The same for a block with two references.
    fn list_pairs<'a>(
        &self,
        tile: &Tile<Search>,
        block: &Block,
        references: [i8; 2],
        found: impl Iterator<Item = &'a Way>,
        motions: &mut Vec<Motion>,
    ) {
        let last = last_candidate(tile);
        let lists = references.map(|number| tile.expected_vectors(block, number));
        let [first, second] = [&lists[0][..=last], &lists[1][..=last]];
        for (i, a) in different(first) {
            for (j, b) in different(second) {
                motions.push(motion_of(references, [a, b], MotionMode::NearNear, [i, j]));
            }
        }
        // If the first vector is new, both start from the same candidate.
        let both = tile.expected_pairs(block, references);
        let both = &both[..=last];
        let sources = sources(tile);
        let base = match references.map(|number| sources.find(number)) {
            [Some(first), Some(second)] => base_of([first, second]),
            _ => 0,
        };
        for way in found {
            let [a, b] = way.vectors;
            if !second.contains(&b) {
                let (b, j) = self.find_nearest(b, second);
                for (i, a) in different(first) {
                    motions.push(motion_of(references, [a, b], MotionMode::NearNew, [i, j]));
                }
            }
            for (i, &[first, second]) in both.iter().enumerate() {
                if a != first {
                    let vectors = [nearest_from(a, first), second];
                    motions.push(motion_of(references, vectors, MotionMode::NewNear, [i; 2]));
                }
            }
            for (i, &expected) in both.iter().enumerate() {
                let vector = nearest_from(way.vectors[base], expected[base]);
                if vector != expected[base] {
                    // The other one follows from this one, and is corrected later.
                    let mut vectors = expected;
                    vectors[base] = vector;
                    motions.push(motion_of(references, vectors, MotionMode::Joint, [i; 2]));
                }
            }
            let bits = |[first, second]: &[Vector; 2]| {
                self.bits_of_vector(a, *first) + self.bits_of_vector(b, *second)
            };
            let best = lowest(both, bits);
            let vectors = [nearest_from(a, both[best][0]), nearest_from(b, both[best][1])];
            motions.push(motion_of(references, vectors, MotionMode::NewNew, [best; 2]));
        }
    }

    /// Finds the expected vector from which it takes the fewest bits to get to another one. Gives
    /// the nearest vector that a difference can lead to, and the number of the expected one.
    fn find_nearest(&self, vector: Vector, expected: &[Vector]) -> (Vector, usize) {
        let index = lowest(expected, |&expected| self.bits_of_vector(vector, expected));
        (nearest_from(vector, expected[index]), index)
    }

    fn bits_of_vector(&self, vector: Vector, expected: Vector) -> f32 {
        self.costs.as_ref().map_or(0.0, |costs| costs.vectors.bits(vector + -expected))
    }
}

/// Keeps the first ways of a list, and the one that takes the fewest bits. A comparison of samples
/// overrates faint noise. So without that one, blocks in which nothing moves would get tiny motions.
pub fn keep_best<T>(ways: &mut Vec<T>, count: usize, bits: impl Fn(&T) -> f32) {
    let cheapest = (0..ways.len()).min_by(|&a, &b| bits(&ways[a]).total_cmp(&bits(&ways[b])));
    if let Some(cheapest) = cheapest.filter(|&cheapest| cheapest >= count && count > 1) {
        ways.swap(count - 1, cheapest);
    }
    ways.truncate(count);
}

/// The number of the candidate that takes the fewest bits. Later ones take about one more bit each.
fn lowest<T>(candidates: &[T], bits: impl Fn(&T) -> f32) -> usize {
    let bits = |&index: &usize| bits(&candidates[index]) + index as f32;
    (0..candidates.len()).min_by(|a, b| bits(a).total_cmp(&bits(b))).unwrap_or(0)
}

/// Leaves out vectors that are there twice. Gives the others with their numbers.
fn different(vectors: &[Vector]) -> impl Iterator<Item = (usize, Vector)> + '_ {
    let is_first = |&(i, vector): &(usize, Vector)| !vectors[..i].contains(&vector);
    vectors.iter().copied().enumerate().filter(is_first)
}

fn motion_of(
    references: [i8; 2],
    vectors: [Vector; 2],
    mode: MotionMode,
    indices: [usize; 2],
) -> Motion {
    let choice = Choice { indices, ..Choice::default() };
    Motion { references, vectors, mode, filter: InterpolationFilter::Regular, choice }
}

/// The highest number of a candidate that blocks can choose.
fn last_candidate(tile: &Tile<Search>) -> usize {
    tile.header.inter.as_ref().map_or(0, |inter| inter.vector_bits)
}

/// The nearest vector that a difference to the expected one can lead to. Differences have a
/// precision of a quarter of a sample.
fn nearest_from(vector: Vector, expected: Vector) -> Vector {
    expected + nearest_quarter(vector + -expected)
}

/// The bits that it takes to write the motion of a block. This also corrects the vectors if one of
/// them follows from the other.
pub fn bits_of_motion(tile: &mut Tile<Search>, block: &Block, motion: &mut Motion) -> f32 {
    let mut block = *block;
    Modes { motion: Some(*motion), ..Default::default() }.apply(&mut block);
    tile.symbols.counter.take();
    tile.read_inter_modes(&mut block);
    let count = if block.motion.is_pair() { 2 } else { 1 };
    debug_assert!(
        motion.mode == MotionMode::Joint
            || block.motion.vectors[..count] == motion.vectors[..count],
        "{motion:?}"
    );
    motion.vectors = block.motion.vectors;
    tile.symbols.counter.take()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cheapest_way_stays() {
        let keep = |mut ways: Vec<i32>, count: usize| {
            keep_best(&mut ways, count, |&way| (way % 10) as f32);
            ways
        };
        assert_eq!(keep(vec![17, 28, 35, 49, 51, 62], 4), [17, 28, 35, 51]);
        // It is already there, there is place for all, or only for the first one.
        assert_eq!(keep(vec![17, 21, 35, 49], 3), [17, 21, 35]);
        assert_eq!(keep(vec![17, 28], 4), [17, 28]);
        assert_eq!(keep(vec![17, 21], 1), [17]);
        assert_eq!(keep(vec![], 3), []);
    }
}
