//! Finds vectors and warps that a block could have. They come from the blocks around it, from
//! earlier frames, and from what was used last.

use super::{Block, Coder, Place, Tile};
use crate::block::{
    reference, BlockInfo, BlockMotion, BlockSize, MotionMode, Vector, EQUAL_WEIGHT,
};
use crate::header::{distance, CandidateOrder, InterHeader};
use crate::motion::{scale, ReferencePair};
use crate::warp::{self, Movement, Warp};
use std::cell::RefCell;

/// The most candidates for a vector.
pub(crate) const MAX_CANDIDATES: usize = 6;

/// The most candidates for a warp.
pub(super) const MAX_WARPS: usize = 4;

/// After this many comparisons, candidates can be there twice.
const MAX_COMPARISONS: usize = 16;

/// The number of steps in a luma sample, as a power of two.
const STEPS_LOG2: u32 = 3;

/// A candidate for the vectors of a block. If there is only one reference, the second one is
/// zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Candidate {
    pub vectors: [Vector; 2],
    /// How often it was found next to the block.
    count: u32,
    /// The weight of the first reference.
    pub weight: i8,
    /// How many rows and columns the block with these vectors is away, or zero if there is none.
    pub place: (isize, isize),
}

impl Default for Candidate {
    fn default() -> Self {
        let vectors = [Vector::default(); 2];
        Candidate { vectors, count: 0, weight: EQUAL_WEIGHT, place: (0, 0) }
    }
}

/// Looks for a value in a list, unless there were too many comparisons already.
fn find<T: PartialEq>(
    mut list: impl ExactSizeIterator<Item = T>,
    value: T,
    comparisons: &mut usize,
    limit: usize,
) -> Option<usize> {
    if *comparisons >= limit {
        return None;
    }
    let count = list.len();
    let found = list.position(|known| known == value);
    *comparisons += found.map_or(count, |index| index + 1);
    found
}

/// The candidates that were found so far.
#[derive(Default)]
struct Candidates {
    list: Vec<Candidate>,
    comparisons: usize,
}

impl Candidates {
    fn find(&mut self, vectors: [Vector; 2]) -> Option<usize> {
        let known = self.list.iter().map(|candidate| candidate.vectors);
        find(known, vectors, &mut self.comparisons, MAX_COMPARISONS)
    }

    fn add(&mut self, candidate: Candidate) {
        if self.list.len() >= MAX_CANDIDATES {
            return;
        }
        match self.find(candidate.vectors) {
            Some(index) => self.list[index].count += candidate.count,
            None => self.list.push(candidate),
        }
    }

    /// Moves the first of the vectors that were found the most to the front.
    fn move_best_to_front(&mut self, count: usize) {
        let mut best = 0;
        for i in 1..count {
            if self.list[i].count > self.list[best].count {
                best = i;
            }
        }
        self.list.swap(0, best);
    }

    /// Adds mixtures of the first vectors.
    fn mix(&mut self) {
        const PAIRS: [(usize, usize); 6] = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)];
        let count = self.list.len();
        for (first, second) in PAIRS.into_iter().filter(|pair| pair.0.max(pair.1) < count) {
            if self.list.len() >= MAX_CANDIDATES {
                break;
            }
            let (first, second) = (self.list[first].vectors, self.list[second].vectors);
            let mixed = |list: usize| Vector { y: first[list].y, x: second[list].x };
            let vectors = [mixed(0), mixed(1)];
            if self.find(vectors).is_none() {
                self.list.push(Candidate { vectors, ..Default::default() });
            }
        }
    }
}

/// Vectors that only come from blocks with other references. They are used if there are not
/// enough candidates.
#[derive(Default)]
struct Derived {
    vectors: Vec<[Vector; 2]>,
    comparisons: usize,
    /// Vectors for only one of two references, with its number.
    halves: Vec<(i8, Vector)>,
    half_comparisons: usize,
}

impl Derived {
    const MAX: usize = 4;
    const MAX_COMPARISONS: usize = 2;

    fn add(&mut self, vectors: [Vector; 2]) {
        let known = self.vectors.iter().copied();
        let found = find(known, vectors, &mut self.comparisons, Self::MAX_COMPARISONS);
        if found.is_none() && self.vectors.len() < Self::MAX {
            self.vectors.push(vectors);
        }
    }
}

/// The last different values, with the newest one at the end.
#[derive(Clone, Copy, Debug, Default)]
struct Recent<T> {
    list: [T; 4],
    count: usize,
}

impl<T: Copy> Recent<T> {
    fn values(&self) -> &[T] {
        &self.list[..self.count]
    }

    /// Moves a value to the end, or adds it if it is not there.
    fn add(&mut self, value: T, is_same: impl Fn(&T) -> bool) {
        let (value, first) = match self.values().iter().position(is_same) {
            Some(index) => (self.list[index], index),
            None if self.count < self.list.len() => {
                self.count += 1;
                (value, self.count - 1)
            }
            None => (value, 0),
        };
        self.list.copy_within(first + 1..self.count, first);
        self.list[self.count - 1] = value;
    }
}

/// References, vectors, and the weight of the prediction from the first reference.
type BankEntry = ([i8; 2], [Vector; 2], i8);

/// The vectors of the last blocks in a row of superblocks, without repetitions.
#[derive(Clone, Default)]
pub(super) struct VectorBank {
    /// There are separate ones for each of the first references, for two common pairs of them,
    /// and for the rest.
    vectors: [Recent<BankEntry>; 9],
    /// How many vectors were added in this superblock.
    added: usize,
    /// How many can still be added, and how many were in the current part of the superblock.
    remaining: usize,
    added_in_part: usize,
}

/// The references as far as they matter for vectors.
fn known_references([first, second]: [i8; 2]) -> [i8; 2] {
    [first, if reference::is_other(second) { second } else { reference::NONE }]
}

impl VectorBank {
    fn index(references: [i8; 2]) -> usize {
        match references {
            [first @ 0..=5, reference::NONE] => first as usize,
            [0, 0] => 6,
            [0, 1] => 7,
            _ => 8,
        }
    }

    fn start_superblock(&mut self) {
        (self.added, self.remaining, self.added_in_part) = (0, 0, 0);
    }

    fn store(&mut self, motion: &BlockMotion) {
        self.added += 1;
        let references = known_references(motion.references);
        let mut vectors = motion.vectors;
        if !motion.is_pair() {
            vectors[1] = Vector::default();
        }
        let bank = &mut self.vectors[Self::index(references)];
        bank.add((references, vectors, motion.weight), |known| {
            (known.0, known.1) == (references, vectors)
        });
    }

    /// Remembers the vectors of a block, if it has some. Small blocks cannot fill the bank alone.
    pub fn add(&mut self, block: &Block, superblock: usize) {
        const MAX_ADDED: usize = 64;
        const MAX_IN_PART: usize = 16;
        if self.added >= MAX_ADDED {
            return;
        }
        let units = superblock / 4;
        let part = units / 8;
        let count = (block.size.columns() / part).max(1) * (block.size.rows() / part).max(1);
        if block.row % units == 0 && block.column % units == 0 {
            self.remaining = count.max(4);
            self.added_in_part = 0;
        } else if block.row % part == 0 && block.column % part == 0 {
            self.remaining += count;
            self.added_in_part = 0;
        }
        if !block.info.has_motion() || self.remaining == 0 || self.added_in_part >= MAX_IN_PART {
            return;
        }
        self.remaining -= 1;
        self.added_in_part += 1;
        self.store(&block.motion);
    }
}

/// The last warps for each reference.
#[derive(Default)]
pub(super) struct WarpBank {
    warps: [Recent<Warp>; 8],
    added: usize,
}

impl WarpBank {
    pub fn add(&mut self, motion: &BlockMotion, count: usize) {
        const MAX_ADDED: usize = 64;
        let references = motion.references.into_iter().zip(motion.warps);
        for (reference, warp) in references.take(count) {
            if self.added < MAX_ADDED && reference::is_other(reference) {
                self.added += 1;
                self.warps[reference as usize].add(warp, |known| known.has_same_shape(&warp));
            }
        }
    }
}

/// What the blocks around a block say about how its motion is given.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ModeContext {
    /// The context for symbols that depend on whether the blocks around have the same reference
    /// and new vectors.
    pub new: usize,
    pub warps: usize,
    /// Whether there are blocks with the first and with the second reference.
    pub has_samples: [bool; 2],
    /// The place of the first block with the same reference.
    pub first_sample: (isize, isize),
}

/// The vectors and warps that a block can choose from.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Choices {
    pub vectors: [Candidate; MAX_CANDIDATES],
    pub warps: [Warp; MAX_WARPS],
    /// The vectors of the motion of the whole frame.
    pub global: [Vector; 2],
}

/// The choices that were found before for a block, by its references and whether there are warps.
/// Encoders need them again and again while they compare the ways to predict a block.
#[derive(Default)]
pub(crate) struct KnownChoices(RefCell<Option<Vec<KnownChoice>>>);

/// The references, whether there are warps, and the choices.
type KnownChoice = ([i8; 2], bool, Choices);

impl KnownChoices {
    /// Remembers all choices from now on. They have to be for the same block until `stop`.
    pub fn start(&self) {
        *self.0.borrow_mut() = Some(Vec::new());
    }

    pub fn stop(&self) {
        *self.0.borrow_mut() = None;
    }

    fn find(&self, references: [i8; 2], wants_warps: bool) -> Option<Choices> {
        let is_right = |known: &&KnownChoice| known.0 == references && known.1 >= wants_warps;
        self.0.borrow().as_ref()?.iter().find(is_right).map(|known| known.2)
    }

    fn add(&self, references: [i8; 2], has_warps: bool, choices: Choices) {
        if let Some(known) = &mut *self.0.borrow_mut() {
            known.push((references, has_warps, choices));
        }
    }
}

/// The search for candidates for one block.
struct Search<'a, S> {
    tile: &'a Tile<'a, S>,
    block: &'a Block,
    inter: Option<&'a InterHeader>,
    references: [i8; 2],
    is_pair: bool,
    /// Whether the block copies from the same frame.
    is_copy: bool,
    pair: Option<ReferencePair>,
    global: [Vector; 2],
    candidates: Candidates,
    derived: Derived,
    warps: Option<Vec<Warp>>,
}

impl<S: Coder> Tile<'_, S> {
    /// Prepares the banks for a superblock. The blocks above it are more likely to matter than
    /// those of the last superblock.
    pub(super) fn start_banks(&mut self, row: usize, column: usize) {
        const MAX_BLOCKS: usize = 4;
        self.vector_bank.start_superblock();
        self.warp_bank.added = 0;
        if self.header.inter.is_none() || row == self.rows.start {
            return;
        }
        let end = (column + self.header.superblock_size / 4).min(self.header.size.columns);
        let mut at = column;
        let mut count = 0;
        while at < end && count < MAX_BLOCKS {
            let info = &self.output.blocks[(row - 1, at & !1)];
            if info.has_motion() {
                count += 1;
                let motion = &self.output.motions[info.motion as usize];
                self.vector_bank.store(motion);
                if motion.kind.is_warp() {
                    self.warp_bank.add(motion, 1);
                }
            }
            at += info.size.columns();
        }
    }

    pub(super) fn is_first_row(&self, block: &Block) -> bool {
        block.row % (self.header.superblock_size / 4) == 0
    }

    /// The block at some distance from another one, in units of four samples.
    fn block_at(&self, block: &Block, (down, right): (isize, isize)) -> Option<&BlockInfo> {
        let row = block.row.checked_add_signed(down)?;
        let column = block.column.checked_add_signed(right)?;
        let is_inside = self.rows.contains(&row) && self.columns.contains(&column);
        is_inside.then(|| &self.output.blocks[(row, column)])
    }

    /// The motion of the block at some distance, if it has one.
    fn motion_at(&self, block: &Block, place: (isize, isize)) -> Option<&BlockMotion> {
        let info = self.block_at(block, place)?;
        info.has_motion().then(|| &self.output.motions[info.motion as usize])
    }

    /// Finds out what the blocks around have in common with a block with these references.
    pub(super) fn mode_context(&self, block: &Block) -> ModeContext {
        let is_first_row = self.is_first_row(block);
        let (columns, rows) = (block.size.columns() as isize, block.size.rows() as isize);
        let mut context = ModeContext::default();
        let mut new_count = 0;
        let references = block.motion.references;
        let pair = self.motion_field.pair;
        let mut check = |place: (isize, isize)| {
            let Some(motion) = self.motion_at(block, place) else { return false };
            if block.motion.is_pair() {
                let is_between = |pair: ReferencePair| {
                    motion.is_interpolated()
                        && references.map(usize::try_from) == [Ok(pair.past), Ok(pair.future)]
                };
                let is_same = motion.references == references || pair.is_some_and(is_between);
                new_count += u32::from(is_same && motion.mode.has_new());
                is_same
            } else {
                let list = motion.references.iter().position(|&known| known == references[0]);
                new_count += u32::from(list.is_some_and(|list| motion.mode.is_new_for(list)));
                list.is_some()
            }
        };
        let left = check((rows - 1, -1)) | check((0, -1));
        let above = check((-1, columns - 1)) | check((-1, 0));
        context.new = usize::from(left) + usize::from(above) + 2 * usize::from(new_count > 0);

        let border = isize::from(is_first_row);
        let mut check = |(down, mut right): (isize, isize)| {
            if down < 0 && is_first_row {
                right -= (block.column & 1) as isize;
            }
            let Some(motion) = self.motion_at(block, (down, right)) else { return };
            if motion.references.contains(&references[0]) {
                if !context.has_samples[0] {
                    context.first_sample = (down, right);
                }
                context.has_samples[0] = true;
                context.warps += usize::from(motion.kind.is_warp());
            }
            context.has_samples[1] |= motion.references.contains(&references[1]);
        };
        check((rows - 1, -1));
        check((-1, (columns - 1 - border).max(0)));
        check((0, -1));
        if columns >= if is_first_row { 4 } else { 2 } {
            check((-1, 0));
        }
        context
    }

    /// Finds vectors that a block with these references could have, starting with the most
    /// likely one, and warps if they are wanted.
    pub(super) fn find_candidates(
        &self,
        block: &Block,
        references: [i8; 2],
        wants_warps: bool,
    ) -> Choices {
        let known = self.symbols.known_choices();
        if let Some(choices) = known.and_then(|known| known.find(references, wants_warps)) {
            return choices;
        }
        let is_copy = references[0] == reference::SAME_FRAME;
        let global = references.map(|number| self.global_vector(block, number));
        let search = Search {
            tile: self,
            block,
            inter: self.header.inter.as_ref(),
            references,
            is_pair: reference::is_other(references[1]),
            is_copy,
            pair: self.motion_field.pair,
            global,
            candidates: Candidates::default(),
            derived: Derived::default(),
            warps: wants_warps.then(Vec::new),
        };
        let choices = search.run();
        if let Some(known) = known {
            known.add(references, wants_warps, choices);
        }
        choices
    }

    /// The vector of a block if it moves like the whole frame.
    fn global_vector(&self, block: &Block, number: i8) -> Vector {
        let Some(inter) = &self.header.inter else { return Vector::default() };
        match inter.global_motion.get(number as usize) {
            Some(warp) if number >= 0 => self.warp_vector(block, warp, inter.precision),
            _ => Vector::default(),
        }
    }

    /// The vector of the center of a block, given its warp.
    pub(super) fn warp_vector(
        &self,
        block: &Block,
        warp: &Warp,
        precision: crate::block::Precision,
    ) -> Vector {
        let (x, y) = block.center();
        let vector = self.limited_vector(block, warp.vector_with(x, y, precision));
        if precision < crate::block::Precision::HALF {
            vector.rounded(precision)
        } else {
            vector
        }
    }

    /// Limits a vector, because there is no need to go far outside the frame.
    pub(super) fn limited_vector(&self, block: &Block, vector: Vector) -> Vector {
        self.limited_at((4 * block.column, 4 * block.row), block.size, vector)
    }

    /// Like `limited_vector`, for a block that starts at a place in luma samples.
    pub(super) fn limited_at(
        &self,
        (x, y): (usize, usize),
        block_size: BlockSize,
        vector: Vector,
    ) -> Vector {
        const MARGIN: i32 = 128;
        let size = &self.header.size;
        let limit = |value: i32, start: usize, length: usize, end: usize| {
            let steps = |units: usize| (units as i32) << (2 + STEPS_LOG2);
            let highest = steps(end) - steps(start) + MARGIN;
            value.clamp(-steps(start + length) - MARGIN, highest)
        };
        let Place { first_row, rows } = self.place;
        Vector {
            y: limit(vector.y, y / 4 + first_row, block_size.rows(), rows),
            x: limit(vector.x, x / 4, block_size.columns(), size.columns),
        }
    }

    /// The vectors to both references of a block that is predicted from a picture between them.
    /// The motion of small parts is known from earlier frames.
    pub(super) fn interpolation_vectors(
        &self,
        motion: &BlockMotion,
        (row, column): (usize, usize),
    ) -> [Vector; 2] {
        let Some(pair) = self.motion_field.pair else { return [motion.vectors[0]; 2] };
        let (width, height) = (motion.size.width(), motion.size.height());
        let has_large_parts = if self.sequence.motion.refines_interpolation {
            width == 256 && height == 256
        } else {
            width >= 16 && height >= 16
        };
        let mask = if has_large_parts { !3 } else { !1 };
        let part = |place: usize, start: u32| start as usize + ((place - start as usize) & mask);
        let (row, column) = (part(row, motion.row), part(column, motion.column));
        let size = &self.header.size;
        let place = ((row / 2).min(size.rows / 2 - 1), (column / 2).min(size.columns / 2 - 1));
        let field = &self.motion_field.vectors;
        match field[place].get() {
            Some((vector, _)) => pair.distances.map(|distance| {
                (scale(vector, distance, pair.between) + motion.vectors[0]).limited()
            }),
            None => [motion.vectors[0].limited(); 2],
        }
    }
}

impl<S: Coder> Search<'_, S> {
    fn run(mut self) -> Choices {
        let (tile, block) = (self.tile, self.block);
        let is_first_row = tile.is_first_row(block);
        let border = isize::from(is_first_row);
        let (columns, rows) = (block.size.columns() as isize, block.size.rows() as isize);
        let order = tile.sequence.motion.candidate_order;
        let is_interpolated = self.references[0] == reference::INTERPOLATED;
        let uses_earlier = self.inter.is_some_and(|inter| inter.temporal_vectors)
            && !self.is_copy
            && !is_interpolated
            && (block.motion.is_skip_mode || self.references[0] != self.references[1]);
        let starts_with_earlier = order != CandidateOrder::Sorted
            && uses_earlier
            && self.references[1] == reference::NONE
            && self.inter.is_some_and(|inter| !inter.has_both_sides())
            && self.distance_to(self.references[0]).abs() <= 2;

        if self.warps.is_some() {
            self.add_corner_warp(false);
            if self.warps.as_ref().is_some_and(Vec::is_empty) && columns <= 16 {
                self.add_corner_warp(true);
            }
        }
        if starts_with_earlier {
            self.add_earlier();
        }
        // The places of blocks next to this one, as the distance in rows and columns.
        let places = [
            Some((rows - 1, -1)),
            Some((-1, (columns - 1 - border).max(0))),
            (rows >= 2).then_some((0, -1)),
            (columns >= if is_first_row { 4 } else { 2 }).then_some((-1, 0)),
            (rows <= 16).then_some((rows, -1)),
            (columns <= 16).then_some((-1, if is_first_row { columns.max(2) } else { columns })),
        ];
        for place in places.into_iter().flatten() {
            self.add_block(place);
        }
        if uses_earlier && !starts_with_earlier {
            self.add_earlier();
        }
        self.add_block((-1, -1 - border));
        let nearest = self.candidates.list.len();
        // Blocks that are a bit farther to the left.
        let right = -3 + if columns == 1 { (block.column & 1) as isize } else { 0 };
        for down in [Some(rows - 1), (rows > 1).then_some(0)].into_iter().flatten() {
            let start = |right| tile.block_at(block, (down, right)).map(|info| info.column);
            if start(right).is_some_and(|column| Some(column) != start(-1)) {
                self.add_block((down, right));
            }
        }
        let is_sorted = match order {
            CandidateOrder::Unchanged => false,
            CandidateOrder::Constrained => !starts_with_earlier && nearest >= 4,
            CandidateOrder::Sorted => true,
        };
        if is_sorted && nearest > 0 {
            self.candidates.move_best_to_front(nearest);
        }

        let choice_bits = match (self.is_copy, self.inter, tile.header.block_copy) {
            (false, Some(inter), _) => inter.vector_bits,
            (.., copy) => copy.map_or(0, |copy| copy.choice_bits),
        };
        let enough = choice_bits + 1;
        if self.is_pair {
            self.use_derived(enough);
        }
        if tile.sequence.motion.vector_bank {
            self.use_bank(enough);
        }
        if !self.is_pair {
            self.use_derived(enough);
        }
        self.limit_vectors();
        self.add_last(enough);

        let mut choices = Choices { global: self.global, ..Default::default() };
        let vectors = choices.vectors.iter_mut().zip(self.candidates.list);
        vectors.for_each(|(choice, candidate)| *choice = candidate);
        let warps = choices.warps.iter_mut().zip(self.warps.unwrap_or_default());
        warps.for_each(|(choice, warp)| *choice = warp);
        choices
    }

    /// How many frames the current one is after a reference. This is negative if the reference
    /// is shown later.
    fn distance_to(&self, number: i8) -> i32 {
        let Some(inter) = self.inter else { return 0 };
        let order = inter.references.get(number as usize).and_then(|reference| reference.order);
        distance(Some(self.tile.header.order), order)
    }

    fn limit_vectors(&mut self) {
        for candidate in &mut self.candidates.list {
            let count = if self.is_pair { 2 } else { 1 };
            for vector in &mut candidate.vectors[..count] {
                *vector = self.tile.limited_vector(self.block, *vector);
            }
        }
    }

    fn add_warp(&mut self, warp: Warp) {
        if let Some(warps) = &mut self.warps {
            if warps.len() < MAX_WARPS {
                warps.push(warp);
            }
        }
    }

    /// Looks at a block nearby.
    fn add_block(&mut self, (down, mut right): (isize, isize)) {
        let block = self.block;
        if down < 0 && self.tile.is_first_row(block) {
            // Only every other block above a superblock has to be remembered.
            right -= (block.column as isize + right) & 1;
        }
        let place = (down, right);
        let Some(motion) = self.tile.motion_at(block, place) else { return };
        if motion.kind.is_warp() && motion.references[0] == self.references[0] {
            self.add_warp(motion.warps[0]);
        }
        if self.candidates.list.len() >= MAX_CANDIDATES {
            return;
        }
        let is_near = right >= -1 && place != (-1, -1);
        let candidate = Candidate {
            count: u32::from(is_near),
            weight: motion.weight,
            place,
            ..Default::default()
        };
        let row = block.row.wrapping_add_signed(down);
        let column = block.column.wrapping_add_signed(right);
        if self.is_pair {
            self.add_pair(motion, (row, column), candidate);
        } else {
            self.add_single(motion, (row, column), candidate);
        }
    }

    fn global_warp(&self, number: i8) -> Option<&Warp> {
        let warp = self.inter?.global_motion.get(usize::try_from(number).ok()?)?;
        (*warp != Warp::IDENTITY).then_some(warp)
    }

    /// The vector of another block. If it moves like the whole frame, that is the vector which
    /// this one would have.
    fn vector_of(
        &self,
        motion: &BlockMotion,
        place: (usize, usize),
        list: usize,
        own: usize,
    ) -> Vector {
        let is_global =
            motion.is_large_global() && self.global_warp(motion.references[list]).is_some();
        if is_global {
            self.global[own]
        } else {
            motion.vector_at(list, place)
        }
    }

    fn add_single(&mut self, motion: &BlockMotion, place: (usize, usize), candidate: Candidate) {
        let wanted = self.references[0];
        let one = |vector: Vector| [vector, Vector::default()];
        let equal = Candidate { weight: EQUAL_WEIGHT, ..candidate };
        for list in 0..if self.is_copy { 1 } else { 2 } {
            let number = motion.references[list];
            let ends = self.pair.map(|pair| [pair.past as i8, pair.future as i8]);
            if number == wanted {
                let vectors = one(self.vector_of(motion, place, list, 0));
                self.candidates.add(Candidate { vectors, ..equal });
            } else if self.is_copy {
                continue;
            } else if motion.is_interpolated() {
                let Some(ends) = ends else { continue };
                let vector = self.tile.interpolation_vectors(motion, place)[list];
                if wanted == ends[list] {
                    let vectors = one(vector);
                    self.candidates.add(Candidate { vectors, place: (0, 0), ..equal });
                } else if wanted != reference::INTERPOLATED {
                    self.derive_single(vector, ends[list]);
                }
            } else if wanted == reference::INTERPOLATED {
                let Some(pair) = self.pair else { continue };
                if list == 0 && Some(motion.references) == ends {
                    let [past, future] = [0, 1].map(|list| motion.vector_at(list, place));
                    let shift = scale(past + -future, pair.distances[0], pair.between);
                    self.derived.add(one((past + -shift).limited()));
                }
            } else if reference::is_other(number) {
                self.derive_single(motion.vector_at(list, place), number);
            }
        }
    }

    /// The vectors that lead from this block to the references, if they are known from earlier
    /// frames.
    fn track(&self, number: i8) -> Option<Vector> {
        let track = self.tile.motion_field.tracks.get(usize::try_from(number).ok()?)?;
        track[(self.block.row / 2, self.block.column / 2)].get()
    }

    /// Derives a vector from the one to another reference.
    fn derive_single(&mut self, vector: Vector, number: i8) {
        let Some(inter) = self.inter else { return };
        let wanted = self.references[0];
        let vector = if let (Some(own), Some(other)) = (self.track(wanted), self.track(number)) {
            (vector + own + -other).limited()
        } else {
            let [own, other] =
                [wanted, number].map(|number| inter.references[number as usize].distance);
            if own.signum() * other.signum() <= 0 {
                return;
            }
            scale(vector, own.abs(), other.abs())
        };
        self.derived.add([vector, Vector::default()]);
    }

    fn add_pair(&mut self, motion: &BlockMotion, place: (usize, usize), candidate: Candidate) {
        let ends = self.pair.map(|pair| [pair.past as i8, pair.future as i8]);
        if motion.is_interpolated() && ends == Some(self.references) {
            let vectors = self.tile.interpolation_vectors(motion, place);
            let weight = EQUAL_WEIGHT;
            self.candidates.add(Candidate { vectors, weight, place: (0, 0), ..candidate });
        } else if motion.references == self.references {
            let is_global = motion.mode == MotionMode::GlobalGlobal;
            let vectors = [0, 1].map(|list| match is_global {
                true => self.vector_of(motion, place, list, list),
                false => motion.vector_at(list, place),
            });
            self.candidates.add(Candidate { vectors, ..candidate });
        } else {
            self.derive_pair(motion, place);
        }
    }

    /// Derives vectors from those of a block that has at most one of the references.
    fn derive_pair(&mut self, motion: &BlockMotion, place: (usize, usize)) {
        if self.references[0] != self.references[1] {
            for list in 0..2 {
                let number = motion.references[list];
                if number == reference::INTERPOLATED {
                    continue;
                }
                let tracks = [self.track(self.references[0]), self.track(self.references[1])];
                if let (Some(other), [Some(first), Some(second)]) = (self.track(number), tracks) {
                    let base = motion.vector_at(list, place) + -other;
                    self.derived.add([first, second].map(|own| (base + own).limited()));
                }
            }
        }

        let own = |&own: &usize| motion.references.contains(&self.references[own]);
        let Some(own) = [0, 1].iter().copied().find(own) else { return };
        let number = self.references[own];
        let list = usize::from(motion.references[0] != number);
        let vector = self.vector_of(motion, place, list, own);
        let other = self.references[1 - own];
        if self.derived.vectors.len() < Derived::MAX {
            let half = self.derived.halves.iter().find(|half| half.0 == other);
            if let Some(&(_, half)) = half {
                self.derived.add(if own == 0 { [vector, half] } else { [half, vector] });
            }
        }
        let derived = &mut self.derived;
        let halves = derived.halves.iter().copied();
        let comparisons = &mut derived.half_comparisons;
        let found = find(halves, (number, vector), comparisons, Derived::MAX_COMPARISONS);
        if found.is_none() && derived.halves.len() < Derived::MAX {
            derived.halves.push((number, vector));
        }
    }

    /// Adds vectors that come from earlier frames.
    fn add_earlier(&mut self) {
        let size = self.block.size;
        let step = |units: usize| if units >= 16 { 4 } else { 2 };
        let (step_rows, step_columns) = (step(size.rows()), step(size.columns()));
        let (rows, columns) = (size.rows().min(16), size.columns().min(16));
        let count = self.candidates.list.len();
        if rows >= step_rows && columns >= step_columns {
            self.add_earlier_at(rows - step_rows, columns - step_columns);
        }
        let is_large = rows >= 3 * step_rows || columns >= 3 * step_columns;
        if is_large && self.candidates.list.len() == count {
            self.add_earlier_at(rows / 2, columns / 2);
        }
    }

    fn add_earlier_at(&mut self, down: usize, right: usize) {
        let (row, column) = (self.block.row + down, self.block.column + right);
        let tile = self.tile;
        if !tile.rows.contains(&row) || !tile.columns.contains(&column) {
            return;
        }
        let place = (row / 2, column / 2);
        let Some((vector, span)) = tile.motion_field.vectors[place].get() else { return };
        let to = |number: i8| {
            let tracks = tile.motion_field.tracks.get(number as usize);
            let track = tracks.and_then(|track| track[place].get());
            track.unwrap_or_else(|| scale(vector, self.distance_to(number), span))
        };
        let candidate = if self.is_pair {
            Candidate { vectors: self.references.map(to), count: 1, ..Default::default() }
        } else {
            let is_near = self.distance_to(self.references[0]).abs() <= 2;
            Candidate {
                vectors: [to(self.references[0]), Vector::default()],
                count: if is_near { 2 } else { 1 },
                ..Default::default()
            }
        };
        self.candidates.add(candidate);
    }

    fn use_derived(&mut self, enough: usize) {
        if self.candidates.list.len() >= enough {
            return;
        }
        for i in 0..self.derived.vectors.len() {
            let vectors = self.derived.vectors[i];
            if self.candidates.find(vectors).is_none() && self.candidates.list.len() < enough {
                self.candidates.list.push(Candidate { vectors, ..Default::default() });
            }
        }
    }

    fn use_bank(&mut self, enough: usize) {
        let references = known_references(self.references);
        let bank = &self.tile.vector_bank.vectors[VectorBank::index(references)];
        for &(known, vectors, weight) in bank.values().iter().rev() {
            if self.candidates.list.len() >= enough {
                break;
            }
            if known != references {
                continue;
            }
            let count = if self.is_pair { 2 } else { 1 };
            if self.candidates.find(vectors).is_none()
                && vectors[..count].iter().all(|&vector| self.points_inside(vector))
            {
                self.candidates.list.push(Candidate { vectors, weight, ..Default::default() });
            }
        }
    }

    /// Whether at least a part of the source of a block is inside the frame.
    fn points_inside(&self, vector: Vector) -> bool {
        let is_inside = |start: usize, distance: i32, length: usize, end: usize| {
            let start = 4 * start as i32 + distance / (1 << STEPS_LOG2);
            start > -(length as i32) && start < 4 * end as i32
        };
        let (block, size, frame) = (self.block, self.block.size, &self.tile.header.size);
        let Place { first_row, rows } = self.tile.place;
        is_inside(block.row + first_row, vector.y, size.height(), rows)
            && is_inside(block.column, vector.x, size.width(), frame.columns)
    }

    /// Adds candidates that do not depend on other blocks.
    fn add_last(&mut self, enough: usize) {
        let size = self.block.size;
        if self.is_copy {
            /// The last samples are not available yet when a block is decoded.
            const DELAY: usize = 256;
            let superblock = self.tile.header.superblock_size;
            let others =
                [(superblock, 0), (0, superblock + DELAY), (size.height(), 0), (0, size.width())];
            for (up, left) in others {
                let back = |samples: usize| -((samples as i32) << STEPS_LOG2);
                if self.candidates.list.len() < enough {
                    let vectors = [Vector { y: back(up), x: back(left) }, Vector::default()];
                    self.candidates.list.push(Candidate { vectors, ..Default::default() });
                }
            }
            return;
        }
        if self.candidates.list.len() < MAX_CANDIDATES {
            let vectors =
                [self.global[0], if self.is_pair { self.global[1] } else { Vector::default() }];
            if self.candidates.find(vectors).is_none() {
                self.candidates.list.push(Candidate { vectors, ..Default::default() });
            }
        }
        if size.width() > 32 && size.height() > 32 {
            self.candidates.mix();
        }
        if self.warps.is_some() {
            let number = self.references[0] as usize;
            let bank = &self.tile.warp_bank.warps[number];
            for &warp in bank.values().iter().rev() {
                self.add_warp(warp);
            }
            if let Some(inter) = self.inter {
                self.add_warp(inter.global_motion[number]);
            }
        }
        self.limit_vectors();
    }

    /// Adds the warp that fits to the vectors at three corners of the block.
    fn add_corner_warp(&mut self, is_inside: bool) {
        let (block, tile) = (self.block, self.tile);
        let size = block.size;
        let (columns, rows) = (size.columns() as isize, size.rows() as isize);
        let shift = isize::from(is_inside);
        let corners = [((-1, -1), shift), ((-1, columns - 1), shift), ((rows - 1, -1), 0)];
        // The place of each corner in samples, and where it comes from with all fractional bits.
        let mut found = [((0, 0), Vector::default()); 3];
        for (((down, right), shift), found) in corners.into_iter().zip(&mut found) {
            let is_first_row = tile.is_first_row(block);
            if is_first_row && right + shift == 0 && columns <= 2 {
                return;
            }
            let right_of_block = if down < 0 && is_first_row {
                ((right + shift) & !1) - (block.column & 1) as isize
            } else {
                right + shift
            };
            let place = (down, right_of_block);
            let Some(motion) = tile.motion_at(block, place) else { return };
            let wanted = |&number: &i8| number == self.references[0];
            let Some(list) = motion.references.iter().position(wanted) else { return };
            let y = 4 * block.row.wrapping_add_signed(down + 1);
            let x = 4 * block.column.wrapping_add_signed(right + 1);
            let vector = if !motion.kind.is_warp() {
                motion.vectors[list]
            } else if list == 0 {
                tile.limited_vector(block, motion.warps[0].vector_at(x, y))
            } else {
                return;
            };
            *found = ((x, y), vector);
        }
        if found.iter().all(|corner| corner.1 == found[0].1) {
            return;
        }
        let sources = found.map(|((x, y), vector)| {
            let source = |place: usize, vector: i32| {
                ((place as i64) << warp::BITS) + (i64::from(vector) << (warp::BITS - STEPS_LOG2))
            };
            (source(x, vector.x), source(y, vector.y))
        });
        if sources.iter().any(|&(x, y)| x < 0 || y < 0) {
            return;
        }
        let [start, right, below] = sources;
        let wide = |value: i64| (value >> size.width_log2()) as i32;
        let high = |value: i64| (value >> size.height_log2()) as i32;
        let warp = Warp([
            0,
            0,
            wide(right.0 - start.0),
            high(below.0 - start.0),
            wide(right.1 - start.1),
            high(below.1 - start.1),
        ]);
        let ((x, y), _) = found[0];
        let (source_x, source_y) = warp.source(x as i64, y as i64);
        self.add_warp(warp.reduced().moved_to(start.0 - source_x, start.1 - source_y));
    }
}

impl Block {
    /// The sample in the middle of the block, as column and row.
    pub(super) fn center(&self) -> (usize, usize) {
        let (width, height) = (self.size.width(), self.size.height());
        (4 * self.column + width / 2 - 1, 4 * self.row + height / 2 - 1)
    }

    /// The movement of the center.
    pub(super) fn movement(&self, list: usize) -> Movement {
        movement(self.center(), self.motion.vectors[list])
    }
}

fn movement((x, y): (usize, usize), vector: Vector) -> Movement {
    let from = Vector { y: 8 * y as i32, x: 8 * x as i32 };
    Movement { from, to: from + vector }
}

impl<S: Coder> Tile<'_, S> {
    /// The movements of the blocks around that have a reference of a block.
    pub(super) fn movements_around(&self, block: &Block, list: usize) -> Vec<Movement> {
        const MAX: usize = 8;
        let mut movements = Vec::new();
        let mut add = |place: (isize, isize)| {
            let Some(motion) = self.motion_at(block, place) else { return };
            for (known, vector) in motion.references.into_iter().zip(motion.vectors) {
                if known == block.motion.references[list] && movements.len() < MAX {
                    let x = 4 * motion.column as usize + motion.size.width() / 2 - 1;
                    let y = 4 * motion.row as usize + motion.size.height() / 2 - 1;
                    movements.push(movement((x, y), vector));
                }
            }
        };
        let (columns, rows) = (block.size.columns(), block.size.rows());
        let is_first_row = self.is_first_row(block);
        let is_stored = |right: isize| {
            let Some(info) = self.block_at(block, (-1, right)) else { return false };
            let column = block.column.wrapping_add_signed(right);
            !is_first_row
                || column % 2 == 0
                || info.size.columns() > 1 && self.has_columns_from(column + 1)
        };
        let (mut use_corner, mut use_right) = (true, true);
        if block.has_above {
            let end = columns.min(self.header.size.columns - block.column) as isize;
            let blocks = &self.output.blocks;
            let first = &blocks[(block.row - 1, block.column)];
            let mut at = first.column as isize - block.column as isize;
            use_corner &= at >= 0;
            while at < end {
                let info = &blocks[(block.row - 1, block.column.wrapping_add_signed(at))];
                if is_stored(at) {
                    add((-1, at));
                }
                at += info.size.columns() as isize;
            }
            use_right = at == columns as isize && self.has_columns_from(block.column + columns);
        }
        if block.has_left {
            let end = rows.min(self.header.size.rows - block.row) as isize;
            let blocks = &self.output.blocks;
            let first = &blocks[(block.row, block.column - 1)];
            let mut at = first.row as isize - block.row as isize;
            use_corner &= at >= 0;
            while at < end {
                let info = &blocks[(block.row.wrapping_add_signed(at), block.column - 1)];
                add((at, -1));
                at += info.size.rows() as isize;
            }
        }
        if use_corner && is_stored(-1) {
            add((-1, -1));
        }
        if use_right && columns <= 16 && is_stored(columns as isize) {
            add((-1, columns as isize));
        }
        movements
    }

    /// The warp of a neighbor, changed so that it also has the vector of this block.
    pub(super) fn extended_warp(&self, block: &Block, place: (isize, isize)) -> Option<Warp> {
        let motion = self.motion_at(block, place)?;
        let list = usize::from(motion.references[0] != block.motion.references[0]);
        let global = &self.header.inter.as_ref()?.global_motion;
        let global = usize::try_from(motion.references[list]).ok().and_then(|i| global.get(i));
        let warp = match global {
            _ if motion.kind.is_warp() => motion.warps[0],
            Some(&warp) if motion.is_large_global() && warp != Warp::IDENTITY => warp,
            _ => Warp::translation(motion.vectors[list]),
        };
        let (x, y) = block.center();
        let target = |place: usize, vector: i32| {
            ((place as i64) << warp::BITS) + (i64::from(vector) << (warp::BITS - STEPS_LOG2))
        };
        let vector = block.motion.vectors[0];
        let (target_x, target_y) = (target(x, vector.x), target(y, vector.y));
        let [.., xx, xy, yx, yy] = warp.0;
        // The middle of the side that both blocks have in common stays where it is.
        let divide = |value: i64, log2: usize| {
            let shift = log2 - 1;
            ((value + (1 << shift >> 1)) >> shift) as i32
        };
        let warp = if place.0 == -1 && place.1 >= 0 {
            let (above_x, above_y) = warp.source(x as i64, 4 * block.row as i64 - 1);
            let height = block.size.height_log2();
            let xy = divide(target_x - above_x, height);
            Warp([0, 0, xx, xy, yx, divide(target_y - above_y, height)])
        } else {
            let (left_x, left_y) = warp.source(4 * block.column as i64 - 1, y as i64);
            let width = block.size.width_log2();
            Warp([0, 0, divide(target_x - left_x, width), xy, divide(target_y - left_y, width), yy])
        };
        Some(warp.reduced().through((x, y), vector))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector(x: i32) -> Vector {
        Vector { y: 0, x }
    }

    #[test]
    fn best_candidate_first() {
        let mut candidates = Candidates::default();
        for x in [1, 2, 3, 3, 2] {
            let vectors = [vector(x), Vector::default()];
            candidates.add(Candidate { vectors, count: 1, ..Default::default() });
        }
        candidates.move_best_to_front(3);
        let list: Vec<_> = candidates.list.iter().map(|known| known.vectors[0].x).collect();
        assert_eq!(list, [2, 1, 3]);
    }

    #[test]
    fn mixed_candidates() {
        let mut candidates = Candidates::default();
        for (y, x) in [(1, 2), (3, 4)] {
            let vectors = [Vector { y, x }, Vector::default()];
            candidates.add(Candidate { vectors, count: 1, ..Default::default() });
        }
        candidates.mix();
        let list = candidates.list.iter().map(|known| (known.vectors[0].y, known.vectors[0].x));
        assert_eq!(list.collect::<Vec<_>>(), [(1, 2), (3, 4), (1, 4), (3, 2)]);
    }

    #[test]
    fn bank_without_repetitions() {
        let mut bank = VectorBank::default();
        for x in [1, 2, 3, 1, 4, 5] {
            let motion = BlockMotion {
                references: [0, reference::NONE],
                vectors: [vector(x), Vector::default()],
                ..Default::default()
            };
            bank.store(&motion);
        }
        let vectors = bank.vectors[0].values().iter().map(|known| known.1[0].x);
        assert_eq!(vectors.collect::<Vec<_>>(), [3, 1, 4, 5]);
    }
}
