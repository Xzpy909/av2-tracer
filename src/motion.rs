//! Finds out how the parts of a frame move, from the vectors of earlier frames.
//!
//! Vectors of blocks in earlier frames are followed to the current one. Where they cross it, the
//! vector is likely to be right for the block there too. Positions are in units of 8x8 luma
//! samples.

use crate::block::Vector;
use crate::grid::Grid;
use crate::header::{distance, FrameHeader, FrameKind, InterHeader, Order, SequenceHeader, Slot};
use crate::threads::Threads;
use std::ops::Range;

/// The motion in a square of 8x8 samples: the numbers of up to two references, or -1, and the
/// vectors to them. Large vectors are stored with less precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SavedVectors {
    references: [i8; 2],
    /// Each of them as `y` and `x`.
    vectors: [[i8; 2]; 2],
}

impl SavedVectors {
    /// The vectors must not be larger than [`MAX_SAVED`].
    pub fn new(references: [i8; 2], vectors: [Vector; 2]) -> Self {
        let [first, second] = vectors;
        let vectors =
            [[compress(first.y), compress(first.x)], [compress(second.y), compress(second.x)]];
        SavedVectors { references, vectors }
    }
}

impl Default for SavedVectors {
    fn default() -> Self {
        SavedVectors { references: [-1; 2], vectors: [[0; 2]; 2] }
    }
}

/// Room for a vector that is not larger than [`MAX_SAVED`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Track {
    y: i16,
    x: i16,
}

impl Track {
    const NONE: Self = Track { y: i16::MIN, x: 0 };

    fn new(vector: Vector) -> Self {
        Track { y: vector.y as i16, x: vector.x as i16 }
    }

    #[inline]
    pub fn get(self) -> Option<Vector> {
        (self != Self::NONE).then(|| Vector { y: self.y.into(), x: self.x.into() })
    }
}

impl Default for Track {
    fn default() -> Self {
        Self::NONE
    }
}

/// Room for a small vector and the number of frames that it spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Traced {
    vector: Track,
    span: i16,
}

impl Default for Traced {
    fn default() -> Self {
        Self::NONE
    }
}

impl Traced {
    const NONE: Self = Traced { vector: Track::NONE, span: 0 };

    fn new(vector: Vector, span: i32) -> Self {
        Traced { vector: Track::new(vector), span: span as i16 }
    }

    #[inline]
    pub fn get(self) -> Option<(Vector, i32)> {
        self.vector.get().map(|vector| (vector, self.span.into()))
    }
}

pub(crate) type SavedMotion = Grid<SavedVectors>;

/// The largest vector that later frames can use, in eighths of a sample.
pub(crate) const MAX_SAVED: i32 = (1 << 11) - 1;

/// References that are farther away are treated as if they had this distance.
const MAX_DISTANCE: i32 = 31;

/// The two references for interpolated prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReferencePair {
    pub past: usize,
    pub future: usize,
    /// How many frames are between them, and how many the current one is after each of them.
    pub between: i32,
    pub distances: [i32; 2],
}

/// The motion of a frame, as far as it is known before its blocks are.
#[derive(Default)]
pub(crate) struct MotionField {
    /// The vector at each position.
    pub vectors: Grid<Traced>,
    /// The vectors to each of the references.
    pub tracks: Vec<Grid<Track>>,
    pub pair: Option<ReferencePair>,
}

/// The vector for another number of frames.
pub(crate) fn scale(vector: Vector, to: i32, from: i32) -> Vector {
    let factor = factor(to, from);
    vector
        .map(|value| {
            let product = i64::from(value) * i64::from(factor);
            let size = (product.abs() + (1 << 13)) >> 14;
            (product.signum() * size) as i32
        })
        .limited()
}

/// `to` divided by `from`, with 14 fractional bits.
fn factor(to: i32, from: i32) -> i32 {
    /// 2^14 divided by each distance.
    const FACTORS: [i32; 32] = [
        0, 16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638, 1489, 1365, 1260, 1170,
        1092, 1024, 963, 910, 862, 819, 780, 744, 712, 682, 655, 630, 606, 585, 564, 546, 528,
    ];
    to.clamp(-MAX_DISTANCE, MAX_DISTANCE) * FACTORS[from.min(MAX_DISTANCE) as usize]
}

/// Like `scale`, but with the result of `factor`, and only for vectors up to [`MAX_SAVED`].
#[inline(always)]
fn scale_saved(vector: Vector, factor: i32) -> Vector {
    vector.map(|value| round_off(value * factor, 14)).limited()
}

/// Divides by a power of two, and rounds to the nearest number. Halves go away from zero.
#[inline(always)]
fn round_off(value: i32, bits: u32) -> i32 {
    // For negative numbers, the smallest step less makes halves go down.
    (value + (1 << bits >> 1) + (value >> 31)) >> bits
}

fn small(vector: Vector) -> Vector {
    vector.map(|value| value.clamp(-MAX_SAVED, MAX_SAVED))
}

/// The average of up to four vectors, given their sum.
fn average(sum: Vector, count: i32) -> Vector {
    sum.map(|value| match count {
        1 => value,
        2 => round_off(value, 1),
        3 => round_off(value * 85, 8),
        _ => round_off(value, 2),
    })
}

/// Makes a part of a vector shorter by storing only the first bits and how many there are.
fn compress(value: i32) -> i8 {
    let size = value.abs();
    let shift = (size | 1).ilog2().saturating_sub(4);
    (value.signum() * ((size >> shift) + (shift << 4) as i32)) as i8
}

#[inline(always)]
fn decompress(value: i8) -> i32 {
    let value = i32::from(value);
    let size = value.abs();
    let shift = ((size >> 4) - 1).max(0);
    value.signum() * ((size - (shift << 4)) << shift)
}

/// Which vectors to follow, and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Projection {
    reference: usize,
    /// Whether to use the vectors to frames before the reference, to get to frames before the
    /// current one. This is for references that are shown later.
    is_backward: bool,
    /// The other reference for interpolated prediction. Vectors that lead to it are better.
    target: Option<usize>,
}

/// The references of a frame, and in which order they are shown.
struct Timeline<'a> {
    header: &'a FrameHeader,
    inter: &'a InterHeader,
    slots: &'a [Slot],
    current: Order,
    /// The references from the first to the last.
    sorted: Vec<usize>,
    /// How many of them are before the current frame.
    past: usize,
}

impl<'a> Timeline<'a> {
    fn new(header: &'a FrameHeader, inter: &'a InterHeader, slots: &'a [Slot]) -> Self {
        let (sorted, past) = inter.sorted_references(header.order);
        Timeline { header, inter, slots, current: Some(header.order), sorted, past }
    }

    /// The orders of the references of a reference that are still known.
    fn known_references(&self, index: usize) -> impl Iterator<Item = i32> + '_ {
        self.slots[index].frame.references.iter().filter_map(|&order| order)
    }

    /// Whether the vectors of a reference can be used.
    fn is_eligible(&self, index: usize) -> bool {
        let frame = &self.slots[index].frame;
        let (size, other) = (&self.header.size, frame.size());
        matches!(frame.kind, FrameKind::Inter | FrameKind::Switch)
            && (size.width, size.height) == (other.width, other.height)
    }

    /// Visits a reference after those that it depends on.
    fn visit(&self, index: usize, visited: &mut [bool], order: &mut Vec<usize>) {
        if std::mem::replace(&mut visited[index], true) {
            return;
        }
        // A frame that is shown at the same time as one of its references.
        let is_overlay = |index: usize| {
            let slot = &self.slots[index];
            slot.frame.references.contains(&slot.order)
        };
        if self.slots[index].frame.kind == FrameKind::Inter {
            for known in self.known_references(index) {
                let same =
                    |&other: &usize| self.slots[other].order == Some(known) && !is_overlay(other);
                if let Some(other) = (0..self.slots.len()).find(same) {
                    self.visit(other, visited, order);
                }
            }
        }
        order.push(index);
    }

    /// How far the nearest reference of a reference is on the other side of the current frame.
    fn distance_across(&self, index: usize, is_forward: bool) -> i32 {
        if !self.is_eligible(index) {
            return i32::MAX;
        }
        let distances = self.known_references(index).filter_map(|other| {
            let from_reference = distance(self.slots[index].order, Some(other));
            let from_current = distance(self.current, Some(other));
            let is_across = if is_forward {
                from_reference > 0 && from_current > 0
            } else {
                from_reference < 0 && from_current < 0
            };
            is_across.then_some(from_reference.abs())
        });
        distances.min().unwrap_or(i32::MAX)
    }

    /// Chooses the vectors to follow, starting with the best ones.
    fn projections(&self, sequence: &SequenceHeader) -> (Vec<Projection>, Option<ReferencePair>) {
        const MAX_FIRST: usize = 3;
        const MAX_ALL: usize = 4;
        let count = self.slots.len();
        let mut order = Vec::new();
        let mut visited = vec![false; count];
        for index in 0..count {
            if self.slots[index].order.is_some() {
                self.visit(index, &mut visited, &mut order);
            }
        }
        let mut list: Vec<Projection> = Vec::new();
        if order.len() < 2 {
            return (list, None);
        }
        let mut add = |reference: usize, is_backward: bool, target: Option<usize>, max: usize| {
            let from_current = distance(self.slots[reference].order, self.current);
            let updated = self.inter.update.map(|update| update.reference);
            let is_updated = updated == Some(reference) || updated.is_some() && updated == target;
            let is_known = list
                .iter()
                .any(|known| (known.reference, known.is_backward) == (reference, is_backward));
            if self.is_eligible(reference)
                && from_current.abs() <= MAX_DISTANCE
                && !is_updated
                && list.len() < max
                && !is_known
            {
                list.push(Projection { reference, is_backward, target });
            }
        };

        let (sorted, past) = (&self.sorted, self.past);
        let futures = count - past;
        let has_both_sides = self.inter.has_both_sides();
        let mut pair = None;
        if sequence.motion.interpolation {
            if let Some((first, second)) = self.inter.interpolated_references(self.header.order) {
                let depth = |index| order.iter().position(|&other| other == index);
                let (from, to) =
                    if depth(first) > depth(second) { (first, second) } else { (second, first) };
                let is_backward = self.slots[from].order < self.slots[to].order;
                add(from, is_backward, Some(to), MAX_FIRST);
                let orders = [self.slots[first].order, self.slots[second].order];
                let between = if has_both_sides {
                    distance(orders[1], orders[0])
                } else {
                    distance(orders[0], orders[1])
                };
                pair = Some(ReferencePair {
                    past: first,
                    future: second,
                    between: between.min(MAX_DISTANCE),
                    distances: orders.map(|order| distance(self.current, order)),
                });
            }
        }
        for group in 0..2 {
            let crosses = |index: usize, is_later: bool| {
                let order = self.slots[index].order;
                let Some(order) = order else { return false };
                self.known_references(index).any(|other| {
                    if is_later {
                        other > order
                    } else {
                        other < order
                    }
                })
            };
            let before = past.checked_sub(group + 1).map(|index| sorted[index]);
            let before = before.filter(|&index| crosses(index, true));
            let after = (group < futures).then(|| sorted[past + group]);
            let after = after.filter(|&index| crosses(index, false));
            let before_distance = before.map_or(-1, |index| self.distance_across(index, false));
            let after_distance = after.map_or(-1, |index| self.distance_across(index, true));
            let mut choices = [(before, true), (after, false)];
            if after_distance < before_distance {
                choices.swap(0, 1);
            }
            for (index, is_backward) in choices {
                if let Some(index) = index {
                    add(index, is_backward, None, MAX_FIRST);
                }
            }
        }
        for index in [1, 2].into_iter().filter_map(|back| past.checked_sub(back)) {
            add(sorted[index], false, None, MAX_FIRST);
        }
        for &index in order[1..].iter().rev() {
            let is_backward = self.slots[index].order < self.current;
            add(index, is_backward, None, MAX_ALL);
            add(index, !is_backward, None, MAX_ALL);
        }
        if sequence.motion.fewer_temporal_vectors {
            list.truncate(1);
        }
        (list, pair)
    }
}

/// Where a vector crosses the current frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Crossing {
    y: u16,
    x: u16,
}

impl Crossing {
    const NONE: Self = Crossing { y: u16::MAX, x: u16::MAX };

    fn new((y, x): (usize, usize)) -> Self {
        Crossing { y: y as u16, x: x as u16 }
    }

    #[inline(always)]
    fn get(self) -> Option<(usize, usize)> {
        (self != Self::NONE).then(|| (self.y.into(), self.x.into()))
    }
}

/// The crossings of the vectors that lead to each position of a reference. There can be one for
/// each of three groups of columns, so that columns do not depend on each other.
type Crossings = Grid<[Crossing; 3]>;

/// What can be at the other end of the vectors of a reference.
struct End {
    /// The reference of the current frame that is the same as this one, if there are tracks.
    reference: Option<usize>,
    is_target: bool,
    /// How many frames are between both ends, if the vectors can be used.
    span: Option<i32>,
    /// What to multiply vectors with for the part before the current frame, and for the rest.
    to_current: i32,
    from_current: i32,
}

/// The state of following vectors in a few rows, which vectors never leave.
struct Tracer {
    /// The rows that this is about, and the number of all rows.
    own_rows: Range<usize>,
    rows: usize,
    columns: usize,
    /// The distance between the positions that are looked at.
    step: usize,
    /// The size of the squares that vectors must not leave, except to the sides.
    unit_log2: u32,
    field: MotionField,
    /// The vectors before they are made smooth.
    known: Grid<Traced>,
    /// For each reference. This is empty if there are no tracks.
    crossings: Vec<Crossings>,
}

/// Follows the vectors of earlier frames to the current one. This can use the memory of an old
/// result.
pub(crate) fn estimate(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    slots: &[Slot],
    old: MotionField,
    threads: Threads,
) -> MotionField {
    let Some(inter) = header.inter.as_ref().filter(|inter| inter.temporal_vectors) else {
        return MotionField::default();
    };
    let (rows, columns) = (header.size.rows / 2, header.size.columns / 2);
    let step = inter.projection_step;
    let count = if sequence.motion.trajectories { slots.len() } else { 0 };
    let timeline = Timeline::new(header, inter, slots);
    let (projections, pair) = timeline.projections(sequence);
    // All of these values are replaced below.
    let old_tracks = old.tracks.into_iter().chain(std::iter::repeat_with(Grid::default));
    let mut field = MotionField {
        vectors: old.vectors.resized(rows, columns, Traced::NONE),
        tracks: old_tracks.take(count).map(|old| old.resized(rows, columns, Track::NONE)).collect(),
        pair,
    };

    let unit_log2 = if header.superblock_size == 64 || step == 1 { 3 } else { 4 };
    /// How many rows one thread does at once.
    const PART: usize = 32;
    let ends = || (0..rows).step_by(PART).map(|start| (start + PART).min(rows));
    let vectors = field.vectors.bands(ends());
    let mut tracks: Vec<_> =
        field.tracks.iter_mut().map(|tracks| tracks.bands(ends()).into_iter()).collect();
    let parts = vectors.into_iter().map(|vectors| {
        let tracks: Vec<_> = tracks.iter_mut().filter_map(Iterator::next).collect();
        (vectors, tracks)
    });
    threads.in_parallel(parts.collect(), |(mut vectors, mut tracks)| {
        let mut tracer = Tracer::new((rows, columns), (step, unit_log2), count);
        for start in vectors.rows.clone().step_by(1 << unit_log2) {
            tracer.move_to(start);
            tracer.trace(&timeline, &projections, pair);
            let own_rows = tracer.own_rows.clone();
            vectors.copy_columns(&tracer.field.vectors, own_rows.clone(), 0..columns);
            for (tracks, own) in tracks.iter_mut().zip(&tracer.field.tracks) {
                tracks.copy_columns(own, own_rows.clone(), 0..columns);
            }
        }
    });
    drop(tracks);
    field
}

impl Tracer {
    /// `count` is the number of references with tracks.
    fn new((rows, columns): (usize, usize), (step, unit_log2): (usize, u32), count: usize) -> Self {
        let size = 1 << unit_log2;
        Tracer {
            own_rows: 0..0,
            rows,
            columns,
            step,
            unit_log2,
            field: MotionField {
                vectors: Grid::new(size, columns, Traced::NONE),
                tracks: (0..count).map(|_| Grid::new(size, columns, Track::NONE)).collect(),
                pair: None,
            },
            known: Grid::new(size, columns, Traced::NONE),
            crossings: (0..count).map(|_| Grid::new(size, columns, [Crossing::NONE; 3])).collect(),
        }
    }

    /// Forgets everything and goes to other rows.
    fn move_to(&mut self, start: usize) {
        fn clear<T: Copy>(grid: &mut Grid<T>, start: usize, nothing: T) {
            grid.move_to(start);
            grid.tail_mut(start, 0).fill(nothing);
        }
        self.own_rows = start..(start + (1 << self.unit_log2)).min(self.rows);
        clear(&mut self.field.vectors, start, Traced::NONE);
        self.field.tracks.iter_mut().for_each(|tracks| clear(tracks, start, Track::NONE));
        let crossings = self.crossings.iter_mut();
        crossings.for_each(|crossings| clear(crossings, start, [Crossing::NONE; 3]));
    }

    fn trace(
        &mut self,
        timeline: &Timeline,
        projections: &[Projection],
        pair: Option<ReferencePair>,
    ) {
        for &projection in projections {
            self.project(timeline, projection);
        }
        if self.step == 2 {
            for index in 0..self.field.tracks.len() {
                self.fill_track(index);
            }
        }
        if let (Some(interpolation), Some(pair)) = (timeline.inter.interpolation, pair) {
            self.prepare_interpolation(pair, interpolation.fills_holes);
        }
        if self.step == 2 {
            self.fill_gaps();
        }
    }

    /// Follows the vectors of a reference.
    fn project(&mut self, timeline: &Timeline, projection: Projection) {
        let Projection { reference, is_backward, target } = projection;
        let slots = timeline.slots;
        let source = &slots[reference];
        let sign = if is_backward { -1 } else { 1 };
        let to_current = sign * distance(source.order, timeline.current);
        // Which reference of the current frame is the same as one of the other frame.
        let same_reference = |order: &Order| {
            let known = |slot: &Slot| slot.order == *order && slot.order != source.order;
            order.and_then(|_| slots.iter().position(known))
        };
        let list = usize::from(is_backward);
        let ends: Vec<_> = source
            .frame
            .references
            .iter()
            .map(|order| {
                let span = order.map_or(0, |_| sign * distance(source.order, *order));
                let is_used = (0..=MAX_DISTANCE).contains(&span);
                End {
                    reference: same_reference(order).filter(|_| !self.crossings.is_empty()),
                    is_target: target.is_some() && target == same_reference(order),
                    span: is_used.then_some(span),
                    to_current: if is_used { factor(to_current, span) } else { 0 },
                    from_current: if is_used { factor(span - to_current, span) } else { 0 },
                }
            })
            .collect();
        for y in self.own_rows.clone().step_by(self.step) {
            let row = source.frame.motion.row(y, 0..self.columns);
            for (x, saved) in row.iter().enumerate().step_by(self.step) {
                // Most of those without a reference have -1.
                let Some(end) = ends.get(saved.references[list] as usize) else { continue };
                let [vector_y, vector_x] = saved.vectors[list].map(decompress);
                let vector = Vector { y: vector_y, x: vector_x };
                let there = self.place((y, x), vector);
                if let Some(other) = end.reference {
                    self.extend_tracks(reference, (y, x), other, vector, there);
                }
                let Some(span) = end.span else { continue };
                let projected = scale_saved(vector, end.to_current);
                let place = self.place((y, x), projected);
                let Some(place) = place.filter(|place| self.own_rows.contains(&place.0)) else {
                    continue;
                };
                if !self.is_near((y, x), place) {
                    continue;
                }
                if let Some((_, known)) = self.field.vectors[place].get() {
                    if !end.is_target || known == span {
                        continue;
                    }
                }
                if !self.crossings.is_empty() {
                    let group = self.group(place.1);
                    let crossing = Crossing::new(place);
                    self.crossings[reference][(y, x)][group] = crossing;
                    self.field.tracks[reference][place] = Track::new(small(-projected));
                    if let Some(end_reference) = end.reference {
                        let rest = scale_saved(vector, end.from_current);
                        self.field.tracks[end_reference][place] = Track::new(small(rest));
                        if let Some(there) = there.filter(|&there| self.is_near(there, place)) {
                            self.crossings[end_reference][there][group] = crossing;
                        }
                    }
                }
                self.field.vectors[place] = Traced::new(vector.map(|value| sign * value), span);
            }
        }
    }

    /// Continues known tracks with a vector from one reference to another. `there` is where it
    /// ends.
    #[inline(always)]
    fn extend_tracks(
        &mut self,
        start: usize,
        here: (usize, usize),
        end: usize,
        vector: Vector,
        there: Option<(usize, usize)>,
    ) {
        for (group, crossing) in self.crossings[start][here].into_iter().enumerate() {
            if let Some(place) = crossing.get() {
                self.extend_track(group, (start, end), place, vector);
            }
        }
        // Those in other rows are never near.
        let Some(there) = there.filter(|there| self.own_rows.contains(&there.0)) else { return };
        for (group, crossing) in self.crossings[end][there].into_iter().enumerate() {
            if let Some(place) = crossing.get().filter(|&place| self.is_near(here, place)) {
                self.extend_track(group, (end, start), place, -vector);
            }
        }
    }

    fn extend_track(
        &mut self,
        group: usize,
        (from, to): (usize, usize),
        place: (usize, usize),
        vector: Vector,
    ) {
        let tracks = &mut self.field.tracks;
        if tracks[to][place] != Track::NONE {
            return;
        }
        let known = tracks[from][place].get().unwrap_or_default();
        let whole = small(known + vector);
        tracks[to][place] = Track::new(whole);
        let there = self.place(place, whole);
        if let Some(there) = there.filter(|&there| self.is_near(there, place)) {
            self.crossings[to][there][group] = Crossing::new(place);
        }
    }

    /// The position that a vector leads to, if it is inside the frame.
    #[inline(always)]
    fn place(&self, (y, x): (usize, usize), vector: Vector) -> Option<(usize, usize)> {
        // Negative positions become huge ones.
        let moved = |start: usize, distance: i32| start.wrapping_add_signed(distance as isize / 64);
        let (y, x) = (moved(y, vector.y), moved(x, vector.x));
        let mask = !(self.step - 1);
        (y < self.rows && x < self.columns).then_some((y & mask, x & mask))
    }

    /// Whether a position is close enough to another one that comes from the same vectors. That
    /// one is in the rows that this is about.
    #[inline(always)]
    fn is_near(&self, (y, x): (usize, usize), base: (usize, usize)) -> bool {
        let size = 1 << self.unit_log2;
        let margin = if self.step > 1 { size } else { size / 2 };
        let left = base.1 >> self.unit_log2 << self.unit_log2;
        self.own_rows.contains(&y) && (x + margin).wrapping_sub(left) < size + 2 * margin
    }

    fn group(&self, x: usize) -> usize {
        (x >> self.unit_log2) % 3
    }

    /// Whether two positions are in the same square of the frame.
    fn is_in_unit(&self, base: usize, other: usize, end: usize) -> bool {
        other < end && base >> self.unit_log2 == other >> self.unit_log2
    }

    /// Fills in the positions that were left out in a track.
    fn fill_track(&mut self, index: usize) {
        for y in self.own_rows.clone().step_by(2) {
            for x in (0..self.columns).step_by(2) {
                for (down, right) in [(0, 1), (1, 0), (1, 1)] {
                    let track = &self.field.tracks[index];
                    let Some(first) = track[(y, x)].get() else { continue };
                    if y + down == self.rows || x + right == self.columns {
                        continue;
                    }
                    let mut sum = first;
                    let mut count = 1;
                    for (y, x) in self.positions_around((y, x), (down, right)) {
                        if let Some(vector) = track[(y, x)].get() {
                            sum = sum + vector;
                            count += 1;
                        }
                    }
                    self.field.tracks[index][(y + down, x + right)] =
                        Track::new(average(sum, count));
                }
            }
        }
    }

    /// The other known positions around one that is to be filled in.
    fn positions_around(
        &self,
        (y, x): (usize, usize),
        (down, right): (usize, usize),
    ) -> impl Iterator<Item = (usize, usize)> {
        let has_right = right > 0 && self.is_in_unit(x, x + 2, self.columns);
        let has_below = down > 0 && self.is_in_unit(y, y + 2, self.rows);
        let positions = [
            has_right.then_some((y, x + 2)),
            has_below.then_some((y + 2, x)),
            (has_right && has_below).then_some((y + 2, x + 2)),
        ];
        positions.into_iter().flatten()
    }

    /// Changes the vectors so that they go from one reference of a pair to the other one.
    fn prepare_interpolation(&mut self, pair: ReferencePair, fills_holes: bool) {
        let factors: [i32; MAX_DISTANCE as usize + 1] =
            std::array::from_fn(|from| factor(pair.between, from as i32));
        for y in self.own_rows.clone().step_by(self.step) {
            let row = self.field.vectors.row_mut(y, 0..self.columns);
            for traced in row.iter_mut().step_by(self.step) {
                if let Some((vector, from)) = traced.get() {
                    let scaled = small(scale_saved(vector, factors[from as usize]));
                    *traced = Traced::new(scaled, pair.between);
                }
            }
        }
        if fills_holes {
            self.fill_holes();
            self.smooth(pair.between);
        }
    }

    /// Tells for a row or column, and the number of them in the frame, whether there are others in
    /// the same square: before and after it.
    fn neighbors(&self) -> impl Fn(usize, usize) -> (bool, bool) {
        let (step, size) = (self.step, 1 << self.unit_log2);
        move |place, end| {
            let inside = place & (size - 1);
            (inside != 0, inside + step < size && place + step < end)
        }
    }

    fn fill_holes(&mut self) {
        let (step, columns) = (self.step, self.columns);
        let has_neighbors = self.neighbors();
        for y in self.own_rows.clone().step_by(step) {
            let (has_above, has_below) = has_neighbors(y, self.rows);
            for x in (0..columns).step_by(step) {
                let traced = self.field.vectors[(y, x)];
                if traced == Traced::NONE {
                    continue;
                }
                let (has_left, has_right) = has_neighbors(x, columns);
                let mut fill = |is_there: bool, y: usize, x: usize| {
                    if is_there && self.field.vectors[(y, x)] == Traced::NONE {
                        self.field.vectors[(y, x)] = traced;
                    }
                };
                fill(has_above, y.wrapping_sub(step), x);
                fill(has_left, y, x.wrapping_sub(step));
                fill(has_below, y + step, x);
                fill(has_right, y, x + step);
            }
        }
    }

    /// Replaces each vector with the mean of those next to it and itself. All of them have the same
    /// span.
    fn smooth(&mut self, span: i32) {
        /// 2^16 divided by the number of vectors.
        const FACTORS: [i32; 6] = [0, 65536, 32768, 21845, 16384, 13107];
        let (step, columns) = (self.step, self.columns);
        let has_neighbors = self.neighbors();
        std::mem::swap(&mut self.field.vectors, &mut self.known);
        self.field.vectors.move_to(self.own_rows.start);
        for y in self.own_rows.clone().step_by(step) {
            let (has_above, has_below) = has_neighbors(y, self.rows);
            let row = |is_there: bool, y: usize| {
                let y = if is_there { y } else { self.own_rows.start };
                self.known.row(y, 0..columns)
            };
            let above = row(has_above, y.wrapping_sub(step));
            let here = row(true, y);
            let below = row(has_below, y + step);
            let output = self.field.vectors.row_mut(y, 0..columns);
            for x in (0..columns).step_by(step) {
                let (has_left, has_right) = has_neighbors(x, columns);
                let (mut y, mut x_sum, mut count) = (0, 0, 0);
                let mut add = |is_there: bool, traced: Traced| {
                    if is_there && traced != Traced::NONE {
                        y += i32::from(traced.vector.y);
                        x_sum += i32::from(traced.vector.x);
                        count += 1;
                    }
                };
                add(has_above, above[x]);
                add(has_left, here[x.saturating_sub(step)]);
                add(true, here[x]);
                add(has_right, here[(x + step).min(columns - 1)]);
                add(has_below, below[x]);
                output[x] = if count > 0 {
                    let average = |sum: i32| round_off(sum * FACTORS[count], 16);
                    Traced::new(Vector { y: average(y), x: average(x_sum) }, span)
                } else {
                    Traced::NONE
                };
            }
        }
    }

    /// Fills in the positions that were left out.
    fn fill_gaps(&mut self) {
        for y in self.own_rows.clone().step_by(2) {
            for x in (0..self.columns).step_by(2) {
                for (down, right) in [(0, 1), (1, 0), (1, 1)] {
                    let vectors = &self.field.vectors;
                    let Some((mut sum, span)) = vectors[(y, x)].get() else { continue };
                    if y + down == self.rows || x + right == self.columns {
                        continue;
                    }
                    let mut count = 1;
                    for place in self.positions_around((y, x), (down, right)) {
                        if let Some((vector, from)) = vectors[place].get() {
                            let vector = small(scale_saved(vector, factor(span, from)));
                            sum = sum + vector;
                            count += 1;
                        }
                    }
                    let filled = Traced::new(average(sum, count), span);
                    self.field.vectors[(y + down, x + right)] = filled;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn other_distances() {
        let vector = Vector { y: 12, x: -9 };
        assert_eq!(scale(vector, 1, 2), Vector { y: 6, x: -5 });
        assert_eq!(scale(vector, -4, 2), Vector { y: -24, x: 18 });
        assert_eq!(scale(vector, 3, 0), Vector::default());
        assert_eq!(scale(Vector { y: 65000, x: 0 }, 31, 1).y, (1 << 16) - 1);
    }

    #[test]
    fn saved_with_less_precision() {
        let values = [0, 1, -17, 31, 32, 35, -1000, 2047];
        let saved = values.map(|value| decompress(compress(value)));
        assert_eq!(saved, [0, 1, -17, 31, 32, 34, -992, 1984]);
    }

    #[test]
    fn averages() {
        let sums = [(5, 1), (5, 2), (-5, 2), (9, 3), (-6, 4)];
        let values = sums.map(|(y, count)| average(Vector { y, x: 0 }, count).y);
        assert_eq!(values, [5, 3, -3, 3, -2]);
    }
}
