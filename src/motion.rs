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
    pub references: [i8; 2],
    pub vectors: [Vector; 2],
}

impl Default for SavedVectors {
    fn default() -> Self {
        SavedVectors { references: [-1; 2], vectors: [Vector::default(); 2] }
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
    /// The vector at each position, with the number of frames that it spans.
    pub vectors: Grid<Option<(Vector, i32)>>,
    /// The vectors to each of the references.
    pub tracks: Vec<Grid<Option<Vector>>>,
    pub pair: Option<ReferencePair>,
}

/// The vector for another number of frames.
pub(crate) fn scale(vector: Vector, to: i32, from: i32) -> Vector {
    /// 2^14 divided by each distance.
    const FACTORS: [i32; 32] = [
        0, 16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638, 1489, 1365, 1260, 1170,
        1092, 1024, 963, 910, 862, 819, 780, 744, 712, 682, 655, 630, 606, 585, 564, 546, 528,
    ];
    let factor = to.clamp(-MAX_DISTANCE, MAX_DISTANCE) * FACTORS[from.min(MAX_DISTANCE) as usize];
    vector
        .map(|value| {
            let product = i64::from(value) * i64::from(factor);
            let size = (product.abs() + (1 << 13)) >> 14;
            (product.signum() * size) as i32
        })
        .limited()
}

/// Like `scale`, but the result is small enough to be saved.
fn scale_small(vector: Vector, to: i32, from: i32) -> Vector {
    small(scale(vector, to, from))
}

fn small(vector: Vector) -> Vector {
    vector.map(|value| value.clamp(-MAX_SAVED, MAX_SAVED))
}

/// The average of up to four vectors, given their sum.
fn average(sum: Vector, count: i32) -> Vector {
    let round = |value: i32, bits: u32| value.signum() * ((value.abs() + (1 << bits >> 1)) >> bits);
    sum.map(|value| match count {
        1 => value,
        2 => round(value, 1),
        3 => round(value * 85, 8),
        _ => round(value, 2),
    })
}

/// Makes a part of a vector shorter by storing only the first bits and how many there are.
pub(crate) fn compress(value: i32) -> i32 {
    let size = value.abs();
    let shift = size.checked_ilog2().unwrap_or(0).saturating_sub(4);
    value.signum() * ((size >> shift) + (shift << 4) as i32)
}

fn decompress(value: i32) -> i32 {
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

/// Where the vectors of a reference cross the current frame. There can be one place for each of
/// three groups of columns, so that columns do not depend on each other.
type Crossings = [Grid<Option<(u16, u16)>>; 3];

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
        vectors: old.vectors.resized(rows, columns, None),
        tracks: old_tracks.take(count).map(|old| old.resized(rows, columns, None)).collect(),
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
        let empty = || Grid::new(size, columns, None);
        Tracer {
            own_rows: 0..0,
            rows,
            columns,
            step,
            unit_log2,
            field: MotionField {
                vectors: Grid::new(size, columns, None),
                tracks: (0..count).map(|_| Grid::new(size, columns, None)).collect(),
                pair: None,
            },
            crossings: (0..count).map(|_| [empty(), empty(), empty()]).collect(),
        }
    }

    /// Forgets everything and goes to other rows.
    fn move_to(&mut self, start: usize) {
        fn clear<T: Copy>(grid: &mut Grid<Option<T>>, start: usize) {
            grid.values_mut().for_each(|value| *value = None);
            grid.move_to(start);
        }
        self.own_rows = start..(start + (1 << self.unit_log2)).min(self.rows);
        clear(&mut self.field.vectors, start);
        self.field.tracks.iter_mut().for_each(|tracks| clear(tracks, start));
        self.crossings.iter_mut().flatten().for_each(|crossings| clear(crossings, start));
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
        let ends: Vec<_> = source.frame.references.iter().map(same_reference).collect();
        for y in self.own_rows.clone().step_by(self.step) {
            for x in (0..self.columns).step_by(self.step) {
                let saved = &source.frame.motion[(y, x)];
                let list = usize::from(is_backward);
                let Ok(index) = usize::try_from(saved.references[list]) else { continue };
                let (Some(&end), Some(&order)) =
                    (ends.get(index), source.frame.references.get(index))
                else {
                    continue;
                };
                let vector = saved.vectors[list].map(decompress);
                if let Some(end) = end.filter(|_| !self.crossings.is_empty()) {
                    self.extend_tracks(reference, (y, x), end, vector);
                }
                let span = order.map_or(0, |_| sign * distance(source.order, order));
                if !(0..=MAX_DISTANCE).contains(&span) {
                    continue;
                }
                let projected = scale(vector, to_current, span);
                let place = self.place((y, x), projected);
                let Some(place) = place.filter(|&place| self.is_near((y, x), place)) else {
                    continue;
                };
                let is_better = match self.field.vectors[place] {
                    None => true,
                    Some((_, known)) => target.is_some() && target == end && known != span,
                };
                if !is_better {
                    continue;
                }
                if !self.crossings.is_empty() {
                    let group = self.group(place.1);
                    let crossing = Some((place.0 as u16, place.1 as u16));
                    self.crossings[reference][group][(y, x)] = crossing;
                    self.field.tracks[reference][place] = Some(small(-projected));
                    if let Some(end) = end {
                        let rest = scale(vector, span - to_current, span);
                        self.field.tracks[end][place] = Some(small(rest));
                        let there = self.place((y, x), vector);
                        if let Some(there) = there.filter(|&there| self.is_near(there, place)) {
                            self.crossings[end][group][there] = crossing;
                        }
                    }
                }
                self.field.vectors[place] = Some((vector.map(|value| sign * value), span));
            }
        }
    }

    /// Continues known tracks with a vector from one reference to another.
    fn extend_tracks(&mut self, start: usize, (y, x): (usize, usize), end: usize, vector: Vector) {
        let there = self.place((y, x), vector);
        for group in 0..3 {
            if let Some(place) = self.crossings[start][group][(y, x)] {
                self.extend_track(group, (start, end), place, vector);
            }
        }
        // Those in other rows are never near.
        let Some(there) = there.filter(|there| self.own_rows.contains(&there.0)) else { return };
        for group in 0..3 {
            if let Some(place) = self.crossings[end][group][there] {
                if self.is_near((y, x), (usize::from(place.0), usize::from(place.1))) {
                    self.extend_track(group, (end, start), place, -vector);
                }
            }
        }
    }

    fn extend_track(
        &mut self,
        group: usize,
        (from, to): (usize, usize),
        crossing: (u16, u16),
        vector: Vector,
    ) {
        let place = (usize::from(crossing.0), usize::from(crossing.1));
        let tracks = &mut self.field.tracks;
        if tracks[to][place].is_some() {
            return;
        }
        let known = tracks[from][place].unwrap_or_default();
        let whole = small(known + vector);
        tracks[to][place] = Some(whole);
        let there = self.place(place, whole);
        if let Some(there) = there.filter(|&there| self.is_near(there, place)) {
            self.crossings[to][group][there] = Some(crossing);
        }
    }

    /// The position that a vector leads to, if it is inside the frame.
    fn place(&self, (y, x): (usize, usize), vector: Vector) -> Option<(usize, usize)> {
        let moved = |start: usize, distance: i32, end: usize| {
            let position = start as i32 + distance / 64;
            usize::try_from(position).ok().filter(|&position| position < end)
        };
        let (y, x) = (moved(y, vector.y, self.rows)?, moved(x, vector.x, self.columns)?);
        let mask = !(self.step - 1);
        Some((y & mask, x & mask))
    }

    /// Whether a position is close enough to another one that comes from the same vectors.
    fn is_near(&self, (y, x): (usize, usize), base: (usize, usize)) -> bool {
        let size = 1 << self.unit_log2;
        let margin = if self.step > 1 { size } else { size / 2 };
        let start = |base: usize| base >> self.unit_log2 << self.unit_log2;
        let (top, left) = (start(base.0), start(base.1));
        (top..top + size).contains(&y) && (left..left + size + 2 * margin).contains(&(x + margin))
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
                    let Some(first) = track[(y, x)] else { continue };
                    if y + down == self.rows || x + right == self.columns {
                        continue;
                    }
                    let mut sum = first;
                    let mut count = 1;
                    for (y, x) in self.positions_around((y, x), (down, right)) {
                        if let Some(vector) = track[(y, x)] {
                            sum = sum + vector;
                            count += 1;
                        }
                    }
                    self.field.tracks[index][(y + down, x + right)] = Some(average(sum, count));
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
        let span = pair.between;
        for y in self.own_rows.clone().step_by(self.step) {
            for x in (0..self.columns).step_by(self.step) {
                if let Some((vector, from)) = &mut self.field.vectors[(y, x)] {
                    *vector = scale_small(*vector, span, *from);
                    *from = span;
                }
            }
        }
        if fills_holes {
            self.fill_holes();
            self.smooth();
        }
    }

    /// The positions next to another one, in the same square.
    fn neighbors(&self, (y, x): (usize, usize)) -> impl Iterator<Item = (usize, usize)> {
        let step = self.step;
        let is_inside = |base: usize, other: usize, end| self.is_in_unit(base, other, end);
        let (rows, columns) = (self.rows, self.columns);
        let above = y.checked_sub(step).filter(|&other| is_inside(y, other, rows));
        let left = x.checked_sub(step).filter(|&other| is_inside(x, other, columns));
        let positions = [
            above.map(|y| (y, x)),
            left.map(|x| (y, x)),
            is_inside(y, y + step, rows).then_some((y + step, x)),
            is_inside(x, x + step, columns).then_some((y, x + step)),
        ];
        positions.into_iter().flatten()
    }

    /// All positions, square by square.
    fn positions(&self) -> impl Iterator<Item = (usize, usize)> {
        let (columns, step) = (self.columns, self.step);
        let size = 1 << self.unit_log2;
        let own_rows = self.own_rows.clone();
        (0..columns).step_by(size).flat_map(move |left| {
            own_rows.clone().step_by(step).flat_map(move |y| {
                (left..(left + size).min(columns)).step_by(step).map(move |x| (y, x))
            })
        })
    }

    fn fill_holes(&mut self) {
        for place in self.positions() {
            if let Some(vector) = self.field.vectors[place] {
                for other in self.neighbors(place) {
                    self.field.vectors[other].get_or_insert(vector);
                }
            }
        }
    }

    fn smooth(&mut self) {
        /// 2^16 divided by the number of vectors.
        const FACTORS: [i64; 6] = [0, 65536, 32768, 21845, 16384, 13107];
        let known = self.field.vectors.clone();
        for place in self.positions() {
            let mut sum = Vector::default();
            let mut span = 0;
            let mut count = 0;
            for other in self.neighbors(place).chain([place]) {
                if let Some((vector, from)) = known[other] {
                    sum = sum + vector;
                    (span, count) = (from, count + 1);
                }
            }
            let average = sum.map(|value| {
                let product = i64::from(value) * FACTORS[count];
                (product.signum() * ((product.abs() + (1 << 15)) >> 16)) as i32
            });
            self.field.vectors[place] = (count > 0).then_some((average, span));
        }
    }

    /// Fills in the positions that were left out.
    fn fill_gaps(&mut self) {
        for y in self.own_rows.clone().step_by(2) {
            for x in (0..self.columns).step_by(2) {
                for (down, right) in [(0, 1), (1, 0), (1, 1)] {
                    let vectors = &self.field.vectors;
                    let Some((mut sum, span)) = vectors[(y, x)] else { continue };
                    if y + down == self.rows || x + right == self.columns {
                        continue;
                    }
                    let mut count = 1;
                    for place in self.positions_around((y, x), (down, right)) {
                        if let Some((vector, from)) = vectors[place] {
                            let vector = scale_small(vector, span, from);
                            sum = sum + vector;
                            count += 1;
                        }
                    }
                    let filled = Some((average(sum, count), span));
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
