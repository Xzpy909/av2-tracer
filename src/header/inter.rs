//! The part of a frame header that only frames with references have.

use super::references::{distance, Order, Slot, Slots, MAX_REFERENCES};
use super::sequence::{MotionModes, MotionTools, OpticalFlow, SequenceHeader};
use super::{FrameHeader, FrameKind};
use crate::bits::BitReader;
use crate::block::{InterpolationFilter, Precision, Vector};
use crate::error::{DecodeError, Result};
use crate::predict::divide_by_table;
use crate::warp::Warp;

/// One of the references of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Reference {
    pub slot: usize,
    pub order: Order,
    /// How many frames the current one is after the reference. This is negative for references
    /// that are shown later.
    pub distance: i32,
}

/// The settings for interpolated prediction: a picture between two references.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Interpolation {
    /// The interpolated picture is the whole frame, and there are no tiles.
    pub is_whole_frame: bool,
    pub fills_holes: bool,
    /// The number of the weights for both references.
    pub weights: usize,
    /// The motion of the whole frame, in addition to that of its parts.
    pub vector: Vector,
    pub filter: InterpolationFilter,
}

/// Which frames the settings of an inter frame start from. The numbers are those of references.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Origins {
    /// The probabilities.
    pub cdfs: Option<usize>,
    /// Other probabilities to blend with these.
    pub blended_cdfs: Option<usize>,
    /// The map of segments.
    pub segments: Option<usize>,
}

/// A frame that only replaces some parts of one of its references.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PartialUpdate {
    pub reference: usize,
    /// Nothing changes at all.
    pub is_empty: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct InterHeader {
    pub references: Vec<Reference>,
    /// The nearest references that are shown before and after the frame.
    pub closest_past: Option<usize>,
    pub closest_future: Option<usize>,
    pub furthest_future: Option<usize>,
    /// The reference for blocks that belong to a segment without any changes.
    pub segment_reference: usize,
    pub same_reference_pairs: usize,
    pub update: Option<PartialUpdate>,
    /// The whole frame is a copy of its only reference, which can be larger.
    pub is_bridge: bool,
    /// Whether motion vectors of earlier frames are candidates.
    pub temporal_vectors: bool,
    /// At which places motion is projected, in steps of eight samples.
    pub projection_step: usize,
    pub interpolation: Option<Interpolation>,
    pub optical_flow: OpticalFlow,
    /// How many bits there can be for the choice of an expected vector.
    pub vector_bits: usize,
    pub precision: Precision,
    pub block_precision: bool,
    /// The filter for all blocks. Otherwise blocks can choose.
    pub filter: Option<InterpolationFilter>,
    pub modes: MotionModes,
    pub origins: Origins,
    /// Whether blocks can have two references.
    pub pairs: bool,
    /// The references for blocks without any information of their own.
    pub skip_mode: Option<[usize; 2]>,
    pub adapted_brightness: bool,
    /// Whether blocks can take over a warp and its vector.
    pub warp_vectors: bool,
    pub global_motion: Vec<Warp>,
}

/// What the start of a header says about the references.
pub(super) struct ReferenceChoice {
    pub is_explicit: bool,
    pub indices: Vec<usize>,
}

impl ReferenceChoice {
    pub fn parse(
        r: &mut BitReader,
        sequence: &SequenceHeader,
        kind: FrameKind,
        order: i32,
        slots: &Slots,
    ) -> Result<Self> {
        let limit = MAX_REFERENCES.min(sequence.fields.references as usize);
        let is_explicit =
            kind == FrameKind::Switch || sequence.motion.explicit_references && r.flag()?;
        if !is_explicit {
            return Ok(ReferenceChoice { is_explicit, indices: slots.choose(order, limit, None) });
        }
        let count = r.bits(3)? as usize;
        if count > limit {
            return Err(DecodeError::Invalid("there are too many references"));
        }
        let mut indices = Vec::new();
        for _ in 0..count {
            indices.push(r.bits(sequence.fields.slot_bits())? as usize);
        }
        Ok(ReferenceChoice { is_explicit, indices })
    }
}

impl InterHeader {
    /// Sorts the references by time. The other settings are the simplest ones.
    pub fn new(indices: &[usize], order: i32, slots: &Slots) -> Result<Self> {
        let mut references = Vec::new();
        for &slot in indices {
            let other = slots.get(slot)?.order;
            let distance = distance(Some(order), other).abs();
            let is_past = other.map_or(true, |other| other <= order);
            let distance = if is_past { distance } else { -distance };
            references.push(Reference { slot, order: other, distance });
        }
        let ordered = || {
            let references = references.iter().enumerate();
            references.filter(|(_, reference)| reference.order.is_some())
        };
        // The first one of several at the same distance.
        let past = ordered().filter(|(_, reference)| reference.distance > 0);
        let closest_past = past.min_by_key(|(_, reference)| reference.distance).map(|(i, _)| i);
        let future = || ordered().filter(|(_, reference)| reference.distance < 0);
        let closest_future = future().min_by_key(|(_, reference)| reference.order);
        let latest = future().map(|(_, reference)| reference.order).max();
        let furthest_future = future().find(|(_, reference)| Some(reference.order) == latest);
        let current = ordered().find(|(_, reference)| reference.distance == 0);
        Ok(InterHeader {
            closest_past,
            closest_future: closest_future.map(|(i, _)| i),
            furthest_future: furthest_future.map(|(i, _)| i),
            segment_reference: current.map(|(i, _)| i).or(closest_past).unwrap_or(0),
            same_reference_pairs: 0,
            update: None,
            is_bridge: false,
            temporal_vectors: false,
            projection_step: 1,
            interpolation: None,
            optical_flow: OpticalFlow::Off,
            vector_bits: 1,
            precision: Precision::WHOLE,
            block_precision: false,
            filter: None,
            modes: MotionModes::default(),
            origins: Origins::default(),
            pairs: false,
            skip_mode: None,
            adapted_brightness: false,
            warp_vectors: false,
            global_motion: vec![Warp::IDENTITY; references.len()],
            references,
        })
    }

    /// Whether nothing else follows in the header, because there are no blocks.
    pub fn has_no_blocks(&self) -> bool {
        self.is_interpolated()
            || self.is_bridge
            || self.update.is_some_and(|update| update.is_empty)
    }

    /// The reference that some or all superblocks are copies of.
    pub fn copied_reference(&self) -> Option<usize> {
        self.update.map(|update| update.reference).or(self.is_bridge.then_some(0))
    }

    pub fn is_interpolated(&self) -> bool {
        self.interpolation.is_some_and(|interpolation| interpolation.is_whole_frame)
    }

    /// The size of the squares that have vectors of their own if the whole frame is interpolated.
    pub fn interpolated_part_size(&self, tools: &MotionTools) -> usize {
        let is_sharp =
            |interpolation: Interpolation| interpolation.filter == InterpolationFilter::Sharp;
        let is_small = tools.refines_interpolation && self.interpolation.is_some_and(is_sharp);
        if is_small {
            8
        } else {
            16
        }
    }

    /// The references from the first to the last, and how many of them are before the frame.
    pub fn sorted_references(&self, order: i32) -> (Vec<usize>, usize) {
        let order_of = |index: usize| self.references[index].order;
        let mut sorted: Vec<usize> = (0..self.references.len()).collect();
        for i in 0..sorted.len() {
            for j in i + 1..sorted.len() {
                if distance(order_of(sorted[j]), order_of(sorted[i])) < 0 {
                    sorted.swap(i, j);
                }
            }
        }
        let is_past = |&&index: &&usize| distance(order_of(index), Some(order)) < 0;
        let past = sorted.iter().take_while(is_past).count();
        (sorted, past)
    }

    /// The references for interpolation: the closest ones on both sides, or else the last two.
    pub fn interpolated_references(&self, order: i32) -> Option<(usize, usize)> {
        let (sorted, past) = self.sorted_references(order);
        let first = *sorted.get(past.checked_sub(1)?)?;
        let second = if self.has_both_sides() { past } else { past.checked_sub(2)? };
        Some((first, *sorted.get(second)?))
    }

    /// Whether there are references before and after the frame.
    pub fn has_both_sides(&self) -> bool {
        self.closest_past.is_some() && self.closest_future.is_some()
    }

    /// Reads how motion from earlier frames is used.
    pub fn parse_temporal(
        &mut self,
        r: &mut BitReader,
        tools: &MotionTools,
        kind: FrameKind,
        superblock_size: usize,
        is_interpolated: bool,
    ) -> Result<()> {
        let count = self.references.len();
        self.same_reference_pairs = tools.same_reference_pairs.min(count);
        if tools.partial_updates && kind == FrameKind::Inter && !is_interpolated && r.flag()? {
            let reference = r.bits(count.next_power_of_two().ilog2())? as usize;
            if self.references.get(reference).map_or(true, |known| known.order.is_none()) {
                return Err(DecodeError::Invalid("a reference does not exist"));
            }
            self.update = Some(PartialUpdate { reference, is_empty: r.flag()? });
        }
        let is_empty = self.update.is_some_and(|update| update.is_empty);
        self.temporal_vectors =
            kind != FrameKind::Switch && tools.temporal_vectors && !is_empty && r.flag()?;
        if self.temporal_vectors && count > 1 && superblock_size != 64 {
            self.projection_step = r.bits(1)? as usize + 1;
        }
        if tools.interpolation && self.temporal_vectors && count >= 2 {
            let is_whole_frame = tools.interpolated_frames && is_interpolated;
            let is_used = is_whole_frame || r.flag()?;
            self.parse_optical_flow(r, tools, is_whole_frame)?;
            if is_used {
                self.parse_interpolation(r, tools, is_whole_frame)?;
            }
        } else if !is_empty {
            self.parse_optical_flow(r, tools, false)?;
        }
        if is_interpolated && !self.is_interpolated() {
            return Err(DecodeError::Invalid("an interpolated frame needs two references"));
        }
        Ok(())
    }

    fn parse_optical_flow(
        &mut self,
        r: &mut BitReader,
        tools: &MotionTools,
        is_interpolated: bool,
    ) -> Result<()> {
        self.optical_flow = match tools.optical_flow {
            OpticalFlow::Off => OpticalFlow::Off,
            _ if is_interpolated && tools.refines_interpolation => OpticalFlow::All,
            _ if is_interpolated => OpticalFlow::Off,
            OpticalFlow::PerFrame if r.flag()? => OpticalFlow::PerBlock,
            OpticalFlow::PerFrame if r.flag()? => OpticalFlow::All,
            OpticalFlow::PerFrame => OpticalFlow::Off,
            choice => choice,
        };
        Ok(())
    }

    fn parse_interpolation(
        &mut self,
        r: &mut BitReader,
        tools: &MotionTools,
        is_whole_frame: bool,
    ) -> Result<()> {
        let mut interpolation = Interpolation {
            is_whole_frame,
            fills_holes: tools.fills_holes && r.flag()?,
            weights: 0,
            vector: Vector::default(),
            filter: InterpolationFilter::Sharp,
        };
        let refines = self.optical_flow != OpticalFlow::Off || tools.refinement;
        let is_even = tools.refines_interpolation && self.has_both_sides() && refines;
        if !is_even {
            interpolation.weights = r.bits(3)? as usize;
        }
        if is_whole_frame {
            if !r.flag()? {
                let sizes = [r.bits(4)? as i32, r.bits(4)? as i32];
                let mut values = [0; 2];
                for (value, size) in values.iter_mut().zip(sizes) {
                    let is_negative = size != 0 && r.flag()?;
                    *value = if is_negative { -size } else { size };
                }
                interpolation.vector = Vector { y: values[0], x: values[1] };
            }
            interpolation.filter = if r.flag()? {
                InterpolationFilter::Sharp
            } else if r.flag()? {
                InterpolationFilter::Regular
            } else {
                InterpolationFilter::Smooth
            };
        }
        self.interpolation = Some(interpolation);
        Ok(())
    }

    /// Reads which vectors and motion modes blocks can have.
    pub fn parse_vectors(
        &mut self,
        r: &mut BitReader,
        tools: &MotionTools,
        whole_samples: bool,
    ) -> Result<()> {
        self.vector_bits = tools.vector_bits;
        if tools.vector_bits_can_change && r.flag()? {
            let other = r.below(4)? as usize + 1;
            self.vector_bits = other + usize::from(other >= self.vector_bits);
        }
        if !whole_samples {
            self.precision = if r.flag()? {
                Precision::QUARTER
            } else if r.flag()? {
                Precision::EIGHTH
            } else {
                Precision::HALF
            };
            self.block_precision = tools.block_precision;
        }
        if !r.flag()? {
            self.filter = Some(match r.bits(2)? {
                0 => InterpolationFilter::Regular,
                1 => InterpolationFilter::Smooth,
                2 => InterpolationFilter::Sharp,
                _ => InterpolationFilter::Bilinear,
            });
        }
        self.modes = tools.modes;
        if tools.modes_can_change {
            let modes = &mut self.modes;
            for mode in [
                &mut modes.inter_intra,
                &mut modes.local_warp,
                &mut modes.delta_warp,
                &mut modes.extended_warp,
            ] {
                *mode = *mode && r.flag()?;
            }
        }
        Ok(())
    }

    /// Chooses the frames that the settings start from. `signaled` is the reference in the
    /// header, if there is one, or `Some(None)` for none at all.
    pub fn choose_origins(
        &mut self,
        kind: FrameKind,
        order: i32,
        base_index: usize,
        slots: &Slots,
        signaled: Option<Option<usize>>,
    ) -> Result<()> {
        if kind != FrameKind::Inter || signaled == Some(None) {
            return Ok(());
        }
        if let Some(Some(index)) = signaled {
            if self.references.get(index).map_or(true, |reference| reference.order.is_none()) {
                return Err(DecodeError::Invalid("a reference does not exist"));
            }
        }
        // The two frames with the most similar quality. Between equal ones, the closer and
        // larger one is better.
        let mut best: [Option<(i32, i32, i32, usize)>; 2] = [None; 2];
        for (i, reference) in self.references.iter().enumerate() {
            let slot = slots.get(reference.slot)?;
            let Some(slot_order) = slot.order else { continue };
            if slot.frame.kind != FrameKind::Inter || !slots.is_first(reference.slot) {
                continue;
            }
            let size = slot.frame.size();
            let difference = slot.frame.base_index.abs_diff(base_index) as i32;
            let area = (size.width * size.height).ilog2() as i32;
            let far = distance(Some(order), Some(slot_order)).abs() - 2 * area;
            let candidate = (difference, far, -slot_order, i);
            let is_better = |other: Option<(i32, i32, i32, usize)>| {
                other.map_or(true, |other| {
                    (candidate.0, candidate.1, candidate.2) < (other.0, other.1, other.2)
                })
            };
            if is_better(best[0]) {
                best = [Some(candidate), best[0]];
            } else if is_better(best[1]) {
                best[1] = Some(candidate);
            }
        }
        let [mut first, mut second] = best.map(|best| best.map(|best| best.3));
        if let Some(Some(index)) = signaled {
            if first != Some(index) {
                if second.is_none() || second == Some(index) {
                    second = first;
                }
                first = Some(index);
            }
        }
        self.origins = Origins { cdfs: first, blended_cdfs: second, segments: first };
        Ok(())
    }

    /// Reads which references blocks without information use.
    pub fn parse_skip_mode(&mut self, r: &mut BitReader) -> Result<()> {
        let mut frames = [0, 0];
        if let [first, second, ..] = self.references[..] {
            let size = |reference: Reference| match reference.order {
                Some(_) => reference.distance.abs(),
                None => 0,
            };
            if size(first).abs_diff(size(second)) <= 1 {
                frames[1] = 1;
            }
        }
        if r.flag()? {
            self.skip_mode = Some(frames);
        }
        Ok(())
    }

    /// Reads the motion of the whole frame relative to each reference.
    pub fn parse_global_motion(
        &mut self,
        r: &mut BitReader,
        kind: FrameKind,
        slots: &Slots,
    ) -> Result<()> {
        if !r.flag()? {
            return Ok(());
        }
        let count = self.references.len();
        let mut base = (Warp::IDENTITY, 1);
        let choice =
            if kind == FrameKind::Switch { count } else { r.below(count as u32 + 1)? as usize };
        if let Some(reference) = self.references.get(choice) {
            let frame = &slots.get(reference.slot)?.frame;
            if !frame.references.is_empty() {
                let index = r.below(frame.references.len() as u32)? as usize;
                base.0 = frame.global_motion[index];
                base.1 = distance(reference.order, frame.references[index]);
            }
        }
        for (i, reference) in self.references.iter().enumerate() {
            if reference.distance == 0 || reference.order.is_none() {
                continue;
            }
            let expected = scale_warp(base, reference.distance);
            if r.flag()? {
                let has_four_parameters = r.flag()?;
                self.global_motion[i] = read_warp(r, expected, has_four_parameters)?;
            }
        }
        Ok(())
    }
}

/// The precision of the numbers in the stream, by how much they are shifted, and their limit.
const TRANSLATION: (u32, i32) = (13, (1 << 14) - 1);
const MATRIX: (u32, i32) = (6, (1 << 9) - 1);

/// Turns the motion over one distance into that over another one.
fn scale_warp((base, mut from): (Warp, i32), mut to: i32) -> Warp {
    const LIMIT: i32 = (1 << 22) - 1;
    if from == 0 {
        return Warp::IDENTITY;
    }
    if from < 0 {
        (from, to) = (-from, -to);
    }
    Warp(std::array::from_fn(|i| {
        let (shift, limit) = if i < 2 { TRANSLATION } else { MATRIX };
        let center = Warp::IDENTITY.0[i];
        let input = (base.0[i] - center).clamp(-LIMIT, LIMIT);
        let scaled = divide_by_table(i64::from(input), from as u64) * i64::from(to);
        let half = 1 << (shift - 1);
        let rounded = scaled.signum() * ((scaled.abs() + half) >> shift);
        center + ((rounded.clamp(-i64::from(limit), i64::from(limit)) as i32) << shift)
    }))
}

fn read_warp(r: &mut BitReader, expected: Warp, has_four_parameters: bool) -> Result<Warp> {
    let mut read = |i: usize| -> Result<i32> {
        let (shift, limit) = if i < 2 { TRANSLATION } else { MATRIX };
        let center = Warp::IDENTITY.0[i];
        let expected = (expected.0[i] >> shift) - (center >> shift);
        let value = r.near(2 * limit + 1, expected + limit, 3)? - limit;
        Ok((value << shift) + center)
    };
    let mut warp = Warp::IDENTITY;
    warp.0[2] = read(2)?;
    warp.0[3] = read(3)?;
    if has_four_parameters {
        warp.0[4] = -warp.0[3];
        warp.0[5] = warp.0[2];
    } else {
        warp.0[4] = read(4)?;
        warp.0[5] = read(5)?;
    }
    warp.0[0] = read(0)?;
    warp.0[1] = read(1)?;
    Ok(warp)
}

/// What a frame needs to know about its references to use their settings again.
pub(super) fn slots_of<'a>(header: &FrameHeader, slots: &'a Slots) -> Result<Vec<&'a Slot>> {
    let references = header.inter.iter().flat_map(|inter| &inter.references);
    references.map(|reference| slots.get(reference.slot)).collect()
}
