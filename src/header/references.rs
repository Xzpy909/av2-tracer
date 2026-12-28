//! Earlier frames, and how frames choose the ones that they use.

use super::{Filters, FrameKind, FrameSize, Grain, Layers};
use crate::cdf::Cdfs;
use crate::error::{DecodeError, Result};
use crate::frame::Picture;
use crate::grid::Grid;
use crate::motion::SavedMotion;
use crate::obu::Layer;
use crate::warp::Warp;
use std::sync::Arc;

/// The most references of a frame.
pub(crate) const MAX_REFERENCES: usize = 7;

/// The place of a frame in the order in which frames are shown. References from before a switch
/// to another stream have none, and only their samples can be used.
pub(crate) type Order = Option<i32>;

/// How many frames `first` is after `second`, up to a limit.
pub(crate) fn distance(first: Order, second: Order) -> i32 {
    const LIMIT: i32 = 127;
    match (first, second) {
        (Some(first), Some(second)) => (first - second).clamp(-LIMIT, LIMIT),
        (None, None) => 0,
        (None, Some(_)) => LIMIT,
        (Some(_), None) => -LIMIT,
    }
}

/// A decoded frame, with everything that later frames can use.
pub(crate) struct StoredFrame {
    pub picture: Arc<Picture>,
    pub kind: FrameKind,
    pub layer: Layer,
    pub long_term_id: Option<u32>,
    /// Whether the frame is shown at all, unless a later frame asks for it.
    pub is_shown: bool,
    pub base_index: usize,
    /// What to add to the quantizer index for the chroma planes.
    pub chroma_change: [i32; 2],
    pub filters: Filters,
    /// Where sample offsets were used, for each plane.
    pub offset_units: [Grid<bool>; 3],
    /// The references of the frame.
    pub references: Vec<Order>,
    pub global_motion: Vec<Warp>,
    pub cdfs: Cdfs,
    pub motion: SavedMotion,
    pub segments: Grid<u8>,
}

impl StoredFrame {
    pub fn size(&self) -> &FrameSize {
        &self.picture.size
    }
}

/// One of the places for earlier frames.
#[derive(Clone)]
pub(crate) struct Slot {
    pub frame: Arc<StoredFrame>,
    pub order: Order,
    /// The same with several versions of each frame, as a number for each of them.
    pub place: i64,
    /// Whether the frame is shown when its time has come.
    pub is_waiting: bool,
    /// The film grain to show the frame with.
    pub grain: Option<Grain>,
}

/// The earlier frames that are still there.
pub(crate) struct Slots {
    pub slots: [Option<Slot>; Slots::COUNT],
    /// The slots that the current frame can use, as bits.
    pub allowed: u32,
    /// The layer of the current frame.
    pub layer: Layer,
}

impl Default for Slots {
    fn default() -> Self {
        Slots { slots: std::array::from_fn(|_| None), allowed: u32::MAX, layer: Layer::default() }
    }
}

impl Slots {
    pub const COUNT: usize = 16;

    /// The same frames without their places in the order, so that only their samples can be used.
    /// Versions that do not depend on the current one keep them.
    pub fn without_order(&self, layers: &Layers) -> Self {
        let mut slots = self.slots.clone();
        for slot in slots.iter_mut().flatten() {
            if layers.depends(slot.frame.layer.version, self.layer.version) {
                slot.order = None;
            }
        }
        Slots { slots, ..*self }
    }

    /// Only those frames that the layer of the current one can use.
    pub fn in_reach(&self, layers: &Layers) -> Self {
        let is_used = |slot: &Slot| layers.uses(self.layer, slot.frame.layer);
        let slots = self.slots.each_ref().map(|slot| slot.clone().filter(is_used));
        Slots { slots, ..*self }
    }

    pub fn get(&self, index: usize) -> Result<&Slot> {
        let slot = self.slots.get(index).and_then(Option::as_ref);
        slot.ok_or(DecodeError::Invalid("an earlier frame is missing"))
    }

    /// Whether this is the first slot with its frame.
    pub(super) fn is_first(&self, index: usize) -> bool {
        let Some(slot) = &self.slots[index] else { return false };
        let mut earlier = self.slots[..index].iter().flatten();
        !earlier.any(|other| Arc::ptr_eq(&other.frame, &slot.frame))
    }

    /// Finds the order of a frame from its lowest bits.
    pub fn whole_order(&self, low: i32, bits: u32) -> i32 {
        let slots = self.slots.iter().flatten().filter(|slot| slot.frame.is_shown);
        let latest = slots.filter_map(|slot| slot.order).max().unwrap_or(0).max(0);
        let missing = latest - (1 << bits >> 1) - low;
        if missing >= 0 {
            low + (((missing >> bits) + 1) << bits)
        } else {
            low
        }
    }

    /// Chooses the references of a frame when they are not in its header. The best ones come
    /// first. Without a size, any size is fine.
    pub fn choose(&self, order: i32, count: usize, size: Option<(usize, usize)>) -> Vec<usize> {
        let is_allowed = |index: usize| self.allowed >> index & 1 == 1;
        let has_right_size = |slot: &Slot| {
            let known = slot.frame.size();
            size.map_or(true, |size| can_scale(size, (known.width, known.height)))
        };
        let slots = self.slots.iter().enumerate();
        let slots = slots.filter_map(|(i, slot)| slot.as_ref().map(|slot| (i, slot)));
        let known = slots.clone().filter(|&(i, _)| self.is_first(i) && is_allowed(i));
        let known: Vec<_> = known.filter_map(|(i, slot)| Some((i, slot, slot.order?))).collect();
        let latest = known.iter().map(|&(.., order)| order).max().unwrap_or(0).max(0);

        let mut candidates: Vec<Candidate> = Vec::new();
        for (index, slot, slot_order) in known {
            let distance = distance(Some(order), Some(slot_order));
            let size = slot.frame.size();
            let base_index = slot.frame.base_index as i32;
            let version = slot.frame.layer.version;
            let versions_below = i32::from(self.layer.version) - i32::from(version);
            let score = base_index + time_score(distance.abs() + versions_below, latest > order)
                - ((size.width * size.height).ilog2() as i32) * 32;
            let is_new = |other: &Candidate| {
                (other.score, other.order, other.version) != (score, slot_order, version)
            };
            if has_right_size(slot) && candidates.iter().all(is_new) {
                candidates.push(Candidate {
                    index,
                    score,
                    order: slot_order,
                    version,
                    distance,
                    base_index,
                });
            }
        }
        if candidates.len() > MAX_REFERENCES {
            if let Some(worst) = find_worst(&candidates) {
                candidates[worst].score = i32::MAX;
            }
        }
        candidates.sort_by_key(|candidate| candidate.score);
        let mut chosen: Vec<_> = candidates.iter().map(|candidate| candidate.index).collect();
        chosen.truncate(count);
        if size.is_some() {
            let without_order = slots.filter(|&(i, slot)| slot.order.is_none() && is_allowed(i));
            let missing = count - chosen.len();
            chosen.extend(without_order.map(|(i, _)| i).take(missing));
        }
        chosen
    }
}

/// Whether frames can use a reference with another size.
pub(crate) fn can_scale(size: (usize, usize), reference: (usize, usize)) -> bool {
    2 * size.0 >= reference.0
        && 2 * size.1 >= reference.1
        && size.0 <= 16 * reference.0
        && size.1 <= 16 * reference.1
}

/// A frame that could be a reference. Low scores are better.
struct Candidate {
    index: usize,
    score: i32,
    order: i32,
    version: u8,
    distance: i32,
    base_index: i32,
}

/// The part of a score that depends on when a frame is shown.
fn time_score(distance: i32, has_later: bool) -> i32 {
    const SCORES: [i32; 7] = [0, 64, 96, 112, 120, 124, 126];
    if has_later {
        distance << 6
    } else {
        let near = distance.min(6);
        SCORES[near as usize] + distance - near
    }
}

/// Finds the candidate to leave out: the farthest one with a low quality, on the side that has
/// more of them.
fn find_worst(candidates: &[Candidate]) -> Option<usize> {
    let qualities = candidates.iter().map(|candidate| candidate.base_index);
    let sum = qualities.clone().max()? + qualities.min()?;
    let limit = (sum + 1) / 2;
    let farthest = |sign: i32| {
        let mut count = 0;
        let mut best = (0, 0);
        for (i, candidate) in candidates.iter().enumerate() {
            let distance = sign * candidate.distance;
            if candidate.base_index >= limit && distance > 0 {
                count += 1;
                if distance > best.0 {
                    best = (distance, i);
                }
            }
        }
        (count, best)
    };
    let (past, future) = (farthest(1), farthest(-1));
    if past.0 + future.0 == 0 {
        None
    } else if (past.0, past.1 .0) >= (future.0, future.1 .0) {
        Some(past.1 .1)
    } else {
        Some(future.1 .1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances() {
        assert_eq!(distance(Some(8), Some(3)), 5);
        assert_eq!(distance(Some(0), Some(300)), -127);
        assert_eq!(distance(None, Some(3)), 127);
        assert_eq!(distance(None, None), 0);
    }

    #[test]
    fn reference_to_leave_out() {
        let candidate = |distance, base_index| Candidate {
            index: 0,
            score: 0,
            order: 0,
            version: 0,
            distance,
            base_index,
        };
        let candidates = [candidate(1, 90), candidate(4, 90), candidate(-9, 90), candidate(8, 10)];
        assert_eq!(find_worst(&candidates), Some(1));
        assert_eq!(find_worst(&[candidate(0, 90)]), None);
        // As many on both sides.
        assert_eq!(find_worst(&candidates[1..3]), Some(1));
    }
}
