//! The order in which frames are encoded, and which ones they are predicted from.
//!
//! Frames are encoded in groups. The last frame of a group comes first, then the one in the middle,
//! and so on. This way, most frames can be predicted from both sides. Frames that many others
//! depend on have a low level, and get more bits. Those of the same level do not depend on each
//! other, so that several threads can encode them at the same time. A group can also start before
//! the one in front of it is ready, because it only needs frames of the same or lower levels from
//! there.

use super::pyramid::Reference;
use crate::header::Slot;
use std::sync::{Arc, OnceLock};

/// The usual number of frames in a group. Only a few have more, see `fades`.
pub(super) const GROUP_SIZE: usize = 16;

/// The level of the last frame of a group. Key frames have the level 0.
pub(super) const BASE_LEVEL: usize = 1;

/// What to do next with a group of frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    /// Encodes a frame. If it is not shown right away, others can refer to it before.
    Encode { index: usize, level: usize, is_shown: bool, is_reference: bool },
    /// Shows a frame that was encoded before.
    Show { index: usize },
    /// Shows another frame in place of one that looks the same. Its place in the group is one more
    /// than the index, and 0 stands for the frame before the group.
    Repeat { index: usize, place: usize },
}

/// The steps for a group of frames, whose indices start at zero.
pub(super) fn steps(count: usize) -> Vec<Step> {
    let mut steps = Vec::new();
    if count == 0 {
        return steps;
    }
    let index = count - 1;
    let is_shown = count == 1;
    steps.push(Step::Encode { index, level: BASE_LEVEL, is_shown, is_reference: true });
    // Positions are higher by one than indices, because the frame before the group is zero.
    add_steps_between(&mut steps, 0, count, BASE_LEVEL + 1);
    if !is_shown {
        steps.push(Step::Show { index });
    }
    steps
}

/// Leaves out frames that look the same as the closest reference frame before or after them, as long
/// as that is encoded earlier. Only the last frame of a group always stays. `looks_same` gets the
/// places of a frame and of the other one, see `Step::Repeat`.
pub(super) fn without_repeats(
    steps: Vec<Step>,
    looks_same: impl Fn(usize, usize) -> bool,
) -> Vec<Step> {
    // The places of the reference frames, and those of repeated frames with what they look like.
    let (mut kept, mut repeats) = (vec![0], Vec::new());
    let find_step = |step: Step| match step {
        Step::Encode { index, level, is_shown, is_reference } => {
            let place = index + 1;
            let before = kept.iter().copied().filter(|&other| other < place).max();
            let after = kept.iter().copied().filter(|&other| other > place).min();
            let mut closest = before.into_iter().chain(after).filter(|_| level > BASE_LEVEL);
            if let Some(other) = closest.find(|&other| looks_same(place, other)) {
                repeats.push((place, other));
                return is_shown.then_some(Step::Repeat { index, place: other });
            }
            if is_reference {
                kept.push(place);
            }
            Some(step)
        }
        Step::Show { index } => {
            let other = repeats.iter().find(|(place, _)| *place == index + 1);
            Some(other.map_or(step, |&(_, place)| Step::Repeat { index, place }))
        }
        Step::Repeat { .. } => Some(step),
    };
    steps.into_iter().filter_map(find_step).collect()
}

/// Adds the steps for the frames between two others that have been encoded.
fn add_steps_between(steps: &mut Vec<Step>, first: usize, last: usize, level: usize) {
    if last - first < 2 {
        return;
    }
    let middle = (first + last) / 2;
    let index = middle - 1;
    let is_shown = middle - first == 1;
    let is_reference = last - first > 2;
    steps.push(Step::Encode { index, level, is_shown, is_reference });
    add_steps_between(steps, first, middle, level + 1);
    if !is_shown {
        steps.push(Step::Show { index });
    }
    add_steps_between(steps, middle, last, level + 1);
}

/// A frame that later ones can be predicted from.
pub(super) struct KeptFrame {
    /// What decoders keep of it.
    pub slot: Slot,
    /// Its luma samples, prepared for finding motion.
    pub samples: Reference,
    /// Whether it is a screen with text.
    pub is_screen: bool,
}

/// The same before it is encoded. Others can already plan to be predicted from it.
pub(super) struct PlannedFrame {
    /// The place in the video.
    number: usize,
    level: usize,
    kept: OnceLock<KeptFrame>,
}

impl PlannedFrame {
    pub fn new(number: usize, level: usize) -> Arc<Self> {
        Arc::new(PlannedFrame { number, level, kept: OnceLock::new() })
    }

    /// Lets others use the frame, after it has been encoded.
    pub fn keep(&self, frame: KeptFrame) {
        let is_new = self.kept.set(frame).is_ok();
        debug_assert!(is_new);
    }

    /// The frame, if it has been encoded already.
    pub fn kept(&self) -> Option<&KeptFrame> {
        self.kept.get()
    }
}

/// The places for frames that later ones can be predicted from. Decoders do the same with theirs.
#[derive(Default)]
pub(super) struct PlannedSlots {
    frames: [Option<Arc<PlannedFrame>>; 8],
}

impl PlannedSlots {
    /// At most `count` frames that a new one can be predicted from, with the best ones first. Each
    /// of them comes with its slot. `first` is the number of the first frame in the group.
    pub fn choose(
        &self,
        number: usize,
        level: usize,
        first: usize,
        count: usize,
    ) -> Vec<(usize, Arc<PlannedFrame>)> {
        let is_allowed = |frame: &PlannedFrame| match level {
            BASE_LEVEL => frame.level <= BASE_LEVEL,
            _ => frame.level < level || frame.level == level && frame.number < first,
        };
        let frames = self.frames.iter().enumerate();
        let mut frames: Vec<(usize, Arc<PlannedFrame>)> = frames
            .filter_map(|(slot, frame)| Some((slot, frame.clone()?)))
            .filter(|(_, frame)| is_allowed(frame))
            .collect();
        // The closest ones are the most similar ones. Those of lower levels look better.
        frames.sort_by_key(|(_, frame)| (frame.number.abs_diff(number), frame.level));
        frames.truncate(count);
        frames
    }

    /// Finds a frame by its number, and gives its slot.
    pub fn find(&self, number: usize) -> (usize, Arc<PlannedFrame>) {
        let frames = self.frames.iter().enumerate();
        let mut frames = frames.filter_map(|(slot, frame)| Some((slot, frame.clone()?)));
        let found = frames.find(|(_, frame)| frame.number == number);
        found.expect("frames are kept until they are shown")
    }

    /// The slot for a new frame. It takes the place of the oldest one that is not needed any more,
    /// but the last frames of groups stay longer than the others.
    pub fn next_slot(&self, number: usize) -> usize {
        let value = |&slot: &usize| {
            let frame = self.frames[slot].as_ref()?;
            Some(match frame.level <= BASE_LEVEL {
                // It has not been shown yet.
                _ if frame.number > number => usize::MAX,
                true => frame.number + 2 * GROUP_SIZE,
                false => frame.number,
            })
        };
        (0..self.frames.len()).min_by_key(value).unwrap_or(0)
    }

    /// Puts a frame into a slot.
    pub fn keep(&mut self, frame: &Arc<PlannedFrame>, slot: usize) {
        self.frames[slot] = Some(frame.clone());
    }

    /// Puts a key frame into the first slot. Decoders forget everything else.
    pub fn keep_only(&mut self, frame: &Arc<PlannedFrame>) {
        *self = PlannedSlots::default();
        self.keep(frame, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    /// Every frame is encoded once and shown once in the right order, and frames that are not
    /// shown right away are references.
    #[test]
    fn all_frames_are_shown_in_order() {
        for count in 0..40 {
            let mut shown = Vec::new();
            let mut encoded = Vec::new();
            for step in steps(count) {
                match step {
                    Step::Encode { index, is_shown, is_reference, .. } => {
                        assert!(is_shown || is_reference);
                        encoded.push(index);
                        if is_shown {
                            shown.push(index);
                        }
                    }
                    Step::Show { index } => {
                        assert!(encoded.contains(&index));
                        shown.push(index);
                    }
                    Step::Repeat { .. } => unreachable!("nobody has looked for these"),
                }
            }
            assert!(shown.into_iter().eq(0..count));
            encoded.sort_unstable();
            assert!(encoded.into_iter().eq(0..count));
        }
    }

    /// Frames are predicted from closer ones on both sides, but not from those of higher levels, and
    /// from the same level only in other groups. So frames of a level can be encoded at the same
    /// time.
    #[test]
    fn frames_of_a_level_do_not_need_each_other() {
        let mut slots = PlannedSlots::default();
        slots.keep_only(&PlannedFrame::new(0, 0));
        for (first, count) in [(1, 16), (17, 16), (33, 7), (40, 16), (56, 32), (88, 16)] {
            for step in steps(count) {
                let Step::Encode { index, level, is_reference, .. } = step else { continue };
                let number = first + index;
                let references = slots.choose(number, level, first, 7);
                assert!(references.iter().any(|(_, frame)| frame.number < number));
                if level > BASE_LEVEL {
                    assert!(references.iter().any(|(_, frame)| frame.number > number));
                }
                for (slot, frame) in references {
                    let highest = match level {
                        BASE_LEVEL => BASE_LEVEL,
                        _ if frame.number < first => level,
                        _ => level - 1,
                    };
                    assert!(frame.level <= highest, "{number} is predicted from {}", frame.number);
                    assert_eq!(slots.find(frame.number).0, slot);
                }
                if is_reference {
                    let slot = slots.next_slot(number);
                    slots.keep(&PlannedFrame::new(number, level), slot);
                }
            }
        }
    }

    /// Frames are shown in place of others only as long as they are kept.
    #[test]
    fn repeated_frames_are_kept() {
        let mut random = Random::new(1);
        for _ in 0..300 {
            let mut slots = PlannedSlots::default();
            slots.keep_only(&PlannedFrame::new(0, 0));
            let (mut first, share) = (1, random.below(11));
            for _ in 0..6 {
                let count = if random.below(3) == 0 { 1 + random.below(32) } else { 16 };
                let same: Vec<bool> = (0..33 * 33).map(|_| random.below(10) < share).collect();
                let looks_same = |place: usize, other: usize| same[33 * place + other];
                let mut shown = 0;
                for step in without_repeats(steps(count), looks_same) {
                    let index = match step {
                        Step::Encode { index, level, is_shown, is_reference } => {
                            let number = first + index;
                            if is_reference {
                                let slot = slots.next_slot(number);
                                slots.keep(&PlannedFrame::new(number, level), slot);
                            }
                            if !is_shown {
                                continue;
                            }
                            index
                        }
                        Step::Show { index } => {
                            slots.find(first + index);
                            index
                        }
                        Step::Repeat { index, place } => {
                            slots.find(first + place - 1);
                            assert!(looks_same(index + 1, place));
                            index
                        }
                    };
                    assert_eq!(index, shown);
                    shown += 1;
                }
                assert_eq!(shown, count);
                first += count;
            }
        }
    }

    #[test]
    fn small_group() {
        let encode = |index, level, is_shown, is_reference| Step::Encode {
            index,
            level,
            is_shown,
            is_reference,
        };
        let expected = [
            encode(3, 1, false, true),
            encode(1, 2, false, true),
            encode(0, 3, true, false),
            Step::Show { index: 1 },
            encode(2, 3, true, false),
            Step::Show { index: 3 },
        ];
        assert_eq!(steps(4), expected);
    }
}
