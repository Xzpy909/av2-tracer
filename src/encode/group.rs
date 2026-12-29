//! The order in which frames are encoded.
//!
//! Frames are encoded in groups. The last frame of a group comes first, then the one in the middle,
//! and so on. This way, most frames can be predicted from both sides. Frames that many others
//! depend on have a low level, and get more bits.

use crate::header::Slots;

/// The largest number of frames in a group.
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

/// The slot for a new frame, out of the first `count` ones. It takes the place of the oldest one
/// that is not needed any more, but the last frames of groups stay longer than the others.
pub(super) fn next_slot(slots: &Slots, levels: &[usize], count: usize, order: i32) -> usize {
    let value = |&index: &usize| {
        let other = slots.slots[index].as_ref()?.order?;
        Some(match levels[index] <= BASE_LEVEL {
            // It has not been shown yet.
            _ if other > order => i32::MAX,
            true => other + 2 * GROUP_SIZE as i32,
            false => other,
        })
    };
    (0..count).min_by_key(value).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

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
                }
            }
            assert!(shown.into_iter().eq(0..count));
            encoded.sort_unstable();
            assert!(encoded.into_iter().eq(0..count));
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
