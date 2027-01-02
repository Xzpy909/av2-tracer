//! Parts of a video that are encoded as a whole: a key frame, or a group of frames.
//!
//! A section knows everything that its frames need, except for the frames that they are predicted
//! from. So threads can work on several sections at the same time, and wait only for what they
//! really need.

use super::bits::write_obu;
use super::cleaning::Others;
use super::effort::{Cleaning, Effort, Kind};
use super::frame::{Earlier, Encoded, Original, Task};
use super::group::{self, KeptFrame, PlannedFrame, PlannedSlots, Step, BASE_LEVEL};
use super::importance::{self, Comparison, Importance, Later};
use super::quality::step_size;
use super::same::{looks_same, similarity};
use super::threads::{Job, Threads};
use super::{headers, write_start, EncodedFrame, EncoderSettings, ImageProgress, Packet, Progress};
use crate::frame::Frame;
use crate::header::{SequenceHeader, Slot};
use crate::obu::ObuKind;
use std::sync::{Arc, OnceLock};

/// Every one of so many frames further away helps to find out what is noise.
const FAR_STEP: usize = 5;

/// At most so many of them on each side, if there are some on both sides.
const MOST_FAR_PAIRS: usize = 3;

/// How much more errors count in the first visible frame of a fade. The next ones need its detail,
/// but the comparison mostly sees that they are brighter.
const FIRST_VISIBLE: f32 = 4.0;

/// How much higher the quantizer of parts is that no other frames depend on.
const QUANTIZER_CHANGE: i32 = 4;

/// Some frames of a video that are encoded together, and what is known about them.
pub(super) struct Section {
    pub settings: EncoderSettings,
    pub sequence: SequenceHeader,
    /// The place of the first frame in the video, and that of the last key frame. This can be the
    /// same.
    pub first_number: usize,
    pub key_number: usize,
    /// The last frames before the first one.
    pub earlier: Vec<Arc<Original>>,
    /// The frames from the first one on, and some more after the last one.
    pub frames: Vec<Arc<Original>>,
    /// The number of frames until the next key frame. There can be more than are known yet.
    pub scene_length: usize,
    /// The number of frames in the group, or in that after the key frame.
    pub group_length: usize,
    /// The place in the group of the first frame that shows a picture which then gets brighter. The
    /// frame before the group has the place 0.
    pub first_visible: Option<usize>,
    /// How the frames of the group depend on each other, or those of the group after a key frame.
    pub comparison: Arc<OnceLock<Comparison>>,
    /// How much the parts of the frames matter for others.
    pub importance: OnceLock<Vec<Importance>>,
    /// The number of sections before this one.
    pub index: usize,
    pub progress: Progress,
}

/// A frame that should be encoded.
struct FramePlan {
    /// The place in the section.
    index: usize,
    /// The same in the group, where 0 stands for the frame before it.
    position: usize,
    level: usize,
    is_shown: bool,
    /// The slot that the frame goes to, if others can be predicted from it.
    slot: Option<usize>,
    /// The frames that it is predicted from, and their slots.
    references: Vec<(usize, Arc<PlannedFrame>)>,
    /// The same frame for those that are predicted from it.
    planned: Arc<PlannedFrame>,
}

/// The data of a frame, what a decoder gets from it, and facts about it.
type Finished = (Vec<u8>, Frame, EncodedFrame);

/// What a step for a section adds to the video.
enum Part {
    /// A new frame, and whether it is shown right away.
    Encoded(Job<Finished>, bool),
    /// A frame from before, and its slot. It has a new place in the order of frames if it is shown in
    /// place of another one.
    ShownAgain(Arc<PlannedFrame>, usize, Option<i32>),
}

/// What the section of a key frame finds out about the group that follows.
pub(super) struct Compared {
    /// The number of frames in the group.
    count: usize,
    comparison: Arc<OnceLock<Comparison>>,
}

/// The work on a section.
pub(super) struct Work {
    /// The number of frames.
    pub count: usize,
    section: Arc<Section>,
    importance: Job<()>,
    parts: Vec<Part>,
}

impl Section {
    /// Starts to encode the first frame as a key frame. The next section may need the second
    /// result.
    pub fn start_key_frame(self, slots: &mut PlannedSlots, threads: &Threads) -> (Work, Compared) {
        let compared = Compared { count: self.group_length, comparison: self.comparison.clone() };
        let section = Arc::new(self);
        let importance = section.start_importance(1, false, threads);
        let planned = PlannedFrame::new(section.first_number, 0);
        slots.keep_only(&planned);
        let plan = FramePlan {
            index: 0,
            position: 0,
            level: 0,
            is_shown: true,
            slot: Some(0),
            references: Vec::new(),
            planned,
        };
        let parts = vec![Part::Encoded(section.start_frame(plan, threads), true)];
        (Work { count: 1, section, importance, parts }, compared)
    }

    /// Starts to encode the first frames as a group. `known` comes from the last section if that is
    /// a key frame.
    pub fn start_group(
        mut self,
        known: Option<Compared>,
        slots: &mut PlannedSlots,
        threads: &Threads,
    ) -> Work {
        let count = self.group_length;
        let known = known.filter(|known| known.count == count);
        let is_started = known.is_some();
        if let Some(Compared { comparison, .. }) = known {
            self.comparison = comparison;
        }
        let section = Arc::new(self);
        let importance = section.start_importance(0, is_started, threads);
        // One more than blocks are searched in. The probabilities often start better with that one.
        let most = Effort::new(section.settings.speed, Kind::Video).references + 1;
        let start = |step: Step| match step {
            Step::Encode { index, level, is_shown, is_reference } => {
                let number = section.first_number + index;
                let references = slots.choose(number, level, section.first_number, most);
                let planned = PlannedFrame::new(number, level);
                let slot = is_reference.then(|| slots.next_slot(number));
                if let Some(slot) = slot {
                    slots.keep(&planned, slot);
                }
                let position = index + 1;
                let plan =
                    FramePlan { index, position, level, is_shown, slot, references, planned };
                Part::Encoded(section.start_frame(plan, threads), is_shown)
            }
            Step::Show { index } => {
                let (slot, frame) = slots.find(section.first_number + index);
                Part::ShownAgain(frame, slot, None)
            }
            Step::Repeat { index, place } => {
                section.progress.add_frame();
                let (slot, frame) = slots.find(section.first_number + place - 1);
                Part::ShownAgain(frame, slot, Some(section.order(index)))
            }
        };
        let steps = group::without_repeats(group::steps(count), |place, other| {
            section.looks_same(place, other)
        });
        let parts = steps.into_iter().map(start).collect();
        Work { count, section, importance, parts }
    }

    /// Starts to encode a frame as soon as those that it needs are there.
    fn start_frame(self: &Arc<Self>, plan: FramePlan, threads: &Threads) -> Job<Finished> {
        let (section, same) = (self.clone(), self.clone());
        let needed: Vec<_> = plan.references.iter().map(|(_, frame)| frame.clone()).collect();
        let is_ready =
            move || section.importance.get().is_some() && needed.iter().all(|f| f.kept().is_some());
        threads.start(self.rank(plan.level), is_ready, move |threads| {
            let finished = same.encode_frame(plan, threads);
            same.progress.add_frame();
            finished
        })
    }

    /// The rank of the work on a frame. Those that many others wait for go first, even if they
    /// belong to one of the next sections.
    fn rank(&self, level: usize) -> usize {
        self.index + level
    }

    /// Starts to find out how much the frames of a group matter for others, and also the one before
    /// it. `first` is the index of the first frame of the group. If the section before this one has
    /// already started to compare the frames, this waits for it.
    fn start_importance(
        self: &Arc<Self>,
        first: usize,
        is_started: bool,
        threads: &Threads,
    ) -> Job<()> {
        let (section, same) = (self.clone(), self.clone());
        let is_ready = move || !is_started || same.comparison.get().is_some();
        threads.start(self.rank(0), is_ready, move |threads| {
            let comparison = section.comparison.get_or_init(|| section.compare(first, threads));
            let later = section.look_further(first);
            let is_new = section.importance.set(comparison.importance(later.as_ref())).is_ok();
            debug_assert!(is_new);
        })
    }

    /// The frame before the one with this index.
    fn frame_before(&self, index: usize) -> &Original {
        let before = index.checked_sub(1).map_or(self.earlier.last(), |i| self.frames.get(i));
        before.expect("a video starts with a key frame")
    }

    /// Finds out how the frames of a group depend on each other, and on the one before them.
    fn compare(&self, first: usize, threads: &Threads) -> Comparison {
        let frames = (first..=first + self.group_length).map(|index| self.frame_before(index));
        Comparison::new(&frames.collect::<Vec<_>>(), self.step(), threads)
    }

    /// Finds out how the scene goes on after a group.
    fn look_further(&self, first: usize) -> Option<Later> {
        let end = first + self.group_length;
        let count = self.scene_length - end;
        Later::new(self.frame_before(end), &self.frames[end..], count, self.step())
    }

    /// Whether a frame can be shown in place of another one. These are places in the group, see
    /// `Step::Repeat`.
    fn looks_same(&self, place: usize, other: usize) -> bool {
        // The differences should not be easier to see than what gets lost anyway.
        let limit = (0.3 * self.step()).min(3.0);
        let frames = [place, other].map(|place| self.frame_before(place));
        looks_same(frames[0], frames[1], limit) && !self.moves_slowly(place, other)
    }

    /// Whether two frames that look the same are part of a slow movement or a slow fade. These should
    /// not stop for some frames and then jump. Something slow goes on for longer, while noise is
    /// different in other frames.
    fn moves_slowly(&self, place: usize, other: usize) -> bool {
        /// Frames up to so many places away show how it goes on.
        const DISTANCE: usize = 8;
        let (first, last) = (place.min(other), place.max(other));
        let (before, end) = (first.saturating_sub(DISTANCE), self.scene_length);
        let after = (last + DISTANCE).min(end).min(self.frames.len());
        // The two frames themselves would always seem to be similar.
        let others = match (before < first, last < after) {
            (true, true) => [after, before],
            (true, false) => [first - 1, before],
            (false, true) => [after, last + 1],
            (false, false) => return false,
        };
        let [change, others] =
            [[last, first], others].map(|places| places.map(|place| self.frame_before(place)));
        // In small frames there is less noise that cancels out.
        let count = change[0].luma.planes[2].width * change[0].luma.planes[2].height;
        similarity(change, others) > 0.15 + 3.0 / (count as f32).sqrt()
    }

    /// The place of a frame in the order that decoders use.
    fn order(&self, index: usize) -> i32 {
        (self.first_number + index - self.key_number) as i32
    }

    fn quantizer(&self) -> i32 {
        i32::from(self.settings.quantizer) + QUANTIZER_CHANGE
    }

    /// The usual size of the steps between levels, in samples with 8 bits.
    fn step(&self) -> f32 {
        step_size(self.quantizer().min(255) as usize, 0, 8)
    }

    /// The frames from the same scene that help to remove the noise of one, if there are some. This
    /// only pays off for frames that many others depend on.
    fn others(&self, index: usize, level: usize) -> Option<Others<'_>> {
        if level > BASE_LEVEL {
            return None;
        }
        let Cleaning { reach, rings } = Cleaning::new(self.settings.speed);
        let mut before: Vec<&Original> = Vec::new();
        let mut is_first = self.frames[index].starts_scene;
        for other in self.earlier.iter().chain(&self.frames[..index]).rev() {
            if is_first {
                break;
            }
            is_first = other.starts_scene;
            before.push(other);
        }
        let after = self.frames[index + 1..].iter().take_while(|other| !other.starts_scene);
        let after: Vec<&Original> = after.map(|other| &**other).collect();
        let close = [&before, &after].into_iter().flat_map(|frames| frames.iter().take(reach));
        let close: Vec<&Original> = close.copied().collect();
        if close.is_empty() {
            return None;
        }
        let [before, after] = [before, after]
            .map(|frames| frames.into_iter().skip(reach).skip(FAR_STEP - 1).step_by(FAR_STEP));
        let far = match level {
            // Most frames of the scene depend on this one, so it should be their average.
            0 => (Vec::new(), after.collect()),
            // Slow changes only cancel each other out if there are as many frames on both sides.
            _ => before.zip(after).take(MOST_FAR_PAIRS).unzip(),
        };
        Some(Others { close, far: [far.0, far.1], rings })
    }

    /// Encodes a frame. Those that it is predicted from have to be there.
    fn encode_frame(&self, plan: FramePlan, threads: &Threads) -> Finished {
        let FramePlan { index, position, level, is_shown, slot, references, planned } = plan;
        let is_key = level == 0;
        let importance = self.importance.get().expect("frames wait for this");
        let mut importance = importance::weights(&importance[position], level);
        if self.first_visible == Some(position) {
            importance.values_mut().for_each(|weight| *weight *= FIRST_VISIBLE);
        }
        let order = self.order(index);
        let kept = references.iter().map(|(slot, frame)| {
            (*slot, frame.kept().expect("frames wait for those that they are predicted from"))
        });
        let kept: Vec<(usize, &KeptFrame)> = kept.collect();
        let refreshes = slot.map_or(0, |slot| 1 << slot);
        let original = &self.frames[index];
        let Encoded { payload, stored, samples, quantizer, is_screen, .. } = Task {
            original,
            others: self.others(index, level).as_ref(),
            importance: Some(&importance),
            // The other frames mostly show what these have. It would take more data to do the same
            // there, without much of a difference.
            keeps_lines: level <= BASE_LEVEL + 1,
            sequence: &self.sequence,
            order,
            quantizer: Some(self.quantizer()),
            earlier: (!is_key).then_some(Earlier { references: &kept, refreshes, is_shown }),
            // The frames in the middle of a group look like those around them.
            is_screen: kept
                .first()
                .filter(|_| level > BASE_LEVEL)
                .map(|(_, frame)| frame.is_screen),
            effort: &Effort::new(self.settings.speed, Kind::Video),
            threads,
            progress: &ImageProgress::default(),
        }
        .run()
        .expect("the size of the frames has been checked");
        let mut data = Vec::new();
        if is_key {
            write_start(&self.sequence, &original.picture.color, &mut data);
        }
        let kind = if is_key { ObuKind::ClosedLoopKey } else { ObuKind::TileGroup };
        write_obu(kind, &payload, &mut data);
        let quantizer = quantizer.clamp(1, 255) as u8;
        let facts = EncodedFrame { layer: level, quantizer, size: data.len() };
        let output = Frame::from_shared(&stored.picture);
        if let Some(samples) = samples.filter(|_| slot.is_some()) {
            let slot = Slot {
                frame: Arc::new(stored),
                order: Some(order),
                place: order.into(),
                is_waiting: false,
                grain: None,
            };
            planned.keep(KeptFrame { slot, samples, is_screen });
        }
        (data, output, facts)
    }
}

impl Work {
    /// Waits until everything is encoded, and adds the packets.
    pub fn finish(self, packets: &mut Vec<Packet>) {
        self.importance.finish();
        let (mut data, mut contents) = (Vec::new(), Vec::new());
        for part in self.parts {
            if data.is_empty() {
                write_obu(ObuKind::TemporalDelimiter, &[], &mut data);
            }
            let frame = match part {
                Part::Encoded(job, is_shown) => {
                    let (new, frame, facts) = job.finish();
                    contents.push(facts);
                    data.extend_from_slice(&new);
                    if !is_shown {
                        continue;
                    }
                    frame
                }
                Part::ShownAgain(frame, slot, order) => {
                    let sequence = &self.section.sequence;
                    let existing = headers::write_existing_frame(sequence, slot, order);
                    write_obu(ObuKind::ExistingFrame, &existing, &mut data);
                    let kept = frame.kept().expect("the frame was encoded before");
                    Frame::from_shared(&kept.slot.frame.picture)
                }
            };
            let (data, contents) = (std::mem::take(&mut data), std::mem::take(&mut contents));
            packets.push(Packet { data, frame, contents });
        }
    }
}
