//! Parts of a video that are encoded as a whole: a key frame, or a group of frames.
//!
//! A section knows everything that its frames need, except for the frames that they are predicted
//! from. So threads can work on several sections at the same time, and wait only for what they
//! really need.

use super::bits::write_obu;
use super::effort::{Effort, Kind};
use super::frame::{Earlier, Encoded, Original, Task};
use super::group::{self, KeptFrame, PlannedFrame, PlannedSlots, Step};
use super::importance::{self, Comparison, Importance, Later};
use super::quality::step_size;
use super::threads::{Job, Threads};
use super::{headers, write_start, EncodedFrame, EncoderSettings, ImageProgress, Packet, Progress};
use crate::frame::Frame;
use crate::header::{SequenceHeader, Slot};
use crate::obu::ObuKind;
use std::sync::{Arc, OnceLock};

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
    /// The frame before the first one.
    pub earlier: Option<Arc<Original>>,
    /// The frames from the first one on, and some more after the last one.
    pub frames: Vec<Arc<Original>>,
    /// The number of frames until the next key frame. There can be more than are known yet.
    pub scene_length: usize,
    /// The number of frames in the group, or in that after the key frame.
    pub group_length: usize,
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
    /// A frame from before, and its slot.
    ShownAgain(Arc<PlannedFrame>, usize),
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
                Part::ShownAgain(frame, slot)
            }
        };
        let parts = group::steps(count).into_iter().map(start).collect();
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
            let later = section.look_further(first, threads);
            let is_new = section.importance.set(comparison.importance(later.as_ref())).is_ok();
            debug_assert!(is_new);
        })
    }

    /// The frame before the one with this index.
    fn frame_before(&self, index: usize) -> &Original {
        let before = index.checked_sub(1).map_or(self.earlier.as_ref(), |i| self.frames.get(i));
        before.expect("a video starts with a key frame")
    }

    /// Finds out how the frames of a group depend on each other, and on the one before them.
    fn compare(&self, first: usize, threads: &Threads) -> Comparison {
        let frames = (first..=first + self.group_length).map(|index| self.frame_before(index));
        Comparison::new(&frames.collect::<Vec<_>>(), self.step(), threads)
    }

    /// Finds out how the scene goes on after a group.
    fn look_further(&self, first: usize, threads: &Threads) -> Option<Later> {
        let end = first + self.group_length;
        let around = [first, end].map(|index| self.frame_before(index));
        Later::new(around, &self.frames[end..], self.scene_length - end, self.step(), threads)
    }

    fn quantizer(&self) -> i32 {
        i32::from(self.settings.quantizer) + QUANTIZER_CHANGE
    }

    /// The usual size of the steps between levels, in samples with 8 bits.
    fn step(&self) -> f32 {
        step_size(self.quantizer().min(255) as usize, 0, 8)
    }

    /// Encodes a frame. Those that it is predicted from have to be there.
    fn encode_frame(&self, plan: FramePlan, threads: &Threads) -> Finished {
        let FramePlan { index, position, level, is_shown, slot, references, planned } = plan;
        let is_key = level == 0;
        let importance = self.importance.get().expect("frames wait for this");
        let importance = importance::weights(&importance[position], level);
        let order = (self.first_number + index - self.key_number) as i32;
        let kept = references.iter().map(|(slot, frame)| {
            (*slot, frame.kept().expect("frames wait for those that they are predicted from"))
        });
        let kept: Vec<(usize, &KeptFrame)> = kept.collect();
        let refreshes = slot.map_or(0, |slot| 1 << slot);
        let original = &self.frames[index];
        let Encoded { payload, stored, samples, quantizer, .. } = Task {
            original,
            importance: Some(&importance),
            sequence: &self.sequence,
            order,
            quantizer: Some(self.quantizer()),
            earlier: (!is_key).then_some(Earlier { references: &kept, refreshes, is_shown }),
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
            planned.keep(KeptFrame { slot, samples });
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
                Part::ShownAgain(frame, slot) => {
                    let existing = headers::write_existing_frame(&self.section.sequence, slot);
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
