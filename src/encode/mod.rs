//! Encodes frames: takes them one after the other, and gives packets.

mod bits;
mod cleaning;
mod color;
mod copies;
mod effort;
mod fades;
mod filters;
mod frame;
mod group;
mod headers;
mod importance;
mod incoming;
mod lines;
mod logarithm;
mod motion;
mod plan;
mod progress;
mod pyramid;
mod quality;
mod repeats;
mod rows;
mod same;
mod scenes;
mod search;
mod section;
mod symbol;
pub(crate) mod threads;
mod transform;
mod visibility;

use crate::error::EncodeError;
use crate::frame::{check_bit_depth, Frame};
use crate::header::{ChromaLayout, ColorInfo, SequenceHeader, StreamInfo};
use crate::obu::ObuKind;
use crate::threads::default_threads;
use bits::write_obu;
pub(crate) use effort::DEFAULT_SPEED;
use effort::{Cleaning, Effort, Kind, FASTEST};
use fades::{find_turn, Turn};
use frame::{Encoded, Original, Task};
use group::{PlannedSlots, GROUP_SIZE};
use importance::LOOK_AHEAD;
use incoming::{Copies, NewFrame};
use motion::guess_near_motion;
use scenes::novelty;
use section::{Compared, Section, Work};
use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use threads::Threads;

pub use progress::{ImageFormat, ImageProgress, Progress};

/// Settings for an [`Encoder`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncoderSettings {
    /// How much detail may be lost, from 1 to 255. The smaller the number, the better the frames
    /// look, and the more data they need. The default is 100.
    ///
    /// This is the scale of AV2 itself: each 24 more double the size of the errors.
    pub quantizer: u8,
    /// Bits per sample in the video: 8 or 10. The default is 10, also for frames with 8, because
    /// less is lost by rounding.
    pub bit_depth: Option<u8>,
    /// How fast to encode, from 0 to 9. With 0, files get as small as possible, and each step needs
    /// less time and a bit more data for the same quality. The default is 2.
    pub speed: u8,
    /// The largest number of frames from one key frame to the next, up to 65536. Players can only
    /// start at key frames, but they need much more data than others. The default is 240.
    pub key_distance: usize,
    /// Largest number of threads to use, by default one per CPU core. The result does not depend
    /// on it.
    pub threads: usize,
}

impl Default for EncoderSettings {
    fn default() -> Self {
        EncoderSettings {
            quantizer: 100,
            bit_depth: None,
            speed: DEFAULT_SPEED,
            key_distance: 240,
            threads: default_threads(),
        }
    }
}

impl EncoderSettings {
    /// The largest number for [`speed`](Self::speed), which takes the least time.
    pub const MAX_SPEED: u8 = FASTEST;
}

/// The largest number of frames from one key frame to the next. More would not fit into the numbers
/// that frames can have.
const MAX_KEY_DISTANCE: usize = 1 << 16;

/// A piece of an encoded video, for one frame. It can also hold others that come later, because
/// this one is predicted from them.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Packet {
    /// What a decoder needs. This is a temporal unit in the words of the AV2 specification.
    pub data: Vec<u8>,
    /// The frame that every decoder gets from it, for example to compare it with the original. It
    /// can have more bits per sample, see [`EncoderSettings::bit_depth`].
    pub frame: Frame,
    /// The frames whose data is in here. There are none if it came before.
    pub contents: Vec<EncodedFrame>,
}

/// Facts about the data of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncodedFrame {
    /// 0 for key frames, 1 for the last frame of each group, and higher numbers for the frames
    /// between them. Those only depend on frames with lower numbers, or on earlier ones.
    pub layer: usize,
    /// The usual quantizer of the frame, from 1 to 255.
    pub quantizer: u8,
    /// The number of bytes.
    pub size: usize,
}

/// Encodes AV2 video.
///
/// The first frame is a key frame, which is stored as a picture of its own. The others are
/// predicted from those around them, until the next key frame. This needs groups of 16 frames, so
/// the packets come later than the frames.
///
/// ```
/// use av2_tracer::{ChromaLayout, ColorInfo, Encoder, EncoderSettings, Frame};
///
/// // A gray frame with 64x48 samples, and color planes of half the size
/// let (luma, color) = ([128_u8; 64 * 48], [128; 32 * 24]);
/// let layout = ChromaLayout::Yuv420;
/// let frame = Frame::new(64, 48, 8, layout, ColorInfo::default(), &[&luma, &color, &color])?;
///
/// let mut encoder = Encoder::new(EncoderSettings::default())?;
/// let mut packets = encoder.encode(&frame)?;
/// packets.extend(encoder.finish()?);
/// assert_eq!(packets.len(), 1);
/// # Ok::<(), av2_tracer::EncodeError>(())
/// ```
pub struct Encoder {
    settings: EncoderSettings,
    /// What all frames have in common. This is known from the first one on.
    format: Option<(SequenceHeader, ColorInfo)>,
    /// The last frames, which threads prepare.
    incoming: VecDeque<NewFrame>,
    /// Copies of the very last one and of the one before it, for the next frame.
    last_copies: [Option<Copies>; 2],
    /// Frames that wait until enough of those after them are known.
    waiting: VecDeque<Arc<Original>>,
    /// The last frames before those that wait.
    earlier: Vec<Arc<Original>>,
    /// The number of the first frame that waits.
    next_number: usize,
    /// The number of the last frame of a fade that started before the frames that wait.
    fade_end: usize,
    /// The numbers of the last key frame and of the next one.
    last_key: usize,
    next_key: usize,
    /// The frames that others can be predicted from.
    slots: PlannedSlots,
    /// Whether all frames are there.
    is_complete: bool,
    threads: Threads,
    /// The number of key frames and groups so far.
    sections: usize,
    /// What the last section has found out about the next one.
    compared: Option<Compared>,
    /// The key frames and groups that threads are working on.
    in_work: VecDeque<Work>,
    progress: Progress,
}

impl Encoder {
    /// Prepares to encode a video.
    pub fn new(settings: EncoderSettings) -> Result<Self, EncodeError> {
        if settings.quantizer == 0 {
            return Err(EncodeError::Unsupported("videos without any loss"));
        }
        check_speed(settings.speed)?;
        settings.bit_depth.map_or(Ok(()), check_bit_depth)?;
        let threads = Threads::for_jobs(settings.threads);
        Ok(Encoder {
            settings,
            format: None,
            incoming: VecDeque::new(),
            last_copies: [None, None],
            waiting: VecDeque::new(),
            earlier: Vec::new(),
            next_number: 0,
            fade_end: 0,
            last_key: 0,
            next_key: 0,
            slots: PlannedSlots::default(),
            is_complete: false,
            threads,
            sections: 0,
            compared: None,
            in_work: VecDeque::new(),
            progress: Progress::default(),
        })
    }

    /// Counts the frames that are encoded. Another thread can look at it.
    pub fn progress(&self) -> Progress {
        self.progress.clone()
    }

    /// What the start of the video says about it. This is known from the first frame on.
    pub fn info(&self) -> Option<StreamInfo> {
        self.format.as_ref().map(|(sequence, _)| sequence.info)
    }

    /// Encodes the next frame. All frames need the same size and format.
    ///
    /// The packets are for this frame or for earlier ones, and there can be none at all.
    pub fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, EncodeError> {
        check_color(frame.layout(), &frame.color())?;
        let size = (frame.width(), frame.height());
        let (bit_depth, layout) = (self.settings.bit_depth.unwrap_or(10), frame.layout());
        let effort = Effort::new(self.settings.speed, Kind::Video);
        let distance = Some(self.key_distance());
        let mut sequence = headers::sequence_header(size, bit_depth, layout, distance, &effort);
        sequence.transform.separate_uv_delta = has_two_colors(frame);
        headers::check_size(&sequence)?;
        let format = (sequence, frame.color());
        if *self.format.get_or_insert_with(|| format.clone()) != format {
            return Err(EncodeError::Invalid("a frame has another size or format than the first"));
        }
        let last_copies = std::mem::take(&mut self.last_copies);
        let new = NewFrame::start(frame, bit_depth, last_copies.clone(), &self.threads);
        let [last, _] = last_copies;
        self.last_copies = [Some(new.copies.clone()), last];
        self.incoming.push_back(new);
        let mut packets = Vec::new();
        while self.incoming.len() > self.most_incoming() {
            self.take_in(&mut packets);
        }
        Ok(packets)
    }

    /// Gives the packets that are left after the last frame. If another one follows, it is a key
    /// frame.
    pub fn finish(&mut self) -> Result<Vec<Packet>, EncodeError> {
        let mut packets = Vec::new();
        while !self.incoming.is_empty() {
            self.take_in(&mut packets);
        }
        self.is_complete = true;
        while !self.waiting.is_empty() {
            self.start_next();
            self.finish_work(self.most_in_work(), &mut packets);
        }
        self.finish_work(0, &mut packets);
        self.is_complete = false;
        self.last_copies = [None, None];
        self.earlier.clear();
        self.next_key = self.next_number;
        Ok(packets)
    }

    /// The largest number of frames from one key frame to the next.
    fn key_distance(&self) -> usize {
        self.settings.key_distance.clamp(1, MAX_KEY_DISTANCE)
    }

    /// Waits until the oldest new frame is ready, and starts to encode those before it if that is
    /// possible now.
    fn take_in(&mut self, packets: &mut Vec<Packet>) {
        // So many frames wait before the next one is encoded.
        let most_waiting = GROUP_SIZE + LOOK_AHEAD + Cleaning::new(self.settings.speed).reach;
        let Some(new) = self.incoming.pop_front() else { return };
        self.waiting.push_back(Arc::new(new.finish()));
        while self.waiting.len() > most_waiting {
            self.start_next();
        }
        self.finish_work(self.most_in_work(), packets);
    }

    /// So many new frames can be prepared at the same time while others are encoded.
    fn most_incoming(&self) -> usize {
        match self.settings.threads {
            1 => 0,
            threads => threads.div_ceil(4).min(8),
        }
    }

    /// So many frames can be in work when packets are returned. More of them keep more threads
    /// busy, but need more memory.
    fn most_in_work(&self) -> usize {
        let (threads, Some((sequence, _))) = (self.settings.threads, &self.format) else {
            return 0;
        };
        if threads < 2 {
            return 0;
        }
        let count = |length: u32| (length as usize).div_ceil(sequence.superblock_size);
        let (columns, rows) = (count(sequence.info.max_width), count(sequence.info.max_height));
        // In a frame, each row of superblocks stays some of them behind the one above. So only so
        // many threads can work on it at the same time. On average, one and a half frames of each
        // group are ready to be encoded.
        let busy = (3 * columns * rows / (2 * (columns + rows::LEAD * rows))).max(1);
        threads.div_ceil(busy).min(8) * GROUP_SIZE
    }

    /// Starts to encode the next key frame or the next group.
    fn start_next(&mut self) {
        let (sequence, _) = self.format.clone().expect("this is known from the first frame on");
        let (count, turn) = self.next_group(0);
        if count == 0 {
            self.last_key = self.next_number;
            self.next_key = self.next_number + self.key_distance();
        }
        if turn.rest > 0 {
            self.fade_end = self.next_number + turn.rest;
        }
        // A key frame knows what follows.
        let (group_length, turn) = if count == 0 { self.next_group(1) } else { (count, turn) };
        let mut scene_length = self.count_until_key(1);
        if self.is_complete {
            scene_length = scene_length.min(self.waiting.len());
        }
        let section = Section {
            settings: self.settings.clone(),
            sequence,
            first_number: self.next_number,
            key_number: self.last_key,
            earlier: self.earlier.clone(),
            frames: self.waiting.iter().cloned().collect(),
            scene_length,
            group_length,
            first_visible: turn.first_visible,
            comparison: Arc::default(),
            importance: OnceLock::new(),
            index: self.sections,
            progress: self.progress.clone(),
        };
        let compared = self.compared.take();
        let work = if count == 0 {
            let (work, compared) = section.start_key_frame(&mut self.slots, &self.threads);
            self.compared = Some(compared);
            work
        } else {
            section.start_group(compared, &mut self.slots, &self.threads)
        };
        self.sections += 1;
        self.next_number += work.count;
        self.earlier.extend(self.waiting.drain(..work.count));
        let reach = Cleaning::new(self.settings.speed).reach;
        self.earlier.drain(..self.earlier.len().saturating_sub(reach));
        self.in_work.push_back(work);
    }

    /// Waits for the oldest frames in work until there are at most so many.
    fn finish_work(&mut self, limit: usize, packets: &mut Vec<Packet>) {
        while self.in_work.iter().map(|work| work.count).sum::<usize>() > limit {
            let work = self.in_work.pop_front().expect("there are frames in work");
            work.finish(packets);
        }
    }

    /// The number of frames in the group that starts with the one with this index, and what it has to
    /// do with a fade. If the frame is a key frame, there are none.
    fn next_group(&self, first: usize) -> (usize, Turn) {
        let until_key = self.count_until_key(first).min(self.waiting.len()) - first;
        let before = first.checked_sub(1).map_or(self.earlier.last(), |i| self.waiting.get(i));
        let rest = self.fade_end.saturating_sub(self.next_number + first);
        let turn = match before {
            // This fade has started before the group.
            _ if rest > 0 => Turn { count: Some(rest.min(GROUP_SIZE)), ..Turn::default() },
            Some(before) => {
                let frames = self.waiting.iter().skip(first).take(until_key);
                find_turn(&before.luma, frames.map(|frame| &*frame.luma))
            }
            None => Turn::default(),
        };
        (until_key.min(turn.count.unwrap_or(GROUP_SIZE)), turn)
    }

    /// The number of frames until the next key frame. `first` is the index of the first one that
    /// can be a key frame.
    fn count_until_key(&self, first: usize) -> usize {
        let is_cut = |&i: &usize| self.waiting[i].starts_scene && !self.is_flash(i);
        let cut = (first..self.waiting.len()).find(is_cut);
        let latest = match self.next_key - self.next_number {
            // The very next frame is a key frame, and this looks for the one after that.
            0 if first > 0 => self.key_distance(),
            count => count,
        };
        cut.unwrap_or(usize::MAX).min(latest)
    }

    /// Whether a frame is different from the one before, but the next one is clearly not.
    fn is_flash(&self, index: usize) -> bool {
        let before = index.checked_sub(1).map_or(self.earlier.last(), |i| self.waiting.get(i));
        let (Some(before), Some(after)) = (before, self.waiting.get(index + 1)) else {
            return false;
        };
        let (motion, _) = guess_near_motion(&after.luma, &before.luma);
        novelty(&before.luma, &after.luma, &motion) < 0.9
    }
}

/// Encodes a frame as a single image, like those in AVIF files. The quantizer is for 8 bits per
/// sample, and it can be below 1 if there are more. Without it, nothing gets lost. Gives the facts
/// about the image that a file has to repeat, and the data.
pub(crate) fn encode_image(
    frame: &Frame,
    quantizer: Option<i32>,
    speed: u8,
    threads: &Threads,
    progress: &ImageProgress,
) -> Result<(StreamInfo, Vec<u8>), EncodeError> {
    let (encoded, data) = encode_picture(frame, quantizer, speed, threads, progress)?;
    Ok((encoded.sequence.info, data))
}

/// Whether U and V should have steps of their own.
fn has_two_colors(frame: &Frame) -> bool {
    frame.color().is_hdr() && frame.layout() != ChromaLayout::Monochrome
}

/// Encodes a frame as a single picture. Also gives all the data that a decoder needs.
fn encode_picture(
    frame: &Frame,
    quantizer: Option<i32>,
    speed: u8,
    threads: &Threads,
    progress: &ImageProgress,
) -> Result<(Encoded, Vec<u8>), EncodeError> {
    check_color(frame.layout(), &frame.color())?;
    let size = (frame.width(), frame.height());
    let kind = if quantizer.is_none() { Kind::ExactPicture } else { Kind::Picture };
    let effort = Effort::new(speed, kind);
    let (bit_depth, layout) = (frame.bit_depth(), frame.layout());
    let mut sequence = headers::sequence_header(size, bit_depth, layout, None, &effort);
    sequence.transform.separate_uv_delta = has_two_colors(frame);
    let task = Task {
        original: &Original::new(frame, threads),
        others: None,
        importance: None,
        keeps_lines: false,
        sequence: &sequence,
        order: 0,
        quantizer,
        earlier: None,
        is_screen: None,
        effort: &effort,
        threads,
        progress,
    };
    let encoded = task.run()?;
    let mut data = Vec::new();
    write_start(&encoded.sequence, &frame.color(), &mut data);
    write_obu(ObuKind::ClosedLoopKey, &encoded.payload, &mut data);
    Ok((encoded, data))
}

/// Writes what comes in front of each key frame.
fn write_start(sequence: &SequenceHeader, color: &ColorInfo, data: &mut Vec<u8>) {
    write_obu(ObuKind::SequenceHeader, &headers::write_sequence(sequence), data);
    if let Some(colors) = headers::write_colors(color) {
        write_obu(ObuKind::ContentInterpretation, &colors, data);
    }
}

pub(crate) fn check_speed(speed: u8) -> Result<(), EncodeError> {
    if speed > FASTEST {
        return Err(EncodeError::Invalid("the speed must be from 0 to 9"));
    }
    Ok(())
}

/// How many superblocks an image has.
pub(crate) fn count_superblocks(width: usize, height: usize) -> usize {
    width.div_ceil(headers::SUPERBLOCK) * height.div_ceil(headers::SUPERBLOCK)
}

/// Some colors go only with planes of the same size.
fn check_color(layout: ChromaLayout, color: &ColorInfo) -> Result<(), EncodeError> {
    match layout {
        ChromaLayout::Yuv420 | ChromaLayout::Yuv422 if color.matrix == 0 => {
            Err(EncodeError::Invalid("RGB needs planes of the same size"))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::grid::Grid;
    use crate::header::{HLG, PQ};
    use crate::Decoder;

    /// Numbers that look random, but are the same each time.
    pub struct Random(u64);

    impl Random {
        pub fn new(seed: u64) -> Self {
            Random(seed)
        }

        pub fn below(&mut self, limit: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 20) as usize % limit
        }
    }

    /// A square picture that is easy to follow: rectangles of different sizes that cover each
    /// other. All samples are below 200.
    pub fn rectangles(side: usize, random: &mut Random) -> Grid<u16> {
        let mut picture = Grid::new(side, side, 100);
        for _ in 0..side * side / 270 {
            let (row, column) = (random.below(side - 40), random.below(side - 40));
            let (height, width) = (8 + random.below(32), 8 + random.below(32));
            let value = random.below(200) as u16;
            picture.fill(row..row + height, column..column + width, value);
        }
        picture
    }

    /// Makes a frame of a part of a picture. It is as wide as it is high.
    pub(super) fn part(picture: &Grid<u16>, row: usize, column: usize, side: usize) -> Original {
        let rows = (row..row + side).map(|row| picture.row(row, column..column + side));
        let samples: Vec<u16> = rows.flatten().copied().collect();
        let (layout, color) = (ChromaLayout::Monochrome, ColorInfo::default());
        let frame = Frame::new(side, side, 8, layout, color, &[&samples]).unwrap();
        Original::new(&frame, &Threads::new(1))
    }

    const ALL_LAYOUTS: [ChromaLayout; 4] = [
        ChromaLayout::Monochrome,
        ChromaLayout::Yuv420,
        ChromaLayout::Yuv422,
        ChromaLayout::Yuv444,
    ];

    /// A picture with smooth areas, sharp edges, lines and noise.
    fn test_frame(width: usize, height: usize, bit_depth: u8, layout: ChromaLayout) -> Frame {
        let mut random = Random::new((width * height + 1) as u64);
        let max = (1 << bit_depth) - 1;
        let planes: Vec<Vec<u16>> = (0..layout.planes())
            .map(|plane| {
                let (shift_x, shift_y) = if plane > 0 { layout.shifts() } else { (0, 0) };
                let (width, height) = ((width + shift_x) >> shift_x, (height + shift_y) >> shift_y);
                let sample = |i: usize| {
                    let (x, y) = (i % width, i / width);
                    let value = match (x / 24 + y / 40 + plane) % 5 {
                        0 => max / 3 + (x * max / 200) + (y * max / 150),
                        1 => random.below(max + 1),
                        2 => (x + y) / 3 % 2 * max,
                        3 => max / 2 + random.below(max / 16 + 1),
                        _ => max - y % 100 * max / 100,
                    };
                    value.min(max) as u16
                };
                (0..width * height).map(sample).collect()
            })
            .collect();
        let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
        Frame::new(width, height, bit_depth, layout, ColorInfo::default(), &planes).unwrap()
    }

    /// Lines of text on areas with plain colors, like on a screen. There are only a few letters.
    /// One part is noisy.
    fn screen_frame(width: usize, height: usize, bit_depth: u8, layout: ChromaLayout) -> Frame {
        let mut random = Random::new(5);
        let letters: [[bool; 35]; 4] = [(); 4].map(|_| [(); 35].map(|_| random.below(5) < 2));
        let words: Vec<usize> = (0..64).map(|_| random.below(5)).collect();
        let max = (1 << bit_depth) - 1;
        let planes: Vec<Vec<u16>> = (0..layout.planes())
            .map(|plane| {
                let (shift_x, shift_y) = if plane > 0 { layout.shifts() } else { (0, 0) };
                let (width, height) = ((width + shift_x) >> shift_x, (height + shift_y) >> shift_y);
                let mut sample = |i: usize| {
                    let (x, y) = ((i % width) << shift_x, (i / width) << shift_y);
                    let (line, column) = (y / 9, x / 6);
                    let letter = letters.get(words[(line * 11 + column) % words.len()]);
                    let is_dark =
                        |letter: &[bool; 35]| x % 6 < 5 && y % 9 < 7 && letter[y % 9 * 5 + x % 6];
                    let value = match (letter.is_some_and(is_dark), line / 5 % 2) {
                        _ if x / 40 == 3 && y / 40 == 1 => max / 2 + random.below(max / 8),
                        (true, _) => max / 10,
                        (false, 0) => max * (9 - plane) / 10,
                        (false, _) => max * (4 + 2 * plane) / 10,
                    };
                    value as u16
                };
                (0..width * height).map(&mut sample).collect()
            })
            .collect();
        let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
        Frame::new(width, height, bit_depth, layout, ColorInfo::default(), &planes).unwrap()
    }

    fn assert_same(a: &Frame, b: &Frame, name: &str) {
        assert_eq!((a.width(), a.height()), (b.width(), b.height()), "{name}");
        assert_eq!((a.bit_depth(), a.layout()), (b.bit_depth(), b.layout()), "{name}");
        assert_eq!(a.color(), b.color(), "{name}");
        for (i, (a, b)) in a.planes().zip(b.planes()).enumerate() {
            for (y, (a, b)) in a.rows().zip(b.rows()).enumerate() {
                assert!(a == b, "{name}: line {y} of plane {i} is different");
            }
        }
    }

    /// Encodes a frame, and makes sure that the decoder gets the same one as the encoder.
    fn check(frame: &Frame, settings: EncoderSettings) -> Packet {
        let bit_depth = Some(frame.bit_depth());
        let name = format!(
            "{}x{} {:?} with {} bits, {settings:?}",
            frame.width(),
            frame.height(),
            frame.layout(),
            frame.bit_depth()
        );
        let mut encoder = Encoder::new(EncoderSettings { bit_depth, ..settings }).unwrap();
        let mut packets = encoder.encode(frame).unwrap();
        packets.extend(encoder.finish().unwrap());
        let [packet] = <[Packet; 1]>::try_from(packets).unwrap();
        let mut decoder = Decoder::new();
        let mut decoded = decoder.decode(&packet.data).expect(&name);
        decoded.extend(decoder.finish());
        assert_eq!(decoded.len(), 1, "{name}");
        assert_same(&packet.frame, &decoded[0], &name);
        packet
    }

    /// A video of a camera that moves over a picture, with something else moving in front of it.
    fn moving_frames(
        count: usize,
        size: (usize, usize),
        bits: u8,
        layout: ChromaLayout,
    ) -> Vec<Frame> {
        let (width, height) = size;
        let whole = test_frame(width + 8 * count, height + 4 * count, bits, layout);
        let cut = |number: usize| {
            let planes = whole.planes().enumerate().map(|(i, plane)| {
                let (shift_x, shift_y) = if i > 0 { layout.shifts() } else { (0, 0) };
                let (width, height) = ((width + shift_x) >> shift_x, (height + shift_y) >> shift_y);
                let rows: Vec<&[u16]> = plane.rows().collect();
                let sample = move |i: usize| {
                    let (x, y) = (i % width, i / width);
                    let (left, top) = ((4 * number) >> shift_x, (2 * number) >> shift_y);
                    let is_inside = (left + 10..left + 34 + 24 / layout.planes()).contains(&x)
                        && (12..30).contains(&(y + top));
                    match is_inside {
                        true => rows[y + top][x - left],
                        false => rows[y + top][x + left],
                    }
                };
                (0..width * height).map(sample).collect()
            });
            let planes: Vec<Vec<u16>> = planes.collect();
            let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
            Frame::new(width, height, bits, layout, ColorInfo::default(), &planes).unwrap()
        };
        (0..count).map(cut).collect()
    }

    /// Encodes a video, and makes sure that the decoder gets the same frames as the encoder.
    fn check_video(frames: &[Frame], settings: EncoderSettings) -> Vec<Packet> {
        let (first, bit_depth) = (&frames[0], Some(frames[0].bit_depth()));
        let size = (first.width(), first.height(), first.layout());
        let name = format!("{size:?} with {bit_depth:?} bits, {settings:?}");
        let mut encoder = Encoder::new(EncoderSettings { bit_depth, ..settings }).unwrap();
        let mut packets: Vec<Packet> =
            frames.iter().flat_map(|frame| encoder.encode(frame).unwrap()).collect();
        packets.extend(encoder.finish().unwrap());
        let mut decoder = Decoder::new();
        let mut decoded: Vec<Frame> =
            packets.iter().flat_map(|packet| decoder.decode(&packet.data).expect(&name)).collect();
        decoded.extend(decoder.finish());
        assert_eq!((packets.len(), decoded.len()), (frames.len(), frames.len()), "{name}");
        for (i, (packet, decoded)) in packets.iter().zip(&decoded).enumerate() {
            assert_same(&packet.frame, decoded, &format!("frame {i}, {name}"));
        }
        packets
    }

    #[test]
    fn videos() {
        for (layout, bit_depth) in ALL_LAYOUTS.into_iter().zip([10, 10, 8, 8]) {
            for (count, size) in [(7, (1, 1)), (6, (8, 40)), (5, (70, 9)), (4, (130, 100))] {
                let frames = moving_frames(count, size, bit_depth, layout);
                for (quantizer, speed) in [(1, 6), (60, 0), (90, 2), (140, 5), (255, 9)] {
                    check_video(
                        &frames,
                        EncoderSettings { quantizer, speed, ..Default::default() },
                    );
                }
            }
        }
    }

    /// The steps for color and their weights are different in each frame of an HDR video.
    #[test]
    fn hdr_videos() {
        for (transfer, layout) in [PQ, HLG, PQ].into_iter().zip(&ALL_LAYOUTS[1..]) {
            for (count, size) in [(2, (9, 70)), (5, (130, 70))] {
                let color = ColorInfo { transfer, full_range: count == 2, ..ColorInfo::HDR };
                let frames = moving_frames(count, size, 10, *layout);
                let frames: Vec<Frame> = frames
                    .iter()
                    .map(|frame| {
                        let samples = frame.planes().map(|plane| plane.rows().flatten().copied());
                        let planes: Vec<Vec<u16>> = samples.map(Iterator::collect).collect();
                        let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
                        Frame::new(size.0, size.1, 10, *layout, color, &planes).unwrap()
                    })
                    .collect();
                check_video(&frames, EncoderSettings { speed: 5, ..Default::default() });
            }
        }
    }

    /// Frames that show the same as before from another place need little data, and look as good.
    #[test]
    fn motion_is_found() {
        for layout in ALL_LAYOUTS {
            let frames = moving_frames(6, (200, 140), 8, layout);
            for quantizer in [70, 120] {
                let settings = EncoderSettings { quantizer, speed: 4, ..Default::default() };
                let packets = check_video(&frames, settings);
                let errors: Vec<f64> =
                    frames.iter().zip(&packets).map(|(a, b)| error(a, &b.frame)).collect();
                let sizes: Vec<usize> = packets.iter().map(|packet| packet.data.len()).collect();
                let results =
                    format!("{layout:?}, {quantizer}: {sizes:?} bytes, errors {errors:?}");
                let average = sizes[1..].iter().sum::<usize>() / (sizes.len() - 1);
                assert!(4 * average < sizes[0], "{results}");
                assert!(
                    errors[1..].iter().all(|&error| error < 4.0 * errors[0] + 1.0),
                    "{results}"
                );
            }
        }
    }

    /// Text that moves up. Key frames have palettes and copies, and the others have palettes.
    #[test]
    fn videos_of_screens() {
        const LINES: usize = 130;
        for (layout, bit_depth) in ALL_LAYOUTS.into_iter().zip([10, 8, 10, 8]) {
            let all = screen_frame(190, LINES + 4 * 50, bit_depth, layout);
            let cut = |top: usize| {
                let planes = all.planes().enumerate().map(|(i, plane)| -> Vec<u16> {
                    let shift = if i > 0 { layout.shifts().1 } else { 0 };
                    let rows = plane.rows().skip(top >> shift).take(LINES >> shift);
                    rows.flatten().copied().collect()
                });
                let planes: Vec<Vec<u16>> = planes.collect();
                let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
                Frame::new(190, LINES, bit_depth, layout, all.color(), &planes).unwrap()
            };
            let frames: Vec<Frame> = (0..5).map(|i| cut(50 * i)).collect();
            for (quantizer, speed) in [(60, 1), (100, 5), (160, 8)] {
                let settings = EncoderSettings { quantizer, speed, ..Default::default() };
                let packets = check_video(&frames, settings);
                let contents = packets.iter().flat_map(|packet| &packet.contents);
                let sizes: Vec<usize> = contents.map(|frame| frame.size).collect();
                let picture = check_picture(&frames[0], Some(quantizer.into()), speed);
                let results = format!("{layout:?}, {quantizer}: {sizes:?} bytes, {picture} alone");
                // With planes of the same size, only pictures can copy blocks of all planes at once.
                assert!(layout == ChromaLayout::Yuv444 || 4 * sizes[0] < 5 * picture, "{results}");
                // All lines are new in the next frame, which cannot copy them.
                let is_gray = layout == ChromaLayout::Monochrome;
                assert!(!is_gray || 2 * sizes[1] < 3 * sizes[0], "{results}");
            }
        }
    }

    /// Where nothing moves and only the noise is new, most frames need hardly any data.
    #[test]
    fn still_scenes() {
        let mut random = Random::new(3);
        let picture = rectangles(240, &mut random);
        let layout = ChromaLayout::Yuv420;
        let (width, height) = (230, 140);
        let mut noisy = |_| {
            let planes = [(width, height), (width / 2, height / 2), (width / 2, height / 2)];
            let planes = planes.map(|(width, height)| -> Vec<u8> {
                let places =
                    (0..height).flat_map(|row| (0..width).map(move |column| (row, column)));
                places.map(|place| (picture[place] as usize + random.below(3)) as u8).collect()
            });
            let planes = planes.each_ref().map(Vec::as_slice);
            Frame::new(width, height, 8, layout, ColorInfo::default(), &planes).unwrap()
        };
        let frames: Vec<Frame> = (0..17).map(&mut noisy).collect();
        for speed in [2, 5, 8] {
            let packets = check_video(&frames, EncoderSettings { speed, ..Default::default() });
            let contents = packets.iter().flat_map(|packet| &packet.contents);
            let sizes: Vec<usize> = contents.map(|frame| frame.size).collect();
            // Most of this is the header.
            assert!(sizes[1..].iter().all(|&size| size < 20), "speed {speed}: {sizes:?}");
        }
    }

    #[test]
    fn key_frames() {
        let frames = moving_frames(7, (64, 64), 8, ChromaLayout::Yuv420);
        for (key_distance, expected) in [(0, 7), (1, 7), (3, 3), (6, 2), (7, 1), (240, 1)] {
            let settings = EncoderSettings { key_distance, speed: 7, ..Default::default() };
            let packets = check_video(&frames, settings);
            let is_key =
                |packet: &Packet| packet.contents.first().is_some_and(|frame| frame.layer == 0);
            assert_eq!(packets.iter().filter(|packet| is_key(packet)).count(), expected);
            // Decoders can start there.
            for start in (0..packets.len()).filter(|&i| is_key(&packets[i])) {
                let mut decoder = Decoder::new();
                for packet in &packets[start..] {
                    assert_same(&decoder.decode(&packet.data).unwrap()[0], &packet.frame, "start");
                }
            }
        }
    }

    /// Decoders have to find out the whole order of frames from its lowest bits.
    #[test]
    fn long_videos() {
        let picture = |number: usize| {
            let samples: Vec<u8> = (0..256).map(|i| (i + 3 * number) as u8).collect();
            let layout = ChromaLayout::Monochrome;
            Frame::new(16, 16, 8, layout, ColorInfo::default(), &[&samples]).unwrap()
        };
        let frames: Vec<Frame> = (0..300).map(picture).collect();
        for (length, key_distance) in [(130, 120), (300, 1000), (20, usize::MAX)] {
            let settings = EncoderSettings { key_distance, speed: 9, ..Default::default() };
            let packets = check_video(&frames[..length], settings);
            let count = packets
                .iter()
                .flat_map(|packet| &packet.contents)
                .filter(|frame| frame.layer == 0)
                .count();
            assert_eq!(count, length.div_ceil(key_distance));
        }
    }

    /// Each frame is in one packet, and the packets of a group have the frames that others need.
    #[test]
    fn groups() {
        let frames = moving_frames(38, (128, 128), 8, ChromaLayout::Yuv420);
        let settings = EncoderSettings { speed: 9, threads: 1, ..Default::default() };
        let mut encoder = Encoder::new(settings).unwrap();
        let mut packets = Vec::new();
        for (i, frame) in frames.iter().enumerate() {
            let new = encoder.encode(frame).unwrap();
            // Each group needs to know the next one and two more frames, and the key frame does too.
            let expected = match i {
                34 => 1,
                35 => 16,
                _ => 0,
            };
            assert_eq!(new.len(), expected);
            packets.extend(new);
        }
        packets.extend(encoder.finish().unwrap());
        assert_eq!(packets.len(), frames.len());
        let layers: Vec<Vec<usize>> = packets
            .iter()
            .map(|packet| packet.contents.iter().map(|frame| frame.layer).collect())
            .collect();
        assert_eq!(layers[..5], [vec![0], vec![1, 2, 3, 4, 5], vec![], vec![5], vec![]]);
        assert_eq!(layers[33..], [vec![1, 2, 3], vec![], vec![3], vec![4], vec![]]);
        // Another video can follow.
        assert!(encoder.encode(&frames[0]).unwrap().is_empty());
        assert_eq!(encoder.finish().unwrap()[0].contents[0].layer, 0);
    }

    /// The same for a single picture. Without a quantizer, nothing gets lost. Gives the number of
    /// bytes.
    fn check_picture(frame: &Frame, quantizer: Option<i32>, speed: u8) -> usize {
        let (progress, threads) = (ImageProgress::default(), &Threads::new(2));
        let (picture, data) = encode_picture(frame, quantizer, speed, threads, &progress).unwrap();
        let mut decoder = Decoder::new();
        let mut decoded = decoder.decode(&data).unwrap();
        decoded.extend(decoder.finish());
        let (width, height, layout) = (frame.width(), frame.height(), frame.layout());
        let name = format!("{width}x{height} {layout:?}, quantizer {quantizer:?}, speed {speed}");
        assert_same(&Frame::from_shared(&picture.stored.picture), &decoded[0], &name);
        if quantizer.is_none() {
            assert_same(frame, &decoded[0], &name);
        }
        data.len()
    }

    /// Text with palettes and copies
    #[test]
    fn screens() {
        for (layout, bit_depth) in ALL_LAYOUTS.into_iter().zip([10, 8, 10, 8]) {
            let frame = screen_frame(190, 130, bit_depth, layout);
            for (quantizer, speed) in
                [(None, 0), (None, 2), (None, 9), (Some(60), 1), (Some(160), 6)]
            {
                let size = check_picture(&frame, quantizer, speed);
                // Small color planes do not have copies.
                if matches!(layout, ChromaLayout::Monochrome | ChromaLayout::Yuv444) {
                    let limit = 190 * 130 * layout.planes() / 6;
                    assert!(size < limit, "{size} bytes, {layout:?}, {quantizer:?}, {speed}");
                }
            }
        }
    }

    #[test]
    fn lossless() {
        for (width, height) in [(8, 8), (17, 15), (64, 64), (100, 75)] {
            for layout in ALL_LAYOUTS {
                check_picture(&test_frame(width, height, 8, layout), None, DEFAULT_SPEED);
            }
        }
    }

    #[test]
    fn all_speeds() {
        for (layout, bit_depth) in ALL_LAYOUTS.into_iter().zip([8, 10, 8, 10]) {
            let frame = test_frame(100, 75, bit_depth, layout);
            for speed in 0..=EncoderSettings::MAX_SPEED {
                check(&frame, EncoderSettings { speed, ..Default::default() });
                check_picture(&frame, Some(100), speed);
                check_picture(&frame, None, speed);
            }
        }
    }

    #[test]
    fn threads_change_nothing() {
        let frame = test_frame(200, 300, 8, ChromaLayout::Yuv420);
        let encode =
            |threads| check(&frame, EncoderSettings { threads, ..Default::default() }).data;
        let expected = encode(1);
        assert!([2, 3, 8].into_iter().all(|threads| encode(threads) == expected));

        let frames = moving_frames(4, (200, 150), 8, ChromaLayout::Yuv420);
        let encode = |threads| -> Vec<Vec<u8>> {
            let packets = check_video(&frames, EncoderSettings { threads, ..Default::default() });
            packets.into_iter().map(|packet| packet.data).collect()
        };
        let expected = encode(1);
        assert!([2, 5].into_iter().all(|threads| encode(threads) == expected));
    }

    /// The mean squared error of all planes.
    fn error(a: &Frame, b: &Frame) -> f64 {
        let samples = |frame: &Frame| -> Vec<u16> {
            frame
                .planes()
                .flat_map(|plane| plane.rows().flatten().copied().collect::<Vec<_>>())
                .collect()
        };
        let (a, b) = (samples(a), samples(b));
        let sum: f64 = a.iter().zip(&b).map(|(a, b)| f64::from(a.abs_diff(*b)).powi(2)).sum();
        sum / a.len() as f64
    }

    /// Each filter brings the frame closer to the source.
    #[test]
    fn filters_help() {
        let progress = ImageProgress::default();
        let usual = Effort::new(DEFAULT_SPEED, Kind::Video);
        for layout in [ChromaLayout::Yuv420, ChromaLayout::Yuv444] {
            let frame = test_frame(150, 100, 8, layout);
            let original = Original::new(&frame, &Threads::new(1));
            let sequence = headers::sequence_header((150, 100), 8, layout, None, &usual);
            let error_with = |effort: Effort| {
                let task = Task {
                    original: &original,
                    others: None,
                    sequence: &sequence,
                    order: 0,
                    importance: None,
                    keeps_lines: false,
                    quantizer: Some(140),
                    earlier: None,
                    is_screen: None,
                    effort: &effort,
                    threads: &Threads::new(2),
                    progress: &progress,
                };
                error(&frame, &Frame::from_shared(&task.run().unwrap().stored.picture))
            };
            let none = Effort {
                cdef_blocks: 0,
                sample_offsets: false,
                guided: false,
                restoration: false,
                ..usual
            };
            let with_one = [
                Effort { cdef_blocks: 1, ..none },
                Effort { sample_offsets: true, ..none },
                Effort { guided: true, ..none },
                Effort { restoration: true, ..none },
            ];
            let with_one = with_one.map(error_with);
            let (none, all) = (error_with(none), error_with(usual));
            let errors =
                format!("{layout:?}: {none} without filters, {with_one:?}, {all} with all");
            assert!(with_one.iter().all(|error| (all..none).contains(error)), "{errors}");
        }
    }

    #[test]
    fn decoder_gets_the_same_frame() {
        let sizes = [
            (1, 1),
            (1, 40),
            (70, 2),
            (8, 8),
            (9, 7),
            (16, 16),
            (17, 15),
            (33, 64),
            (64, 33),
            (65, 63),
            (100, 75),
            (130, 200),
        ];
        for (width, height) in sizes {
            for bit_depth in [8, 10] {
                for layout in ALL_LAYOUTS {
                    let frame = test_frame(width, height, bit_depth, layout);
                    for quantizer in [1, 130, 255] {
                        check(&frame, EncoderSettings { quantizer, ..Default::default() });
                    }
                    for quantizer in [-40, 60, 130, 255] {
                        check_picture(&frame, Some(quantizer), DEFAULT_SPEED);
                    }
                }
            }
        }
    }
}
