//! Encodes frames: takes them one after the other, and gives packets.

mod bits;
mod copies;
mod effort;
mod filters;
mod frame;
mod headers;
mod logarithm;
mod motion;
mod plan;
mod progress;
mod pyramid;
mod quality;
mod repeats;
mod rows;
mod search;
mod symbol;
mod transform;
mod visibility;

use crate::error::EncodeError;
use crate::frame::{check_bit_depth, Frame};
use crate::header::{ChromaLayout, ColorInfo, SequenceHeader, Slot, Slots, StreamInfo};
use crate::obu::ObuKind;
use crate::threads::{default_threads, Threads};
use bits::write_obu;
pub(crate) use effort::DEFAULT_SPEED;
use effort::{Effort, Kind, FASTEST};
use frame::{Earlier, Encoded, Task};
use pyramid::Reference;
use std::sync::Arc;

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
    /// The largest number of frames from one key frame to the next. Players can only start at key
    /// frames, but they need much more data than others. The default is 240.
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

/// How much lower the quantizers of key frames are. Many others are predicted from them, so it is
/// worth it to store them with more detail.
const KEY_BONUS: i32 = 24;

/// A piece of an encoded video, for one frame.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Packet {
    /// What a decoder needs. This is a temporal unit in the words of the AV2 specification.
    pub data: Vec<u8>,
    /// The frame that every decoder gets from it, for example to compare it with the original. It
    /// can have more bits per sample, see [`EncoderSettings::bit_depth`].
    pub frame: Frame,
    /// The frames whose data is in here.
    pub contents: Vec<EncodedFrame>,
}

/// Facts about the data of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncodedFrame {
    /// 0 for key frames, and 1 for those that are predicted from earlier ones.
    pub layer: usize,
    /// The usual quantizer of the frame, from 1 to 255.
    pub quantizer: u8,
    /// The number of bytes.
    pub size: usize,
}

/// Encodes AV2 video.
///
/// The first frame is a key frame, which is stored as a picture of its own. The others are predicted from
/// earlier ones, until the next key frame.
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
    /// The number of frames since the last key frame, including that one.
    count: usize,
    /// The frames that others can be predicted from. Decoders keep the same ones.
    slots: Slots,
    /// Their samples, prepared for finding motion.
    samples: [Option<Arc<Reference>>; 8],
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
        let (slots, progress) = (Slots::default(), Progress::default());
        let samples = Default::default();
        Ok(Encoder { settings, format: None, count: 0, slots, samples, progress })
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
        let frame = frame.with_bit_depth(self.settings.bit_depth.unwrap_or(10))?;
        let size = (frame.width(), frame.height());
        let effort = Effort::new(self.settings.speed, Kind::Video);
        let sequence =
            headers::sequence_header(size, frame.bit_depth(), frame.layout(), false, &effort);
        let format = (sequence, frame.color());
        let (sequence, _) = &*self.format.get_or_insert_with(|| format.clone());
        if (sequence, frame.color()) != (&format.0, format.1) {
            return Err(EncodeError::Invalid("a frame has another size or format than the first"));
        }

        let is_key = self.count % self.settings.key_distance.max(1) == 0;
        if is_key {
            self.count = 0;
        }
        let order = self.count as i32;
        let refreshes = 1 << next_slot(&self.slots, sequence.fields.references as usize);
        let earlier = Earlier { slots: &self.slots, samples: &self.samples, refreshes };
        let Encoded { payload, stored, samples, quantizer, .. } = Task {
            frame: &frame,
            sequence,
            order,
            quantizer: Some(
                i32::from(self.settings.quantizer) - if is_key { KEY_BONUS } else { 0 },
            ),
            earlier: (!is_key).then_some(earlier),
            effort: &effort,
            threads: Threads::new(self.settings.threads),
            progress: &ImageProgress::default(),
        }
        .run()?;
        let mut data = Vec::new();
        write_obu(ObuKind::TemporalDelimiter, &[], &mut data);
        if is_key {
            write_start(sequence, &frame.color(), &mut data);
        }
        let kind = if is_key { ObuKind::ClosedLoopKey } else { ObuKind::TileGroup };
        write_obu(kind, &payload, &mut data);
        self.count += 1;
        self.progress.add_frame();
        let quantizer = quantizer.clamp(1, 255) as u8;
        let layer = usize::from(!is_key);
        let contents = vec![EncodedFrame { layer, quantizer, size: data.len() }];
        let output = Frame::shown(&stored.picture, None, 0);
        if is_key {
            // Decoders forget everything from before. The frame only goes to the first slot.
            self.slots = Slots::default();
            self.samples = Default::default();
        }
        let slot = Slot {
            frame: Arc::new(stored),
            order: Some(order),
            place: order.into(),
            is_waiting: false,
            grain: None,
        };
        let number = if is_key { 0 } else { refreshes.trailing_zeros() as usize };
        self.slots.slots[number] = Some(slot);
        self.samples[number] = samples.map(Arc::new);
        Ok(vec![Packet { data, frame: output, contents }])
    }

    /// Gives the packets that are left after the last frame.
    pub fn finish(&mut self) -> Result<Vec<Packet>, EncodeError> {
        Ok(Vec::new())
    }
}

/// The slot for the next frame, if there are so many. It takes the place of the oldest one, but key
/// frames stay.
fn next_slot(slots: &Slots, count: usize) -> usize {
    let order = |&slot: &usize| slots.slots[slot].as_ref().map(|slot| slot.order);
    (1..count).min_by_key(order).unwrap_or(0)
}

/// Encodes a frame as a single image, like those in AVIF files. The quantizer is for 8 bits per
/// sample, and it can be below 1 if there are more. Without it, nothing gets lost. Gives the facts
/// about the image that a file has to repeat, and the data.
pub(crate) fn encode_image(
    frame: &Frame,
    quantizer: Option<i32>,
    speed: u8,
    threads: Threads,
    progress: &ImageProgress,
) -> Result<(StreamInfo, Vec<u8>), EncodeError> {
    let (encoded, data) = encode_picture(frame, quantizer, speed, threads, progress)?;
    Ok((encoded.sequence.info, data))
}

/// Encodes a frame as a single picture. Also gives all the data that a decoder needs.
fn encode_picture(
    frame: &Frame,
    quantizer: Option<i32>,
    speed: u8,
    threads: Threads,
    progress: &ImageProgress,
) -> Result<(Encoded, Vec<u8>), EncodeError> {
    check_color(frame.layout(), &frame.color())?;
    let size = (frame.width(), frame.height());
    let kind = if quantizer.is_none() { Kind::ExactPicture } else { Kind::Picture };
    let effort = Effort::new(speed, kind);
    let sequence = headers::sequence_header(size, frame.bit_depth(), frame.layout(), true, &effort);
    let (sequence, effort) = (&sequence, &effort);
    let earlier = None;
    let task = Task { frame, sequence, order: 0, quantizer, earlier, effort, threads, progress };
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

    /// Lines of text on areas with plain colors, like on a screen. There are only a few letters. One
    /// part is noisy.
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

    /// A video of a camera that moves over a picture, with something else that moves in front of it.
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
            for size in [(1, 1), (8, 40), (70, 9), (130, 100)] {
                let frames = moving_frames(4, size, bit_depth, layout);
                for (quantizer, speed) in [(1, 6), (60, 0), (90, 2), (140, 5), (255, 9)] {
                    check_video(
                        &frames,
                        EncoderSettings { quantizer, speed, ..Default::default() },
                    );
                }
            }
        }
    }

    /// Frames that show the same as before from another place need little data, and look as good.
    #[test]
    fn motion_is_found() {
        for layout in ALL_LAYOUTS {
            let frames = moving_frames(6, (200, 140), 8, layout);
            for (quantizer, limit) in [(70, 3), (120, 4)] {
                let settings = EncoderSettings { quantizer, speed: 4, ..Default::default() };
                let packets = check_video(&frames, settings);
                let errors: Vec<f64> =
                    frames.iter().zip(&packets).map(|(a, b)| error(a, &b.frame)).collect();
                let sizes: Vec<usize> = packets.iter().map(|packet| packet.data.len()).collect();
                let results =
                    format!("{layout:?}, {quantizer}: {sizes:?} bytes, errors {errors:?}");
                assert!(sizes[1..].iter().all(|size| size * limit < sizes[0]), "{results}");
                assert!(
                    errors[1..].iter().all(|&error| error < 4.0 * errors[0] + 1.0),
                    "{results}"
                );
            }
        }
    }

    #[test]
    fn key_frames() {
        let frames = moving_frames(7, (64, 64), 8, ChromaLayout::Yuv420);
        for (key_distance, expected) in [(0, 7), (1, 7), (3, 3), (6, 2), (7, 1), (240, 1)] {
            let settings = EncoderSettings { key_distance, speed: 7, ..Default::default() };
            let packets = check_video(&frames, settings);
            let is_key = |packet: &Packet| packet.contents[0].layer == 0;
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

    /// The same for a single picture. Without a quantizer, nothing gets lost. Gives the number of
    /// bytes.
    fn check_picture(frame: &Frame, quantizer: Option<i32>, speed: u8) -> usize {
        let (progress, threads) = (ImageProgress::default(), Threads::new(2));
        let (picture, data) = encode_picture(frame, quantizer, speed, threads, &progress).unwrap();
        let mut decoder = Decoder::new();
        let mut decoded = decoder.decode(&data).unwrap();
        decoded.extend(decoder.finish());
        let (width, height, layout) = (frame.width(), frame.height(), frame.layout());
        let name = format!("{width}x{height} {layout:?}, quantizer {quantizer:?}, speed {speed}");
        assert_same(&Frame::shown(&picture.stored.picture, None, 0), &decoded[0], &name);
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
            let sequence = headers::sequence_header((150, 100), 8, layout, true, &usual);
            let error_with = |effort: Effort| {
                let task = Task {
                    frame: &frame,
                    sequence: &sequence,
                    order: 0,
                    quantizer: Some(140),
                    earlier: None,
                    effort: &effort,
                    threads: Threads::new(2),
                    progress: &progress,
                };
                error(&frame, &Frame::shown(&task.run().unwrap().stored.picture, None, 0))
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
