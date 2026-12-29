//! Encodes frames: takes them one after the other, and gives packets.

mod bits;
mod effort;
mod filters;
mod headers;
mod plan;
mod progress;
mod rows;
mod search;
mod symbol;
mod transform;

use crate::cdf::Cdfs;
use crate::error::EncodeError;
use crate::frame::{check_bit_depth, Frame, Picture};
use crate::grid::Grid;
use crate::header::{
    max_index, Choice, ChromaLayout, ColorInfo, FrameHeader, FrameSize, Quantization,
    SequenceHeader, StreamInfo,
};
use crate::matrices::OwnMatrices;
use crate::motion::MotionField;
use crate::obu::ObuKind;
use crate::threads::{default_threads, Threads};
use crate::tile::{Decoded, FilterChoices, FrameContext, Tile};
use crate::transform::quantizer_step;
use bits::write_obu;
pub(crate) use effort::DEFAULT_SPEED;
use effort::{Effort, FASTEST};
use filters::FilterSearch;
use plan::{Plan, Writer};
use rows::Rows;
use std::ops::Range;

pub use progress::{ImageFormat, ImageProgress, Progress};

/// How much the sum of all squared errors may grow to save one bit. The unit is the square of the
/// step between the levels of coefficients.
const BIT_PRICE: f32 = 0.1;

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
            threads: default_threads(),
        }
    }
}

impl EncoderSettings {
    /// The largest number for [`speed`](Self::speed), which takes the least time.
    pub const MAX_SPEED: u8 = FASTEST;
}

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
    /// 0 for key frames. There are no others yet.
    pub layer: usize,
    /// The usual quantizer of the frame, from 1 to 255.
    pub quantizer: u8,
    /// The number of bytes.
    pub size: usize,
}

/// Encodes AV2 video.
///
/// So far, every frame is a key frame, which is stored as if it was a picture of its own. So videos
/// need much more data than with frames that make use of earlier ones.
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
    /// The number of the next frame.
    next: i32,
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
        Ok(Encoder { settings, format: None, next: 0, progress: Progress::default() })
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
        let effort = Effort::new(self.settings.speed, false);
        let sequence =
            headers::sequence_header(size, frame.bit_depth(), frame.layout(), false, &effort);
        let format = (sequence, frame.color());
        let (sequence, _) = &*self.format.get_or_insert_with(|| format.clone());
        if (sequence, frame.color()) != (&format.0, format.1) {
            return Err(EncodeError::Invalid("a frame has another size or format than the first"));
        }

        let quantizer = self.settings.quantizer;
        let quantization = quantization(sequence, quantizer.into());
        let progress = ImageProgress::default();
        let threads = Threads::new(self.settings.threads);
        let KeyFrame { payload, output, .. } = encode_key_frame(
            &frame,
            sequence,
            self.next,
            quantization,
            &effort,
            threads,
            &progress,
        )?;
        let mut data = Vec::new();
        write_obu(ObuKind::TemporalDelimiter, &[], &mut data);
        write_start(sequence, &frame.color(), &mut data);
        write_obu(ObuKind::ClosedLoopKey, &payload, &mut data);
        self.next += 1;
        self.progress.add_frame();
        let contents = vec![EncodedFrame { layer: 0, quantizer, size: data.len() }];
        Ok(vec![Packet { data, frame: output, contents }])
    }

    /// Gives the packets that are left after the last frame.
    pub fn finish(&mut self) -> Result<Vec<Packet>, EncodeError> {
        Ok(Vec::new())
    }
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
    check_color(frame.layout(), &frame.color())?;
    let size = (frame.width(), frame.height());
    let effort = Effort::new(speed, quantizer.is_none());
    let sequence = headers::sequence_header(size, frame.bit_depth(), frame.layout(), true, &effort);
    let quantization = match quantizer {
        Some(quantizer) => quantization(&sequence, quantizer),
        None => Quantization::default(),
    };
    let KeyFrame { payload, sequence, .. } =
        encode_key_frame(frame, &sequence, 0, quantization, &effort, threads, progress)?;
    let mut data = Vec::new();
    write_start(&sequence, &frame.color(), &mut data);
    write_obu(ObuKind::ClosedLoopKey, &payload, &mut data);
    Ok((sequence.info, data))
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

/// How to scale coefficients, for a quantizer in the scale for 8 bits. With more bits, samples are
/// larger, and so are the steps for the same quantizer.
fn quantization(sequence: &SequenceHeader, quantizer: i32) -> Quantization {
    let max = max_index(sequence.info.bit_depth);
    let base_index = (quantizer + max as i32 - 255).clamp(1, max as i32) as usize;
    let trellis = sequence.transform.trellis == Choice::On;
    Quantization { base_index, trellis, ..Default::default() }
}

/// A frame that is encoded without looking at others.
struct KeyFrame {
    /// The payload of its unit.
    payload: Vec<u8>,
    /// What decoders get.
    output: Frame,
    /// The sequence header that goes with it. For single pictures, this has just the tools that
    /// they use.
    sequence: SequenceHeader,
}

fn encode_key_frame(
    frame: &Frame,
    sequence: &SequenceHeader,
    order: i32,
    quantization: Quantization,
    effort: &Effort,
    threads: Threads,
    progress: &ImageProgress,
) -> Result<KeyFrame, EncodeError> {
    let size = (frame.width(), frame.height());
    let mut header = headers::key_frame_header(sequence, order, size, quantization)?;
    let source = fill_up(frame, &header.size);
    let steps = steps(sequence, &header.quantization);
    let mut decoded = Decoded::new(sequence, &header, &[]);
    let max = (1 << sequence.info.bit_depth) - 1;
    let rough = threads.in_parallel(
        source.iter().zip(steps).enumerate().collect(),
        |(plane, (source, step))| {
            let shift = if plane > 0 { sequence.info.layout.shifts().1 } else { 0 };
            let rows = (4 * header.size.rows).next_multiple_of(64) >> shift;
            match header.quantization.all_lossless {
                true => (source.clone(), Grid::new(rows / 8, source.stride() / 8, 0.0)),
                false => search::draft::roughen(source, rows, step, max),
            }
        },
    );
    let (rough, details): (Vec<_>, Vec<_>) = rough.into_iter().unzip();
    let rows = Rows {
        sequence,
        header: &header,
        source: &source,
        rough: &rough,
        details: &details,
        steps,
        effort,
        progress,
    };
    let plans = rows.plan(&mut decoded, threads);

    let mut sequence = sequence.clone();
    if !header.quantization.all_lossless {
        let weights = steps.map(|step| 1.0 / (BIT_PRICE * step * step));
        let search =
            FilterSearch { sequence: &sequence, source: &source, weights, effort, threads };
        search.run(&mut header, &mut decoded);
    }
    if sequence.single_picture {
        headers::keep_used_filters(&mut sequence, &header.filters);
    }

    let tiles = write_tiles(&sequence, &header, &plans, &mut decoded);
    let payload = headers::write_key_frame(&sequence, &header, &tiles)?;
    let picture = Picture {
        size: header.size,
        bit_depth: sequence.info.bit_depth,
        layout: sequence.info.layout,
        color: frame.color(),
        planes: decoded.planes,
    };
    Ok(KeyFrame { payload, output: Frame::from_picture(picture), sequence })
}

/// The steps between the levels of coefficients in each plane, in the scale of samples.
fn steps(sequence: &SequenceHeader, quantization: &Quantization) -> [f32; 3] {
    let max = max_index(sequence.info.bit_depth);
    quantization
        .ac_change
        .map(|change| quantizer_step(quantization.base_index, change, max) as f32 / 64.0)
}

/// The areas of all tiles, as rows and columns in units of four luma samples.
fn tile_areas(header: &FrameHeader) -> impl Iterator<Item = (Range<usize>, Range<usize>)> + '_ {
    let ranges = |starts: &[usize]| starts.windows(2).map(|ends| ends[0]..ends[1]).collect();
    let columns: Vec<Range<usize>> = ranges(&header.tiles.column_starts);
    header.tiles.row_starts.windows(2).flat_map(move |rows| {
        let rows = rows[0]..rows[1];
        columns.clone().into_iter().map(move |columns| (rows.clone(), columns))
    })
}

fn frame_context<'a>(
    sequence: &'a SequenceHeader,
    header: &'a FrameHeader,
    cdfs: &'a Cdfs,
    own_matrices: &'a OwnMatrices,
    motion_field: &'a MotionField,
) -> FrameContext<'a> {
    FrameContext {
        sequence,
        header,
        cdfs,
        own_matrices,
        references: &[],
        scales: Vec::new(),
        motion_field,
        known_segments: None,
    }
}

/// Writes the blocks of all tiles, and which filters they use. This is what `decoded.filters` has.
fn write_tiles(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    plans: &[Plan],
    decoded: &mut Decoded,
) -> Vec<Vec<u8>> {
    let cdfs = Cdfs::new(header.quantization.base_index, sequence.transform.reduced_partitions);
    let (own_matrices, motion_field) = (OwnMatrices::default(), MotionField::default());
    let context = frame_context(sequence, header, &cdfs, &own_matrices, &motion_field);
    let choices = FilterChoices::new(sequence, header, &[]);
    let choices = std::mem::replace(&mut decoded.filters, choices);
    let write = |((rows, columns), plan)| {
        let tile = Tile::new(&context, decoded, rows, columns, Writer::new(plan, &choices));
        let (_, writer) = tile.decode(true).expect(NO_ERRORS);
        debug_assert!(writer.is_finished());
        writer.encoder.finish()
    };
    tile_areas(header).zip(plans).map(write).collect()
}

const NO_ERRORS: &str = "the encoder only makes choices that are possible";

/// Copies the samples of a frame. The planes are filled up to whole superblocks with the samples
/// at the edges.
fn fill_up(frame: &Frame, size: &FrameSize) -> Vec<Grid<u16>> {
    let planes = frame.planes().enumerate().map(|(i, plane)| {
        let (shift_x, shift_y) = if i > 0 { frame.layout().shifts() } else { (0, 0) };
        let height = (4 * size.rows).next_multiple_of(256) >> shift_y;
        let width = (4 * size.columns).next_multiple_of(256) >> shift_x;
        let mut output = Grid::new(height, width, 0);
        for y in 0..height {
            let samples = plane.row(y.min(plane.height() - 1));
            let (inside, outside) = output.row_mut(y, 0..width).split_at_mut(samples.len());
            inside.copy_from_slice(samples);
            outside.fill(samples[samples.len() - 1]);
        }
        output
    });
    planes.collect()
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

    fn check_lossless(frame: &Frame, speed: u8) {
        let progress = ImageProgress::default();
        let (_, data) = encode_image(frame, None, speed, Threads::new(2), &progress).unwrap();
        let mut decoder = Decoder::new();
        let mut decoded = decoder.decode(&data).unwrap();
        decoded.extend(decoder.finish());
        let (width, height, layout) = (frame.width(), frame.height(), frame.layout());
        assert_same(frame, &decoded[0], &format!("{width}x{height} {layout:?}, speed {speed}"));
    }

    #[test]
    fn lossless() {
        for (width, height) in [(8, 8), (17, 15), (64, 64), (100, 75)] {
            for layout in ALL_LAYOUTS {
                check_lossless(&test_frame(width, height, 8, layout), DEFAULT_SPEED);
            }
        }
    }

    #[test]
    fn all_speeds() {
        for (layout, bit_depth) in ALL_LAYOUTS.into_iter().zip([8, 10, 8, 10]) {
            let frame = test_frame(100, 75, bit_depth, layout);
            for speed in 0..=EncoderSettings::MAX_SPEED {
                check(&frame, EncoderSettings { speed, ..Default::default() });
                check_lossless(&frame, speed);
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
        let usual = Effort::new(DEFAULT_SPEED, false);
        for layout in [ChromaLayout::Yuv420, ChromaLayout::Yuv444] {
            let frame = test_frame(150, 100, 8, layout);
            let sequence = headers::sequence_header((150, 100), 8, layout, true, &usual);
            let quantization = quantization(&sequence, 140);
            let error_with = |effort: Effort| {
                let threads = Threads::new(2);
                let quantization = quantization.clone();
                let result = encode_key_frame(
                    &frame,
                    &sequence,
                    0,
                    quantization,
                    &effort,
                    threads,
                    &progress,
                );
                error(&frame, &result.unwrap().output)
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
                    for quantizer in [1, 60, 130, 255] {
                        check(&frame, EncoderSettings { quantizer, ..Default::default() });
                    }
                }
            }
        }
    }
}
