//! Encodes frames: takes them one after the other, and gives packets.

mod bits;
mod headers;
mod plan;
mod progress;
mod symbol;
mod tile;
mod transform;

use crate::cdf::Cdfs;
use crate::error::EncodeError;
use crate::filter::filter_frame;
use crate::frame::{check_bit_depth, Frame, Picture};
use crate::grid::Grid;
use crate::header::{
    max_index, ChromaLayout, ColorInfo, FrameHeader, FrameSize, Quantization, SequenceHeader,
    StreamInfo,
};
use crate::matrices::OwnMatrices;
use crate::motion::MotionField;
use crate::obu::ObuKind;
use crate::tile::{Decoded, FrameContext, Tile};
use crate::transform::quantizer_step;
use bits::write_obu;
use plan::Writer;
use std::ops::Range;
use tile::Planner;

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
}

impl Default for EncoderSettings {
    fn default() -> Self {
        EncoderSettings { quantizer: 100, bit_depth: None }
    }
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
/// This is at its beginning: every frame is a key frame, and the files are much larger than they
/// have to be.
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
        let sequence = headers::sequence_header(size, frame.bit_depth(), frame.layout(), false);
        let format = (sequence, frame.color());
        let (sequence, _) = &*self.format.get_or_insert_with(|| format.clone());
        if (sequence, frame.color()) != (&format.0, format.1) {
            return Err(EncodeError::Invalid("a frame has another size or format than the first"));
        }

        let quantizer = self.settings.quantizer;
        let quantization = quantization(sequence, quantizer.into());
        let progress = ImageProgress::default();
        let (payload, output) =
            encode_key_frame(&frame, sequence, self.next, quantization, &progress)?;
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
    progress: &ImageProgress,
) -> Result<(StreamInfo, Vec<u8>), EncodeError> {
    check_color(frame.layout(), &frame.color())?;
    let size = (frame.width(), frame.height());
    let sequence = headers::sequence_header(size, frame.bit_depth(), frame.layout(), true);
    let quantization = match quantizer {
        Some(quantizer) => quantization(&sequence, quantizer),
        None => Quantization::default(),
    };
    let (payload, _) = encode_key_frame(frame, &sequence, 0, quantization, progress)?;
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
    Quantization { base_index, ..Default::default() }
}

/// Encodes a frame without looking at others. Gives the payload of its unit, and the frame that
/// decoders get.
fn encode_key_frame(
    frame: &Frame,
    sequence: &SequenceHeader,
    order: i32,
    quantization: Quantization,
    progress: &ImageProgress,
) -> Result<(Vec<u8>, Frame), EncodeError> {
    let size = (frame.width(), frame.height());
    let mut header = headers::key_frame_header(sequence, order, size, quantization)?;
    header.filters.deblocking = match header.quantization.all_lossless {
        true => [None; 4],
        false if sequence.info.layout.planes() == 1 => [Some(0), Some(0), None, None],
        false => [Some(0); 4],
    };
    let source = fill_up(frame, &header.size);
    let mut decoded = Decoded::new(sequence, &header, &[]);
    let tiles = encode_tiles(sequence, &header, &source, &mut decoded, progress);
    filter_frame(sequence, &header, &mut decoded);
    let payload = headers::write_key_frame(sequence, &header, &tiles)?;
    let picture = Picture {
        size: header.size,
        bit_depth: sequence.info.bit_depth,
        layout: sequence.info.layout,
        color: frame.color(),
        planes: decoded.planes,
    };
    Ok((payload, Frame::from_picture(picture)))
}

/// Encodes all tiles of a frame, and gives their data.
fn encode_tiles(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    source: &[Grid<u16>],
    decoded: &mut Decoded,
    progress: &ImageProgress,
) -> Vec<Vec<u8>> {
    let quantization = &header.quantization;
    let cdfs = Cdfs::new(quantization.base_index, sequence.transform.reduced_partitions);
    let context = FrameContext {
        sequence,
        header,
        cdfs: &cdfs,
        own_matrices: &OwnMatrices::default(),
        references: &[],
        scales: Vec::new(),
        motion_field: &MotionField::default(),
        known_segments: None,
    };
    let max = max_index(sequence.info.bit_depth);
    let steps = quantization
        .ac_change
        .map(|change| quantizer_step(quantization.base_index, change, max) as f32 / 64.0);
    let tiles = &header.tiles;
    let mut data = Vec::new();
    for rows in tiles.row_starts.windows(2) {
        for columns in tiles.column_starts.windows(2) {
            let area = (rows[0]..rows[1], columns[0]..columns[1]);
            let planner = Planner::new(source, steps, progress);
            data.push(encode_tile(&context, planner, area, decoded));
        }
    }
    data
}

fn encode_tile(
    context: &FrameContext,
    planner: Planner,
    (rows, columns): (Range<usize>, Range<usize>),
    decoded: &mut Decoded,
) -> Vec<u8> {
    const NO_ERRORS: &str = "the encoder only makes choices that are possible";
    let tile = Tile::new(context, decoded, rows.clone(), columns.clone(), planner);
    let (_, planner) = tile.decode(true).expect(NO_ERRORS);
    let writer = Writer::new(&planner.plan);
    let tile = Tile::new(context, decoded, rows, columns, writer);
    let (_, writer) = tile.decode(true).expect(NO_ERRORS);
    debug_assert!(writer.is_finished());
    writer.encoder.finish()
}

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
    fn check(frame: &Frame, quantizer: u8) -> Packet {
        let bit_depth = Some(frame.bit_depth());
        let mut encoder = Encoder::new(EncoderSettings { quantizer, bit_depth }).unwrap();
        let mut packets = encoder.encode(frame).unwrap();
        packets.extend(encoder.finish().unwrap());
        let [packet] = <[Packet; 1]>::try_from(packets).unwrap();
        let name = format!(
            "{}x{} {:?} with {} bits, quantizer {quantizer}",
            frame.width(),
            frame.height(),
            frame.layout(),
            frame.bit_depth()
        );
        let mut decoder = Decoder::new();
        let mut decoded = decoder.decode(&packet.data).expect(&name);
        decoded.extend(decoder.finish());
        assert_eq!(decoded.len(), 1, "{name}");
        assert_same(&packet.frame, &decoded[0], &name);
        packet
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
                        check(&frame, quantizer);
                    }
                }
            }
        }
    }
}
