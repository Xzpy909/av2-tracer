//! Encoding frames and decoding them again.

use crate::damage::Random;
use crate::videos::{decode, raw_samples, video};
use av2_tracer::{
    ChromaLayout, ColorInfo, Decoder, EncodeError, Encoder, EncoderSettings, Frame, IvfWriter,
    Packet,
};

/// Videos in all formats: with 8 and 10 bits, 4:2:2, 4:4:4, and without color.
pub const FORMATS: [&str; 6] = [
    "intra.ivf",
    "filters-10-bits.ivf",
    "filters-422.ivf",
    "intra-10-bits-422.ivf",
    "intra-444.ivf",
    "monochrome.ivf",
];

/// An encoder that keeps the bit depth of its input.
fn encoder(quantizer: u8, speed: u8, frame: &Frame) -> Encoder {
    let mut settings = EncoderSettings::default();
    (settings.quantizer, settings.speed) = (quantizer, speed);
    settings.bit_depth = Some(frame.bit_depth());
    Encoder::new(settings).unwrap()
}

/// Encodes the same frame once with each quantizer. Its last digit is also the speed.
pub fn encode(frame: &Frame, quantizers: &[u8]) -> Vec<Packet> {
    let frame = std::slice::from_ref(frame);
    quantizers.iter().flat_map(|&quantizer| encode_video(frame, quantizer)).collect()
}

/// The upper left corner of a frame. If that is too small, its edges are repeated.
pub fn cut(frame: &Frame, width: usize, height: usize) -> Frame {
    cut_at(frame, (0, 0), width, height)
}

/// A part of a frame that starts at the given column and row, which have to be even.
fn cut_at(frame: &Frame, (left, top): (usize, usize), width: usize, height: usize) -> Frame {
    let layout = frame.layout();
    let planes = frame.planes().enumerate().map(|(i, plane)| {
        let (shift_x, shift_y) = if i > 0 { layout.shifts() } else { (0, 0) };
        let (width, height) = ((width + shift_x) >> shift_x, (height + shift_y) >> shift_y);
        let (left, top) = (left >> shift_x, top >> shift_y);
        let rows: Vec<&[u16]> = plane.rows().collect();
        let row = |y: usize| {
            let row = rows[y.min(rows.len() - 1)];
            (left..left + width).map(move |x| row[x.min(row.len() - 1)])
        };
        (top..top + height).flat_map(row).collect()
    });
    let planes: Vec<Vec<u16>> = planes.collect();
    let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
    Frame::new(width, height, frame.bit_depth(), layout, frame.color(), &planes).unwrap()
}

/// A video of a camera that moves over a frame.
pub fn pan(frame: &Frame, count: usize, width: usize, height: usize) -> Vec<Frame> {
    (0..count).map(|i| cut_at(frame, (6 * i, 2 * i), width, height)).collect()
}

/// Encodes a video. The last digit of the quantizer is also the speed.
pub fn encode_video(frames: &[Frame], quantizer: u8) -> Vec<Packet> {
    encode_with(&mut encoder(quantizer, quantizer % 10, &frames[0]), frames)
}

/// Encodes a video and makes sure that there is a packet for each frame.
fn encode_with(encoder: &mut Encoder, frames: &[Frame]) -> Vec<Packet> {
    let mut packets: Vec<Packet> =
        frames.iter().flat_map(|frame| encoder.encode(frame).unwrap()).collect();
    packets.extend(encoder.finish().unwrap());
    assert_eq!(packets.len(), frames.len());
    packets
}

/// Replaces all samples with noise that is as strong as possible: they are only black or white.
pub fn noise(frame: &Frame) -> Frame {
    let mut random = Random(1);
    let max = (1 << frame.bit_depth()) - 1;
    let planes = frame.planes().map(|plane| {
        (0..plane.width() * plane.height()).map(|_| max * random.below(2) as u16).collect()
    });
    let planes: Vec<Vec<u16>> = planes.collect();
    let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
    let (width, height, bit_depth) = (frame.width(), frame.height(), frame.bit_depth());
    Frame::new(width, height, bit_depth, frame.layout(), frame.color(), &planes).unwrap()
}

pub fn ivf(frame: &Frame, packets: &[Packet]) -> Vec<u8> {
    let mut writer = IvfWriter::new(Vec::new(), frame.width(), frame.height(), (10, 1)).unwrap();
    for packet in packets {
        writer.write(&packet.data).unwrap();
    }
    writer.finish().unwrap()
}

/// The mean squared difference of all samples, for 8 bits per sample.
fn error(a: &Frame, b: &Frame) -> f64 {
    let samples = |frame: &Frame| -> Vec<u16> {
        frame.planes().flat_map(|p| p.rows().flatten().copied().collect::<Vec<_>>()).collect()
    };
    let (a, b) = (samples(a), samples(b));
    let sum: f64 = a.iter().zip(&b).map(|(&a, &b)| f64::from(a.abs_diff(b)).powi(2)).sum();
    sum / a.len() as f64
}

/// Videos in which something moves.
const MOVING: [&str; 5] = [
    "inter.ivf",
    "inter-fast.ivf",
    "inter-10-bits-422.ivf",
    "inter-444.ivf",
    "inter-monochrome.ivf",
];

#[test]
fn videos_stay_similar() {
    for name in FORMATS.into_iter().chain(MOVING) {
        let frames = decode(video(name)).unwrap();
        let frames = &frames[..frames.len().min(5)];
        for (quantizer, limit) in [(1, 0.7), (50, 3.0), (120, 40.0)] {
            let packets = encode_with(&mut encoder(quantizer, 2, &frames[0]), frames);
            let mut decoder = Decoder::new();
            for (frame, packet) in frames.iter().zip(&packets) {
                let decoded = decoder.decode(&packet.data).unwrap();
                assert_eq!(decoded.len(), 1);
                assert!(raw_samples(&decoded[0]) == raw_samples(&packet.frame), "{name}");
                assert_eq!(decoded[0].color(), frame.color());
                let scale = f64::from(1u32 << (frame.bit_depth() - 8)).powi(2);
                let error = error(frame, &decoded[0]) / scale;
                assert!(error < limit, "{name} with quantizer {quantizer}: {error}");
            }
        }
    }
}

/// Whether something moves or not, later frames need much less data than the first one.
#[test]
fn later_frames_are_small() {
    for name in ["filters-10-bits.ivf", "filters-422.ivf"] {
        let source = &decode(video(name)).unwrap()[0];
        let (width, height) = (source.width() - 24, source.height() - 8);
        let still = vec![cut(source, width, height); 3];
        for (frames, limit) in [(still, 20), (pan(source, 3, width, height), 4)] {
            let packets = encode_video(&frames, 95);
            let sizes: Vec<usize> = packets.iter().map(|packet| packet.data.len()).collect();
            assert!(sizes[1..].iter().all(|size| size * limit < sizes[0]), "{name}: {sizes:?}");
        }
    }
}

/// Larger frames have to be divided into tiles.
#[test]
fn tiles() {
    let source = &decode(video("intra.ivf")).unwrap()[0];
    for (width, height) in [(4097, 70), (4096, 2310)] {
        let frame = cut(source, width, height);
        let packets = encode_video(&pan(source, 2, width, height), 129);
        let decoded = decode(&ivf(&frame, &packets)).unwrap();
        assert_eq!(decoded.len(), 2);
        for (packet, decoded) in packets.iter().zip(&decoded) {
            assert!(raw_samples(decoded) == raw_samples(&packet.frame));
        }
    }
}

#[test]
fn wrong_input() {
    let color = ColorInfo::default();
    let (gray, yuv) = (ChromaLayout::Monochrome, ChromaLayout::Yuv420);
    let new = |width, height, planes: &[&[u16]]| {
        Frame::new(width, height, 8, gray, color, planes).unwrap()
    };
    let mut settings = EncoderSettings::default();
    settings.quantizer = 0;
    assert!(matches!(Encoder::new(settings), Err(EncodeError::Unsupported(_))));

    let mut encoder = Encoder::new(EncoderSettings::default()).unwrap();
    encoder.encode(&new(3, 1, &[&[0, 9, 255]])).unwrap();
    let other = encoder.encode(&new(1, 3, &[&[0, 9, 255]]));
    assert!(matches!(other, Err(EncodeError::Invalid(_))));
    encoder.encode(&new(3, 1, &[&[9, 9, 9]])).unwrap();

    let rgb = ColorInfo { matrix: 0, ..color };
    let frame = Frame::new(1, 1, 8, yuv, rgb, &[&[0_u8], &[0], &[0]]).unwrap();
    assert!(self::encoder(100, 2, &frame).encode(&frame).is_err());
}

/// Without a setting, videos get 10 bits per sample.
#[test]
fn bit_depths() {
    let source = &decode(video("intra.ivf")).unwrap()[0];
    let mut settings = EncoderSettings::default();
    for (setting, bit_depth) in [(None, 10), (Some(8), 8), (Some(10), 10)] {
        settings.bit_depth = setting;
        for frame in [source.clone(), source.with_bit_depth(10).unwrap()] {
            let mut encoder = Encoder::new(settings.clone()).unwrap();
            let packet = encode_with(&mut encoder, &[frame]).remove(0);
            assert_eq!(encoder.info().unwrap().bit_depth, bit_depth);
            let decoded = Decoder::new().decode(&packet.data).unwrap().remove(0);
            assert_eq!(decoded.bit_depth(), bit_depth);
            let difference = error(&source.with_bit_depth(bit_depth).unwrap(), &decoded);
            let scale = f64::from(1u32 << (bit_depth - 8)).powi(2);
            assert!(difference / scale < 20.0, "{setting:?}: {}", difference / scale);
        }
    }
    settings.bit_depth = Some(12);
    assert!(matches!(Encoder::new(settings), Err(EncodeError::Invalid(_))));
}
