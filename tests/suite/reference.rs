//! Compares every pixel with the reference software, AVM. These tests need `ffmpeg`, `avmenc` and
//! `avmdec` in the path: `cargo test --release -- --ignored`. The one for images needs `avifdec` from
//! a libavif that is built with AVM.

use crate::encoder::{cut, encode, encode_video, ivf, noise, pan, FORMATS as ENCODER_FORMATS};
use crate::image_encoder;
use crate::random::for_clips;
use crate::videos::{decode, raw_samples, video};
use av2_tracer::avif::{self, EncodeOptions, Image, Options, Pixels, Upsampling};
use av2_tracer::{ChromaLayout, Frame, Packet};
use std::process::Command;

fn run(program: &str, arguments: &[&str]) {
    let output = Command::new(program).args(arguments).output().unwrap();
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{program} {arguments:?}: {message}");
}

/// Options that turn a filter off.
const FILTERS: [&str; 5] = [
    "--enable-deblocking=0",
    "--enable-cdef=0",
    "--enable-ccso=0",
    "--enable-gdf=0",
    "--enable-restoration=0",
];

const FORMATS: [&str; 6] =
    ["yuv420p", "yuv422p", "yuv444p", "yuv420p10le", "yuv422p10le", "yuv444p10le"];

/// Only intra frames.
const INTRA: [&str; 2] = ["--lag-in-frames=0", "--kf-max-dist=0"];

/// Encodes a generated video of intra frames, and compares the frames of both decoders.
fn compare(name: &str, format: &str, options: &[&str]) {
    compare_frames(name, format, 2, &[&INTRA, options].concat());
}

/// Like `compare`, for a number of frames of any kind.
fn compare_frames(name: &str, format: &str, count: usize, options: &[&str]) {
    let count = count.to_string();
    let folder = env!("CARGO_TARGET_TMPDIR");
    let path = |extension: &str| format!("{folder}/{name}-{format}.{extension}");
    let (source, encoded, raw) = (path("y4m"), path("ivf"), path("yuv"));
    let picture = "testsrc2=size=98x66:rate=5,noise=alls=9:all_seed=1";
    let input = ["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", picture];
    let output = ["-frames:v", &count, "-pix_fmt", format, "-strict", "-1", source.as_str()];
    run("ffmpeg", &[&input[..], &output].concat());

    let common = ["--ivf", "--passes=1", "--pass=1", "--end-usage=q", "--cpu-used=5"];
    let depth = ["--bit-depth=10", "--input-bit-depth=10"];
    let depth = if format.ends_with("10le") { &depth[..] } else { &[] };
    let files = ["-o", encoded.as_str(), source.as_str()];
    run("avmenc", &[&common[..], depth, options, &files].concat());
    run("avmdec", &["--rawvideo", "-o", &raw, &encoded]);

    let expected = std::fs::read(raw).unwrap();
    let mut rest = &expected[..];
    for (i, frame) in decode(&std::fs::read(encoded).unwrap()).unwrap().iter().enumerate() {
        let samples = raw_samples(frame);
        assert!(rest.starts_with(&samples), "{name} {format}: frame {i} is different");
        rest = &rest[samples.len()..];
    }
    assert!(!expected.is_empty() && rest.is_empty(), "{name} {format}: frames are missing");
}

#[test]
#[ignore = "needs the reference software"]
fn formats() {
    for format in FORMATS {
        compare("medium", format, &["--qp=110"]);
        compare("lossless", format, &["--lossless=1"]);
    }
}

#[test]
#[ignore = "needs the reference software"]
fn screens() {
    for format in FORMATS {
        compare("screen", format, &["--qp=80", "--tune-content=screen"]);
        compare("lossless-screen", format, &["--lossless=1", "--tune-content=screen"]);
    }
}

#[test]
#[ignore = "needs the reference software"]
fn tools() {
    let settings: &[(&str, &[&str])] = &[
        ("best", &["--qp=20"]),
        ("worst", &["--qp=230"]),
        ("slow", &["--qp=100", "--cpu-used=1"]),
        ("screen-slow", &["--qp=80", "--tune-content=screen", "--cpu-used=2"]),
        ("screen-shared", &["--qp=80", "--tune-content=screen", "--enable-sdp=0"]),
        ("screen-order", &["--qp=80", "--tune-content=screen", "--enable-drl-reorder=2"]),
        ("matrices", &["--qp=80", "--enable-qm=1", "--qm-min=0", "--qm-max=14"]),
        ("block-quantizers", &["--qp=100", "--deltaq-mode=2"]),
        ("tiles", &["--qp=100", "--tile-columns=1", "--sb-size=64"]),
        ("few-tools", &["--qp=80", "--enable-ibp=0", "--enable-cctx=0", "--enable-fsc=0"]),
        ("reduced", &["--qp=80", "--reduced-tx-type-set=1", "--reduced-tx-part-set=1"]),
        ("no-filters", &["--qp=100", FILTERS[0], FILTERS[1], FILTERS[2], FILTERS[3], FILTERS[4]]),
        ("deblocking", &["--qp=180", FILTERS[1], FILTERS[2], FILTERS[3], FILTERS[4]]),
        ("directions", &["--qp=180", FILTERS[0], FILTERS[2], FILTERS[3], FILTERS[4]]),
        ("sample-offsets", &["--qp=180", FILTERS[0], FILTERS[1], FILTERS[3], FILTERS[4]]),
        ("guided", &["--qp=180", FILTERS[0], FILTERS[1], FILTERS[2], FILTERS[4]]),
        (
            "restoration",
            &["--qp=120", "--cpu-used=1", FILTERS[0], FILTERS[1], FILTERS[2], FILTERS[3]],
        ),
        ("fixed-probabilities", &["--qp=80", "--cdf-update-mode=0"]),
    ];
    for (name, options) in settings {
        compare(name, "yuv420p", options);
    }
}

#[test]
#[ignore = "needs the reference software"]
fn inter_formats() {
    for format in FORMATS {
        compare_frames("inter", format, 5, &["--qp=110", "--lag-in-frames=4"]);
        compare_frames("inter-lossless", format, 2, &["--lossless=1", "--lag-in-frames=0"]);
    }
}

#[test]
#[ignore = "needs the reference software"]
fn inter_tools() {
    let settings: &[(&str, &[&str])] = &[
        ("inter-past", &["--qp=110", "--lag-in-frames=0"]),
        ("inter-best", &["--qp=20", "--lag-in-frames=4"]),
        ("inter-worst", &["--qp=230", "--lag-in-frames=4"]),
        ("inter-screen", &["--qp=80", "--tune-content=screen", "--lag-in-frames=0"]),
        ("inter-resized", &["--qp=110", "--resize-mode=3", "--lag-in-frames=0"]),
        ("inter-updates", &["--qp=110", "--enable-bru=1", "--lag-in-frames=0"]),
        ("inter-warped", &["--qp=110", "--enable-global-motion=1", "--lag-in-frames=0"]),
        ("inter-switch", &["--qp=110", "--sframe-dist=2", "--sframe-mode=1", "--lag-in-frames=0"]),
        (
            "inter-switch-restricted",
            &["--qp=110", "--enable-sframe=1", "--sframe-dist=2", "--lag-in-frames=0"],
        ),
        ("inter-bridge", &["--qp=110", "--resize-mode=5", "--lag-in-frames=0"]),
        ("inter-flow", &["--qp=110", "--enable-opfl-refine=2", "--lag-in-frames=4"]),
        ("inter-few-tools", &["--qp=110", "--enable-tip=0", "--enable-refinemv=0"]),
        ("inter-tiles", &["--qp=110", "--tile-columns=1", "--sb-size=64", "--lag-in-frames=4"]),
        ("inter-fixed-probabilities", &["--qp=110", "--cdf-update-mode=0", "--lag-in-frames=0"]),
    ];
    for (name, options) in settings {
        compare_frames(name, "yuv420p", 5, options);
    }
}

#[test]
#[ignore = "needs the reference software"]
fn film_grain() {
    for format in FORMATS {
        compare_frames("grain", format, 2, &["--qp=200", "--film-grain-test=1"]);
    }
    for test in 2..=16 {
        let option = format!("--film-grain-test={test}");
        let options = ["--qp=200", "--cpu-used=9", &option];
        compare_frames(&format!("grain-{test}"), "yuv420p", 1, &options);
    }
}

/// Encodes a frame once with each quantizer, and makes sure that the reference decoder gets the
/// same as our own encoder.
fn compare_encoder(name: &str, frame: &Frame, quantizers: &[u8]) {
    compare_packets(name, frame, &encode(frame, quantizers));
}

/// Makes sure that the reference decoder gets the same frames from an encoded video.
fn compare_packets(name: &str, frame: &Frame, packets: &[Packet]) {
    let expected: Vec<u8> = packets.iter().flat_map(|p| raw_samples(&p.frame)).collect();
    let name = format!("encoder-{}x{}-{name}", frame.width(), frame.height());
    let path = format!("{}/{name}", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&path, ivf(frame, packets)).unwrap();
    let raw = format!("{path}.yuv");
    run("avmdec", &["--rawvideo", "-o", &raw, &path]);
    assert!(std::fs::read(raw).unwrap() == expected, "{name}: avmdec gives something else");
}

#[test]
#[ignore = "needs the reference software"]
fn encoder_with_many_sizes() {
    let sizes = [
        (1, 1),
        (2, 3),
        (3, 130),
        (8, 8),
        (16, 16),
        (17, 9),
        (25, 40),
        (64, 64),
        (65, 63),
        (150, 7),
        (127, 129),
        (176, 144),
    ];
    std::thread::scope(|scope| {
        for format in ENCODER_FORMATS {
            scope.spawn(move || {
                let source = &decode(video(format)).unwrap()[0];
                for (width, height) in sizes {
                    compare_encoder(format, &cut(source, width, height), &[1, 90, 255]);
                }
                let all: Vec<u8> = (1..=255).collect();
                compare_encoder(&format!("noise-{format}"), &noise(&cut(source, 70, 50)), &all);
            });
        }
    });
}

#[test]
#[ignore = "needs the reference software"]
fn encoder_with_motion() {
    let sizes = [(1, 1), (3, 130), (17, 9), (64, 64), (65, 63), (150, 100), (127, 129)];
    std::thread::scope(|scope| {
        for format in ENCODER_FORMATS {
            scope.spawn(move || {
                let source = &decode(video(format)).unwrap()[0];
                for (width, height) in sizes {
                    // Small ones are long enough for several groups of frames.
                    let count = if width * height < 2000 { 40 } else { 10 };
                    let frames = pan(source, count, width, height);
                    for quantizer in [1, 40, 95, 122, 190, 255] {
                        let packets = encode_video(&frames, quantizer);
                        compare_packets(&format!("{format}-{quantizer}"), &frames[0], &packets);
                    }
                }
            });
        }
    });
}

#[test]
#[ignore = "needs the reference software"]
fn encoder_with_random_clips() {
    for_clips(0..1000, |clip| {
        let (file, expected) = clip.encode();
        let path = format!("{}/random-{}", env!("CARGO_TARGET_TMPDIR"), clip.number);
        let raw = format!("{path}.yuv");
        std::fs::write(&path, file).unwrap();
        run("avmdec", &["--rawvideo", "-o", &raw, &path]);
        let samples = std::fs::read(&raw).unwrap();
        assert!(samples == expected, "{}: avmdec gives something else", clip.name);
        for path in [path, raw] {
            std::fs::remove_file(path).unwrap();
        }
    });
}

#[test]
#[ignore = "needs the reference software"]
fn encoder_with_tiles() {
    for (name, width, height) in [("intra.ivf", 4097, 70), ("filters-10-bits.ivf", 4096, 2310)] {
        let source = &decode(video(name)).unwrap()[0];
        compare_encoder(name, &cut(source, width, height), &[124]);
        let packets = encode_video(&pan(source, 3, width, height), 129);
        compare_packets(&format!("moving-{name}"), &cut(source, width, height), &packets);
    }
}

/// Encodes an image, and makes sure that libavif opens the file and gets the same pixels as our own
/// decoder. The colors can be rounded in another way.
fn compare_image(name: &str, image: &Image, options: &EncodeOptions) {
    let path = format!("{}/{name}.avif", env!("CARGO_TARGET_TMPDIR"));
    let file = avif::encode(image, options).unwrap();
    std::fs::write(&path, &file).unwrap();
    let (picture, raw) = (format!("{path}.png"), format!("{path}.raw"));
    // Some lossless files have two bits more than the pixels, and libavif only gives those.
    let has_differences = avif::read_info(&file).unwrap().color.unwrap().matrix == 16;
    let (depth, format) = if has_differences { ("8", "rgba") } else { ("16", "rgba64le") };
    run("avifdec", &["--upsampling", "nearest", "--depth", depth, &path, &picture]);
    let output = ["-pix_fmt", format, "-f", "rawvideo", raw.as_str()];
    let input = ["-nostdin", "-v", "error", "-y", "-i", picture.as_str()];
    run("ffmpeg", &[&input[..], &output].concat());

    let mut settings = Options::default();
    settings.upsampling = Upsampling::Nearest;
    let decoded = avif::decode_with(&file, &settings).unwrap();
    let samples: Vec<u16> = match decoded.pixels {
        Pixels::U8(samples) => samples.into_iter().map(u16::from).collect(),
        Pixels::U16(samples) => samples,
    };
    let max = f32::from((1u16 << decoded.bit_depth) - 1);
    let raw = std::fs::read(raw).unwrap();
    let from_16_bits =
        |bytes: &[u8]| f32::from(u16::from_le_bytes([bytes[0], bytes[1]])) * max / 65535.0;
    let expected: Vec<f32> = match has_differences {
        true => raw.into_iter().map(f32::from).collect(),
        false => raw.chunks_exact(2).map(from_16_bits).collect(),
    };
    let channels = decoded.channels as usize;
    assert_eq!(samples.len() / channels, expected.len() / 4, "{name}");
    let tolerance = if options.lossless { 0.01 } else { 1.01 };
    for (i, (pixel, expected)) in
        samples.chunks_exact(channels).zip(expected.chunks_exact(4)).enumerate()
    {
        let is_close = |(&a, b): (&u16, &f32)| (f32::from(a) - b).abs() <= tolerance;
        assert!(
            pixel.iter().zip(expected).all(is_close),
            "{name}: pixel {i} is {pixel:?} instead of {expected:?}"
        );
    }
}

#[test]
#[ignore = "needs libavif with AVM"]
fn encoded_screenshots() {
    use ChromaLayout::*;
    // The last one has two tiles.
    for (width, height) in [(90, 40), (250, 330), (4100, 70)] {
        std::thread::scope(|scope| {
            for channels in 1..=4 {
                scope.spawn(move || {
                    let image = image_encoder::text(width, height, channels);
                    for (i, layout) in [Some(Yuv444), Some(Yuv420), None].into_iter().enumerate() {
                        let mut options = EncodeOptions::default();
                        options.quality = [70, 40, 100][i];
                        options.speed = [2, 5, 1][i];
                        (options.layout, options.lossless) = (layout, layout.is_none());
                        options.bit_depth = Some([8, 10, 10][i]);
                        let name = format!("text-{width}x{height}-{channels}-{i}");
                        compare_image(&name, &image, &options);
                    }
                });
            }
        });
    }
}

#[test]
#[ignore = "needs libavif with AVM"]
fn encoded_images() {
    use ChromaLayout::*;
    std::thread::scope(|scope| {
        for channels in 1..=4 {
            scope.spawn(move || {
                for (width, height) in [(1, 1), (7, 50), (96, 65), (130, 110)] {
                    let layouts = [None, Some(Yuv420), Some(Yuv422), Some(Yuv444)];
                    for (i, layout) in layouts.into_iter().enumerate() {
                        for bit_depth in [8, 10] {
                            let mut options = EncodeOptions::default();
                            options.quality = [60, 20, 80, 95][i];
                            (options.layout, options.bit_depth) = (layout, Some(bit_depth));
                            let name = format!("{width}x{height}-{channels}-{i}-{bit_depth}");
                            let image = image_encoder::picture(width, height, channels);
                            compare_image(&format!("image-{name}"), &image, &options);
                            let image = image_encoder::noise(width, height, channels, 8);
                            compare_image(&format!("noise-{name}"), &image, &options);
                            if layout.is_none() {
                                options.lossless = true;
                                compare_image(&format!("lossless-{name}"), &image, &options);
                            }
                        }
                    }
                }
            });
        }
    });
}
