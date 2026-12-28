//! Compares every pixel with the reference software, AVM. These tests need `ffmpeg`, `avmenc` and
//! `avmdec` in the path: `cargo test --release -- --ignored`.

use crate::encoder::{cut, encode, ivf, noise, FORMATS as ENCODER_FORMATS};
use crate::videos::{decode, raw_samples, video};
use av2_tracer::Frame;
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
    let packets = encode(frame, quantizers);
    let expected: Vec<u8> = packets.iter().flat_map(|p| raw_samples(&p.frame)).collect();
    let name = format!("encoder-{}x{}-{name}", frame.width(), frame.height());
    let path = format!("{}/{name}", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&path, ivf(frame, &packets)).unwrap();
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
fn encoder_with_tiles() {
    for (name, width, height) in [("intra.ivf", 4097, 70), ("filters-10-bits.ivf", 4096, 2310)] {
        compare_encoder(name, &cut(&decode(video(name)).unwrap()[0], width, height), &[120]);
    }
}
