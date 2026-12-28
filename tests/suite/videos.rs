//! The small videos in `tests/data`.
//!
//! They show pictures that FFmpeg generates, such as `testsrc2` and `mandelbrot`, or that look like
//! screens with text. All of them are encoded with the AV2 reference software.

use av2_tracer::{DecodeError, Decoder, Frame, StreamReader};

/// The name of each video, its data, and the checksum of what the reference decoder makes of it.
pub const VIDEOS: &[(&str, &[u8], u64)] = &[
    ("copies.ivf", include_bytes!("../data/copies.ivf"), 0x2dcb_af31_24ee_8228),
    ("copies-10-bits.ivf", include_bytes!("../data/copies-10-bits.ivf"), 0xe511_7ac1_ec8f_02ef),
    ("copies-444.ivf", include_bytes!("../data/copies-444.ivf"), 0x636d_0305_37f7_2d5a),
    ("copies-lossless.ivf", include_bytes!("../data/copies-lossless.ivf"), 0x00ed_072e_9a32_0748),
    ("copies-ordered.ivf", include_bytes!("../data/copies-ordered.ivf"), 0xf6af_dea0_4e7f_c6bb),
    ("copies-segments.ivf", include_bytes!("../data/copies-segments.ivf"), 0x919c_5387_9fed_eacd),
    ("copies-skipped.ivf", include_bytes!("../data/copies-skipped.ivf"), 0x9d8a_6a5a_249d_5223),
    ("cropped.ivf", include_bytes!("../data/cropped.ivf"), 0x363e_eff6_afb0_63b4),
    ("filters-10-bits.ivf", include_bytes!("../data/filters-10-bits.ivf"), 0x77a0_df71_22f2_199a),
    ("filters-422.ivf", include_bytes!("../data/filters-422.ivf"), 0x367c_682f_eb88_d07d),
    ("filters-444.ivf", include_bytes!("../data/filters-444.ivf"), 0xa7aa_223b_80f1_8414),
    ("filters-tiles.ivf", include_bytes!("../data/filters-tiles.ivf"), 0x411e_c9d7_c507_16e3),
    ("frame-filters.ivf", include_bytes!("../data/frame-filters.ivf"), 0xb51f_f8d3_0413_5655),
    ("intra.ivf", include_bytes!("../data/intra.ivf"), 0x1ac9_1d70_130b_687d),
    (
        "intra-10-bits-422.ivf",
        include_bytes!("../data/intra-10-bits-422.ivf"),
        0xe0e9_f551_b9d4_ec51,
    ),
    ("intra-444.ivf", include_bytes!("../data/intra-444.ivf"), 0x8c2f_30c1_957b_79d9),
    ("large-blocks.ivf", include_bytes!("../data/large-blocks.ivf"), 0x9ed1_8d57_a080_9f2e),
    ("lossless.ivf", include_bytes!("../data/lossless.ivf"), 0xd999_3a4b_9dca_5e96),
    (
        "lossless-segments.ivf",
        include_bytes!("../data/lossless-segments.ivf"),
        0x73f0_2521_4289_15cf,
    ),
    ("monochrome.ivf", include_bytes!("../data/monochrome.ivf"), 0x4ab9_cff8_0d75_4fa9),
    (
        "prediction-matrices.ivf",
        include_bytes!("../data/prediction-matrices.ivf"),
        0x35ac_ebac_d845_148d,
    ),
    ("screen.ivf", include_bytes!("../data/screen.ivf"), 0xf0e4_9500_4c77_bd0b),
    ("segments.ivf", include_bytes!("../data/segments.ivf"), 0x7b89_21f0_e628_85d5),
    ("small.ivf", include_bytes!("../data/small.ivf"), 0x6f81_527f_b150_780b),
    ("tiles.ivf", include_bytes!("../data/tiles.ivf"), 0x34f5_b4de_5030_29f2),
];

pub fn video(name: &str) -> &'static [u8] {
    VIDEOS.iter().find(|video| video.0 == name).expect("no such video").1
}

/// The packets of a video.
pub fn packets(data: &[u8]) -> Vec<Vec<u8>> {
    StreamReader::new(data).unwrap().map(|packet| packet.unwrap().to_vec()).collect()
}

pub fn decode(data: &[u8]) -> Result<Vec<Frame>, DecodeError> {
    let mut decoder = Decoder::new();
    let mut frames = Vec::new();
    for packet in StreamReader::new(data)? {
        frames.extend(decoder.decode(packet?)?);
    }
    Ok(frames)
}

/// The samples of a frame as raw files hold them: one or two bytes each, the lower one first.
pub fn raw_samples(frame: &Frame) -> Vec<u8> {
    let size = if frame.bit_depth() == 8 { 1 } else { 2 };
    let mut bytes = Vec::new();
    for plane in frame.planes() {
        for &sample in plane.rows().flatten() {
            bytes.extend_from_slice(&sample.to_le_bytes()[..size]);
        }
    }
    bytes
}

/// The FNV-1a checksum of all samples.
pub fn checksum(frames: &[Frame]) -> u64 {
    frames.iter().flat_map(raw_samples).fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}
