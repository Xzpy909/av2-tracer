//! The small videos in `tests/data`.
//!
//! They show pictures that FFmpeg generates, such as `testsrc2` and `mandelbrot`, that look like
//! screens with text, or patterns that move. All of them are encoded with the AV2 reference software.

use av2_tracer::{DecodeError, Decoder, Frame, StreamReader};

/// The name of each video, its data, and the checksum of what the reference decoder makes of it.
pub const VIDEOS: &[(&str, &[u8], u64)] = &[
    ("bridges.ivf", include_bytes!("../data/bridges.ivf"), 0x9143_67e6_c8da_6a8b),
    (
        "bridges-10-bits-444.ivf",
        include_bytes!("../data/bridges-10-bits-444.ivf"),
        0x0961_bd38_a498_62cf,
    ),
    (
        "bridges-after-switch.ivf",
        include_bytes!("../data/bridges-after-switch.ivf"),
        0xeddc_405a_5d80_8af4,
    ),
    ("copies.ivf", include_bytes!("../data/copies.ivf"), 0x2dcb_af31_24ee_8228),
    ("copies-10-bits.ivf", include_bytes!("../data/copies-10-bits.ivf"), 0xe511_7ac1_ec8f_02ef),
    ("copies-444.ivf", include_bytes!("../data/copies-444.ivf"), 0x636d_0305_37f7_2d5a),
    ("copies-lossless.ivf", include_bytes!("../data/copies-lossless.ivf"), 0x00ed_072e_9a32_0748),
    ("copies-ordered.ivf", include_bytes!("../data/copies-ordered.ivf"), 0xf6af_dea0_4e7f_c6bb),
    ("copies-segments.ivf", include_bytes!("../data/copies-segments.ivf"), 0x919c_5387_9fed_eacd),
    ("copies-skipped.ivf", include_bytes!("../data/copies-skipped.ivf"), 0x9d8a_6a5a_249d_5223),
    ("cropped.ivf", include_bytes!("../data/cropped.ivf"), 0x363e_eff6_afb0_63b4),
    ("film-grain.ivf", include_bytes!("../data/film-grain.ivf"), 0x3999_87e4_21c2_12b0),
    (
        "film-grain-10-bits-422.ivf",
        include_bytes!("../data/film-grain-10-bits-422.ivf"),
        0x29c0_fe26_d720_dce3,
    ),
    ("film-grain-444.ivf", include_bytes!("../data/film-grain-444.ivf"), 0xd5c7_7d76_c19c_c70e),
    (
        "film-grain-cropped.ivf",
        include_bytes!("../data/film-grain-cropped.ivf"),
        0x2bdb_be3c_52b1_365f,
    ),
    (
        "film-grain-monochrome.ivf",
        include_bytes!("../data/film-grain-monochrome.ivf"),
        0xfa33_59ca_569d_b3ea,
    ),
    (
        "film-grain-odd-size.ivf",
        include_bytes!("../data/film-grain-odd-size.ivf"),
        0xba3c_7436_68d6_b303,
    ),
    ("filters-10-bits.ivf", include_bytes!("../data/filters-10-bits.ivf"), 0x77a0_df71_22f2_199a),
    ("filters-422.ivf", include_bytes!("../data/filters-422.ivf"), 0x367c_682f_eb88_d07d),
    ("filters-444.ivf", include_bytes!("../data/filters-444.ivf"), 0xa7aa_223b_80f1_8414),
    ("filters-tiles.ivf", include_bytes!("../data/filters-tiles.ivf"), 0x411e_c9d7_c507_16e3),
    ("frame-filters.ivf", include_bytes!("../data/frame-filters.ivf"), 0xb51f_f8d3_0413_5655),
    ("inter.ivf", include_bytes!("../data/inter.ivf"), 0xe765_ef23_f653_82ff),
    (
        "inter-10-bits-422.ivf",
        include_bytes!("../data/inter-10-bits-422.ivf"),
        0xf3b5_50cd_cb11_e8df,
    ),
    ("inter-444.ivf", include_bytes!("../data/inter-444.ivf"), 0xfcc0_0fa5_98c8_5f1d),
    (
        "inter-beside-intra.ivf",
        include_bytes!("../data/inter-beside-intra.ivf"),
        0xb2f9_fd5b_4c11_103e,
    ),
    ("inter-fast.ivf", include_bytes!("../data/inter-fast.ivf"), 0x37c6_6ae1_af8f_dc0c),
    ("inter-few-modes.ivf", include_bytes!("../data/inter-few-modes.ivf"), 0xe490_cb8e_ae8c_5af4),
    ("inter-lossless.ivf", include_bytes!("../data/inter-lossless.ivf"), 0x39ab_9066_0520_312f),
    ("inter-monochrome.ivf", include_bytes!("../data/inter-monochrome.ivf"), 0x887a_0fc9_30e7_2254),
    ("inter-narrow.ivf", include_bytes!("../data/inter-narrow.ivf"), 0x5041_b318_548a_3dc3),
    (
        "inter-one-direction.ivf",
        include_bytes!("../data/inter-one-direction.ivf"),
        0x1e46_8443_b9c3_472d,
    ),
    ("inter-resized.ivf", include_bytes!("../data/inter-resized.ivf"), 0xeaef_d229_0a44_44f4),
    ("inter-screen.ivf", include_bytes!("../data/inter-screen.ivf"), 0x6daa_cc8a_f9ed_847c),
    ("inter-segments.ivf", include_bytes!("../data/inter-segments.ivf"), 0xf723_deca_1e66_e3d8),
    (
        "inter-shown-again.ivf",
        include_bytes!("../data/inter-shown-again.ivf"),
        0xef84_3d13_ab00_78e1,
    ),
    ("inter-switch.ivf", include_bytes!("../data/inter-switch.ivf"), 0xa73c_a994_bc86_1d97),
    (
        "inter-switch-restricted.ivf",
        include_bytes!("../data/inter-switch-restricted.ivf"),
        0x0047_cbe1_3e02_3316,
    ),
    ("inter-warped.ivf", include_bytes!("../data/inter-warped.ivf"), 0x8233_f4cd_d5db_d0c0),
    ("interpolated.ivf", include_bytes!("../data/interpolated.ivf"), 0xc2e7_4528_da93_fe37),
    (
        "interpolated-from-the-past.ivf",
        include_bytes!("../data/interpolated-from-the-past.ivf"),
        0x7fd8_f1a8_cba9_c11f,
    ),
    ("layers.ivf", include_bytes!("../data/layers.ivf"), 0x835c_58f6_9097_8dc0),
    (
        "layers-independent.ivf",
        include_bytes!("../data/layers-independent.ivf"),
        0x19a2_7686_0d30_0b3d,
    ),
    ("layers-open-keys.ivf", include_bytes!("../data/layers-open-keys.ivf"), 0x92f5_9290_7a45_3c5a),
    ("layers-three.ivf", include_bytes!("../data/layers-three.ivf"), 0x81b1_6a20_df8e_e037),
    ("own-matrices.ivf", include_bytes!("../data/own-matrices.ivf"), 0x918e_4424_eacf_e498),
    ("own-matrices-444.ivf", include_bytes!("../data/own-matrices-444.ivf"), 0x92e8_234f_5788_3835),
    (
        "own-matrices-monochrome.ivf",
        include_bytes!("../data/own-matrices-monochrome.ivf"),
        0x74f7_8be3_c375_ac5a,
    ),
    (
        "own-matrices-segments.ivf",
        include_bytes!("../data/own-matrices-segments.ivf"),
        0x1e88_3a2b_229c_6aed,
    ),
    (
        "own-matrices-shown-later.ivf",
        include_bytes!("../data/own-matrices-shown-later.ivf"),
        0x0a55_ddb3_51e5_ab52,
    ),
    ("partial-updates.ivf", include_bytes!("../data/partial-updates.ivf"), 0x9f51_fdfe_cffe_6935),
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
    ("streams.ivf", include_bytes!("../data/streams.ivf"), 0xacbb_cf7c_edd5_1c0b),
    (
        "streams-with-layers.ivf",
        include_bytes!("../data/streams-with-layers.ivf"),
        0x5281_6c18_ccdf_dda0,
    ),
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
    decode_with(Decoder::new(), data)
}

pub fn decode_with(mut decoder: Decoder, data: &[u8]) -> Result<Vec<Frame>, DecodeError> {
    let mut frames = Vec::new();
    for packet in StreamReader::new(data)? {
        frames.extend(decoder.decode(packet?)?);
    }
    frames.extend(decoder.finish());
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
