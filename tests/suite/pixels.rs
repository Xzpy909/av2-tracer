//! Whether the pixels are right.

use crate::videos::{checksum, decode, decode_with, packets, video, VIDEOS};
use av2_tracer::{read_info, ChromaLayout, Decoder};

#[test]
fn same_pixels_as_the_reference_decoder() {
    for &(name, data, expected) in VIDEOS {
        for threads in [1, 3] {
            let mut decoder = Decoder::new();
            decoder.set_threads(threads);
            let frames = decode_with(decoder, data);
            let frames = frames.unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(checksum(&frames), expected, "{name} with {threads} threads");
        }
    }
}

#[test]
fn frame_properties() {
    let data = video("intra-10-bits-422.ivf");
    let info = read_info(&packets(data)[0]).unwrap();
    assert_eq!((info.max_width, info.max_height), (130, 98));
    assert_eq!((info.layout, info.bit_depth), (ChromaLayout::Yuv422, 10));

    let frame = &decode(data).unwrap()[0];
    assert_eq!((frame.width(), frame.height(), frame.bit_depth()), (130, 98, 10));
    let sizes: Vec<_> = frame.planes().map(|p| (p.width(), p.height(), p.rows().len())).collect();
    assert_eq!(sizes, [(130, 98, 98), (65, 98, 98), (65, 98, 98)]);

    let frame = &decode(video("small.ivf")).unwrap()[0];
    let sizes: Vec<_> = frame.planes().map(|p| (p.width(), p.height())).collect();
    assert_eq!(sizes, [(53, 41), (27, 21), (27, 21)]);
    let frame = &decode(video("cropped.ivf")).unwrap()[0];
    assert_eq!((frame.width(), frame.height()), (124, 92));
    assert_eq!(decode(video("monochrome.ivf")).unwrap()[0].planes().len(), 1);
}
