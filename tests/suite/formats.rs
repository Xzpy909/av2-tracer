//! The same video in different file formats.

use crate::videos::{checksum, decode, packets, video};

#[test]
fn obu_files() {
    let data = video("small.ivf");
    let packets = packets(data);
    assert!(packets.len() > 1);
    assert_eq!(checksum(&decode(&packets.concat()).unwrap()), checksum(&decode(data).unwrap()));
}

#[test]
fn unknown_files() {
    assert!(decode(b"").is_err());
    assert!(decode(b"This is not a video.").is_err());
    let mut av1 = video("small.ivf").to_vec();
    av1[8..12].copy_from_slice(b"AV01");
    assert!(decode(&av1).is_err());
}

#[test]
fn layers_and_streams() {
    // Two versions of each picture, the first one with half the size.
    let frames = decode(video("layers.ivf")).unwrap();
    assert_eq!(frames.len() % 2, 0);
    for pair in frames.chunks(2) {
        assert_eq!((pair[0].layer(), pair[1].layer()), (0, 1));
        assert_eq!((pair[0].width(), pair[1].width()), (25, 50));
    }
    let frames = decode(video("streams-with-layers.ivf")).unwrap();
    let count = |stream, layer| {
        frames.iter().filter(|frame| (frame.stream(), frame.layer()) == (stream, layer)).count()
    };
    assert!(count(1, 0) > 0 && count(1, 1) == 0);
    assert_eq!(count(3, 0), count(3, 1));
    assert_eq!(count(7, 0), count(7, 1));
    assert_eq!(count(1, 0) + count(3, 0) * 2 + count(7, 0) * 2, frames.len());
}
