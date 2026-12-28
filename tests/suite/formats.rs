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
