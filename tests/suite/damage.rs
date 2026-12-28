//! Damaged videos must give errors, and never a panic.

use crate::videos::{checksum, decode, packets, video, VIDEOS};
use av2_tracer::{DecodeError, Decoder};

/// Decodes all packets, whatever happens.
fn decode_all(packets: &[Vec<u8>]) {
    let mut decoder = Decoder::new();
    decoder.set_max_samples(1 << 18);
    for packet in packets {
        let _ = decoder.decode(packet);
    }
    decoder.finish();
}

/// Numbers that look random, but are the same each time.
pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % limit
    }
}

#[test]
fn changed_bits() {
    let mut random = Random(1);
    for &(_, data, _) in VIDEOS {
        let packets = packets(data);
        for i in 0..40 {
            let mut packets = packets.clone();
            let at = random.below(packets.len());
            let packet = &mut packets[at];
            // Often in the headers
            let end = if i % 2 == 0 { packet.len().min(40) } else { packet.len() };
            packet[random.below(end)] ^= 1 << random.below(8);
            decode_all(&packets);
        }
    }
}

#[test]
fn cut_off_packets() {
    for &(name, data, _) in VIDEOS {
        let packet = &packets(data)[0];
        for length in (1..packet.len()).step_by(packet.len() / 30) {
            decode_all(&[packet[..length].to_vec()]);
        }
        let cut = &packet[..packet.len() - 1];
        assert!(Decoder::new().decode(cut).is_err(), "{name}");
    }
}

#[test]
fn goes_on_after_an_error() {
    let packets = packets(video("small.ivf"));
    let mut decoder = Decoder::new();
    let first = &packets[0];
    assert!(decoder.decode(&first[..first.len() - 1]).is_err());
    let mut frames: Vec<_> =
        packets.iter().flat_map(|packet| decoder.decode(packet).unwrap()).collect();
    frames.extend(decoder.finish());
    assert_eq!(checksum(&frames), checksum(&decode(video("small.ivf")).unwrap()));
}

#[test]
fn large_frames_can_be_refused() {
    let mut decoder = Decoder::new();
    decoder.set_max_samples(1000);
    let result = decoder.decode(&packets(video("intra.ivf"))[0]);
    assert!(matches!(result, Err(DecodeError::Unsupported(_))));
}
