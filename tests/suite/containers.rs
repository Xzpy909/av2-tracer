//! AVIF files that are put together here from the packets of the small videos, for what libavif does
//! not write: headers outside of the data, the configuration of the draft for videos, and layers.

use crate::videos::{packets, video};
use av2_tracer::avif::{self, Animation, Image, Pixels};
use av2_tracer::{DecodeError, Decoder};

fn new_box(kind: &[u8; 4], content: &[u8]) -> Vec<u8> {
    [&(content.len() as u32 + 8).to_be_bytes()[..], kind, content].concat()
}

/// What libavif writes for images. The fields are those for AV1.
const FIELDS: [u8; 4] = [0x81, 0, 0x0c, 0];

const AV2: [u8; 4] = *b"av02";

/// Makes a file with a single image. All properties must be understood.
fn image_file(kind: [u8; 4], data: &[u8], size: [u32; 2], properties: &[Vec<u8>]) -> Vec<u8> {
    let size = [[0; 4], size[0].to_be_bytes(), size[1].to_be_bytes()].concat();
    let properties = [&[new_box(b"ispe", &size)], properties].concat();
    let uses = (1..=properties.len() as u8).map(|index| 0x80 | index);
    let count = properties.len() as u8;
    let uses = [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, count].into_iter().chain(uses).collect::<Vec<_>>();
    // The data is in the `idat` box.
    let place = [1, 0, 0, 0, 0x44, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0];
    let place = [&place[..], &(data.len() as u32).to_be_bytes()].concat();
    let info = [&[2, 0, 0, 0, 0, 1, 0, 0][..], &kind, &[0]].concat();
    let meta = [
        vec![0; 4],
        new_box(b"hdlr", b"\0\0\0\0\0\0\0\0pict\0\0\0\0\0\0\0\0\0\0\0\0\0"),
        new_box(b"pitm", &[0, 0, 0, 0, 0, 1]),
        new_box(b"iloc", &place),
        new_box(b"iinf", &[vec![0, 0, 0, 0, 0, 1], new_box(b"infe", &info)].concat()),
        new_box(
            b"iprp",
            &[new_box(b"ipco", &properties.concat()), new_box(b"ipma", &uses)].concat(),
        ),
        new_box(b"idat", data),
    ];
    [new_box(b"ftyp", b"avif\0\0\0\x02avifmif1"), new_box(b"meta", &meta.concat())].concat()
}

/// Splits a packet into the OBUs with the sequence header, and the other ones. The sizes are less
/// than 128 bytes for the first kind.
fn split_headers(mut packet: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let (mut headers, mut rest) = (Vec::new(), Vec::new());
    while !packet.is_empty() {
        let length = packet.iter().position(|byte| byte & 0x80 == 0).unwrap() + 1;
        let size =
            packet[..length].iter().rev().fold(0, |n, &byte| n << 7 | usize::from(byte & 127));
        let (obu, others) = packet.split_at(length + size);
        let kind = obu[length] >> 2 & 31;
        if kind == 1 { &mut headers } else { &mut rest }.extend(obu);
        packet = others;
    }
    (headers, rest)
}

fn samples(image: &Image) -> &[u8] {
    match &image.pixels {
        Pixels::U8(samples) => samples,
        Pixels::U16(_) => panic!("there should be 8 bits"),
    }
}

#[test]
fn headers_in_different_places() {
    let packet = &packets(video("intra.ivf"))[0];
    let frame = &Decoder::new().decode(packet).unwrap()[0];
    let size = [frame.width() as u32, frame.height() as u32];
    let (headers, rest) = split_headers(packet);
    assert!(!headers.is_empty());
    let fields = new_box(b"av2C", &FIELDS);
    let fields_and_headers = new_box(b"av2C", &[&FIELDS[..], &headers].concat());
    let list = new_box(b"av2C", &[&[0, 0][..], &headers].concat());

    let expected =
        avif::decode(&image_file(AV2, packet, size, std::slice::from_ref(&fields))).unwrap();
    assert_eq!([expected.width, expected.height], size);
    for (data, config) in [
        (packet, &fields_and_headers),
        (packet, &list),
        (&rest, &fields_and_headers),
        (&rest, &list),
    ] {
        let file = image_file(AV2, data, size, std::slice::from_ref(config));
        assert!(avif::decode(&file).unwrap() == expected);
        let info = avif::read_info(&file).unwrap();
        assert_eq!(([info.width, info.height], info.bit_depth), (size, 8));
    }

    assert!(avif::decode(&image_file(AV2, &rest, size, &[fields])).is_err());
    let unknown = new_box(b"av2C", &[&[0x10, 0][..], &headers].concat());
    let av1 = image_file(*b"av01", packet, size, &[list]);
    for file in [image_file(AV2, packet, size, &[unknown]), av1] {
        assert!(matches!(avif::decode(&file), Err(DecodeError::Unsupported(_))));
    }
}

#[test]
fn layers() {
    let packet = &packets(video("layers.ivf"))[0];
    let mut decoder = Decoder::new();
    let mut frames = decoder.decode(packet).unwrap();
    frames.extend(decoder.finish());
    assert!(frames.len() > 1 && frames.last().unwrap().layer() > 0);
    let decode = |layer: Option<u16>| {
        let mut properties = vec![new_box(b"av2C", &FIELDS)];
        properties.extend(layer.map(|layer| new_box(b"lsel", &layer.to_be_bytes())));
        avif::decode(&image_file(AV2, packet, [16, 16], &properties))
    };
    // Gray pixels are enough to tell the versions apart.
    let luma = |index: usize| {
        let plane = frames[index].planes().next().unwrap();
        plane.rows().flatten().map(|&sample| i32::from(sample)).sum::<i32>() / 100
    };
    let brightness = |image: &Image| {
        let pixels = samples(image).chunks_exact(3);
        let luma = |pixel: &[u8]| {
            let [red, green, blue] = [0, 1, 2].map(|i| f64::from(pixel[i]));
            16.0 + (0.299 * red + 0.587 * green + 0.114 * blue) * 219.0 / 255.0
        };
        (pixels.map(luma).sum::<f64>() / 100.0) as i32
    };
    for (index, frame) in frames.iter().enumerate() {
        let image = decode(Some(frame.layer().into())).unwrap();
        assert_eq!((image.width, image.height), (frame.width() as u32, frame.height() as u32));
        let (found, expected) = (brightness(&image), luma(index));
        assert!((found - expected).abs() * 20 < expected, "{index}: {found} is not {expected}");
    }
    // Without a choice, it is the best version.
    let best = decode(Some(frames.last().unwrap().layer().into())).unwrap();
    assert!(decode(None).unwrap() == best && decode(Some(0xffff)).unwrap() == best);
    assert!(decode(Some(0)).unwrap() != best);
    assert!(decode(Some(7)).is_err());
}

/// Makes a file with nothing but an animation. Each frame takes 40 ms.
fn animation_file(kind: &[u8; 4], config: Vec<u8>, packets: &[Vec<u8>], size: [u16; 2]) -> Vec<u8> {
    let numbers = |numbers: &[u32]| {
        numbers.iter().flat_map(|number| number.to_be_bytes()).collect::<Vec<u8>>()
    };
    let count = packets.len() as u32;
    let start = new_box(b"ftyp", b"avis\0\0\0\x02avismsf1");
    let data = new_box(b"mdat", &packets.concat());
    let sizes: Vec<u32> = packets.iter().map(|packet| packet.len() as u32).collect();
    let mut entry = vec![0; 24];
    entry.extend(size.map(u16::to_be_bytes).concat());
    entry.extend([0; 50]);
    entry.extend(config);
    let table = [
        new_box(b"stsd", &[numbers(&[0, 1]), new_box(kind, &entry)].concat()),
        new_box(b"stts", &numbers(&[0, 1, count, 40])),
        new_box(b"stsz", &[numbers(&[0, 0, count]), numbers(&sizes)].concat()),
        new_box(b"stsc", &numbers(&[0, 1, 1, count, 1])),
        new_box(b"stco", &numbers(&[0, 1, start.len() as u32 + 8])),
    ];
    let media = [
        new_box(b"mdhd", &numbers(&[0, 0, 0, 1000, 40 * count, 0])),
        new_box(b"hdlr", b"\0\0\0\0\0\0\0\0pict\0\0\0\0\0\0\0\0\0\0\0\0\0"),
        new_box(b"minf", &new_box(b"stbl", &table.concat())),
    ];
    let track = [
        new_box(b"tkhd", &numbers(&[0, 0, 0, 1, 0, 40 * count])),
        new_box(b"mdia", &media.concat()),
    ];
    [start, data, new_box(b"moov", &new_box(b"trak", &track.concat()))].concat()
}

#[test]
fn animations() {
    // The frames of the second video are stored in another order than they are shown, and the last
    // one has two versions of each frame.
    let fields = || new_box(b"av2C", &FIELDS);
    let in_band = || new_box(b"au2C", &[0, 0, 0]);
    let cases = [
        ("small.ivf", b"av02", fields()),
        ("inter.ivf", b"av02", fields()),
        ("inter.ivf", b"au02", in_band()),
        ("layers.ivf", b"av02", fields()),
    ];
    for (name, kind, config) in cases {
        let mut packets = packets(video(name));
        let mut decoder = Decoder::new();
        let mut frames: Vec<_> =
            packets.iter().flat_map(|packet| decoder.decode(packet).unwrap()).collect();
        frames.extend(decoder.finish());
        let best = frames.iter().map(|frame| frame.layer()).max().unwrap();
        frames.retain(|frame| frame.layer() == best);
        // Some packets only have hidden frames.
        packets.truncate(frames.len());
        let size = [frames[0].width() as u16, frames[0].height() as u16];
        let file = animation_file(kind, config, &packets, size);
        let animation = Animation::open(&file).unwrap();
        assert_eq!(animation.frame_count(), packets.len(), "{name}");
        assert_eq!(animation.duration().as_millis(), 40 * packets.len() as u128);
        let images: Vec<_> = animation.frames().map(|frame| frame.unwrap().image).collect();
        for (i, (image, frame)) in images.iter().zip(&frames).enumerate() {
            // The luma of a pixel in the middle
            let (x, y) = (frame.width() / 2, frame.height() / 2);
            let luma = f64::from(frame.planes().next().unwrap().rows().nth(y).unwrap()[x]);
            let pixel = &samples(image)[(y * frame.width() + x) * 3..][..3];
            let [red, green, blue] = [0, 1, 2].map(|i| f64::from(pixel[i]));
            let found = 16.0 + (0.299 * red + 0.587 * green + 0.114 * blue) * 219.0 / 255.0;
            let is_clipped = pixel.iter().any(|&sample| sample == 0 || sample == 255);
            assert!(is_clipped || (found - luma).abs() < 2.0, "{name} {i}: {found}, {luma}");
        }
        assert!(avif::decode(&file).unwrap() == images[0], "{name}");
        assert_eq!(avif::read_info(&file).unwrap().bit_depth, 8);
    }
}
