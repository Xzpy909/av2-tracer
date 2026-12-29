//! Encoding AVIF images and decoding them again.

use av2_tracer::avif::{self, EncodeOptions, Image, ImageProgress, Options, Pixels};
use av2_tracer::{ChromaLayout, ColorInfo, EncodeError};

/// The first channels of a picture with smooth colors. One or two channels are gray, and alpha.
pub fn picture(width: u32, height: u32, channels: u32) -> Image {
    let pixel = |i: u32| {
        let (x, y) = (i % width, i / width);
        let [red, green, blue, alpha] = [2 * x, 255 - 2 * y, x + y, 250 - x - y].map(|v| v as u8);
        match channels {
            1 => vec![red],
            2 => vec![red, alpha],
            3 => vec![red, green, blue],
            _ => vec![red, green, blue, alpha],
        }
    };
    Image::srgb(width, height, channels, (0..width * height).flat_map(pixel).collect())
}

/// Samples without any pattern
pub fn noise(width: u32, height: u32, channels: u32, bit_depth: u32) -> Image {
    let mut state = 1u32;
    let mut sample = || {
        state = state.wrapping_mul(0x915f_77f5).wrapping_add(1);
        (state >> (32 - bit_depth)) as u16
    };
    let samples: Vec<u16> = (0..width * height * channels).map(|_| sample()).collect();
    let pixels = match bit_depth {
        8 => Pixels::U8(samples.into_iter().map(|sample| sample as u8).collect()),
        _ => Pixels::U16(samples),
    };
    Image { bit_depth, pixels, ..Image::srgb(width, height, channels, Vec::new()) }
}

/// Lines of text in several colors on two plain ones, like in a screenshot. There are only a few
/// letters.
pub fn text(width: u32, height: u32, channels: u32) -> Image {
    const LETTERS: [u32; 5] = [0x3a31_8fe1, 0x1e8c_7a2f, 0x7c21_0843, 0x46a5_294a, 0];
    let pixel = |i: u32| {
        let (x, y) = (i % width, i / width);
        let (line, column) = (y / 9, x / 6);
        let letter = LETTERS[((line * line + 3 * column + column / 7) % 5) as usize];
        let is_text = y % 9 < 6 && x % 6 < 5 && letter >> (y % 9 * 5 + x % 6) & 1 == 1;
        let [red, green, blue] = match (is_text, line / 4 % 2) {
            (false, 0) => [250, 250, 245],
            (false, _) => [40, 44, 52],
            (true, 0) => [[20, 20, 20], [200, 30, 40], [30, 60, 200]][(column / 9 % 3) as usize],
            (true, _) => [[220, 220, 210], [230, 190, 60]][(column / 11 % 2) as usize],
        };
        let alpha = if x < width / 4 { 0 } else { 255 };
        match channels {
            1 => vec![green],
            2 => vec![green, alpha],
            3 => vec![red, green, blue],
            _ => vec![red, green, blue, alpha],
        }
    };
    Image::srgb(width, height, channels, (0..width * height).flat_map(pixel).collect())
}

fn options(quality: u8) -> EncodeOptions {
    let mut options = EncodeOptions::default();
    options.quality = quality;
    options
}

/// The samples with any number of bits, and with three colors for gray images, like in decoded ones.
fn all_samples(image: &Image) -> Vec<u16> {
    let samples: Vec<u16> = match &image.pixels {
        Pixels::U8(samples) => samples.iter().map(|&sample| sample.into()).collect(),
        Pixels::U16(samples) => samples.clone(),
    };
    let pixels = samples.chunks_exact(image.channels as usize);
    let colors = pixels.flat_map(|pixel| match *pixel {
        [gray] => vec![gray; 3],
        [gray, alpha] => vec![gray, gray, gray, alpha],
        _ => pixel.to_vec(),
    });
    colors.collect()
}

/// Decodes a file to 8 bits, and gives the differences from the image that was encoded.
fn errors(file: &[u8], image: &Image) -> Vec<u16> {
    let mut options = Options::default();
    options.eight_bit = true;
    let decoded = avif::decode_with(file, &options).unwrap();
    assert_eq!((decoded.width, decoded.height), (image.width, image.height));
    assert_eq!(decoded.channels, 3 + u32::from(image.channels % 2 == 0));
    let samples = all_samples(&decoded).into_iter().zip(all_samples(image));
    samples.map(|(a, b)| a.abs_diff(b)).collect()
}

fn largest_error(file: &[u8], image: &Image) -> u16 {
    errors(file, image).into_iter().max().unwrap()
}

/// Whether the file says that there is no color.
fn is_monochrome(file: &[u8]) -> bool {
    let at = file.windows(4).position(|kind| kind == b"av2C").unwrap();
    file[at + 6] >> 4 & 1 == 1
}

#[test]
fn all_formats() {
    use ChromaLayout::*;
    for channels in 1..=4 {
        for (width, height) in [(1, 1), (7, 50), (96, 65)] {
            let image = picture(width, height, channels);
            for layout in [None, Some(Monochrome), Some(Yuv420), Some(Yuv422), Some(Yuv444)] {
                if channels > 2 && layout == Some(Monochrome) {
                    continue;
                }
                for bit_depth in [None, Some(10)] {
                    let mut options = options(95);
                    (options.layout, options.bit_depth) = (layout, bit_depth);
                    let file = avif::encode(&image, &options).unwrap();
                    let error = largest_error(&file, &image);
                    let name = format!("{width}x{height}, {channels} channels, {options:?}");
                    assert!(error <= 6, "{name}: {error}");

                    let info = avif::read_info(&file).unwrap();
                    assert_eq!((info.width, info.height), (width, height), "{name}");
                    assert_eq!(info.bit_depth, u32::from(bit_depth.unwrap_or(8)), "{name}");
                    let has_alpha = channels % 2 == 0;
                    assert_eq!((info.has_alpha, info.is_animated), (has_alpha, false), "{name}");
                    assert_eq!(info.color, Some(ColorInfo::SRGB), "{name}");
                }
            }
        }
    }
}

#[test]
fn quality() {
    let image = picture(120, 90, 3);
    let mut last = (0, u32::MAX);
    let mut largest = [0; 2];
    for quality in [0, 30, 60, 90, 99, 100] {
        let file = avif::encode(&image, &options(quality)).unwrap();
        let errors = errors(&file, &image);
        let squares = errors.iter().map(|&error| u32::from(error).pow(2)).sum();
        // Without any loss, such simple images can get even smaller.
        let is_larger = file.len() > last.0 || quality == 100;
        assert!(is_larger && squares < last.1, "quality {quality}: {squares}");
        last = (file.len(), squares);
        largest = [largest[1], errors.into_iter().max().unwrap()];
    }
    // Below 100, this comes mostly from rounding while the colors are converted.
    assert!((1..=3).contains(&largest[0]) && largest[1] == 0, "{largest:?}");
}

/// Encodes an image without any loss, and checks each sample.
fn check_lossless(image: &Image, options: &EncodeOptions, name: &str) -> Vec<u8> {
    let progress = ImageProgress::default();
    let file = avif::encode_with_progress(image, options, &progress).unwrap();
    assert!(progress.format().unwrap().is_lossless, "{name}");
    assert_eq!(progress.share(), 1.0, "{name}");
    let decoded = avif::decode(&file).unwrap();
    assert_eq!((decoded.width, decoded.height), (image.width, image.height), "{name}");
    // With more bits in the file, each value has another one that belongs only to it.
    let max = |depth: u32| (1u32 << depth) - 1;
    let (from, to) = (max(image.bit_depth), max(decoded.bit_depth));
    let expected = all_samples(image).into_iter();
    let expected = expected.map(|sample| ((u32::from(sample) * to + from / 2) / from) as u16);
    assert!(all_samples(&decoded) == expected.collect::<Vec<_>>(), "{name}");
    file
}

fn lossless() -> EncodeOptions {
    let mut options = EncodeOptions::default();
    options.lossless = true;
    options
}

#[test]
fn lossless_in_all_formats() {
    for channels in 1..=4 {
        for (width, height) in [(1, 1), (7, 50), (96, 65), (130, 3)] {
            let name = format!("{width}x{height}, {channels} channels");
            for bit_depth in [None, Some(10)] {
                let mut options = lossless();
                options.bit_depth = bit_depth;
                let name = format!("{name}, stored with {bit_depth:?}");
                check_lossless(&picture(width, height, channels), &options, &name);
            }
            for bit_depth in 8..=10 {
                let image = noise(width, height, channels, bit_depth);
                check_lossless(&image, &lossless(), &format!("{name}, {bit_depth} bits"));
            }
        }
    }
}

/// Text needs less than a bit for each pixel. Without any loss, 10 bits make the files smaller.
#[test]
fn screenshots() {
    for channels in 1..=4 {
        let image = text(300, 200, channels);
        let file = avif::encode(&image, &options(80)).unwrap();
        let errors = errors(&file, &image);
        let squares: u32 = errors.iter().map(|&error| u32::from(error).pow(2)).sum();
        assert!(squares < 2 * errors.len() as u32, "{squares}, {channels} channels");
        let sizes = [None, Some(10)].map(|bit_depth| {
            let mut options = lossless();
            options.bit_depth = bit_depth;
            check_lossless(&image, &options, &format!("{channels} channels")).len()
        });
        let is_small = file.len().max(sizes[0]) < 300 * 200 / 8;
        let is_better = channels < 3 || sizes[1] < sizes[0] * 9 / 10;
        assert!(is_small && is_better, "{} and {sizes:?}, {channels} channels", file.len());
    }
}

/// A gray image with a profile for RGB has color planes, but there is nothing in them.
#[test]
fn lossless_gray_with_profile() {
    let mut image = picture(90, 70, 1);
    let small = check_lossless(&image, &lossless(), "without a profile");
    image.icc_profile = Some(b"................RGB ".to_vec());
    let file = check_lossless(&image, &lossless(), "with a profile");
    assert!(is_monochrome(&small) && !is_monochrome(&file));
    assert!(file.len() < small.len() * 11 / 10 + 100, "{} and {}", small.len(), file.len());
}

/// Some options do not go together with an exact copy. A quality of 100 is still allowed then.
#[test]
fn impossible_lossless() {
    let image = picture(40, 30, 3);
    let deep = |bit_depth| noise(40, 30, 3, bit_depth);
    let cases = [
        (image.clone(), Some(ChromaLayout::Yuv420), None),
        (image.clone(), Some(ChromaLayout::Monochrome), None),
        (deep(10), None, Some(8)),
        (deep(12), None, None),
        (deep(16), None, None),
    ];
    for (i, (image, layout, bit_depth)) in cases.into_iter().enumerate() {
        let mut options = lossless();
        (options.layout, options.bit_depth) = (layout, bit_depth);
        let result = avif::encode(&image, &options);
        assert!(matches!(result, Err(EncodeError::Unsupported(_))), "case {i}: {result:?}");
        (options.lossless, options.quality) = (false, 100);
        let progress = ImageProgress::default();
        avif::encode_with_progress(&image, &options, &progress).unwrap();
        assert!(!progress.format().unwrap().is_lossless, "case {i}");
    }
}

#[test]
fn metadata() {
    let mut image = picture(40, 30, 4);
    image.icc_profile = Some(b"a made-up color profile".to_vec());
    image.premultiplied_alpha = true;
    image.color.transfer = 16;
    let mut options = options(70);
    options.exif = Some(b"Exif\0\0MM\0*\0\0\0\x08".to_vec());
    options.xmp = Some(b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"/>".to_vec());
    let file = avif::encode(&image, &options).unwrap();

    let decoded = avif::decode(&file).unwrap();
    assert_eq!(decoded.icc_profile, image.icc_profile);
    assert_eq!(decoded.color, image.color);
    assert!(decoded.premultiplied_alpha);
    assert_eq!(avif::read_exif(&file).unwrap().unwrap(), b"MM\0*\0\0\0\x08");
    assert_eq!(avif::read_xmp(&file).unwrap(), options.xmp);

    // Without all of this, the file is smaller, but the image is the same.
    let plain = Image { icc_profile: None, ..image };
    let plain = avif::encode(&plain, &self::options(70)).unwrap();
    assert!(plain.len() + 100 < file.len());
    assert!(avif::decode(&plain).unwrap().pixels == decoded.pixels);
    assert_eq!((avif::read_exif(&plain), avif::read_xmp(&plain)), (Ok(None), Ok(None)));
}

/// Without color or transparency, there is less to store.
#[test]
fn automatic_choices() {
    let file = |image: &Image| avif::encode(image, &EncodeOptions::default()).unwrap();
    let mut gray = picture(30, 20, 3);
    let Pixels::U8(samples) = &mut gray.pixels else { panic!("there should be 8 bits") };
    for pixel in samples.chunks_exact_mut(3) {
        pixel.fill(pixel[0]);
    }
    assert!(is_monochrome(&file(&gray)));
    assert!(!is_monochrome(&file(&picture(30, 20, 3))));
    // The profile can say that it is only for gray, or that it is for RGB.
    gray.icc_profile = Some(b"................GRAY".to_vec());
    assert!(is_monochrome(&file(&gray)));
    gray.icc_profile = Some(b"................RGB ".to_vec());
    assert!(!is_monochrome(&file(&gray)));

    let mut opaque = picture(30, 20, 4);
    let Pixels::U8(samples) = &mut opaque.pixels else { panic!("there should be 8 bits") };
    samples.chunks_exact_mut(4).for_each(|pixel| pixel[3] = 255);
    assert!(!avif::read_info(&file(&opaque)).unwrap().has_alpha);
}

#[test]
fn wrong_input() {
    let image = picture(5, 4, 3);
    let with = |change: fn(&mut Image, &mut EncodeOptions)| {
        let (mut image, mut options) = (image.clone(), EncodeOptions::default());
        change(&mut image, &mut options);
        avif::encode(&image, &options).err()
    };
    let wrong = [
        with(|image, _| image.width = 0),
        with(|image, _| image.height = 5),
        with(|image, _| image.channels = 5),
        with(|image, _| image.bit_depth = 10),
        with(|image, _| (image.bit_depth, image.pixels) = (9, Pixels::U16(vec![512; 60]))),
        with(|_, options| options.quality = 101),
        with(|_, options| options.bit_depth = Some(12)),
        with(|_, options| options.exif = Some(b"JFIF".to_vec())),
    ];
    for (i, error) in wrong.iter().enumerate() {
        assert!(matches!(error, Some(EncodeError::Invalid(_))), "case {i}: {error:?}");
    }
}
