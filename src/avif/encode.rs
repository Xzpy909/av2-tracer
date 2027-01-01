//! Encodes AVIF images.

use super::av2::IMAGE;
use super::from_rgb::{alpha_plane, exact_color, is_gray, stored_color, to_planes, PlaneFormat};
use super::write::{write_file, NewItem, NewProperty};
use super::{Image, Pixels};
use crate::encode::threads::Threads;
use crate::encode::{
    check_speed, count_superblocks, encode_image, ImageFormat, ImageProgress, DEFAULT_SPEED,
};
use crate::error::EncodeError;
use crate::frame::{Frame, Picture};
use crate::grid::Grid;
use crate::header::{ChromaLayout, ColorInfo, FrameSize, StreamInfo};
use crate::threads::default_threads;

/// Settings for [`encode`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct EncodeOptions {
    /// From 0 for the smallest file to 100 for the best picture. The default is 80.
    ///
    /// With 100, the file has exactly the same pixels as the image. Most photos are much larger then
    /// than with 99.
    /// Something can still get lost if the image has more than 10 bits per sample, or if
    /// [`bit_depth`](Self::bit_depth) or [`layout`](Self::layout) ask for less than it has.
    /// [`ImageFormat::is_lossless`](super::ImageFormat::is_lossless) tells which it is.
    ///
    /// Transparency is stored with a higher quality, because errors at the edges of objects are
    /// easy to see.
    pub quality: u8,
    /// Whether the file must have exactly the same pixels as the image. This is the same as a quality
    /// of 100, but it is an error if the image or the other options do not allow it.
    pub lossless: bool,
    /// How to store the colors. Without a choice, gray images are stored without color, and all
    /// others with [`ChromaLayout::Yuv444`]. [`ChromaLayout::Yuv420`] gives smaller files, but it
    /// blurs the edges of colored areas.
    pub layout: Option<ChromaLayout>,
    /// How many bits each sample has in the file: 8 or 10. By default there are as many as the image
    /// has, or 10 if it has more. With 10 instead of 8, less is lost by rounding.
    ///
    /// This also makes files without any loss smaller, because there is room for the differences
    /// between the colors (YCgCo-Re). But not all programs can read such files.
    pub bit_depth: Option<u8>,
    /// How fast to encode, from 0 to 9. With 0, files get as small as possible, and each step needs
    /// less time and a bit more data for the same quality. The default is 2.
    pub speed: u8,
    /// Exif data, such as the settings of the camera. It begins with the letters `II` or `MM`,
    /// like the data from [`read_exif`](super::read_exif).
    ///
    /// Programs ignore the orientation in it, so turn the pixels before you encode them.
    pub exif: Option<Vec<u8>>,
    /// XMP data, which is XML text.
    pub xmp: Option<Vec<u8>>,
    /// Largest number of threads to use, by default one per CPU core. Use 1 if the program already
    /// encodes several files at once. The result does not depend on it.
    pub threads: usize,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        EncodeOptions {
            quality: 80,
            lossless: false,
            layout: None,
            bit_depth: None,
            speed: DEFAULT_SPEED,
            exif: None,
            xmp: None,
            threads: default_threads(),
        }
    }
}

/// Encodes an image as an AVIF file.
///
/// The image can have more kinds of channels and bit depths than decoded ones, see [`Image`]. If it
/// is completely opaque, the file has no transparency.
///
/// ```
/// use av2_tracer::avif::{self, EncodeOptions, Image};
///
/// // Two rows of three pixels
/// let red = [255, 0, 0];
/// let white = [255, 255, 255];
/// let samples = [red, white, red, white, red, white].concat();
/// let image = Image::srgb(3, 2, 3, samples);
///
/// let mut options = EncodeOptions::default();
/// options.quality = 90;
/// let file = avif::encode(&image, &options)?;
/// assert_eq!(avif::read_info(&file).unwrap().width, 3);
/// # Ok::<(), av2_tracer::EncodeError>(())
/// ```
pub fn encode(image: &Image, options: &EncodeOptions) -> Result<Vec<u8>, EncodeError> {
    encode_with_progress(image, options, &ImageProgress::default())
}

/// The same as [`encode`], but another thread can see how far it is. Each image needs a new
/// [`ImageProgress`].
pub fn encode_with_progress(
    image: &Image,
    options: &EncodeOptions,
    progress: &ImageProgress,
) -> Result<Vec<u8>, EncodeError> {
    check(image, options)?;
    match &image.pixels {
        Pixels::U8(samples) => encode_samples(samples, image, options, progress),
        Pixels::U16(samples) => encode_samples(samples, image, options, progress),
    }
}

/// Makes sure that everything has a size that is possible.
fn check(image: &Image, options: &EncodeOptions) -> Result<(), EncodeError> {
    let (count, depths) = match &image.pixels {
        Pixels::U8(samples) => (samples.len(), 8..=8),
        Pixels::U16(samples) => (samples.len(), 8..=16),
    };
    let [width, height, channels] = [image.width, image.height, image.channels].map(u64::from);
    if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
        return Err(EncodeError::Invalid("the width and height must be from 1 to 65536"));
    }
    if !(1..=4).contains(&channels) {
        return Err(EncodeError::Invalid("an image must have 1 to 4 channels"));
    }
    if count as u64 != width * height * channels {
        return Err(EncodeError::Invalid("the image has the wrong number of samples"));
    }
    if !depths.contains(&image.bit_depth) {
        return Err(EncodeError::Invalid("the bit depth does not fit the type of the samples"));
    }
    if let Pixels::U16(samples) = &image.pixels {
        let all_bits = samples.iter().fold(0, |bits, &sample| bits | sample);
        if u32::from(all_bits) >> image.bit_depth != 0 {
            return Err(EncodeError::Invalid("a sample is too large for the bit depth"));
        }
    }
    if options.quality > 100 {
        return Err(EncodeError::Invalid("the quality must be from 0 to 100"));
    }
    check_speed(options.speed)?;
    if options.bit_depth.is_some_and(|bit_depth| ![8, 10].contains(&bit_depth)) {
        return Err(EncodeError::Invalid("a file must have 8 or 10 bits per sample"));
    }
    Ok(())
}

fn encode_samples<T: Copy + PartialEq + Into<f32>>(
    samples: &[T],
    image: &Image,
    options: &EncodeOptions,
    progress: &ImageProgress,
) -> Result<Vec<u8>, EncodeError> {
    let exif = options.exif.as_deref().map(find_exif).transpose()?;
    // As many bits as the image has, as far as a file can store them
    let own_depth = if image.bit_depth > 8 { 10 } else { 8 };
    let bit_depth = options.bit_depth.unwrap_or(own_depth);
    let icc_profile = image.icc_profile.as_deref().filter(|profile| !profile.is_empty());
    let is_gray = is_gray(samples, image.channels as usize);
    let layout = options.layout.unwrap_or_else(|| {
        // Not all programs accept a profile for RGB if there is no color.
        let has_gray_profile = icc_profile.map_or(true, |p| p.get(16..20) == Some(b"GRAY"));
        match (is_gray, has_gray_profile) {
            (true, true) => ChromaLayout::Monochrome,
            (true, false) => ChromaLayout::Yuv420,
            (false, _) => ChromaLayout::Yuv444,
        }
    });
    let is_exact = is_exact(image, options, is_gray);
    if options.lossless && !is_exact {
        return Err(EncodeError::Unsupported(match image.bit_depth {
            11.. => "more than 10 bits per sample without any loss",
            _ if u32::from(bit_depth) < image.bit_depth => {
                "fewer bits than in the image without any loss"
            }
            _ => "smaller color planes without any loss",
        }));
    }
    // Gray images with a profile for RGB get empty color planes.
    let layout = match layout {
        ChromaLayout::Yuv420 if is_exact => ChromaLayout::Yuv444,
        layout => layout,
    };
    let threads = &Threads::new(options.threads);
    let encode_planes = |planes: Vec<Grid<u16>>, format: &PlaneFormat, quality: u8| {
        // The quality means the same if there are more bits in the file than in the image.
        let quantizer = (!is_exact).then(|| quantizer(quality, own_depth.min(bit_depth)));
        encode_planes(image, planes, format, quantizer, options.speed, threads, progress)
    };

    let color = ColorInfo { full_range: true, ..ColorInfo::default() };
    let alpha_format = PlaneFormat { layout: ChromaLayout::Monochrome, bit_depth, color };
    let alpha = alpha_plane(samples, image, &alpha_format);
    let has_alpha = alpha.is_some();
    let superblocks = count_superblocks(image.width as usize, image.height as usize);
    let format = ImageFormat { layout, bit_depth, has_alpha, is_lossless: is_exact };
    progress.start(format, superblocks * (1 + usize::from(has_alpha)));

    let color = match is_exact {
        true => exact_color(image, bit_depth, is_gray),
        false => stored_color(&image.color),
    };
    let format = PlaneFormat { layout, bit_depth, color };
    let planes = to_planes(samples, image, &format);
    let (info, data) = encode_planes(planes, &format, options.quality)?;
    let mut properties = image_properties(image, &info, &format.color);
    properties.extend(icc_profile.map(NewProperty::icc_profile));
    properties.push(NewProperty::color(&format.color));
    let mut items = vec![NewItem::new(&IMAGE, data, properties)];

    if let Some(alpha) = alpha {
        let (info, data) = encode_planes(vec![alpha], &alpha_format, (options.quality + 100) / 2)?;
        let mut properties = image_properties(image, &info, &alpha_format.color);
        properties.push(NewProperty::is_alpha());
        if image.premultiplied_alpha {
            items[0].references.push((*b"prem", 1));
        }
        items.push(NewItem {
            references: vec![(*b"auxl", 0)],
            ..NewItem::new(&IMAGE, data, properties)
        });
    }

    let references = vec![(*b"cdsc", 0)];
    if let Some(exif) = exif {
        // The number in front is how many bytes to skip before the Exif data begins.
        let data = [&[0; 4], exif].concat();
        let references = references.clone();
        items.push(NewItem { references, ..NewItem::new(b"Exif", data, Vec::new()) });
    }
    if let Some(xmp) = &options.xmp {
        let content_type = b"application/rdf+xml";
        let item = NewItem::new(b"mime", xmp.clone(), Vec::new());
        items.push(NewItem { references, content_type, ..item });
    }
    write_file(&items)
}

fn encode_planes(
    image: &Image,
    planes: Vec<Grid<u16>>,
    &PlaneFormat { layout, bit_depth, color }: &PlaneFormat,
    quantizer: Option<i32>,
    speed: u8,
    threads: &Threads,
    progress: &ImageProgress,
) -> Result<(StreamInfo, Vec<u8>), EncodeError> {
    let size = FrameSize::whole(image.width as usize, image.height as usize);
    let frame = Frame::from_picture(Picture { size, bit_depth, layout, color, planes });
    encode_image(&frame, quantizer, speed, threads, progress)
}

/// Whether the file will have exactly the same pixels as the image.
fn is_exact(image: &Image, options: &EncodeOptions, is_gray: bool) -> bool {
    let has_all_colors = match options.layout {
        None | Some(ChromaLayout::Yuv444) => true,
        Some(ChromaLayout::Monochrome) => is_gray,
        Some(_) => false,
    };
    let has_all_bits = image.bit_depth <= options.bit_depth.unwrap_or(10).into();
    (options.lossless || options.quality == 100) && has_all_colors && has_all_bits
}

/// Checks how Exif data begins, and leaves out the letters that JPEG files have in front of it.
fn find_exif(data: &[u8]) -> Result<&[u8], EncodeError> {
    let exif = data.strip_prefix(b"Exif\0\0").unwrap_or(data);
    if exif.starts_with(b"II*\0") || exif.starts_with(b"MM\0*") {
        Ok(exif)
    } else {
        Err(EncodeError::Invalid("the Exif data does not begin with `II` or `MM`"))
    }
}

/// What a file says about each image.
fn image_properties(image: &Image, info: &StreamInfo, color: &ColorInfo) -> Vec<NewProperty> {
    vec![
        NewProperty::size(image.width, image.height),
        NewProperty::channels(info.layout.planes(), info.bit_depth),
        NewProperty::av2_config(info, color),
    ]
}

/// The quantizer for a quality from 0 to 100, in the scale for 8 bits. It loses about as much as
/// av1-tracer does with the same quality. The best qualities depend on the number of bits.
fn quantizer(quality: u8, bit_depth: u8) -> i32 {
    /// For the qualities 0, 10, 20 and so on. The others lie on a line between two of them.
    const QUANTIZERS: [i32; 11] = [200, 184, 168, 152, 136, 122, 109, 99, 86, 65, 17];
    const WITH_10_BITS: [i32; 11] = [200, 184, 168, 152, 136, 122, 108, 98, 82, 55, -19];
    let quantizers = if bit_depth > 8 { WITH_10_BITS } else { QUANTIZERS };
    let (index, rest) = (usize::from(quality / 10), i32::from(quality % 10));
    let first = quantizers[index];
    let next = quantizers[(index + 1).min(10)];
    first + (next - first) * rest / 10
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qualities() {
        assert_eq!(
            [0, 5, 80, 99, 100].map(|quality| quantizer(quality, 8)),
            [200, 192, 86, 22, 17]
        );
        for bit_depth in [8, 10] {
            for quality in 0..100 {
                assert!(quantizer(quality, bit_depth) > quantizer(quality + 1, bit_depth));
            }
        }
    }
}
