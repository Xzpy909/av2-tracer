//! Turning red, green and blue into luma and color differences.

use super::color::luma_weights;
use super::Image;
use crate::grid::Grid;
use crate::header::{ChromaLayout, ColorInfo};

/// How to store an image as planes.
pub(super) struct PlaneFormat {
    pub layout: ChromaLayout,
    pub bit_depth: u8,
    pub color: ColorInfo,
}

impl PlaneFormat {
    /// The largest value of a sample.
    fn max(&self) -> f32 {
        f32::from((1u16 << self.bit_depth) - 1)
    }

    /// What the samples of an image have to be multiplied by.
    fn scale(&self, image: &Image) -> f32 {
        self.max() / ((1u32 << image.bit_depth) - 1) as f32
    }
}

/// The colors to store an image with. The matrix can be chosen freely, because the pixels are RGB.
pub(super) fn stored_color(color: &ColorInfo) -> ColorInfo {
    let is_usable = color.matrix != 2 && luma_weights(color).is_ok();
    let matrix = if is_usable { color.matrix } else { ColorInfo::SRGB.matrix };
    ColorInfo { primaries: color.primaries, transfer: color.transfer, matrix, ..ColorInfo::SRGB }
}

/// The colors to store an image with if nothing may get lost.
pub(super) fn exact_color(image: &Image, bit_depth: u8, is_gray: bool) -> ColorInfo {
    let matrix = match is_gray {
        // Gray is the same as luma.
        true => ColorInfo::SRGB.matrix,
        // Differences between the colors need two more bits than the colors.
        false if image.bit_depth + 2 == bit_depth.into() => ColorInfo::EXACT_DIFFERENCES,
        // The planes are green, blue and red.
        false => 0,
    };
    ColorInfo { matrix, ..stored_color(&image.color) }
}

/// Whether all pixels are gray.
pub(super) fn is_gray<T: Copy + PartialEq>(samples: &[T], channels: usize) -> bool {
    let is_same = |pixel: &[T]| pixel[0] == pixel[1] && pixel[1] == pixel[2];
    channels < 3 || samples.chunks_exact(channels).all(is_same)
}

/// Makes the planes for the colors of an image. A smaller color plane gets the average of the
/// pixels that share a sample.
pub(super) fn to_planes<T: Copy + Into<f32>>(
    samples: &[T],
    image: &Image,
    format: &PlaneFormat,
) -> Vec<Grid<u16>> {
    match format.color.matrix {
        0 => return copy_planes(samples, image, format),
        ColorInfo::EXACT_DIFFERENCES => return split_exactly(samples, image),
        _ => {}
    }
    let (width, height) = (image.width as usize, image.height as usize);
    let channels = image.channels as usize;
    let (red, blue) = luma_weights(&format.color).unwrap_or((0.299, 0.114));
    let (red, blue) = (red as f32, blue as f32);
    let max = format.max();
    let colors = Colors { weights: [red, 1.0 - red - blue, blue], scale: format.scale(image), max };
    let middle = f32::from(1u16 << (format.bit_depth - 1));
    let has_color = format.layout.planes() > 1;
    let (shift_x, shift_y) = if has_color { format.layout.shifts() } else { (0, 0) };
    let (color_width, color_height) = ((width + shift_x) >> shift_x, (height + shift_y) >> shift_y);

    let mut luma = Grid::new(height, width, 0);
    let mut planes = [(); 2].map(|_| match has_color {
        true => Grid::new(color_height, color_width, 0),
        false => Grid::from_data(1, Vec::new()),
    });
    let mut differences = [(); 2].map(|_| vec![0.0; width]);
    let mut sums = [(); 2].map(|_| vec![0.0; color_width]);
    for (color_y, rows) in samples.chunks((width * channels) << shift_y).enumerate() {
        sums.iter_mut().for_each(|sums| sums.fill(0.0));
        let rows = rows.chunks_exact(width * channels);
        let count = rows.len() << shift_x;
        for (y, row) in (color_y << shift_y..).zip(rows) {
            colors.split(row, channels, luma.row_mut(y, 0..width), &mut differences);
            for (sums, differences) in sums.iter_mut().zip(&differences) {
                add_differences(differences, 1 << shift_x, sums);
            }
        }
        if !has_color {
            continue;
        }
        let factors = [blue, red].map(|weight| 0.5 / (1.0 - weight) / count as f32);
        for ((plane, sums), factor) in planes.iter_mut().zip(&mut sums).zip(factors) {
            if width % (1 << shift_x) > 0 {
                // The last one has only half as many pixels.
                sums[width >> shift_x] *= 2.0;
            }
            let row = plane.row_mut(color_y, 0..color_width);
            for (output, difference) in row.iter_mut().zip(sums) {
                *output = round(*difference * factor + middle, max);
            }
        }
    }
    let [to_blue, to_red] = planes;
    [luma, to_blue, to_red].into_iter().take(format.layout.planes()).collect()
}

/// Makes planes with green, blue and red. No two values of a sample become the same if the format has
/// as many bits as the image, or more.
fn copy_planes<T: Copy + Into<f32>>(
    samples: &[T],
    image: &Image,
    format: &PlaneFormat,
) -> Vec<Grid<u16>> {
    let (width, channels) = (image.width as usize, image.channels as usize);
    let (scale, max) = (format.scale(image), format.max());
    let plane = |channel: usize| {
        let pixels = samples.chunks_exact(channels);
        let plane = pixels.map(|pixel| round(pixel[channel].into() * scale, max));
        Grid::from_data(width, plane.collect())
    };
    [1, 2, 0].map(plane).into()
}

/// Splits red, green and blue with 8 bits into luma and differences to green and to orange. They can
/// be put together again without any loss. Differences need one bit more than the colors, and the file
/// has 10 bits for all planes.
fn split_exactly<T: Copy + Into<f32>>(samples: &[T], image: &Image) -> Vec<Grid<u16>> {
    const MIDDLE: i32 = 1 << 9;
    let (width, channels) = (image.width as usize, image.channels as usize);
    let mut planes = [(); 3].map(|_| Vec::with_capacity(samples.len() / channels));
    for pixel in samples.chunks_exact(channels) {
        let [red, green, blue] = [0, 1, 2].map(|channel| pixel[channel].into() as i32);
        let to_orange = red - blue;
        let average = blue + (to_orange >> 1);
        let to_green = green - average;
        let luma = average + (to_green >> 1);
        for (plane, value) in planes.iter_mut().zip([luma, to_green + MIDDLE, to_orange + MIDDLE]) {
            plane.push(value as u16);
        }
    }
    planes.into_iter().map(|plane| Grid::from_data(width, plane)).collect()
}

/// How to turn pixels into samples.
struct Colors {
    /// How much red, green and blue there is in luma.
    weights: [f32; 3],
    /// What the samples of the image have to be multiplied by.
    scale: f32,
    /// The largest value of a sample.
    max: f32,
}

impl Colors {
    /// Finds the luma samples for a row of pixels, and how much more blue and red there is.
    fn split<T: Copy + Into<f32>>(
        &self,
        pixels: &[T],
        channels: usize,
        luma: &mut [u16],
        differences: &mut [Vec<f32>; 2],
    ) {
        match channels {
            1 => self.split_pixels::<T, 1>(pixels, luma, differences),
            2 => self.split_pixels::<T, 2>(pixels, luma, differences),
            3 => self.split_pixels::<T, 3>(pixels, luma, differences),
            _ => self.split_pixels::<T, 4>(pixels, luma, differences),
        }
    }

    /// The compiler turns this loop into vector instructions.
    fn split_pixels<T: Copy + Into<f32>, const CHANNELS: usize>(
        &self,
        pixels: &[T],
        luma: &mut [u16],
        [to_blue, to_red]: &mut [Vec<f32>; 2],
    ) {
        let [red, green, blue] = self.weights;
        let pixels = pixels.chunks_exact(CHANNELS);
        for (((pixel, luma), to_blue), to_red) in pixels.zip(luma).zip(to_blue).zip(to_red) {
            let rgb = if CHANNELS < 3 { [pixel[0]; 3] } else { [pixel[0], pixel[1], pixel[2]] };
            let [r, g, b] = rgb.map(|sample| sample.into() * self.scale);
            let sum = red * r + green * g + blue * b;
            *luma = round(sum, self.max);
            *to_blue = b - sum;
            *to_red = r - sum;
        }
    }
}

/// Adds all differences to the sums. One or two of them belong to the same sum.
fn add_differences(differences: &[f32], count: usize, sums: &mut [f32]) {
    for (sum, differences) in sums.iter_mut().zip(differences.chunks(count)) {
        *sum += differences.iter().sum::<f32>();
    }
}

#[inline(always)]
fn round(value: f32, max: f32) -> u16 {
    (value + 0.5).clamp(0.0, max) as u16
}

/// The transparency of an image, if there is some. It is always the last channel.
pub(super) fn alpha_plane<T: Copy + Into<f32>>(
    samples: &[T],
    image: &Image,
    format: &PlaneFormat,
) -> Option<Grid<u16>> {
    let channels = image.channels as usize;
    if channels % 2 == 1 {
        return None;
    }
    let (scale, max) = (format.scale(image), format.max());
    let pixels = samples.chunks_exact(channels);
    let plane: Vec<u16> =
        pixels.map(|pixel| round(pixel[channels - 1].into() * scale, max)).collect();
    let is_transparent = plane.iter().any(|&sample| sample != max as u16);
    is_transparent.then(|| Grid::from_data(image.width as usize, plane))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::avif::color::to_rgb;
    use crate::avif::raster::Raster;
    use crate::avif::{Format, Pixels, Upsampling};
    use crate::encode::tests::Random;
    use crate::frame::{Frame, Picture};
    use crate::header::FrameSize;

    fn image(width: u32, height: u32, channels: u32, samples: &[u8]) -> Image {
        Image::srgb(width, height, channels, samples.to_vec())
    }

    fn format(layout: ChromaLayout, bit_depth: u8, matrix: u8) -> PlaneFormat {
        PlaneFormat { layout, bit_depth, color: ColorInfo { matrix, ..ColorInfo::SRGB } }
    }

    fn planes(image: &Image, format: &PlaneFormat) -> Vec<Grid<u16>> {
        let Pixels::U8(samples) = &image.pixels else { panic!("there should be 8 bits") };
        to_planes(samples, image, format)
    }

    /// The rows of a plane one after the other
    fn samples(plane: &Grid<u16>, width: usize, height: usize) -> Vec<u16> {
        (0..height).flat_map(|y| plane.row(y, 0..width)).copied().collect()
    }

    #[test]
    fn known_colors() {
        let colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255; 3], [0; 3], [100; 3]];
        let image = image(6, 1, 3, &colors.concat());
        let planes = |format: &PlaneFormat| -> Vec<Vec<u16>> {
            planes(&image, format).iter().map(|plane| samples(plane, 6, 1)).collect()
        };
        assert_eq!(
            planes(&format(ChromaLayout::Yuv444, 8, 6)),
            [
                [76, 150, 29, 255, 0, 100],
                [85, 44, 255, 128, 128, 128],
                [255, 21, 107, 128, 128, 128]
            ]
        );
        assert_eq!(
            planes(&format(ChromaLayout::Yuv444, 10, 1)),
            [
                [217, 732, 74, 1023, 0, 401],
                [395, 118, 1023, 512, 512, 512],
                [1023, 47, 465, 512, 512, 512]
            ]
        );
        let gray = planes(&format(ChromaLayout::Monochrome, 8, 6));
        assert_eq!(gray, [[76, 150, 29, 255, 0, 100]]);
        let copied = planes(&format(ChromaLayout::Yuv444, 8, 0));
        assert_eq!(copied[2], [255, 0, 0, 255, 0, 100]);
    }

    #[test]
    fn small_color_planes() {
        // Two rows of blue and black, and a third one that has no partner
        let (on, off) = ([0, 0, 255], [0, 0, 0]);
        let rows = [[on, on, off], [on, off, on], [off, on, on]];
        let image = image(3, 3, 3, &rows.concat().concat());
        let blue = &planes(&image, &format(ChromaLayout::Yuv420, 8, 6))[1];
        // 128 without blue, and 255.5 with nothing else
        assert_eq!(samples(blue, 2, 2), [224, 192, 192, 255]);
        let blue = &planes(&image, &format(ChromaLayout::Yuv422, 8, 6))[1];
        assert_eq!(samples(blue, 2, 3), [255, 128, 192, 255, 192, 255]);
    }

    /// With enough bits and full-size color planes, nothing gets lost.
    #[test]
    fn colors_can_be_restored() {
        let mut random = Random::new(1);
        let samples: Vec<u8> = (0..3 * 5000).map(|_| random.below(256) as u8).collect();
        let image = image(5000, 1, 3, &samples);
        for matrix in [1, 4, 5, 6, 7, 9, 12] {
            let PlaneFormat { layout, bit_depth, color } = format(ChromaLayout::Yuv444, 10, matrix);
            assert_eq!(stored_color(&color), color);
            let planes = planes(&image, &PlaneFormat { layout, bit_depth, color });
            let size = FrameSize::whole(5000, 1);
            let frame = Frame::from_picture(Picture { size, bit_depth, layout, color, planes });
            let output = Format { bit_depth: 8, upsampling: Upsampling::Nearest };
            let raster: Raster<u8> = to_rgb(&frame, None, &color, &output).unwrap();
            assert!(raster.samples == samples, "matrix {matrix}");
        }
    }

    /// Differences between the colors are only stored if there is room for them.
    #[test]
    fn exact_colors() {
        let matrix = |bits_of_image: u32, bits_of_file: u8, is_gray: bool| {
            let color = ColorInfo { transfer: 16, ..ColorInfo::SRGB };
            let image = Image { bit_depth: bits_of_image, color, ..image(0, 0, 3, &[]) };
            let color = exact_color(&image, bits_of_file, is_gray);
            assert_eq!(color.transfer, 16);
            color.matrix
        };
        let depths = [(8, 8), (8, 10), (9, 10), (10, 10)];
        assert_eq!(depths.map(|(image, file)| matrix(image, file, false)), [0, 16, 0, 0]);
        assert_eq!(depths.map(|(image, file)| matrix(image, file, true)), [6; 4]);
    }

    #[test]
    fn exact_differences() {
        let mut random = Random::new(2);
        let mut samples: Vec<u8> = (0..3 * 5000).map(|_| random.below(256) as u8).collect();
        // The corners of the cube
        for (i, pixel) in samples.chunks_exact_mut(3).enumerate().take(8) {
            pixel.copy_from_slice(&[i & 1, i >> 1 & 1, i >> 2].map(|bit| 255 * bit as u8));
        }
        let image = image(5000, 1, 3, &samples);
        let (layout, bit_depth) = (ChromaLayout::Yuv444, 10);
        let color = exact_color(&image, bit_depth, false);
        let planes = planes(&image, &PlaneFormat { layout, bit_depth, color });
        // Luma still fits into 8 bits, and the differences into 9.
        assert!(planes[0].values().all(|&luma| luma < 256));
        assert!(planes[1..]
            .iter()
            .all(|plane| plane.values().all(|value| (257..=767).contains(value))));
        let size = FrameSize::whole(5000, 1);
        let frame = Frame::from_picture(Picture { size, bit_depth, layout, color, planes });
        let output = Format { bit_depth: 8, upsampling: Upsampling::Nearest };
        let raster: Raster<u8> = to_rgb(&frame, None, &color, &output).unwrap();
        assert!(raster.samples == samples);
    }

    #[test]
    fn transparency() {
        let format = format(ChromaLayout::Monochrome, 10, 6);
        let alpha = |channels: u32, pixels: &[u8]| {
            let width = pixels.len() as u32 / channels;
            let plane = alpha_plane(pixels, &image(width, 1, channels, pixels), &format);
            plane.map(|plane| samples(&plane, width as usize, 1))
        };
        assert_eq!(alpha(4, &[1, 2, 3, 0, 4, 5, 6, 255]), Some(vec![0, 1023]));
        assert_eq!(alpha(2, &[9, 128, 9, 255]), Some(vec![514, 1023]));
        assert_eq!(alpha(4, &[1, 2, 3, 255, 4, 5, 6, 255]), None);
        assert_eq!(alpha(3, &[1, 2, 3, 0, 4, 5]), None);
    }

    #[test]
    fn unusual_matrices_are_replaced() {
        for matrix in [0, 2, 3, 8, 10, 11, 13, 14, 15, 16, 255] {
            let color = ColorInfo { primaries: 9, transfer: 16, matrix, ..ColorInfo::default() };
            let stored = stored_color(&color);
            assert_eq!((stored.primaries, stored.transfer, stored.matrix), (9, 16, 6));
            assert!(stored.full_range);
        }
    }
}
