//! Frames that were decoded, or that will be encoded.

use crate::error::EncodeError;
use crate::grain::add_grain;
use crate::grid::Grid;
use crate::header::{ChromaLayout, ColorInfo, FrameSize, Grain};
use crate::threads::Threads;
use std::sync::Arc;

/// The samples of a frame.
#[derive(Clone, Debug)]
pub(crate) struct Picture {
    pub size: FrameSize,
    pub bit_depth: u8,
    pub layout: ChromaLayout,
    pub color: ColorInfo,
    /// The planes may be larger than the frame.
    pub planes: Vec<Grid<u16>>,
}

/// A frame of a video.
#[derive(Clone, Debug)]
pub struct Frame {
    pub(crate) picture: Arc<Picture>,
    pub(crate) version: u8,
    pub(crate) stream: u8,
}

impl Frame {
    /// Makes a frame from its samples, to encode it.
    ///
    /// `planes` are Y, U and V, or only Y if there is no color. For RGB they are G, B and R. Each
    /// one has the samples of all rows, one after the other and without gaps. If the layout says
    /// that color planes have half the width or height, that is rounded up. Samples with 8 bits can
    /// be `u8` or `u16`.
    pub fn new<S: Copy + Into<u16>>(
        width: usize,
        height: usize,
        bit_depth: u8,
        layout: ChromaLayout,
        color: ColorInfo,
        planes: &[&[S]],
    ) -> Result<Frame, EncodeError> {
        if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
            return Err(EncodeError::Invalid("the width and height must be from 1 to 65536"));
        }
        check_bit_depth(bit_depth)?;
        if planes.len() != layout.planes() {
            return Err(EncodeError::Invalid("the layout needs another number of planes"));
        }
        let mut grids = Vec::new();
        for (i, &samples) in planes.iter().enumerate() {
            let (shift_x, shift_y) = if i > 0 { layout.shifts() } else { (0, 0) };
            let (width, height) = ((width + shift_x) >> shift_x, (height + shift_y) >> shift_y);
            if samples.len() != width * height {
                return Err(EncodeError::Invalid("a plane has the wrong number of samples"));
            }
            let samples: Vec<u16> = samples.iter().map(|&sample| sample.into()).collect();
            // This finds values that are too large faster than looking at each of them.
            if samples.iter().fold(0, |bits, &sample| bits | sample) >> bit_depth != 0 {
                return Err(EncodeError::Invalid("a sample is too large for the bit depth"));
            }
            grids.push(Grid::from_data(width, samples));
        }
        let size = FrameSize::whole(width, height);
        Ok(Self::from_picture(Picture { size, bit_depth, layout, color, planes: grids }))
    }

    /// A frame that shows a picture as it is.
    pub(crate) fn from_picture(picture: Picture) -> Self {
        Self::from_shared(&Arc::new(picture))
    }

    /// The same with a picture that other frames may need too.
    pub(crate) fn from_shared(picture: &Arc<Picture>) -> Self {
        Frame { picture: picture.clone(), version: 0, stream: 0 }
    }

    /// A frame that shows a picture that other frames may need too.
    pub(crate) fn shown(
        picture: &Arc<Picture>,
        grain: Option<&Grain>,
        version: u8,
        threads: Threads,
    ) -> Self {
        let picture = match grain {
            Some(grain) => Arc::new(add_grain(picture, grain, threads)),
            None => picture.clone(),
        };
        Frame { picture, version, stream: 0 }
    }

    /// The same frame with another number of bits per sample: 8 or 10.
    ///
    /// With fewer bits, the values are rounded. Going back from more bits gives the same frame
    /// again.
    pub fn with_bit_depth(&self, bit_depth: u8) -> Result<Frame, EncodeError> {
        check_bit_depth(bit_depth)?;
        if bit_depth == self.bit_depth() {
            return Ok(self.clone());
        }
        let Picture { layout, color, .. } = *self.picture;
        let bits = (self.bit_depth(), bit_depth);
        // RGB has no color planes with gray in the middle.
        let values = [false, color.matrix != 0]
            .map(|has_middle| converted_values(bits, color.full_range, has_middle));
        let planes = self.planes().enumerate().map(|(i, plane)| {
            let values = &values[i.min(1)];
            let samples = plane.rows().flatten().map(|&sample| values[usize::from(sample)]);
            Grid::from_data(plane.width(), samples.collect())
        });
        let planes = planes.collect();
        let size = FrameSize::whole(self.width(), self.height());
        let picture = Picture { size, bit_depth, layout, color, planes };
        Ok(Frame { version: self.version, stream: self.stream, ..Self::from_picture(picture) })
    }

    /// Which version of the picture this is, if the video has several. They come one after the
    /// other, and the ones with higher numbers are usually larger or better. The number is
    /// `obu_mlayer_id` in the specification.
    pub fn layer(&self) -> u8 {
        self.version
    }

    /// Which video the frame belongs to, if there are several in the same stream. The number is
    /// `obu_xlayer_id` in the specification.
    pub fn stream(&self) -> u8 {
        self.stream
    }

    /// The width in samples of the first plane.
    pub fn width(&self) -> usize {
        let size = &self.picture.size;
        size.shown_width
    }

    /// The height in samples of the first plane.
    pub fn height(&self) -> usize {
        let size = &self.picture.size;
        size.shown_height
    }

    /// The number of bits per sample: 8 or 10.
    pub fn bit_depth(&self) -> u8 {
        self.picture.bit_depth
    }

    /// Whether there are color planes, and how large they are.
    pub fn layout(&self) -> ChromaLayout {
        self.picture.layout
    }

    /// How to turn the samples into colors, as far as the video says it.
    pub fn color(&self) -> ColorInfo {
        self.picture.color
    }

    /// The planes: Y, U and V, or only Y. For RGB videos they are G, B and R.
    pub fn planes(&self) -> impl ExactSizeIterator<Item = Plane<'_>> {
        self.picture.planes.iter().enumerate().map(|(i, samples)| {
            let (x, y) = if i > 0 { self.picture.layout.shifts() } else { (0, 0) };
            let size = &self.picture.size;
            Plane {
                samples,
                left: size.left >> x,
                top: size.top >> y,
                width: (size.shown_width + x) >> x,
                height: (size.shown_height + y) >> y,
            }
        })
    }
}

/// What becomes of each value of a sample if the number of bits changes from the first to the second
/// one. `has_middle` is for planes where the value in the middle stands for no color.
fn converted_values((from, to): (u8, u8), is_full_range: bool, has_middle: bool) -> Vec<u16> {
    let max = |bits: u8| f32::from((1u16 << bits) - 1);
    let middle = |bits: u8| if has_middle { f32::from(1u16 << (bits - 1)) } else { 0.0 };
    let scale = match is_full_range {
        true => max(to) / max(from),
        false => (f32::from(to) - f32::from(from)).exp2(),
    };
    let convert = |value: u16| (f32::from(value) - middle(from)) * scale + middle(to);
    (0..1 << from).map(|value| convert(value).round().clamp(0.0, max(to)) as u16).collect()
}

pub(crate) fn check_bit_depth(bit_depth: u8) -> Result<(), EncodeError> {
    match bit_depth {
        8 | 10 => Ok(()),
        _ => Err(EncodeError::Invalid("samples must have 8 or 10 bits")),
    }
}

/// One color component of a frame.
#[derive(Clone, Copy, Debug)]
pub struct Plane<'a> {
    samples: &'a Grid<u16>,
    left: usize,
    top: usize,
    width: usize,
    height: usize,
}

impl<'a> Plane<'a> {
    /// The number of samples in a row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The number of rows.
    pub fn height(&self) -> usize {
        self.height
    }

    /// The rows from top to bottom.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &'a [u16]> {
        let plane = *self;
        (0..self.height).map(move |y| plane.row(y))
    }

    /// The row with the number `y`, counted from the top.
    pub(crate) fn row(&self, y: usize) -> &'a [u16] {
        self.samples.row(self.top + y, self.left..self.left + self.width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn other_bit_depths() {
        let values: Vec<u16> = (0..256).collect();
        let samples = |frame: &Frame, plane| {
            let plane = frame.planes().nth(plane).unwrap();
            plane.rows().flatten().copied().collect::<Vec<u16>>()
        };
        // Whether all values are used, the matrix, and what some values of the planes are with 10
        // bits
        let cases = [
            (false, 1, [(16, 64), (235, 940)], [(128, 512), (240, 960)]),
            (true, 1, [(0, 0), (255, 1023)], [(128, 512), (1, 3)]),
            (true, 0, [(0, 0), (255, 1023)], [(128, 514), (1, 4)]),
        ];
        for (full_range, matrix, first, second) in cases {
            let color = ColorInfo { matrix, full_range, ..ColorInfo::default() };
            let planes = [&values[..]; 3];
            let frame = Frame::new(16, 16, 8, ChromaLayout::Yuv444, color, &planes).unwrap();
            let with_10 = frame.with_bit_depth(10).unwrap();
            assert_eq!((with_10.bit_depth(), with_10.color()), (10, color));
            for (plane, pairs) in [first, second, second].iter().enumerate() {
                for &(value, expected) in pairs {
                    assert_eq!(samples(&with_10, plane)[value], expected, "{value}, {plane}");
                }
                assert_eq!(samples(&with_10.with_bit_depth(8).unwrap(), plane), values);
            }
        }
    }

    #[test]
    fn frames_that_are_not_possible() {
        let new = |width, height, bit_depth, planes: &[&[u16]]| {
            let layout = ChromaLayout::Yuv420;
            Frame::new(width, height, bit_depth, layout, ColorInfo::default(), planes).map(|_| ())
        };
        let (luma, color) = (&[1000; 15][..], &[0; 6][..]);
        assert_eq!(new(5, 3, 10, &[luma, color, color]), Ok(()));
        let wrong = [
            (new(5, 3, 8, &[luma, color, color]), "a sample is too large for the bit depth"),
            (new(5, 3, 12, &[luma, color, color]), "samples must have 8 or 10 bits"),
            (new(3, 4, 10, &[luma, color, color]), "a plane has the wrong number of samples"),
            (new(5, 3, 10, &[luma]), "the layout needs another number of planes"),
            (new(0, 3, 10, &[]), "the width and height must be from 1 to 65536"),
        ];
        for (result, expected) in wrong {
            assert_eq!(result, Err(EncodeError::Invalid(expected)));
        }
    }
}
