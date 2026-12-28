//! Decoded frames.

use crate::grain::add_grain;
use crate::grid::Grid;
use crate::header::{ChromaLayout, ColorInfo, FrameSize, Grain};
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

/// A decoded frame of a video.
#[derive(Clone, Debug)]
pub struct Frame {
    pub(crate) picture: Arc<Picture>,
    pub(crate) version: u8,
    pub(crate) stream: u8,
}

impl Frame {
    pub(crate) fn new(picture: &Arc<Picture>, grain: Option<&Grain>, version: u8) -> Self {
        let picture = match grain {
            Some(grain) => Arc::new(add_grain(picture, grain)),
            None => picture.clone(),
        };
        Frame { picture, version, stream: 0 }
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
