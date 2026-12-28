//! Tells other threads how far the encoder is.

use crate::header::ChromaLayout;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// How far an [`Encoder`](crate::Encoder) is.
///
/// A copy counts the same frames, so another thread can look at it while the encoder works.
#[derive(Clone, Debug, Default)]
pub struct Progress {
    frames: Arc<AtomicUsize>,
}

impl Progress {
    /// The number of frames that are encoded.
    pub fn frames(&self) -> usize {
        self.frames.load(Ordering::Relaxed)
    }

    pub(super) fn add_frame(&self) {
        self.frames.fetch_add(1, Ordering::Relaxed);
    }
}

/// How far the encoder is with an AVIF image, see
/// [`encode_with_progress`](crate::avif::encode_with_progress).
///
/// A copy is about the same image, so another thread can look at it while the encoder works.
#[derive(Clone, Debug, Default)]
pub struct ImageProgress {
    state: Arc<ImageState>,
}

#[derive(Debug, Default)]
struct ImageState {
    /// The number of superblocks that are decided, and that of all of them.
    done: AtomicUsize,
    count: AtomicUsize,
    format: OnceLock<ImageFormat>,
}

/// How an image is stored in its file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImageFormat {
    /// The size of the color planes.
    pub layout: ChromaLayout,
    /// Bits per sample: 8 or 10.
    pub bit_depth: u8,
    /// Whether the file has transparency.
    pub has_alpha: bool,
    /// Whether the file has exactly the same pixels as the image.
    pub is_lossless: bool,
}

impl ImageProgress {
    /// The part of the image whose blocks are decided, from 0 to 1. This takes nearly all of the
    /// time. Only the filters and the file itself come after it.
    pub fn share(&self) -> f32 {
        let [done, count] =
            [&self.state.done, &self.state.count].map(|number| number.load(Ordering::Relaxed));
        done as f32 / count.max(1) as f32
    }

    /// How the image is stored, as soon as this is known.
    pub fn format(&self) -> Option<ImageFormat> {
        self.state.format.get().copied()
    }

    /// Prepares for the superblocks of the image with colors and of that with transparency.
    pub(crate) fn start(&self, format: ImageFormat, count: usize) {
        self.state.count.store(count, Ordering::Relaxed);
        // If it is used for a second image, the facts about the first one stay.
        let _ = self.state.format.set(format);
    }

    pub(super) fn add_superblock(&self) {
        self.state.done.fetch_add(1, Ordering::Relaxed);
    }
}
