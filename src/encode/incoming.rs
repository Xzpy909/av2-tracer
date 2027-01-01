//! New frames. Threads prepare them while others encode the frames before.

use super::frame::Original;
use super::threads::{Job, Threads};
use crate::frame::Frame;

/// The work on a new frame.
pub(super) struct NewFrame {
    original: Job<Original>,
}

/// Many frames wait for these, so nothing else is more urgent.
const RANK: usize = 0;

impl NewFrame {
    /// Starts to prepare a frame. Its samples get this number of bits.
    pub fn start(frame: &Frame, bit_depth: u8, threads: &Threads) -> Self {
        let frame = frame.clone();
        let prepare = move |threads: &Threads| {
            let frame = frame.with_bit_depth(bit_depth).expect("the settings are valid");
            Original::new(&frame, threads)
        };
        NewFrame { original: threads.start(RANK, || true, prepare) }
    }

    /// Waits until the frame is ready.
    pub fn finish(self) -> Original {
        self.original.finish()
    }
}
