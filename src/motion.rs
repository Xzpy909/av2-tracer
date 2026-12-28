//! Motion of earlier frames.

use crate::block::Vector;
use crate::grid::Grid;

/// The motion in a square of 8x8 samples: the numbers of up to two references, or -1, and the
/// vectors to them. Large vectors are stored with less precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SavedVectors {
    pub references: [i8; 2],
    pub vectors: [Vector; 2],
}

impl Default for SavedVectors {
    fn default() -> Self {
        SavedVectors { references: [-1; 2], vectors: [Vector::default(); 2] }
    }
}

pub(crate) type SavedMotion = Grid<SavedVectors>;
