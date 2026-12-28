//! Warps: how blocks turn, grow and shrink as they move.

/// The six parameters of a warp: the translation to the right and down, then a matrix with the
/// rows (2, 3) and (4, 5). They have 16 fractional bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Warp(pub [i32; 6]);

impl Warp {
    pub const IDENTITY: Self = Warp([0, 0, 1 << 16, 0, 0, 1 << 16]);
}

impl Default for Warp {
    fn default() -> Self {
        Self::IDENTITY
    }
}
