//! What is known about blocks and transforms: their sizes, modes and types.

use crate::tables::sizes::{MIDDLE_SIZES, PARTITION_SIZES};

/// How a block is split into smaller ones. The numbers in the names say into how many parts, if
/// they are not equal halves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Partition {
    None,
    Horizontal,
    Vertical,
    /// A quarter at the top and at the bottom, and between them two halves side by side.
    Horizontal3,
    Vertical3,
    /// Parts of 1/8, 1/4, 1/2 and 1/8.
    Horizontal4A,
    /// Parts of 1/8, 1/2, 1/4 and 1/8.
    Horizontal4B,
    Vertical4A,
    Vertical4B,
    /// Halved in both directions.
    Split,
}

impl Partition {
    pub const ALL: [Partition; 10] = [
        Partition::None,
        Partition::Horizontal,
        Partition::Vertical,
        Partition::Horizontal3,
        Partition::Vertical3,
        Partition::Horizontal4A,
        Partition::Horizontal4B,
        Partition::Vertical4A,
        Partition::Vertical4B,
        Partition::Split,
    ];

    /// Whether the parts lie on top of each other.
    pub fn is_horizontal(self) -> bool {
        use Partition::*;
        matches!(self, Horizontal | Horizontal3 | Horizontal4A | Horizontal4B)
    }

    /// Whether the parts lie side by side.
    pub fn is_vertical(self) -> bool {
        use Partition::*;
        matches!(self, Vertical | Vertical3 | Vertical4A | Vertical4B)
    }
}

/// The size of a block, as a number that the tables of the specification use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct BlockSize(u8);

/// The base two logarithms of the width and height of each block size, in samples.
const BLOCK_SIZES: [(u8, u8); 29] = [
    (2, 2),
    (2, 3),
    (3, 2),
    (3, 3),
    (3, 4),
    (4, 3),
    (4, 4),
    (4, 5),
    (5, 4),
    (5, 5),
    (5, 6),
    (6, 5),
    (6, 6),
    (6, 7),
    (7, 6),
    (7, 7),
    (7, 8),
    (8, 7),
    (8, 8),
    (2, 4),
    (4, 2),
    (3, 5),
    (5, 3),
    (4, 6),
    (6, 4),
    (2, 5),
    (5, 2),
    (3, 6),
    (6, 3),
];

impl BlockSize {
    pub const B4X4: Self = BlockSize(0);
    pub const B4X8: Self = BlockSize(1);
    pub const B8X4: Self = BlockSize(2);
    pub const B8X8: Self = BlockSize(3);
    pub const B8X16: Self = BlockSize(4);
    pub const B16X8: Self = BlockSize(5);
    pub const B64X64: Self = BlockSize(12);
    pub const B64X128: Self = BlockSize(13);
    pub const B128X64: Self = BlockSize(14);
    pub const B128X128: Self = BlockSize(15);
    pub const B256X256: Self = BlockSize(18);
    pub const B4X16: Self = BlockSize(19);
    pub const B16X4: Self = BlockSize(20);
    pub const B8X32: Self = BlockSize(21);
    pub const B32X8: Self = BlockSize(22);
    pub const B4X32: Self = BlockSize(25);

    /// Finds the size with these base two logarithms of the width and height, if it exists.
    fn from_log2(width: usize, height: usize) -> Option<Self> {
        let size = (width as u8, height as u8);
        BLOCK_SIZES.iter().position(|&known| known == size).map(|i| BlockSize(i as u8))
    }

    fn from_table(index: u8) -> Option<Self> {
        (usize::from(index) < BLOCK_SIZES.len()).then_some(BlockSize(index))
    }

    #[inline]
    pub fn index(self) -> usize {
        usize::from(self.0)
    }

    #[inline]
    pub fn width_log2(self) -> usize {
        usize::from(BLOCK_SIZES[self.index()].0)
    }

    #[inline]
    pub fn height_log2(self) -> usize {
        usize::from(BLOCK_SIZES[self.index()].1)
    }

    #[inline]
    pub fn width(self) -> usize {
        1 << self.width_log2()
    }

    #[inline]
    pub fn height(self) -> usize {
        1 << self.height_log2()
    }

    /// The width in units of four samples.
    #[inline]
    pub fn columns(self) -> usize {
        self.width() >> 2
    }

    /// The height in units of four samples.
    #[inline]
    pub fn rows(self) -> usize {
        self.height() >> 2
    }

    /// The size of the parts. If they are not all the same, this is the size of the first one.
    pub fn split(self, partition: Partition) -> Option<Self> {
        Self::from_table(PARTITION_SIZES[partition as usize][self.index()])
    }

    /// The size of the two parts in the middle, for the partitions that have them.
    pub fn split_middle(self) -> Option<Self> {
        Self::from_table(MIDDLE_SIZES[self.index()])
    }

    /// The size in a color plane, if there can be a block of that size.
    pub fn subsampled(self, (x, y): (usize, usize)) -> Option<Self> {
        let (width, height) = (self.width_log2(), self.height_log2());
        if x > y && width == 2 && height > 2 {
            return None;
        }
        Self::from_log2((width - x).max(2), (height - y).max(2))
    }

    /// The largest transform for the block.
    pub fn largest_transform(self) -> TxSize {
        TxSize::new(self.width_log2().min(6), self.height_log2().min(6))
    }
}

/// The size of a transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TxSize {
    width_log2: u8,
    height_log2: u8,
}

impl TxSize {
    pub const T4X4: Self = TxSize { width_log2: 2, height_log2: 2 };

    /// Takes the base two logarithms of the width and height in samples.
    #[inline]
    pub fn new(width_log2: usize, height_log2: usize) -> Self {
        TxSize { width_log2: width_log2 as u8, height_log2: height_log2 as u8 }
    }

    #[inline]
    pub fn width_log2(self) -> usize {
        usize::from(self.width_log2)
    }

    #[inline]
    pub fn height_log2(self) -> usize {
        usize::from(self.height_log2)
    }

    #[inline]
    pub fn width(self) -> usize {
        1 << self.width_log2
    }

    #[inline]
    pub fn height(self) -> usize {
        1 << self.height_log2
    }

    /// The width in units of four samples.
    #[inline]
    pub fn columns(self) -> usize {
        self.width() >> 2
    }

    /// The height in units of four samples.
    #[inline]
    pub fn rows(self) -> usize {
        self.height() >> 2
    }

    /// The part that can have coefficients. Transforms never use more than 32 in a direction.
    #[inline]
    pub fn coded(self) -> Self {
        TxSize { width_log2: self.width_log2.min(5), height_log2: self.height_log2.min(5) }
    }

    /// The largest square inside, as a number: 0 for 4x4, 1 for 8x8 and so on.
    #[inline]
    pub fn inner_square(self) -> usize {
        usize::from(self.width_log2.min(self.height_log2)) - 2
    }

    /// The smallest square around, as a number like that of `inner_square`.
    #[inline]
    pub fn outer_square(self) -> usize {
        usize::from(self.width_log2.max(self.height_log2)) - 2
    }

    /// Whether halving the size in one direction gives a valid size.
    fn is_valid(self) -> bool {
        self.width_log2 >= 2 && self.height_log2 >= 2
    }

    pub fn can_halve_height(self) -> bool {
        let half = TxSize { height_log2: self.height_log2 - 1, ..self };
        half.is_valid()
    }

    pub fn can_halve_width(self) -> bool {
        let half = TxSize { width_log2: self.width_log2 - 1, ..self };
        half.is_valid()
    }
}

/// How the samples of an intra block are predicted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd)]
pub(crate) enum Mode {
    #[default]
    Dc,
    Vertical,
    Horizontal,
    D45,
    D135,
    D113,
    D157,
    D203,
    D67,
    Smooth,
    SmoothVertical,
    SmoothHorizontal,
    Paeth,
}

impl Mode {
    #[inline]
    pub fn is_directional(self) -> bool {
        (Mode::Vertical..=Mode::D67).contains(&self)
    }

    pub fn is_smooth(self) -> bool {
        matches!(self, Mode::Smooth | Mode::SmoothVertical | Mode::SmoothHorizontal)
    }

    /// The angle in degrees, for directional modes.
    pub fn angle(self) -> i32 {
        const ANGLES: [i32; 13] = [0, 90, 180, 45, 135, 113, 157, 203, 67, 0, 0, 0, 0];
        ANGLES[self as usize]
    }

    /// The transform type that goes best with the mode.
    pub fn transform_type(self) -> TxType {
        use Mode::*;
        match self {
            Dc | D45 => TxType::DctDct,
            Vertical | D113 | D67 | SmoothVertical => TxType::AdstDct,
            Horizontal | D157 | D203 | SmoothHorizontal => TxType::DctAdst,
            D135 | Smooth | Paeth => TxType::AdstAdst,
        }
    }
}

/// Directions near the long side of a narrow block are turned around, because there are more
/// samples to use on the other side. Gives the mode for the choice of transforms, and the angle.
pub(crate) fn wide_angle(mode: Mode, size: TxSize, angle: i32) -> (Mode, i32) {
    const LIMITS: [i32; 5] = [0, 61, 73, 82, 86];
    let (width, height) = (size.width_log2(), size.height_log2());
    if height > width && angle < LIMITS[height - width] {
        (Mode::D203, angle + 180)
    } else if width > height && angle > 270 - LIMITS[width - height] {
        (Mode::D45, angle - 180)
    } else {
        (mode, angle)
    }
}

/// The transforms that turn coefficients into samples: first the vertical, then the horizontal
/// one. `Flip` stands for a sine transform with reversed output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum TxType {
    #[default]
    DctDct,
    AdstDct,
    DctAdst,
    AdstAdst,
    FlipDct,
    DctFlip,
    FlipFlip,
    AdstFlip,
    FlipAdst,
    Identity,
    DctIdentity,
    IdentityDct,
    AdstIdentity,
    IdentityAdst,
    FlipIdentity,
    IdentityFlip,
}

/// In which directions a transform type has an effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TxClass {
    TwoD,
    Horizontal,
    Vertical,
}

impl TxType {
    pub const ALL: [TxType; 16] = [
        TxType::DctDct,
        TxType::AdstDct,
        TxType::DctAdst,
        TxType::AdstAdst,
        TxType::FlipDct,
        TxType::DctFlip,
        TxType::FlipFlip,
        TxType::AdstFlip,
        TxType::FlipAdst,
        TxType::Identity,
        TxType::DctIdentity,
        TxType::IdentityDct,
        TxType::AdstIdentity,
        TxType::IdentityAdst,
        TxType::FlipIdentity,
        TxType::IdentityFlip,
    ];

    pub fn class(self) -> TxClass {
        use TxType::*;
        match self {
            DctIdentity | AdstIdentity | FlipIdentity => TxClass::Vertical,
            IdentityDct | IdentityAdst | IdentityFlip => TxClass::Horizontal,
            _ => TxClass::TwoD,
        }
    }
}

/// What later blocks need to know about the luma part of a block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockInfo {
    pub size: BlockSize,
    /// The mode together with the change of its angle, as one number.
    pub joint_mode: u8,
    pub mode: Mode,
    pub angle_delta: i8,
    /// Forward skip coding: coefficients stand for samples.
    pub skip_coding: bool,
    /// How many lines away the reference samples are: 0 for none, 1 for some, and 2 if the lines
    /// next to the block are used too.
    pub line_kind: u8,
    pub matrix: bool,
    pub segment: u8,
    pub palette_size: u8,
    pub quantizer: BlockQuantizer,
    /// Whether the block has no coefficients. Only copied blocks can say that.
    pub skip: bool,
    /// Where the block is copied from, if it is a copy.
    pub vector: Option<Vector>,
    /// Whether the copy is adapted to the brightness around the block.
    pub is_adapted: bool,
    /// Where the block starts, in units of four samples.
    pub column: u16,
}

/// A motion vector, in eighths of a luma sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Vector {
    pub y: i32,
    pub x: i32,
}

impl Vector {
    pub fn is_zero(self) -> bool {
        self == Vector::default()
    }
}

/// How precise vectors are, as a number that is higher for more precise ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Precision(pub u8);

impl Precision {
    pub const FOUR: Self = Precision(1);
    pub const WHOLE: Self = Precision(3);
    pub const HALF: Self = Precision(4);
    pub const QUARTER: Self = Precision(5);
    pub const EIGHTH: Self = Precision(6);

    /// How many of the lowest bits of a vector are always zero.
    pub fn zero_bits(self) -> u32 {
        u32::from(Self::EIGHTH.0 - self.0)
    }
}

/// How to get samples between those of a reference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum InterpolationFilter {
    #[default]
    Regular,
    Smooth,
    Sharp,
    Bilinear,
}

impl Default for BlockInfo {
    fn default() -> Self {
        BlockInfo {
            size: BlockSize::B256X256,
            joint_mode: 0,
            mode: Mode::Dc,
            angle_delta: 0,
            skip_coding: false,
            line_kind: 0,
            matrix: false,
            segment: 0,
            palette_size: 0,
            quantizer: BlockQuantizer::default(),
            skip: false,
            vector: None,
            is_adapted: false,
            column: 0,
        }
    }
}

/// What later blocks need to know about the chroma part of a block.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ChromaInfo {
    pub is_smooth: bool,
    pub from_luma: bool,
    pub quantizer: BlockQuantizer,
}

/// What filters need to know about the quantizer of a block.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BlockQuantizer {
    pub index: u16,
    pub lossless: bool,
}

/// What filters need to know about the transform at a place.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TxInfo {
    pub width: u8,
    pub height: u8,
    /// Whether the transform starts here.
    pub is_first_row: bool,
    pub is_first_column: bool,
    /// Whether the transform has no coefficients.
    pub is_zero: bool,
    pub kind: TxType,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_in_color_planes() {
        let sizes = |shifts| BlockSize::B4X8.subsampled(shifts);
        assert_eq!(sizes((1, 1)), Some(BlockSize::B4X4));
        assert_eq!(sizes((1, 0)), None);
        assert_eq!(sizes((0, 0)), Some(BlockSize::B4X8));
        assert_eq!(BlockSize::B8X4.subsampled((1, 0)), Some(BlockSize::B4X4));
        assert_eq!(BlockSize::B64X128.subsampled((1, 0)), None);
    }

    #[test]
    fn parts() {
        let split = |size: BlockSize, partition| size.split(partition).unwrap();
        assert_eq!(split(BlockSize::B8X32, Partition::Horizontal3), BlockSize::B8X8);
        assert_eq!(split(BlockSize::B64X64, Partition::Vertical4A).width(), 8);
        assert_eq!(BlockSize::B4X4.split(Partition::Horizontal), None);
    }
}
