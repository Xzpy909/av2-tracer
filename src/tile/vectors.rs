//! Reads the vectors that say where blocks come from.

use super::{Block, Coder, Tile, Tree};
use crate::block::{reference, BlockSize, InterpolationFilter, Precision, Vector};
use crate::cdf::VectorCdfs;
use crate::header::BlockCopy;
use crate::predict::{adapt_brightness, copy_block, Copy, Surroundings};
use crate::symbol::Symbols;

/// How far vectors can go in any direction, in eighths of a sample.
const MAX_DISTANCE: i32 = 1 << 16;

/// Which of the candidates for vectors and warps a block uses.
pub(super) struct Choice {
    pub indices: [usize; 2],
    pub warp_index: usize,
    /// Whether the vector of an expected warp is changed.
    pub has_difference: bool,
    /// How the second vector follows from the first one.
    pub joint_scale: usize,
}

impl Vector {
    /// The nearest vector with some precision.
    pub(super) fn rounded(self, precision: Precision) -> Self {
        let bits = precision.zero_bits();
        let unit = 1 << bits;
        self.map(|value| {
            let size = ((value.abs() - 1 + unit / 2) >> bits) << bits;
            let rounded = if value < 0 { -size } else { size };
            if size == value.abs() {
                rounded
            } else {
                rounded.clamp(unit - MAX_DISTANCE, MAX_DISTANCE - unit)
            }
        })
    }

    /// The vector in whole samples.
    pub(super) fn to_whole(self) -> Self {
        self.map(|value| (value + 4 - i32::from(value < 0)) >> 3)
    }

    pub(super) fn plus(self, other: Vector) -> Self {
        let limit = |value: i32| {
            if value.abs() < MAX_DISTANCE {
                value
            } else {
                value.signum() * (MAX_DISTANCE - 8)
            }
        };
        (self + other).map(limit)
    }
}

/// Reads the size of a difference between two vectors, without the signs.
fn read_difference(
    symbols: &mut impl Symbols,
    cdfs: &mut VectorCdfs,
    precision: Precision,
) -> Vector {
    // First comes the sum of both distances. Larger classes stand for larger sums.
    let is_high = symbols.flag(&mut cdfs.joint_shell_set);
    let class = match (precision.0, is_high) {
        (0, false) => symbols.symbol(&mut cdfs.joint_shell0_class0),
        (0, true) => symbols.symbol(&mut cdfs.joint_shell0_class1),
        (1 | 2, false) => symbols.symbol(&mut cdfs.joint_shell1_class0),
        (1 | 2, true) => symbols.symbol(&mut cdfs.joint_shell1_class1),
        (3, false) => symbols.symbol(&mut cdfs.joint_shell3_class0),
        (3, true) => symbols.symbol(&mut cdfs.joint_shell3_class1),
        (4, false) => symbols.symbol(&mut cdfs.joint_shell4_class0),
        (4, true) => symbols.symbol(&mut cdfs.joint_shell4_class1),
        (5, false) => symbols.symbol(&mut cdfs.joint_shell5_class0),
        (5, true) => symbols.symbol(&mut cdfs.joint_shell5_class1),
        (_, false) => symbols.symbol(&mut cdfs.joint_shell6_class0),
        (_, true) => match symbols.symbol(&mut cdfs.joint_shell6_class1) {
            7 => 7 + symbols.symbol(&mut cdfs.joint_shell_last_two_classes),
            class => class,
        },
    };
    let class = if is_high { class + (11 + usize::from(precision.0)) / 2 } else { class };
    let sum = match class {
        0 | 1 => 2 * class + symbols.symbol(&mut cdfs.shell_offset_low_class[class]),
        2 => {
            let mut offset = symbols.symbol(&mut cdfs.shell_offset_class2);
            while (1..3).contains(&offset) && symbols.bit() {
                offset += 1;
            }
            4 + offset
        }
        _ => (0..class).fold(1 << class, |sum, i| {
            sum | symbols.symbol(&mut cdfs.shell_offset_other_class[i]) << i
        }),
    };

    // Then comes the smaller one of the distances, and which one that is.
    let half = sum / 2;
    let mut smaller = 0;
    while smaller < half.min(2) && symbols.flag(&mut cdfs.col_mv_greater[smaller]) {
        smaller += 1;
    }
    if half > 2 && smaller == 2 {
        smaller += symbols.below(half as u32 - 1) as usize;
    }
    let is_even = 2 * smaller == sum;
    let is_y_smaller = !is_even && symbols.flag(&mut cdfs.col_mv_index[class.min(3)]);
    let x = if is_y_smaller { sum - smaller } else { smaller };
    Vector { y: (sum - x) as i32, x: x as i32 }.map(|value| value << precision.zero_bits())
}

impl<S: Coder> Tile<'_, S> {
    /// Reads from where a block is copied.
    pub(super) fn read_block_copy(&mut self, block: &mut Block, settings: BlockCopy) {
        block.motion.references = [reference::SAME_FRAME, reference::NONE];
        block.motion.filter = InterpolationFilter::Bilinear;
        if let Some(inter) = &self.header.inter {
            block.motion.precision = inter.precision;
        }
        let choices = self.find_candidates(block, block.motion.references, false);
        let is_expected = self.symbols.flag(&mut self.cdfs.modes.intrabc_mode);
        let mut choice = 0;
        while choice < settings.choice_bits && self.symbols.bit() {
            choice += 1;
        }
        let expected = choices.vectors[choice].vectors[0];
        block.motion.vectors[0] = if is_expected {
            expected
        } else {
            let is_precise = !settings.whole_samples
                && self.symbols.flag(&mut self.cdfs.modes.intrabc_precision);
            let precision = if is_precise { Precision::QUARTER } else { Precision::WHOLE };
            let cdfs = &mut self.cdfs.block_vectors;
            let mut difference = read_difference(&mut self.symbols, cdfs, precision);
            for part in [&mut difference.y, &mut difference.x] {
                if *part != 0 && self.symbols.bit() {
                    *part = -*part;
                }
            }
            let expected = if is_precise { expected } else { expected.rounded(precision) };
            expected.plus(difference)
        };
        let can_be_adapted = self.header.is_intra()
            && self.header.screen_content
            && self.sequence.motion.adapted_brightness;
        if can_be_adapted {
            let motions = &self.output.motions;
            let near = self.neighbors(block).map(|info| &motions[info.motion as usize]);
            let context = near.filter(|motion| motion.is_adapted).count();
            block.motion.is_adapted = self.symbols.flag(&mut self.cdfs.modes.morph_pred[context]);
        }
    }

    /// Reads the size of the difference of a vector to the expected one.
    pub(super) fn read_difference(&mut self, precision: Precision) -> Vector {
        read_difference(&mut self.symbols, &mut self.cdfs.vectors, precision)
    }

    /// Like `read_difference`, but there are only a few choices for each part.
    pub(super) fn read_adaptive_difference(&mut self) -> Vector {
        const SIZES: [i32; 8] = [2, 4, 6, 8, 16, 32, 64, 128];
        let cdfs = &mut self.cdfs.modes;
        let parts = self.symbols.symbol(&mut cdfs.mv_joint_adaptive);
        let mut read = |part: usize| {
            let is_there = parts >> (1 - part) & 1 == 1;
            let index = is_there.then(|| self.symbols.symbol(&mut cdfs.amvd_indices[part]));
            index.map_or(0, |index| SIZES[index])
        };
        let y = read(0);
        Vector { y, x: read(1) }
    }

    /// Predicts all planes of a block that is a copy from the same frame.
    pub(super) fn predict_copy(&mut self, block: &Block) {
        let vector = block.motion.vectors[0];
        let bit_depth = self.sequence.info.bit_depth;
        let mut copy = |plane: usize, row: usize, column: usize, size: BlockSize| {
            let (shift_x, shift_y) = self.shifts(plane);
            let (frame, buffer) = (&self.header.size, &mut self.prediction);
            let copy = Copy {
                x: (4 * column) >> shift_x,
                y: (4 * row) >> shift_y,
                width: size.width(),
                height: size.height(),
                distance: ((2 * vector.x) >> shift_x, (2 * vector.y) >> shift_y),
                plane_size: ((4 * frame.columns) >> shift_x, (4 * frame.rows) >> shift_y),
            };
            let samples = &mut self.output.planes[plane];
            copy_block(samples, &copy, buffer);
            if plane == 0 && block.motion.is_adapted {
                let whole = vector.to_whole();
                let around = Surroundings {
                    x: copy.x,
                    y: copy.y,
                    width: copy.width,
                    height: copy.height,
                    source: None,
                    start: (copy.x as i32 + whole.x, copy.y as i32 + whole.y),
                    plane_size: copy.plane_size,
                    source_size: copy.plane_size,
                    has_above: block.has_above,
                    has_left: block.has_left,
                    is_luma: true,
                };
                adapt_brightness(samples, &around, None, bit_depth);
            }
        };
        debug_assert_ne!(block.tree, Tree::Chroma);
        copy(0, block.row, block.column, block.size);
        if let Some(chroma) = block.chroma {
            for plane in 1..3 {
                copy(plane, chroma.row, chroma.column, chroma.plane_size);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectors_to_whole_samples() {
        let round = |value| Vector { y: value, x: 0 }.rounded(Precision::WHOLE).y;
        assert_eq!([0, 4, 5, 8, 12, 13].map(round), [0, 0, 8, 8, 8, 16]);
        assert_eq!([-4, -5, -12, -13].map(round), [0, -8, -8, -16]);
        assert_eq!(round(MAX_DISTANCE - 1), MAX_DISTANCE - 8);
    }
}
