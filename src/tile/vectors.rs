//! Reads the vectors that say where blocks come from.

use super::candidates::MAX_CANDIDATES;
use super::{Block, Coder, Tile, Tree};
use crate::block::{reference, BlockSize, InterpolationFilter, Precision, Vector};
use crate::cdf::VectorCdfs;
use crate::error::{DecodeError, Result};
use crate::header::BlockCopy;
use crate::predict::{adapt_brightness, copy_block, Copy, Surroundings};
use crate::symbol::Symbols;
use std::ops::Range;

/// How far vectors can go in any direction, in eighths of a sample.
const MAX_DISTANCE: i32 = 1 << 16;

/// Which of the candidates for vectors and warps a block uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Choice {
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
    pub fn to_whole(self) -> Self {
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

/// Reads the size of a difference between two vectors, without the signs. Encoders know it.
pub(crate) fn code_difference(
    symbols: &mut impl Symbols,
    cdfs: &mut VectorCdfs,
    precision: Precision,
    known: Vector,
) -> Vector {
    let known = known.map(|value| value.abs() >> precision.zero_bits());
    let known_sum = (known.x + known.y) as usize;
    let known_class = known_sum.max(1).ilog2() as usize;
    // First comes the sum of both distances. Larger classes stand for larger sums.
    let first_high = (11 + usize::from(precision.0)) / 2;
    let is_high = symbols.code_flag(&mut cdfs.joint_shell_set, known_class >= first_high);
    let known_class = known_class.saturating_sub(if is_high { first_high } else { 0 });
    let class = match (precision.0, is_high) {
        (0, false) => symbols.code(&mut cdfs.joint_shell0_class0, known_class),
        (0, true) => symbols.code(&mut cdfs.joint_shell0_class1, known_class),
        (1 | 2, false) => symbols.code(&mut cdfs.joint_shell1_class0, known_class),
        (1 | 2, true) => symbols.code(&mut cdfs.joint_shell1_class1, known_class),
        (3, false) => symbols.code(&mut cdfs.joint_shell3_class0, known_class),
        (3, true) => symbols.code(&mut cdfs.joint_shell3_class1, known_class),
        (4, false) => symbols.code(&mut cdfs.joint_shell4_class0, known_class),
        (4, true) => symbols.code(&mut cdfs.joint_shell4_class1, known_class),
        (5, false) => symbols.code(&mut cdfs.joint_shell5_class0, known_class),
        (5, true) => symbols.code(&mut cdfs.joint_shell5_class1, known_class),
        (_, false) => symbols.code(&mut cdfs.joint_shell6_class0, known_class),
        (_, true) => match symbols.code(&mut cdfs.joint_shell6_class1, known_class.min(7)) {
            7 => {
                let known = known_class.saturating_sub(7);
                7 + symbols.code(&mut cdfs.joint_shell_last_two_classes, known)
            }
            class => class,
        },
    };
    let class = if is_high { class + first_high } else { class };
    let sum = match class {
        0 | 1 => {
            let known = known_sum.saturating_sub(2 * class);
            2 * class + symbols.code(&mut cdfs.shell_offset_low_class[class], known)
        }
        2 => {
            let known = known_sum.saturating_sub(4);
            let mut offset = symbols.code(&mut cdfs.shell_offset_class2, known.min(1));
            while (1..3).contains(&offset) && symbols.code_bit(known > offset) {
                offset += 1;
            }
            4 + offset
        }
        _ => (0..class).fold(1 << class, |sum, i| {
            let known = known_sum >> i & 1;
            sum | symbols.code(&mut cdfs.shell_offset_other_class[i], known) << i
        }),
    };

    // Then comes the smaller one of the distances, and which one that is.
    let half = sum / 2;
    let known_smaller = known.x.min(known.y) as usize;
    let mut smaller = 0;
    while smaller < half.min(2)
        && symbols.code_flag(&mut cdfs.col_mv_greater[smaller], known_smaller > smaller)
    {
        smaller += 1;
    }
    if half > 2 && smaller == 2 {
        let known = known_smaller.saturating_sub(2) as u32;
        smaller += symbols.code_below(half as u32 - 1, known) as usize;
    }
    let is_even = 2 * smaller == sum;
    let is_y_smaller =
        !is_even && symbols.code_flag(&mut cdfs.col_mv_index[class.min(3)], known.y < known.x);
    let x = if is_y_smaller { sum - smaller } else { smaller };
    Vector { y: (sum - x) as i32, x: x as i32 }.map(|value| value << precision.zero_bits())
}

impl<S: Coder> Tile<'_, S> {
    /// Reads from where a block is copied.
    pub(super) fn read_block_copy(&mut self, block: &mut Block, settings: BlockCopy) {
        let (known, known_choice) = (block.motion.vectors[0], block.choice.indices[0]);
        block.motion.references = [reference::SAME_FRAME, reference::NONE];
        block.motion.filter = InterpolationFilter::Bilinear;
        if let Some(inter) = &self.header.inter {
            block.motion.precision = inter.precision;
        }
        let expected = self.expected_copies(block);
        block.motion.vectors[0] = self.code_copy_source(&expected, settings, (known, known_choice));
        let can_be_adapted = self.header.is_intra()
            && self.header.screen_content
            && self.sequence.motion.adapted_brightness;
        if can_be_adapted {
            let motions = &self.output.motions;
            let near = self.neighbors(block).map(|info| &motions[info.motion as usize]);
            let context = near.filter(|motion| motion.is_adapted).count();
            let cdf = &mut self.cdfs.modes.morph_pred[context];
            block.motion.is_adapted = self.symbols.code_flag(cdf, block.motion.is_adapted);
        }
    }

    /// The vectors that are likely for a copied block, starting with the best one.
    pub fn expected_copies(&self, block: &Block) -> [Vector; MAX_CANDIDATES] {
        self.expected_vectors(block, reference::SAME_FRAME)
    }

    /// The vectors that are likely for a block with one reference, starting with the best one.
    pub fn expected_vectors(&self, block: &Block, number: i8) -> [Vector; MAX_CANDIDATES] {
        let choices = self.find_candidates(block, [number, reference::NONE], false);
        choices.vectors.map(|choice| choice.vectors[0])
    }

    /// The same for a block with two references.
    pub fn expected_pairs(&self, block: &Block, numbers: [i8; 2]) -> [[Vector; 2]; MAX_CANDIDATES] {
        self.find_candidates(block, numbers, false).vectors.map(|choice| choice.vectors)
    }

    /// Reads the vector of a copied block, given those that are likely. Encoders know it, and from
    /// which of the others it should start.
    pub fn code_copy_source(
        &mut self,
        expected: &[Vector; MAX_CANDIDATES],
        settings: BlockCopy,
        (known, known_choice): (Vector, usize),
    ) -> Vector {
        let is_known = S::IS_ENCODER && expected[known_choice] == known;
        let is_expected = self.symbols.code_flag(&mut self.cdfs.modes.intrabc_mode, is_known);
        let mut choice = 0;
        while choice < settings.choice_bits && self.symbols.code_bit(known_choice > choice) {
            choice += 1;
        }
        let expected = expected[choice];
        if is_expected {
            expected
        } else {
            // Encoders only use whole samples.
            let is_precise = !settings.whole_samples
                && self.symbols.flag(&mut self.cdfs.modes.intrabc_precision);
            let precision = if is_precise { Precision::QUARTER } else { Precision::WHOLE };
            let expected = if is_precise { expected } else { expected.rounded(precision) };
            let known = if S::IS_ENCODER { known + -expected } else { Vector::default() };
            let cdfs = &mut self.cdfs.block_vectors;
            let mut difference = code_difference(&mut self.symbols, cdfs, precision, known);
            for (part, known) in [(&mut difference.y, known.y), (&mut difference.x, known.x)] {
                if *part != 0 && self.symbols.code_bit(known < 0) {
                    *part = -*part;
                }
            }
            expected.plus(difference)
        }
    }

    /// Blocks can only be copied from the same tile, and in frames with references only from the same
    /// row of superblocks. Threads that draw have nothing else.
    pub(super) fn check_block_copy(&self, block: &Block) -> Result<()> {
        if S::IS_ENCODER {
            return Ok(());
        }
        let units = self.header.superblock_size / 4;
        let rows = if self.header.is_intra() {
            self.rows.clone()
        } else {
            let start = block.row - block.row % units;
            start..start + units
        };
        let is_inside = |place: usize, length: usize, distance: i32, limits: &Range<usize>| {
            let start = 32 * place as i64 + i64::from(distance);
            start >= 32 * limits.start as i64
                && start + 32 * length as i64 <= 32 * limits.end as i64
        };
        let (vector, size) = (block.motion.vectors[0], block.size);
        let is_allowed = is_inside(block.row, size.rows(), vector.y, &rows)
            && is_inside(block.column, size.columns(), vector.x, &self.columns);
        match is_allowed {
            true => Ok(()),
            false => Err(DecodeError::Invalid("a block is copied from outside the tile")),
        }
    }

    /// Reads the size of the difference of a vector to the expected one.
    pub(super) fn read_difference(&mut self, precision: Precision, known: Vector) -> Vector {
        code_difference(&mut self.symbols, &mut self.cdfs.vectors, precision, known)
    }

    /// Like `read_difference`, but there are only a few choices for each part.
    pub(super) fn read_adaptive_difference(&mut self, known: Vector) -> Vector {
        const SIZES: [i32; 8] = [2, 4, 6, 8, 16, 32, 64, 128];
        let cdfs = &mut self.cdfs.modes;
        let known = [known.y, known.x].map(i32::abs);
        let known_parts = 2 * usize::from(known[0] != 0) + usize::from(known[1] != 0);
        let parts = self.symbols.code(&mut cdfs.mv_joint_adaptive, known_parts);
        let mut read = |part: usize| {
            if parts >> (1 - part) & 1 == 0 {
                return 0;
            }
            let index = S::index_of(SIZES.len(), |index| SIZES[index] == known[part]);
            SIZES[self.symbols.code(&mut cdfs.amvd_indices[part], index)]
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
