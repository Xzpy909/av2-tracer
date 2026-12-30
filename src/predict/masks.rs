//! Weights for predictions that are put together, which depend on the place.

use super::motion::Layer;
use super::STRIDE;
use crate::block::{BlockSize, Mode};

/// The rows of a mask have this length, so that the largest block fits.
pub(crate) const MASK_STRIDE: usize = 256;

/// The weights for one of two predictions, from 0 to 64.
pub(crate) type Mask = [u8; MASK_STRIDE * MASK_STRIDE];

/// Divides a block with a line. `angle` is one of 20 directions, and `distance` how far the line
/// is from the center.
pub(crate) fn fill_wedge(
    mask: &mut Mask,
    size: BlockSize,
    angle: usize,
    distance: usize,
    is_swapped: bool,
) {
    const COLUMNS: [i32; 20] =
        [4, 4, 4, 2, 2, 0, -2, -2, -4, -4, -4, -4, -4, -2, -2, 0, 2, 2, 4, 4];
    const ROWS: [i32; 20] = [0, -1, -2, -2, -4, -4, -4, -2, -2, -1, 0, 1, 2, 2, 4, 4, 4, 2, 2, 1];
    const WEIGHTS: [u8; 32] = [
        8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15,
        15, 15, 15, 15, 16, 16, 16, 16,
    ];
    let (width, height) = (size.width(), size.height());
    // Where the line is, in eighths of the block.
    let (x, y) = match angle {
        0..=3 | 17.. => (4 + distance, 4),
        4..=6 => (4, 4 - distance),
        7..=13 => (4 - distance, 4),
        _ => (4, 4 + distance),
    };
    let (x, y) = ((x * width / 8) as i32, (y * height / 8) as i32);
    let steps = if width.max(height) <= 16 { 2 } else { 1 };
    for (i, row) in (0..).zip(mask.chunks_exact_mut(MASK_STRIDE).take(height)) {
        for (j, weight) in (0..).zip(&mut row[..width]) {
            let distance = (2 * (j - x) + 1) * COLUMNS[angle] + (2 * (i - y) + 1) * ROWS[angle];
            let distance = (steps * distance).clamp(-31, 31);
            let size = 4 * WEIGHTS[distance.unsigned_abs() as usize];
            *weight = if (distance < 0) != is_swapped { 64 - size } else { size };
        }
    }
}

/// Makes the first prediction more important where they differ. `shift` is the number of bits to
/// remove from the values.
pub(crate) fn fill_difference(
    mask: &mut [u8],
    layers: &[Layer; 2],
    (width, height): (usize, usize),
    is_swapped: bool,
    shift: u32,
) {
    let [first, second] = layers.each_ref().map(|layer| layer.chunks_exact(STRIDE));
    let rows = mask.chunks_mut(MASK_STRIDE).zip(first.zip(second)).take(height);
    for (row, (first, second)) in rows {
        for (weight, (&first, &second)) in row[..width].iter_mut().zip(first.iter().zip(second)) {
            let difference = i32::from(first) - i32::from(second);
            let difference = (difference.abs() + (1 << shift >> 1)) >> shift;
            let size = (38 + difference / 16).min(64) as u8;
            *weight = if is_swapped { 64 - size } else { size };
        }
    }
}

/// The weight in a plane, which can have fewer samples than the mask.
#[inline]
pub(crate) fn weight_at(mask: &[u8], x: usize, y: usize, shifts: (usize, usize)) -> i32 {
    let at = |x: usize, y: usize| i32::from(mask[y * MASK_STRIDE + x]);
    match shifts {
        (0, _) => at(x, y),
        (_, 0) => (at(2 * x, y) + at(2 * x + 1, y) + 1) >> 1,
        _ => {
            let (x, y) = (2 * x, 2 * y);
            (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1) + 2) >> 2
        }
    }
}

/// The weight of an intra prediction that is blended with one from another frame. It gets smaller
/// with the distance from the samples that it comes from.
pub(crate) fn intra_weight(mode: Mode, (x, y): (usize, usize), longer_side: usize) -> i32 {
    #[rustfmt::skip]
    const WEIGHTS: [u8; 128] = [
        60, 58, 56, 54, 52, 50, 48, 47, 45, 44, 42, 41, 39, 38, 37, 35, 34, 33, 32,
        31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 22, 21, 20, 19, 19, 18, 18, 17, 16,
        16, 15, 15, 14, 14, 13, 13, 12, 12, 12, 11, 11, 10, 10, 10,  9,  9,  9,  8,
         8,  8,  8,  7,  7,  7,  7,  6,  6,  6,  6,  6,  5,  5,  5,  5,  5,  4,  4,
         4,  4,  4,  4,  4,  4,  3,  3,  3,  3,  3,  3,  3,  3,  3,  2,  2,  2,  2,
         2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  1,  1,  1,  1,  1,  1,  1,  1,
         1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,
    ];
    let distance = match mode {
        Mode::Vertical => y,
        Mode::Horizontal => x,
        Mode::Smooth => x.min(y),
        _ => return 32,
    };
    i32::from(WEIGHTS[distance * (128 / longer_side)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wedge_in_the_middle() {
        let mut mask = [0; MASK_STRIDE * MASK_STRIDE];
        // The line goes down from the top, at three quarters of the width.
        fill_wedge(&mut mask, BlockSize::B8X8, 0, 2, false);
        assert_eq!(mask[..8], [0, 0, 0, 0, 4, 16, 48, 60]);
        fill_wedge(&mut mask, BlockSize::B8X8, 0, 2, true);
        assert_eq!(mask[6], 16);
    }

    #[test]
    fn weights_of_intra_predictions() {
        assert_eq!(intra_weight(Mode::Vertical, (7, 1), 8), 34);
        assert_eq!(intra_weight(Mode::Dc, (7, 1), 8), 32);
    }
}
