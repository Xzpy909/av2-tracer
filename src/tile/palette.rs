//! Blocks with only a few colors.

use super::{Block, Coder, Tile};
use crate::error::{DecodeError, Result};

/// The side of the largest block with a palette.
const STRIDE: usize = 64;

impl<S: Coder> Tile<'_, S> {
    /// Reads whether the block has a palette, and its colors.
    pub(super) fn read_palette(&mut self, block: &mut Block) {
        let cdfs = &mut self.cdfs.modes;
        if !self.symbols.flag(&mut cdfs.palette_y_mode) {
            return;
        }
        let size = self.symbols.symbol(&mut cdfs.palette_y_size) + 2;
        let bit_depth = u32::from(self.sequence.info.bit_depth);
        let mut colors = [0; 8];
        let mut count = 0;
        let (known, known_count) = self.colors_around(block);
        for &color in &known[..known_count] {
            if count == size {
                break;
            }
            if self.symbols.bit() {
                colors[count] = color;
                count += 1;
            }
        }
        if count < size {
            colors[count] = self.symbols.bits(bit_depth) as u16;
            count += 1;
        }
        if count < size {
            let max = (1 << bit_depth) - 1;
            let mut bits = bit_depth - 3 + self.symbols.bits(2);
            while count < size {
                let step = self.symbols.bits(bits) + 1;
                let color = (u32::from(colors[count - 1]) + step).min(max);
                colors[count] = color as u16;
                count += 1;
                // Enough bits for the colors that are left.
                let range = max - color;
                bits = bits.min(range.next_power_of_two().ilog2());
            }
        }
        colors[..size].sort_unstable();
        self.palette = colors;
        block.info.palette_size = size as u8;
    }

    /// The colors of the blocks above and to the left, taking turns, and how many there are.
    fn colors_around(&self, block: &Block) -> ([u16; 16], usize) {
        let (row, column) = (block.row, block.column);
        let count = |row, column| usize::from(self.output.blocks[(row, column)].palette_size);
        // Blocks above are left out at multiples of 64 samples.
        let above_count = if row % 16 != 0 { count(row - 1, column) } else { 0 };
        let left_count = if block.has_left { count(row, column - 1) } else { 0 };
        let (above, left) = (&self.palettes_above[column], &self.palettes_left[row]);
        let mut colors = [0; 16];
        let mut length = 0;
        for i in 0..8 {
            for (colors_there, count) in [(above, above_count), (left, left_count)] {
                if i < count {
                    colors[length] = colors_there[i];
                    length += 1;
                }
            }
        }
        (colors, length)
    }

    /// Reads which color each sample has.
    pub(super) fn read_color_map(&mut self, block: &Block) -> Result<()> {
        let (width, height) = (block.size.width(), block.size.height());
        let visible_width = width.min(4 * (self.header.size.columns - block.column));
        let visible_height = height.min(4 * (self.header.size.rows - block.row));
        let count = usize::from(block.info.palette_size);
        let by_columns = width < 64 && height < 64 && self.symbols.bit();
        let (lines, length) = match by_columns {
            true => (visible_width, visible_height),
            false => (visible_height, visible_width),
        };
        // The distances to the previous line, and to the previous sample in a line.
        let (line_step, step) = if by_columns { (1, STRIDE) } else { (STRIDE, 1) };
        let mut kind = 3;
        for line in 0..lines {
            kind = self.symbols.symbol(&mut self.cdfs.modes.identity_row_y[kind]);
            if kind == 2 && line == 0 {
                return Err(DecodeError::Invalid("the first line of a palette is a copy"));
            }
            for i in 0..length {
                let position = line * line_step + i * step;
                self.color_map[position] = if kind == 2 {
                    self.color_map[position - line_step]
                } else if kind == 1 && i > 0 {
                    self.color_map[position - step]
                } else if position == 0 {
                    self.symbols.below(count as u32) as u8
                } else {
                    let (x, y) = (position % STRIDE, position / STRIDE);
                    self.read_color(x, y, count)
                };
            }
        }
        // The part outside the frame repeats the last samples.
        for row in self.color_map.chunks_exact_mut(STRIDE).take(visible_height) {
            let last = row[visible_width - 1];
            row[visible_width..width].fill(last);
        }
        for y in visible_height..height {
            let last = (visible_height - 1) * STRIDE;
            self.color_map.copy_within(last..last + width, y * STRIDE);
        }
        Ok(())
    }

    fn read_color(&mut self, x: usize, y: usize, count: usize) -> u8 {
        let map = &self.color_map;
        let at = |x: usize, y: usize| map[y * STRIDE + x];
        let left = (x > 0).then(|| at(x - 1, y));
        let above = (y > 0).then(|| at(x, y - 1));
        let corner = (x > 0 && y > 0).then(|| at(x - 1, y - 1));
        let (likely, likely_count, context) = rank_colors(left, above, corner);
        let cdfs = &mut self.cdfs.modes;
        let index = match count {
            2 => self.symbols.symbol(&mut cdfs.palette_color_2[context]),
            3 => self.symbols.symbol(&mut cdfs.palette_color_3[context]),
            4 => self.symbols.symbol(&mut cdfs.palette_color_4[context]),
            5 => self.symbols.symbol(&mut cdfs.palette_color_5[context]),
            6 => self.symbols.symbol(&mut cdfs.palette_color_6[context]),
            7 => self.symbols.symbol(&mut cdfs.palette_color_7[context]),
            _ => self.symbols.symbol(&mut cdfs.palette_color_8[context]),
        };
        let likely = &likely[..likely_count];
        if index < likely.len() {
            return likely[index];
        }
        // The other colors follow in their usual order.
        let mut others = (0..count as u8).filter(|color| !likely.contains(color));
        others.nth(index - likely.len()).unwrap_or(0)
    }
}

/// Sorts the colors around a sample by how likely they are, and gives the number of different
/// ones and the context. There is always a color to the left or above.
fn rank_colors(left: Option<u8>, above: Option<u8>, corner: Option<u8>) -> ([u8; 3], usize, usize) {
    match (left, above, corner) {
        (Some(left), Some(above), Some(corner)) => {
            if left == above && above == corner {
                ([left; 3], 1, 4)
            } else if left == above {
                ([left, corner, 0], 2, 3)
            } else if left == corner {
                ([left, above, 0], 2, 2)
            } else if above == corner {
                ([above, left, 0], 2, 2)
            } else {
                // Left and above are equally likely.
                ([left, above, corner], 3, 1)
            }
        }
        (Some(color), ..) | (_, Some(color), _) => ([color; 3], 1, 0),
        _ => ([0; 3], 0, 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn likely_colors() {
        let rank = |left, above, corner| rank_colors(Some(left), Some(above), Some(corner));
        assert_eq!(rank(3, 3, 3), ([3; 3], 1, 4));
        assert_eq!(rank(3, 3, 1), ([3, 1, 0], 2, 3));
        assert_eq!(rank(5, 2, 2), ([2, 5, 0], 2, 2));
        assert_eq!(rank(5, 2, 1), ([5, 2, 1], 3, 1));
        assert_eq!(rank_colors(None, Some(6), None), ([6; 3], 1, 0));
    }
}
