//! Blocks with only a few colors.

use super::{Block, Coder, Tile};
use crate::error::{DecodeError, Result};

/// The side of the largest block with a palette.
const STRIDE: usize = 64;

/// The colors of a palette that an encoder still has to write, from dark to bright. There are none
/// in the decoder.
struct NewColors {
    colors: [u16; 8],
    count: usize,
}

impl NewColors {
    fn new(palette: &[u16]) -> Self {
        let mut colors = [0; 8];
        colors[..palette.len()].copy_from_slice(palette);
        NewColors { colors, count: palette.len() }
    }

    /// Takes out a color, if it is there.
    fn remove(&mut self, color: u16) -> bool {
        let place = self.colors[..self.count].iter().position(|&other| other == color);
        if let Some(place) = place {
            self.colors[place..self.count].rotate_left(1);
            self.count -= 1;
        }
        place.is_some()
    }

    fn first(&self) -> u32 {
        self.colors[0].into()
    }

    /// The bits for the largest step from a color to the next one, minus one.
    fn bits(&self) -> u32 {
        let steps = self.colors[..self.count].windows(2).map(|pair| pair[1] - pair[0] - 1);
        steps.max().map_or(0, |step| u16::BITS - step.leading_zeros())
    }

    /// Takes out the first color, and gives the step to the next one, minus one.
    fn step(&mut self) -> u32 {
        let step = u32::from(self.colors[1]).saturating_sub(self.first() + 1);
        self.colors.rotate_left(1);
        step
    }
}

impl<S: Coder> Tile<'_, S> {
    /// Reads whether the block has a palette, and its colors.
    pub(super) fn read_palette(&mut self, block: &mut Block) {
        let cdfs = &mut self.cdfs.modes;
        let known = usize::from(block.info.palette_size);
        if !self.symbols.code_flag(&mut cdfs.palette_y_mode, known > 0) {
            return;
        }
        let size = self.symbols.code(&mut cdfs.palette_y_size, known.wrapping_sub(2)) + 2;
        let bit_depth = u32::from(self.sequence.info.bit_depth);
        let mut colors = [0; 8];
        let mut count = 0;
        // Encoders know the colors: these are the ones that are not in the stream yet.
        let mut new = NewColors::new(if S::IS_ENCODER { &self.palette[..size] } else { &[] });
        let (around, around_count) = self.colors_around(block);
        for &color in &around[..around_count] {
            if count == size {
                break;
            }
            if self.symbols.code_bit(new.remove(color)) {
                colors[count] = color;
                count += 1;
            }
        }
        if count < size {
            colors[count] = self.symbols.code_bits(bit_depth, new.first()) as u16;
            count += 1;
        }
        if count < size {
            let max = (1 << bit_depth) - 1;
            let min_bits = bit_depth - 3;
            let mut bits =
                min_bits + self.symbols.code_bits(2, new.bits().max(min_bits) - min_bits);
            while count < size {
                let step = self.symbols.code_bits(bits, new.step()) + 1;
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
    pub fn colors_around(&self, block: &Block) -> ([u16; 16], usize) {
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
        let by_columns =
            width < 64 && height < 64 && self.symbols.code_bit(block.colors_by_columns);
        let (lines, length) = match by_columns {
            true => (visible_width, visible_height),
            false => (visible_height, visible_width),
        };
        // The distances to the previous line, and to the previous sample in a line.
        let (line_step, step) = if by_columns { (1, STRIDE) } else { (STRIDE, 1) };
        let mut kind = 3;
        for line in 0..lines {
            let known = match S::IS_ENCODER {
                true => kind_of_line(&self.color_map, line, length, (line_step, step)),
                false => 0,
            };
            kind = self.symbols.code(&mut self.cdfs.modes.identity_row_y[kind], known);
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
                    self.symbols.code_below(count as u32, self.color_map[0].into()) as u8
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
        let likely = &likely[..likely_count];
        let known = if S::IS_ENCODER { place_of_color(at(x, y), likely) } else { 0 };
        let cdfs = &mut self.cdfs.modes;
        let index = match count {
            2 => self.symbols.code(&mut cdfs.palette_color_2[context], known),
            3 => self.symbols.code(&mut cdfs.palette_color_3[context], known),
            4 => self.symbols.code(&mut cdfs.palette_color_4[context], known),
            5 => self.symbols.code(&mut cdfs.palette_color_5[context], known),
            6 => self.symbols.code(&mut cdfs.palette_color_6[context], known),
            7 => self.symbols.code(&mut cdfs.palette_color_7[context], known),
            _ => self.symbols.code(&mut cdfs.palette_color_8[context], known),
        };
        if index < likely.len() {
            return likely[index];
        }
        // The other colors follow in their usual order.
        let mut others = (0..count as u8).filter(|color| !likely.contains(color));
        others.nth(index - likely.len()).unwrap_or(0)
    }
}

/// The place of a color in the list that starts with the likely ones.
pub(crate) fn place_of_color(color: u8, likely: &[u8]) -> usize {
    likely.iter().position(|&other| other == color).unwrap_or_else(|| {
        likely.len() + (0..color).filter(|other| !likely.contains(other)).count()
    })
}

/// How a line of a color map can be written: 2 if it is the same as the one before, 1 if it has only
/// one color, or 0. The steps are those to the next line and to the next sample.
fn kind_of_line(
    map: &[u8; STRIDE * STRIDE],
    line: usize,
    length: usize,
    (line_step, step): (usize, usize),
) -> usize {
    let mut places = (0..length).map(|i| line * line_step + i * step);
    if line > 0 && places.clone().all(|place| map[place] == map[place - line_step]) {
        2
    } else {
        usize::from(places.all(|place| map[place] == map[line * line_step]))
    }
}

/// Sorts the colors around a sample by how likely they are, and gives the number of different
/// ones and the context. There is always a color to the left or above.
pub(crate) fn rank_colors(
    left: Option<u8>,
    above: Option<u8>,
    corner: Option<u8>,
) -> ([u8; 3], usize, usize) {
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
