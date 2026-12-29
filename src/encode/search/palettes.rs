//! Chooses palettes for blocks with few colors.

use super::colors::{Colors, Palette, MAX_COLORS};
use super::costs::costs;
use super::lossless::{cost_of_differences, Differences};
use super::Search;
use crate::block::BlockSize;
use crate::cdf::ModeCdfs;
use crate::encode::plan::Modes;
use crate::grid::Grid;
use crate::tile::{place_of_color, rank_colors, Block, Tile};

/// Color maps have so many samples in each line.
const STRIDE: usize = 64;

/// The number of the color of each sample.
pub type ColorMap = [u8; STRIDE * STRIDE];

/// How many contexts there are for the color of a sample.
const CONTEXTS: usize = 5;

/// How a line of a map can be written: sample by sample, with one color for all of them, or as a copy
/// of the line before. The first line has a context of its own.
const SAMPLES: usize = 0;
const PLAIN: usize = 1;
const SAME: usize = 2;
const NO_LINE: usize = 3;

/// The bits for everything about a palette but its colors.
pub struct PaletteCosts {
    /// For the color of a sample: by the number of colors minus two, by the context, and by the place
    /// of the color in the list that starts with the most likely ones.
    colors: [[[f32; MAX_COLORS]; CONTEXTS]; MAX_COLORS - 1],
    /// By how the line before is written, and by how the line is.
    lines: [[f32; 3]; 4],
    /// Whether there is a palette, and the number of its colors minus two.
    flag: [f32; 2],
    counts: [f32; MAX_COLORS - 1],
}

/// One of the two directions in which a map can be written.
struct Direction {
    /// For each line: the bits of all samples, and those of the first one.
    bits: [[f32; 2]; STRIDE],
    /// Whether all samples of a line have the same color, and whether they are like in the line
    /// before.
    is_plain: [bool; STRIDE],
    is_same: [bool; STRIDE],
}

impl Default for Direction {
    fn default() -> Self {
        Direction { bits: [[0.0; 2]; STRIDE], is_plain: [true; STRIDE], is_same: [true; STRIDE] }
    }
}

impl PaletteCosts {
    pub fn new(cdfs: &ModeCdfs) -> Self {
        PaletteCosts {
            colors: [
                cdfs.palette_color_2.each_ref().map(costs),
                cdfs.palette_color_3.each_ref().map(costs),
                cdfs.palette_color_4.each_ref().map(costs),
                cdfs.palette_color_5.each_ref().map(costs),
                cdfs.palette_color_6.each_ref().map(costs),
                cdfs.palette_color_7.each_ref().map(costs),
                cdfs.palette_color_8.each_ref().map(costs),
            ],
            lines: cdfs.identity_row_y.each_ref().map(costs),
            flag: costs(&cdfs.palette_y_mode),
            counts: costs(&cdfs.palette_y_size),
        }
    }

    /// The bits to write that there is a palette with this number of colors.
    fn of_count(&self, count: usize) -> f32 {
        self.flag[1] + self.counts[count - 2]
    }

    /// The bits for a map with `count` colors, and whether it is better to write it by columns. Only
    /// the visible part of the block counts.
    fn of_map(
        &self,
        map: &ColorMap,
        size: BlockSize,
        (width, height): (usize, usize),
        count: usize,
    ) -> (f32, bool) {
        let colors = &self.colors[count - 2];
        let [mut rows, mut columns] = [(); 2].map(|_| Direction::default());
        (rows.is_same[0], columns.is_same[0]) = (false, false);
        for y in 0..height {
            let row = &map[y * STRIDE..][..width];
            let above = &map[y.saturating_sub(1) * STRIDE..][..width];
            for x in 0..width {
                let (color, left) = (row[x], row[x.saturating_sub(1)]);
                let bits = match (x, y) {
                    // All colors are equally likely.
                    (0, 0) => (count as f32).log2(),
                    (0, _) => colors[0][place_next_to(color, above[x])],
                    (_, 0) => colors[0][place_next_to(color, left)],
                    _ => {
                        let (likely, count, context) =
                            rank_colors(Some(left), Some(above[x]), Some(above[x - 1]));
                        colors[context][place_of_color(color, &likely[..count])]
                    }
                };
                rows.bits[y][0] += bits;
                columns.bits[x][0] += bits;
                if x == 0 {
                    rows.bits[y][1] = bits;
                }
                if y == 0 {
                    columns.bits[x][1] = bits;
                }
                columns.is_same[x] &= color == left;
                columns.is_plain[x] &= color == map[x];
            }
            rows.is_same[y] &= row == above;
            rows.is_plain[y] = row.iter().all(|&color| color == row[0]);
        }
        let by_rows = self.of_lines(&rows, height);
        if size.width() == STRIDE || size.height() == STRIDE {
            return (by_rows, false);
        }
        let by_columns = self.of_lines(&columns, width);
        (1.0 + by_rows.min(by_columns), by_columns < by_rows)
    }

    /// The bits for all lines in a direction.
    fn of_lines(&self, direction: &Direction, count: usize) -> f32 {
        let mut before = NO_LINE;
        let bits = (0..count).map(|i| {
            let (kind, bits) = match (direction.is_same[i], direction.is_plain[i]) {
                (true, _) => (SAME, 0.0),
                (_, true) => (PLAIN, direction.bits[i][1]),
                _ => (SAMPLES, direction.bits[i][0]),
            };
            self.lines[std::mem::replace(&mut before, kind)][kind] + bits
        });
        bits.sum()
    }
}

/// The place of a color in the list if only one sample next to it is known.
#[inline(always)]
fn place_next_to(color: u8, near: u8) -> usize {
    match color == near {
        true => 0,
        false => usize::from(color + u8::from(near > color)),
    }
}

/// Finds the closest color for each sample.
fn fill_map(
    plane: &Grid<u16>,
    (x, y): (usize, usize),
    (width, height): (usize, usize),
    palette: &Palette,
    map: &mut ColorMap,
) {
    for (i, line) in map.chunks_exact_mut(STRIDE).enumerate().take(height) {
        let samples = plane.row(y + i, x..x + width);
        let mut lowest = [u16::MAX; STRIDE];
        for (number, &color) in palette.iter().enumerate() {
            for ((output, lowest), &sample) in line.iter_mut().zip(&mut lowest).zip(samples) {
                let difference = sample.abs_diff(color);
                let is_closer = difference < *lowest;
                *output = if is_closer { number as u8 } else { *output };
                *lowest = if is_closer { difference } else { *lowest };
            }
        }
    }
}

/// A palette for a block that is not decided yet.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    /// The bits, and what the errors are worth if there are no coefficients.
    pub cost: f32,
    /// The bits alone.
    pub bits: f32,
    pub palette: Palette,
}

/// Room for the search for palettes.
pub struct Work {
    /// The colors in each square of 8x8 samples of a superblock.
    squares: Vec<Option<Colors>>,
    pub map: Box<ColorMap>,
}

impl Default for Work {
    fn default() -> Self {
        Work { squares: Vec::new(), map: Box::new([0; STRIDE * STRIDE]) }
    }
}

/// The sides of the squares whose colors are collected, in units of four samples.
const SQUARE: usize = 2;

impl Work {
    /// Collects the colors of a superblock.
    pub fn start(&mut self, plane: &Grid<u16>, (row, column): (usize, usize)) {
        let count = STRIDE / 4 / SQUARE;
        self.squares.clear();
        for (i, j) in (0..count).flat_map(|i| (0..count).map(move |j| (i, j))) {
            let (y, x) = (4 * (row + i * SQUARE), 4 * (column + j * SQUARE));
            self.squares.push(Colors::new(plane, y..y + 4 * SQUARE, x..x + 4 * SQUARE));
        }
    }

    /// The colors of a block that has at least 8x8 samples. Its place is in units of four samples,
    /// as seen from the start of the superblock.
    pub fn colors(&self, (row, column): (usize, usize), size: BlockSize) -> Option<Colors> {
        let count = STRIDE / 4 / SQUARE;
        let rows = row / SQUARE..(row + size.rows()) / SQUARE;
        let columns = column / SQUARE..(column + size.columns()) / SQUARE;
        let squares = rows.flat_map(|row| &self.squares[row * count..][columns.clone()]);
        Colors::merge(squares)
    }
}

/// About how many bits it takes to write the colors of a palette. Some may already be in the blocks
/// around, but the others are more than these bits then.
fn bits_of_colors(palette: &Palette, bit_depth: u8) -> f32 {
    f32::from(bit_depth) + (f32::from(bit_depth) - 2.0) * (palette.len() - 1) as f32
}

/// Finds the best palette for a block, and puts its map into `map`.
pub fn estimate(
    tile: &Tile<Search>,
    block: &Block,
    colors: &Colors,
    map: &mut ColorMap,
) -> Option<Way> {
    let search = &tile.symbols;
    let (weight, costs) = (search.scales[0].weight, &search.costs().2);
    let bit_depth = tile.sequence.info.bit_depth;
    let visible = visible_size(tile, block);
    let place = (4 * block.column, 4 * block.row);
    let mut best: Option<Way> = None;
    let mut fewest_bits = 0.0f32;
    for palette in colors.palettes() {
        let error = colors.error(&palette) * weight;
        let bits = costs.of_count(palette.len()) + bits_of_colors(&palette, bit_depth);
        // More colors hardly ever make the map cheaper.
        if best.is_some_and(|best| error + bits + 0.8 * fewest_bits >= best.cost) {
            continue;
        }
        fill_map(&search.source[0], place, visible, &palette, map);
        let (map_bits, _) = costs.of_map(map, block.size, visible, palette.len());
        fewest_bits = fewest_bits.max(map_bits);
        let bits = bits + map_bits;
        if best.map_or(true, |best| bits + error < best.cost) {
            best = Some(Way { cost: bits + error, bits, palette });
        }
    }
    let best = best?;
    fill_map(&search.source[0], place, visible, &best.palette, map);
    Some(best)
}

/// The largest blocks where samples can have other colors than those of the palette, if nothing may
/// get lost. There are transforms for others too, but they rarely help.
const MAX_SIZE_WITH_DIFFERENCES: usize = 32;

/// Finds the best palette for a block if nothing may get lost.
pub fn estimate_exact(
    tile: &mut Tile<Search>,
    block: &Block,
    colors: &Colors,
    map: &mut ColorMap,
) -> Option<Way> {
    let is_complete = colors.count() <= MAX_COLORS;
    let (width, height) = (block.size.width(), block.size.height());
    if !is_complete && width.max(height) > MAX_SIZE_WITH_DIFFERENCES {
        return None;
    }
    let palette = colors.exact_palette();
    let visible = visible_size(tile, block);
    let (x, y) = (4 * block.column, 4 * block.row);
    fill_map(&tile.symbols.source[0], (x, y), visible, &palette, map);
    let costs = &tile.symbols.costs().2;
    let bits = costs.of_count(palette.len())
        + bits_of_colors(&palette, tile.sequence.info.bit_depth)
        + costs.of_map(map, block.size, visible, palette.len()).0;
    let mut cost = bits;
    if !is_complete {
        let mut differences: Differences = [[0; STRIDE]; STRIDE];
        let lines = differences.iter_mut().zip(map.chunks_exact(STRIDE)).take(visible.1);
        for (i, (line, map)) in lines.enumerate() {
            let samples = tile.symbols.source[0].row(y + i, x..x + visible.0);
            for ((difference, &color), &sample) in line.iter_mut().zip(map).zip(samples) {
                *difference = sample as i16 - palette.list[usize::from(color) % MAX_COLORS] as i16;
            }
        }
        cost += cost_of_differences(tile, 0, block.size, false, &differences);
    }
    Some(Way { cost, bits, palette })
}

/// The part of a block inside of the frame, in luma samples.
fn visible_size(tile: &Tile<Search>, block: &Block) -> (usize, usize) {
    let frame = &tile.header.size;
    (
        block.size.width().min(4 * (frame.columns - block.column)),
        block.size.height().min(4 * (frame.rows - block.row)),
    )
}

/// Prepares the palette of a block, which may still change a bit: colors become the same as in the
/// blocks around if they are almost the same, because then they need fewer bits. Gives nothing if
/// there is only one color left.
pub fn prepare(tile: &mut Tile<Search>, block: &Block, palette: &Palette) -> Option<Modes> {
    /// This is for samples with 8 bits.
    const MAX_CHANGE: u16 = 2;
    let max_change = match block.lossless {
        true => 0,
        false => MAX_CHANGE << (tile.sequence.info.bit_depth - 8),
    };
    let (known, count) = tile.colors_around(block);
    let mut colors = *palette;
    for color in &mut colors.list[..palette.len()] {
        let closest = known[..count].iter().min_by_key(|known| known.abs_diff(*color));
        if let Some(&known) = closest.filter(|known| known.abs_diff(*color) <= max_change) {
            *color = known;
        }
    }
    colors.list[..palette.len()].sort_unstable();
    let palette = Palette::new(colors.iter().copied());
    if palette.len() < 2 {
        return None;
    }
    let visible = visible_size(tile, block);
    let place = (4 * block.column, 4 * block.row);
    fill_map(&tile.symbols.source[0], place, visible, &palette, &mut tile.color_map);
    tile.palette = palette.list;
    let costs = &tile.symbols.costs().2;
    let (_, colors_by_columns) = costs.of_map(&tile.color_map, block.size, visible, palette.len());
    Some(Modes { palette_size: palette.len() as u8, colors_by_columns, ..Default::default() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf::Cdfs;
    use crate::encode::tests::Random;

    /// Adds up the bits of a map line by line, like a decoder reads it.
    fn count_bits(
        costs: &PaletteCosts,
        map: &ColorMap,
        (width, height): (usize, usize),
        count: usize,
        by_columns: bool,
    ) -> f32 {
        let (lines, length) = if by_columns { (width, height) } else { (height, width) };
        let at = |line: usize, i: usize| if by_columns { (i, line) } else { (line, i) };
        let color = |(y, x): (usize, usize)| map[STRIDE * y + x];
        let mut before = NO_LINE;
        let mut sum = 0.0;
        for line in 0..lines {
            let is_same =
                line > 0 && (0..length).all(|i| color(at(line, i)) == color(at(line - 1, i)));
            let is_plain = (0..length).all(|i| color(at(line, i)) == color(at(line, 0)));
            let (kind, samples) = match (is_same, is_plain) {
                (true, _) => (SAME, 0),
                (_, true) => (PLAIN, 1),
                _ => (SAMPLES, length),
            };
            sum += costs.lines[before][kind];
            before = kind;
            for (y, x) in (0..samples).map(|i| at(line, i)) {
                if (y, x) == (0, 0) {
                    sum += (count as f32).log2();
                    continue;
                }
                let left = (x > 0).then(|| color((y, x - 1)));
                let above = (y > 0).then(|| color((y - 1, x)));
                let corner = (x > 0 && y > 0).then(|| color((y - 1, x - 1)));
                let (likely, likely_count, context) = rank_colors(left, above, corner);
                let place = place_of_color(color((y, x)), &likely[..likely_count]);
                sum += costs.colors[count - 2][context][place];
            }
        }
        sum
    }

    #[test]
    fn costs_of_maps_are_exact() {
        let costs = PaletteCosts::new(&Cdfs::new(100, false).modes);
        let mut random = Random::new(9);
        let mut map: ColorMap = [0; STRIDE * STRIDE];
        let mut results = [0; 2];
        for round in 0..400 {
            let count = 2 + random.below(7);
            let size = [
                BlockSize::B8X8,
                BlockSize::B16X8,
                BlockSize::B8X16,
                BlockSize::B8X32,
                BlockSize::B64X64,
            ][round % 5];
            // The block can go over the edge of the frame.
            let width = size.width() - 4 * random.below(2);
            let height = size.height() - 4 * random.below(2);
            // Stripes in both directions with some noise
            let stripes: Vec<u8> = (0..STRIDE).map(|_| random.below(count) as u8).collect();
            let noise = [1, 2, 10, 1000][random.below(4)];
            for (i, color) in map.iter_mut().enumerate() {
                let line = if round % 2 == 0 { i / STRIDE } else { i % STRIDE };
                let is_noise = random.below(noise) == 1;
                *color = if is_noise { random.below(count) as u8 } else { stripes[line / 3] };
            }
            let (bits, by_columns) = costs.of_map(&map, size, (width, height), count);
            let mut choices = vec![count_bits(&costs, &map, (width, height), count, false)];
            if size != BlockSize::B64X64 {
                choices[0] += 1.0;
                choices.push(1.0 + count_bits(&costs, &map, (width, height), count, true));
            }
            let lowest = choices.iter().copied().fold(f32::INFINITY, f32::min);
            assert!((bits - lowest).abs() < 0.01 + 1e-4 * bits, "{bits} instead of {choices:?}");
            assert!((choices[usize::from(by_columns)] - lowest).abs() < 0.01 + 1e-4 * bits);
            results[usize::from(by_columns)] += 1;
        }
        assert!(results.iter().all(|&count| count > 50), "{results:?}");
    }

    #[test]
    fn samples_get_the_closest_color() {
        let samples = (0..256).map(|i| (i * 37 % 256) as u16).collect();
        let plane = Grid::from_data(16, samples);
        let palette = Palette::new([10, 60, 61, 200].into_iter());
        let mut map = [9; STRIDE * STRIDE];
        fill_map(&plane, (3, 2), (12, 13), &palette, &mut map);
        for (y, x) in (0..13).flat_map(|y| (0..12).map(move |x| (y, x))) {
            let sample = plane[(2 + y, 3 + x)];
            let error = palette[usize::from(map[STRIDE * y + x])].abs_diff(sample);
            assert!(palette.iter().all(|color| color.abs_diff(sample) >= error));
        }
        // Nothing else has changed.
        assert_eq!((map[12], map[13 * STRIDE]), (9, 9));
    }
}
