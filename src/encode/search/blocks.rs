//! The list of all blocks that a superblock can have, and of the ways to split them.

use crate::block::{BlockSize, Partition};
use std::ops::Range;

/// The size of a superblock in units of four samples.
pub const UNITS: usize = 16;

/// No block.
pub const NONE: u16 = u16::MAX;

/// A block that a superblock can have. The place is in units of four luma samples.
pub struct Node {
    pub row: usize,
    pub column: usize,
    pub size: BlockSize,
    /// How many units there are after the corners at the top right and bottom left.
    pub top_right: usize,
    pub bottom_left: usize,
    /// Which ways to split it are in the list.
    pub ways: Range<usize>,
}

impl Node {
    /// The base two logarithm of the number of samples, minus four.
    pub fn class(&self) -> usize {
        self.size.width_log2() + self.size.height_log2() - 4
    }
}

/// A way to split a block, with the numbers of the parts.
pub struct Way {
    pub partition: Partition,
    parts: [u16; 4],
}

impl Way {
    /// The numbers of the parts.
    pub fn parts(&self) -> impl Iterator<Item = usize> + '_ {
        self.parts.iter().filter(|&&part| part != NONE).map(|&part| part.into())
    }
}

/// How much detail there may be in blocks of some size for them to be worth a try: their short and
/// their long side, and the bits for the details in a square of 8x8 samples.
///
/// Small blocks save nothing where there is little to encode, and large ones have to be split where
/// there is a lot. The others can always be the best ones.
const DETAIL_LIMITS: [(usize, usize, f32, f32); 11] = [
    (4, 4, 40.0, f32::INFINITY),
    (4, 8, 25.0, f32::INFINITY),
    (4, 16, 20.0, f32::INFINITY),
    (8, 16, 0.0, 500.0),
    (8, 32, 0.0, 200.0),
    (16, 16, 0.0, 1500.0),
    (16, 32, 0.0, 120.0),
    (16, 64, 0.0, 25.0),
    (32, 32, 0.0, 80.0),
    (32, 64, 0.0, 25.0),
    (64, 64, 0.0, 10.0),
];

/// Tells which blocks fit the amount of detail in a superblock.
#[derive(Default)]
pub struct DetailCheck {
    /// The amount of detail that makes each block worth a try.
    limits: Vec<Range<f32>>,
    /// The size of a square of 8x8 samples, in units of four luma samples.
    square: (usize, usize),
    /// The sums of the details in all squares above and on the left of each place.
    sums: [[f32; UNITS + 1]; UNITS + 1],
}

impl DetailCheck {
    /// Prepares to check blocks in a plane with a certain size compared with luma.
    pub fn new(blocks: &Blocks, (shift_x, shift_y): (usize, usize), strictness: f32) -> Self {
        let limits_of = |node: &Node| {
            let (width, height) = (node.size.width() >> shift_x, node.size.height() >> shift_y);
            let sides = (width.min(height), width.max(height));
            let limits = DETAIL_LIMITS.iter().find(|limits| (limits.0, limits.1) == sides);
            match limits {
                Some(&(_, _, low, high)) if strictness > 0.0 => low * strictness..high / strictness,
                _ => 0.0..f32::INFINITY,
            }
        };
        DetailCheck {
            limits: blocks.nodes.iter().map(limits_of).collect(),
            square: (2 << shift_x, 2 << shift_y),
            sums: [[0.0; UNITS + 1]; UNITS + 1],
        }
    }

    /// Takes the details of a superblock. `details` gives those of a square with a row and a column.
    pub fn start(&mut self, details: impl Fn(usize, usize) -> f32) {
        for row in 0..UNITS / self.square.1 {
            let mut sum = 0.0;
            for column in 0..UNITS / self.square.0 {
                sum += details(row, column);
                self.sums[row + 1][column + 1] = self.sums[row][column + 1] + sum;
            }
        }
    }

    /// Whether a block has an amount of detail that is right for its size.
    pub fn fits(&self, number: usize, node: &Node) -> bool {
        let (sum, count) = self.sum_and_count(node);
        self.limits[number].contains(&(sum / count as f32))
    }

    /// The bits for the details in a block.
    pub fn sum(&self, node: &Node) -> f32 {
        self.sum_and_count(node).0
    }

    /// The same, and how many squares it has.
    fn sum_and_count(&self, node: &Node) -> (f32, usize) {
        let (top, left) = (node.row / self.square.1, node.column / self.square.0);
        let bottom = (node.row + node.size.rows()).div_ceil(self.square.1);
        let right = (node.column + node.size.columns()).div_ceil(self.square.0);
        let sums = &self.sums;
        let sum = sums[bottom][right] - sums[top][right] - sums[bottom][left] + sums[top][left];
        // Rounding errors can make it negative where a block is flat.
        (sum.max(0.0), (bottom - top) * (right - left))
    }
}

/// All blocks that are possible in a superblock.
#[derive(Default)]
pub struct Blocks {
    /// From small to large, so that the parts of a block come before it.
    pub nodes: Vec<Node>,
    pub ways: Vec<Way>,
    /// The number of a block by its size and place.
    numbers: Vec<u16>,
}

/// The place of a unit in the order in which quarters of quarters are decoded.
pub fn z_order(row: usize, column: usize) -> usize {
    (0..4).map(|i| (column >> i & 1) << (2 * i) | (row >> i & 1) << (2 * i + 1)).sum()
}

/// How many units there are after the corners of a block at the top right and bottom left. The place
/// is that in the superblock.
///
/// This depends on how the larger blocks around it are split. It is right if these are quarters.
pub fn corners(row: usize, column: usize, (rows, columns): (usize, usize)) -> (usize, usize) {
    let own = z_order(row, column);
    let (right, below) = (column + columns, row + rows);
    let top_right = match (row, right) {
        (0, _) => columns,
        (_, UNITS) => 0,
        _ if z_order(row - 1, right) < own => columns.min(UNITS - right),
        _ => 0,
    };
    let bottom_left = match (below, column) {
        (UNITS, _) => 0,
        (_, 0) => rows.min(UNITS - below),
        _ if z_order(below, column - 1) < own => rows.min(UNITS - below),
        _ => 0,
    };
    (top_right, bottom_left)
}

/// The places and sizes of the parts of a block.
fn split(
    row: usize,
    column: usize,
    size: BlockSize,
    partition: Partition,
) -> Option<Vec<(usize, usize, BlockSize)>> {
    use Partition::*;
    let part = size.split(partition)?;
    let (rows, columns) = (size.rows(), size.columns());
    // In eighths of the block along the direction in which it is split.
    let at = |eighths: usize| match partition.is_horizontal() {
        true => (row + eighths * rows / 8, column),
        false => (row, column + eighths * columns / 8),
    };
    let half = if partition.is_horizontal() { Horizontal } else { Vertical };
    let list = |parts: &[(usize, BlockSize)]| {
        parts.iter().map(|&(eighths, size)| (at(eighths).0, at(eighths).1, size)).collect()
    };
    Some(match partition {
        Horizontal | Vertical => list(&[(0, part), (4, part)]),
        Horizontal3 | Vertical3 => {
            let middle = size.split_middle()?;
            let (row, column) = at(2);
            let second = match partition {
                Horizontal3 => (row, column + columns / 2),
                _ => (row + rows / 2, column),
            };
            let mut parts: Vec<_> = list(&[(0, part), (2, middle), (6, part)]);
            parts.insert(2, (second.0, second.1, middle));
            parts
        }
        Horizontal4A | Horizontal4B | Vertical4A | Vertical4B => {
            let large = size.split(half)?;
            let medium = large.split(half)?;
            match partition {
                Horizontal4A | Vertical4A => list(&[(0, part), (1, medium), (3, large), (7, part)]),
                _ => list(&[(0, part), (1, large), (5, medium), (7, part)]),
            }
        }
        None | Split => return Option::None,
    })
}

fn index_of(row: usize, column: usize, size: BlockSize) -> usize {
    (size.index() * UNITS + row) * UNITS + column
}

impl Blocks {
    /// Makes a list of all blocks that are possible with some partitions. None of their sides is
    /// shorter than `min_side`.
    pub fn new(partitions: &[Partition], max_ratio: usize, min_side: usize) -> Self {
        // All sizes have an area of 2^4 to 2^12 samples.
        let mut lists: Vec<Vec<(usize, usize, BlockSize)>> = vec![Vec::new(); 13];
        let area = |size: BlockSize| size.width_log2() + size.height_log2();
        let is_possible = |size: BlockSize| {
            let short = size.width().min(size.height());
            size.width().max(size.height()) <= max_ratio * short && short >= min_side
        };
        let ways_of = |row, column, size| {
            partitions.iter().filter_map(move |&partition| {
                let parts = split(row, column, size, partition)?;
                parts.iter().all(|part| is_possible(part.2)).then_some((partition, parts))
            })
        };
        lists[12].push((0, 0, BlockSize::B64X64));
        for i in (4..=12).rev() {
            let mut list = std::mem::take(&mut lists[i]);
            list.sort_by_key(|&(row, column, size)| index_of(row, column, size));
            list.dedup();
            for &(row, column, size) in &list {
                for (_, parts) in ways_of(row, column, size) {
                    parts.iter().for_each(|part| lists[area(part.2)].push(*part));
                }
            }
            lists[i] = list;
        }
        let all: Vec<_> = lists.into_iter().flatten().collect();
        let mut numbers = vec![NONE; 29 * UNITS * UNITS];
        for (i, &(row, column, size)) in all.iter().enumerate() {
            numbers[index_of(row, column, size)] = i as u16;
        }
        let number =
            |&(row, column, size): &(usize, usize, BlockSize)| numbers[index_of(row, column, size)];
        let mut ways = Vec::new();
        let mut nodes = Vec::with_capacity(all.len());
        for &(row, column, size) in &all {
            let first = ways.len();
            for (partition, list) in ways_of(row, column, size) {
                let mut parts = [NONE; 4];
                parts.iter_mut().zip(&list).for_each(|(part, place)| *part = number(place));
                ways.push(Way { partition, parts });
            }
            let (top_right, bottom_left) = corners(row, column, (size.rows(), size.columns()));
            let ways = first..ways.len();
            nodes.push(Node { row, column, size, top_right, bottom_left, ways });
        }
        Blocks { nodes, ways, numbers }
    }

    /// Finds the number of a block by its place and size.
    pub fn find(&self, row: usize, column: usize, size: BlockSize) -> Option<usize> {
        let number = self.numbers.get(index_of(row % UNITS, column % UNITS, size))?;
        (*number != NONE).then_some(usize::from(*number))
    }

    /// The ways to split a block.
    pub fn ways(&self, number: usize) -> &[Way] {
        &self.ways[self.nodes[number].ways.clone()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    fn all_blocks() -> impl Iterator<Item = Blocks> {
        [(3, 8, 4), (3, 4, 8), (5, 4, 4), (9, 8, 4)].into_iter().map(
            |(count, max_ratio, min_side)| {
                Blocks::new(&Partition::ALL[1..count], max_ratio, min_side)
            },
        )
    }

    /// The units of a superblock that belong to a block.
    fn units(node: &Node) -> impl Iterator<Item = (usize, usize)> + '_ {
        let (rows, columns) = (node.size.rows(), node.size.columns());
        (0..rows * columns).map(move |i| (node.row + i / columns, node.column + i % columns))
    }

    #[test]
    fn parts_fill_their_block() {
        for blocks in all_blocks() {
            for (number, node) in blocks.nodes.iter().enumerate() {
                assert_eq!(blocks.find(node.row, node.column + UNITS, node.size), Some(number));
                for way in blocks.ways(number) {
                    let mut all: Vec<_> = units(node).collect();
                    for part in way.parts() {
                        assert!(part < number);
                        for unit in units(&blocks.nodes[part]) {
                            let place = all.iter().position(|&other| other == unit);
                            all.swap_remove(place.expect("each unit has one part"));
                        }
                    }
                    assert_eq!(all, []);
                }
            }
        }
    }

    /// Splits a block at random. Checks what is known around each of the parts.
    fn split_and_check(
        blocks: &Blocks,
        number: usize,
        random: &mut Random,
        known: &mut [[bool; 33]; 33],
    ) {
        let node = &blocks.nodes[number];
        let (rows, columns) = (node.size.rows(), node.size.columns());
        // Squares are split into halves or quarters.
        let mut ways: Vec<&Way> = blocks.ways(number).iter().collect();
        ways.retain(|way| {
            rows == columns || rows < columns && way.partition == Partition::Vertical
        });
        if let Some(way) = ways.get(random.below(ways.len() + 1)) {
            return way.parts().for_each(|part| split_and_check(blocks, part, random, known));
        }
        // The first row and column are outside of the superblock.
        let (right, below) = (node.column + columns, node.row + rows);
        let after = (right..right + columns).take_while(|x| known[node.row][x + 1]);
        let under = (below..below + rows).take_while(|y| known[y + 1][node.column]);
        assert_eq!((node.top_right, node.bottom_left), (after.count(), under.count()));
        units(node).for_each(|(row, column)| known[row + 1][column + 1] = true);
    }

    #[test]
    fn corners_are_right() {
        let mut random = Random::new(1);
        let blocks = Blocks::new(&Partition::ALL[1..3], 2, 4);
        for _ in 0..1000 {
            let mut known = [[false; 33]; 33];
            known[0] = [true; 33];
            known[..=UNITS].iter_mut().for_each(|row| row[0] = true);
            split_and_check(&blocks, blocks.nodes.len() - 1, &mut random, &mut known);
        }
    }

    #[test]
    fn details_decide_about_sizes() {
        let half = BlockSize::B64X64.split(Partition::Horizontal).unwrap();
        let quarter = half.split(Partition::Vertical).unwrap();
        let blocks = Blocks::new(&Partition::ALL[1..3], 4, 4);
        // The left half of the superblock is flat.
        let mut check = DetailCheck::new(&blocks, (0, 0), 1.0);
        check.start(|_, column| if column < 4 { 0.0 } else { 600.0 });
        let fits = |row, column, size| {
            let number = blocks.find(row, column, size).unwrap();
            check.fits(number, &blocks.nodes[number])
        };
        assert!(fits(0, 0, BlockSize::B8X8) && fits(0, 8, BlockSize::B8X8));
        assert!(!fits(0, 0, BlockSize::B4X4) && fits(0, 8, BlockSize::B4X4));
        assert!(fits(0, 0, quarter) && !fits(0, 8, quarter));
        assert!(!fits(0, 0, BlockSize::B64X64));
        // The color planes have half the size, and larger squares.
        let mut check = DetailCheck::new(&blocks, (1, 1), 1.0);
        check.start(|row, _| if row < 2 { 0.0 } else { 600.0 });
        let fits = |row, column, size| {
            let number = blocks.find(row, column, size).unwrap();
            check.fits(number, &blocks.nodes[number])
        };
        assert!(fits(0, 0, BlockSize::B16X16) && fits(8, 0, BlockSize::B16X16));
        assert!(!fits(0, 0, BlockSize::B8X8) && fits(8, 0, BlockSize::B8X8));
        assert!(fits(0, 0, quarter) && fits(8, 0, quarter));
        assert!(!fits(0, 0, BlockSize::B64X64));
        // A flat square fits between others, whatever their sums are.
        let mut check = DetailCheck::new(&blocks, (0, 0), 1.0);
        check.start(
            |row, column| if row + column == 7 { 0.0 } else { (row + 9 * column) as f32 / 0.7 },
        );
        for row in 0..8 {
            let number = blocks.find(2 * row, 14 - 2 * row, BlockSize::B8X8).unwrap();
            assert!(check.fits(number, &blocks.nodes[number]));
        }
        // Without strictness, everything fits.
        assert!((0..blocks.nodes.len()).all(|number| {
            DetailCheck::new(&blocks, (0, 0), 0.0).fits(number, &blocks.nodes[number])
        }));
    }
}
