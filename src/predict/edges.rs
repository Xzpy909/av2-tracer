//! The samples around a block that predict it.

use crate::grid::Grid;

/// The place of the first sample next to the block. There is room for some before it.
const ORIGIN: usize = 8;

/// The samples along one edge of a block, from before the corner to the end. Index 0 is the
/// sample next to the first one of the block, and -1 is the corner.
#[derive(Clone)]
pub(super) struct Edge([u16; ORIGIN + 2 * 64 + 16]);

impl Edge {
    #[inline(always)]
    pub fn get(&self, index: isize) -> u16 {
        self.0[(ORIGIN as isize + index) as usize]
    }

    pub fn set(&mut self, index: isize, value: u16) {
        self.0[(ORIGIN as isize + index) as usize] = value;
    }

    pub fn corner(&self) -> u16 {
        self.0[ORIGIN - 1]
    }

    /// The samples from the one next to the block.
    #[inline]
    pub fn samples(&self) -> &[u16] {
        &self.0[ORIGIN..]
    }

    /// Some samples in a row, starting at an index.
    #[inline(always)]
    pub fn window<const N: usize>(&self, index: isize) -> [u16; N] {
        let start = (ORIGIN as isize + index) as usize;
        let mut window = [0; N];
        window.copy_from_slice(&self.0[start..start + N]);
        window
    }

    /// Smooths the first samples after the corner. `count` includes the corner.
    pub fn smooth(&mut self, count: usize, strength: usize) {
        const KERNELS: [[u32; 5]; 3] = [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];
        let Some(kernel) = strength.checked_sub(1).map(|i| KERNELS[i]) else { return };
        let old = self.0;
        let old = &old[ORIGIN - 1..][..count];
        for i in 1..count {
            let taps = kernel.iter().enumerate();
            let sum: u32 = taps
                .map(|(j, factor)| {
                    factor * u32::from(old[(i + j).saturating_sub(2).min(count - 1)])
                })
                .sum();
            self.0[ORIGIN - 1 + i] = ((sum + 8) >> 4) as u16;
        }
    }
}

/// Where the samples of the edges come from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Around {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    /// Whether there are samples above and to the left.
    pub has_above: bool,
    pub has_left: bool,
    /// How many samples there are after the corners at the top right and bottom left.
    pub top_right: usize,
    pub bottom_left: usize,
    /// The size of the plane, without what is only there to fill blocks.
    pub plane_size: (usize, usize),
    /// How many lines to skip next to the block, on the left and above.
    pub line: usize,
    pub line_above: usize,
}

pub(super) struct Edges {
    pub above: Edge,
    pub left: Edge,
}

impl Edges {
    /// Collects the samples. Each edge has `length` of them.
    pub fn new(plane: &Grid<u16>, around: &Around, length: usize, bit_depth: u8) -> Self {
        let &Around { x, y, width, height, has_above, has_left, line, line_above, .. } = around;
        let middle = 1u16 << (bit_depth - 1);
        let mut above = Edge([middle - 1; ORIGIN + 2 * 64 + 16]);
        let mut left = Edge([middle + 1; ORIGIN + 2 * 64 + 16]);
        let end = ORIGIN + length;
        if has_above {
            let row = y - 1 - line_above;
            let last = (x + width + around.top_right).min(around.plane_size.0) - 1;
            let count = length.min(last + 1 - x);
            above.0[ORIGIN..][..count].copy_from_slice(plane.row(row, x..x + count));
            above.0[ORIGIN + count..end].fill(plane[(row, last)]);
        } else if has_left {
            above.0[ORIGIN..end].fill(plane[(y, x - 1 - line)]);
        }
        if has_left {
            let last = (y + height + around.bottom_left).min(around.plane_size.1) - 1;
            let count = length.min(last + 1 - y);
            let column = x - 1 - line;
            let samples = plane.tail(y, column).iter().step_by(plane.stride());
            left.0[ORIGIN..][..count].iter_mut().zip(samples).for_each(|(to, &from)| *to = from);
            left.0[ORIGIN + count..end].fill(plane[(last, column)]);
        } else if has_above {
            left.0[ORIGIN..end].fill(plane[(y - 1 - line_above, x)]);
        }
        for i in 1..=1 + line {
            let (corner_above, corner_left) = match (has_above, has_left) {
                (true, true) => (
                    plane[(y - 1 - line_above, x - i)],
                    plane[(y - i.min(1 + line_above), x - 1 - line)],
                ),
                (true, false) => (plane[(y - 1 - line_above, x)], plane[(y - 1 - line_above, x)]),
                (false, true) => (plane[(y, x - 1 - line)], plane[(y, x - 1 - line)]),
                (false, false) => (middle, middle),
            };
            above.set(-(i as isize), corner_above);
            left.set(-(i as isize), corner_left);
        }
        Edges { above, left }
    }

    /// Smooths the corner.
    pub fn smooth_corner(&mut self) {
        let around = [self.left.get(0), self.above.corner(), self.above.get(0)];
        let [left, corner, above] = around.map(u32::from);
        let value = ((left * 5 + corner * 6 + above * 5 + 8) >> 4) as u16;
        self.above.set(-1, value);
        self.left.set(-1, value);
    }
}
