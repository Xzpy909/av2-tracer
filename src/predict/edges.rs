//! The samples around a block that predict it.

use crate::grid::Grid;

/// The place of the first sample next to the block. There is room for some before it.
pub(super) const ORIGIN: usize = 16;

/// The samples next to a block and after its corner, and room to continue after the end.
pub(super) const LENGTH: usize = ORIGIN + 3 * 64 + 16;

/// The samples along one edge of a block, from before the corner to the end. Index 0 is the
/// sample next to the first one of the block, and -1 is the corner.
#[derive(Clone)]
pub(super) struct Edge(pub [u16; LENGTH]);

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

    /// Copies samples from another edge, up to `length` after the corner.
    #[inline]
    pub fn copy_from(&mut self, other: &Edge, length: usize) {
        self.0[..ORIGIN].copy_from_slice(&other.0[..ORIGIN]);
        self.0[ORIGIN..][..length].copy_from_slice(&other.0[ORIGIN..][..length]);
    }

    /// Repeats the first and the last sample, because filters need more of them: one before the
    /// first one, and after the last one enough for a row that starts there.
    #[inline]
    pub fn extend(&mut self, first: isize, last: isize, length: usize) {
        self.set(first - 1, self.get(first));
        let end = (ORIGIN as isize + last) as usize;
        let value = self.0[end];
        self.0[end + 1..][..length + 3].fill(value);
    }

    /// Smooths the first samples after the corner. `count` includes the corner.
    pub fn smooth(&mut self, count: usize, strength: usize) {
        // From the outside to the middle. They are symmetrical.
        const KERNELS: [[u16; 3]; 3] = [[0, 4, 8], [0, 5, 6], [2, 4, 4]];
        let Some(kernel) = strength.checked_sub(1).map(|i| KERNELS[i]) else { return };
        // The first and the last sample continue.
        let mut old = [0; LENGTH];
        old[2..2 + count].copy_from_slice(&self.0[ORIGIN - 1..][..count]);
        (old[0], old[1]) = (old[2], old[2]);
        (old[2 + count], old[3 + count]) = (old[1 + count], old[1 + count]);
        let output = &mut self.0[ORIGIN..][..count - 1];
        for (sample, old) in output.iter_mut().zip(old[1..].windows(5)) {
            let sum = kernel[0] * (old[0] + old[4]) + kernel[1] * (old[1] + old[3]);
            *sample = (sum + kernel[2] * old[2] + 8) >> 4;
        }
    }
}

/// Where the samples of the edges come from.
#[derive(Clone, Copy, Debug, Default)]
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

impl Default for Edges {
    fn default() -> Self {
        Edges { above: Edge([0; LENGTH]), left: Edge([0; LENGTH]) }
    }
}

impl Edges {
    /// Collects the samples. Each edge has `length` of them.
    pub fn collect(&mut self, plane: &Grid<u16>, around: &Around, length: usize, bit_depth: u8) {
        let &Around { x, y, width, height, has_above, has_left, line, line_above, .. } = around;
        let middle = 1u16 << (bit_depth - 1);
        let Edges { above, left } = self;
        above.0[..ORIGIN].fill(middle - 1);
        left.0[..ORIGIN].fill(middle + 1);
        let end = ORIGIN + length;
        if has_above {
            let row = y - 1 - line_above;
            let last = (x + width + around.top_right).min(around.plane_size.0) - 1;
            let count = length.min(last + 1 - x);
            above.0[ORIGIN..][..count].copy_from_slice(plane.row(row, x..x + count));
            above.0[ORIGIN + count..end].fill(plane[(row, last)]);
        } else {
            let value = if has_left { plane[(y, x - 1 - line)] } else { middle - 1 };
            above.0[ORIGIN..end].fill(value);
        }
        if has_left {
            let last = (y + height + around.bottom_left).min(around.plane_size.1) - 1;
            let count = length.min(last + 1 - y);
            let column = x - 1 - line;
            let samples = plane.tail(y, column).iter().step_by(plane.stride());
            left.0[ORIGIN..][..count].iter_mut().zip(samples).for_each(|(to, &from)| *to = from);
            left.0[ORIGIN + count..end].fill(plane[(last, column)]);
        } else {
            let value = if has_above { plane[(y - 1 - line_above, x)] } else { middle + 1 };
            left.0[ORIGIN..end].fill(value);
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
    }

    /// The corner after smoothing.
    pub fn smooth_corner(&self) -> u16 {
        let around = [self.left.get(0), self.above.corner(), self.above.get(0)];
        let [left, corner, above] = around.map(u32::from);
        ((left * 5 + corner * 6 + above * 5 + 8) >> 4) as u16
    }
}
