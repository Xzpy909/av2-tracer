//! The cross-component sample offset: changes samples of all planes by what luma looks like at
//! the same place.

use super::Context;
use crate::grid::Grid;

/// Where the two neighbors are, as a row and a column. The other one is on the opposite side.
const NEIGHBORS: [(isize, isize); 7] =
    [(-1, 0), (0, -1), (-1, -1), (-1, 1), (-1, -2), (1, -2), (0, 2)];

/// `luma` are the samples before CDEF.
pub(super) fn filter(context: &Context, luma: &Grid<u16>, planes: &mut [Grid<u16>]) {
    let filters = &context.header.filters;
    let unit_log2 = filters.offset_unit_log2;
    let max = (1 << context.bit_depth) - 1;
    for (plane, output) in planes.iter_mut().enumerate() {
        let Some(offsets) = &filters.sample_offsets[plane] else { continue };
        let choices = &context.decoded.filters.offsets[plane];
        let (shift_x, shift_y) = context.shifts(plane);
        let band_shift = u32::from(context.bit_depth) - offsets.bands_log2;
        let kind = |difference: i32| {
            if difference < -offsets.threshold {
                0
            } else if difference > offsets.threshold && !offsets.darker_only {
                2
            } else {
                1
            }
        };
        let (down, right) = NEIGHBORS[offsets.direction];
        for region in &context.regions {
            for y in region.y.clone().step_by(1 << shift_y) {
                let row = |down: isize| {
                    let y = y.saturating_add_signed(down).clamp(region.y.start, region.y.end - 1);
                    luma.row(y, region.x.clone())
                };
                let (middle, first, second) = (row(0), row(down), row(-down));
                // The filter is on or off for squares of at least four samples.
                for x in region.x.clone().step_by(4) {
                    if !choices[(y >> unit_log2, x >> unit_log2)]
                        || context.is_lossless(plane, y / 4, x / 4)
                        || !context.decoded.is_active(context.header, (y / 4, x / 4))
                    {
                        continue;
                    }
                    let samples = output.row_mut(y >> shift_y, x >> shift_x..(x + 4) >> shift_x);
                    for (i, sample) in samples.iter_mut().enumerate() {
                        let x = x + (i << shift_x) - region.x.start;
                        let value = i32::from(middle[x]);
                        let band = &offsets.offsets[(value >> band_shift) as usize];
                        let offset = if offsets.band_only {
                            band[0][0]
                        } else {
                            let last = middle.len() - 1;
                            let at = |right: isize| x.saturating_add_signed(right).min(last);
                            let first = i32::from(first[at(right)]);
                            let second = i32::from(second[at(-right)]);
                            band[kind(first - value)][kind(second - value)]
                        };
                        *sample = (i32::from(*sample) + i32::from(offset)).clamp(0, max) as u16;
                    }
                }
            }
        }
    }
}
