//! The cross-component sample offset: changes samples of all planes by what luma looks like at
//! the same place.

use super::Context;
use crate::grid::{Band, Grid};
use crate::header::SampleOffsets;
use crate::simd::{dispatch, Shorts, Simd, LANES};
use std::ops::Range;

/// Where the two neighbors are, as a row and a column. The other one is on the opposite side.
pub(crate) const NEIGHBORS: [(isize, isize); 7] =
    [(-1, 0), (0, -1), (-1, -1), (-1, 1), (-1, -2), (1, -2), (0, 2)];

/// How many samples are changed at once.
const PART: usize = 64;

/// The luma samples at some places, and their neighbors on both sides.
type Lines = [[u16; PART]; 3];

/// What to add to samples, in a form that suits vectors.
struct Table {
    /// The offsets of all bands, one after the other. See `SampleOffsets::offsets`.
    offsets: Vec<i16>,
    band_shift: u32,
    band_only: bool,
    darker_only: bool,
    threshold: i16,
    /// The largest sample.
    max: i16,
}

impl Table {
    fn new(offsets: &SampleOffsets, bit_depth: u8) -> Self {
        Table {
            offsets: offsets
                .offsets
                .as_flattened()
                .as_flattened()
                .iter()
                .map(|&o| o.into())
                .collect(),
            band_shift: u32::from(bit_depth) - offsets.bands_log2,
            band_only: offsets.band_only,
            darker_only: offsets.darker_only,
            threshold: offsets.threshold as i16,
            max: (1 << bit_depth) - 1,
        }
    }
}

/// Changes some rows of luma samples, and the color samples at the same places. `luma` are the
/// samples before CDEF.
pub(crate) fn filter(
    context: &Context,
    luma: &Grid<u16>,
    planes: &mut [Band<u16>],
    rows: &Range<usize>,
) {
    let filters = &context.header.filters;
    let unit_log2 = filters.offset_unit_log2;
    // Usually, whole units change or do not.
    let has_exceptions =
        context.header.quantization.lossless.contains(&true) || context.decoded.active.stride() > 0;
    let mut lines: Lines = [[0; PART]; 3];
    for (plane, output) in planes.iter_mut().enumerate() {
        let Some(offsets) = &filters.sample_offsets[plane] else { continue };
        let choices = &context.decoded.filters.offsets[plane];
        let (shift_x, shift_y) = context.shifts(plane);
        let table = Table::new(offsets, context.bit_depth);
        let (down, right) = NEIGHBORS[offsets.direction];
        for region in &context.regions {
            let rows = region.y.start.max(rows.start)..region.y.end.min(rows.end);
            for y in rows.step_by(1 << shift_y) {
                let row = |down: isize| {
                    let y = y.saturating_add_signed(down).clamp(region.y.start, region.y.end - 1);
                    luma.row(y, region.x.clone())
                };
                let sources = [(row(0), 0), (row(down), right), (row(-down), -right)];
                // The filter is on or off for squares of at least four samples.
                let is_changed = |x: usize| {
                    choices[(y >> unit_log2, x >> unit_log2)]
                        && !(has_exceptions
                            && (context.is_lossless(plane, y / 4, x / 4)
                                || !context.decoded.is_active(context.header, (y / 4, x / 4))))
                };
                let step = if has_exceptions { 4 } else { PART };
                for x in region.x.clone().step_by(step).filter(|&x| is_changed(x)) {
                    let width = step.min(region.x.end - x);
                    for (line, (source, right)) in lines.iter_mut().zip(sources) {
                        take(source, (x - region.x.start) as isize + right, shift_x, width, line);
                    }
                    let columns = x >> shift_x..(x + width) >> shift_x;
                    add_offsets(&table, &lines, output.row_mut(y >> shift_y, columns));
                }
            }
        }
    }
}

/// Takes samples from a row, or every second one. Those at its ends repeat.
#[inline]
fn take(row: &[u16], start: isize, shift: usize, width: usize, output: &mut [u16; PART]) {
    let inside = usize::try_from(start).ok().and_then(|start| row.get(start..start + width));
    match inside {
        Some(row) if shift == 0 => output[..width].copy_from_slice(row),
        Some(row) => {
            let pairs = row.chunks_exact(2);
            output.iter_mut().zip(pairs).for_each(|(output, pair)| *output = pair[0]);
        }
        None => {
            let last = row.len() as isize - 1;
            for (i, output) in output[..width >> shift].iter_mut().enumerate() {
                *output = row[(start + (i << shift) as isize).clamp(0, last) as usize];
            }
        }
    }
}

dispatch! {
    fn add_offsets(table: &Table, lines: &Lines, output: &mut [u16]) = add_offsets_with;
}

/// Whether neighbors are darker, about the same, or brighter: 0, 1 or 2.
#[inline(always)]
fn kind_of<S: Simd>(simd: S, table: &Table, luma: S::Shorts, neighbor: S::Shorts) -> S::Shorts {
    let threshold = simd.shorts(table.threshold);
    // Compared numbers have all bits set, so they are -1.
    let is_darker = (luma - threshold).is_above(neighbor);
    if table.darker_only {
        simd.shorts(1) + is_darker
    } else {
        simd.shorts(1) + is_darker - neighbor.is_above(luma + threshold)
    }
}

#[inline(always)]
fn add_offsets_with<S: Simd>(simd: S, table: &Table, lines: &Lines, output: &mut [u16]) {
    let three = simd.shorts(3);
    let count = output.len();
    for x in (0..count).step_by(LANES) {
        let luma = simd.load(&lines[0][x..]);
        let mut places = luma.shift_right(table.band_shift).multiply(three);
        if !table.band_only {
            places = places + kind_of(simd, table, luma, simd.load(&lines[1][x..]));
        }
        places = places.multiply(three);
        if !table.band_only {
            places = places + kind_of(simd, table, luma, simd.load(&lines[2][x..]));
        }
        let mut numbers = [0u16; LANES];
        places.store(&mut numbers);
        let mut offsets = [0i16; LANES];
        for i in 0..LANES {
            // Places behind the end of the output can be anything.
            offsets[i] = *table.offsets.get(usize::from(numbers[i])).unwrap_or(&0);
        }
        let mut samples = [0u16; LANES];
        let end = count.min(x + LANES);
        let output = &mut output[x..end];
        if let Ok(output) = <&mut [u16; LANES]>::try_from(&mut *output) {
            samples = *output;
        } else {
            samples[..output.len()].copy_from_slice(output);
        }
        let changed = simd.load(&samples) + simd.load(&offsets);
        let changed = changed.clamp(simd.shorts(0), simd.shorts(table.max));
        if output.len() == LANES {
            changed.store(output);
        } else {
            changed.store(&mut samples);
            output.copy_from_slice(&samples[..output.len()]);
        }
    }
}
