//! Chooses the cross-component sample offsets.

use super::FilterSearch;
use crate::filter::offset::{self, NEIGHBORS};
use crate::filter::Context;
use crate::grid::Grid;
use crate::header::{offset_unit_log2, FrameHeader, SampleOffsets};
use crate::tile::Decoded;

/// The number of thresholds, and that of the kinds of differences which they tell apart.
const THRESHOLDS: usize = 16;
const KINDS: usize = 2 * THRESHOLDS + 1;

/// The most bands of brightness together with differences, and without them.
const BANDS: usize = 8;
const ONLY_BANDS: usize = 64;

/// How many samples there are of some kind, and the sum of their errors.
type Sum = (f32, f32);

/// All thresholds from the smallest to the largest, with the number of the scale for the offsets.
fn thresholds() -> [(i32, usize); THRESHOLDS] {
    let mut thresholds = std::array::from_fn(|i| (SampleOffsets::THRESHOLDS[i / 4][i % 4], i / 4));
    thresholds.sort_unstable();
    thresholds
}

/// The best offsets for a plane so far.
struct Best {
    cost: f32,
    offsets: Option<SampleOffsets>,
}

impl FilterSearch<'_> {
    /// Finds offsets that bring the planes closer to the source, and changes them. `luma` are the
    /// samples before CDEF.
    pub(super) fn choose_offsets(
        &self,
        header: &mut FrameHeader,
        decoded: &mut Decoded,
        luma: &Grid<u16>,
        planes: &mut [Grid<u16>],
    ) {
        let unit_log2 = offset_unit_log2(self.sequence, header.superblock_size, &header.tiles);
        let (rows, columns) = (4 * header.size.rows, 4 * header.size.columns);
        let (unit_rows, unit_columns) =
            (rows.div_ceil(1 << unit_log2), columns.div_ceil(1 << unit_log2));
        let units = Grid::new(unit_rows, unit_columns, true);
        let all = planes.iter().enumerate().collect();
        let found = self.threads.in_parallel(all, |(plane, samples)| {
            let mut choices = units.clone();
            let mut best: Option<(f32, SampleOffsets, Grid<bool>)> = None;
            // The offsets can be better if they are only for the units that use them.
            const ROUNDS: usize = 2;
            for _ in 0..ROUNDS {
                let known = (unit_log2, &choices);
                let offsets = self.find_offsets(header, plane, luma, samples, known);
                let Some(offsets) = offsets else { break };
                let (used, gain) =
                    self.find_units(header, plane, luma, samples, unit_log2, &offsets);
                let cost = gain + bits_of(&offsets);
                if best.as_ref().map_or(cost < 0.0, |(least, ..)| cost < *least) {
                    best = Some((cost, offsets, used.clone()));
                }
                if used.values().eq(choices.values()) {
                    break;
                }
                choices = used;
            }
            best
        });
        for (plane, best) in found.into_iter().enumerate() {
            if let Some((_, offsets, choices)) = best {
                header.filters.offset_unit_log2 = unit_log2;
                header.filters.sample_offsets[plane] = Some(offsets);
                decoded.filters.offsets[plane] = choices;
            }
        }
        let context = Context::new(self.sequence, header, decoded);
        let mut bands: Vec<_> = planes.iter_mut().map(Grid::band).collect();
        offset::filter(&context, luma, &mut bands, &(0..4 * header.size.rows));
    }

    /// Calls a function for every second row of a plane: with the errors, and the luma samples at the
    /// same places and those next to them in one direction. That many rows are enough to choose.
    fn for_each_row(
        &self,
        header: &FrameHeader,
        plane: usize,
        luma: &Grid<u16>,
        samples: &Grid<u16>,
        direction: usize,
        mut handle: impl FnMut(usize, &[i16], [&[i16]; 3]),
    ) {
        let (shift_x, shift_y) =
            if plane > 0 { self.sequence.info.layout.shifts() } else { (0, 0) };
        let (rows, columns) = (4 * header.size.rows, 4 * header.size.columns);
        let width = columns >> shift_x;
        let (down, right) = NEIGHBORS[direction];
        let mut errors = vec![0; width];
        let mut values = [vec![0; width], vec![0; width], vec![0; width]];
        for y in (0..rows >> shift_y).map(|y| y ^ (y >> 1 & 1)).step_by(2) {
            let pairs = self.source[plane].row(y, 0..width).iter().zip(samples.row(y, 0..width));
            for (error, (&source, &sample)) in errors.iter_mut().zip(pairs) {
                *error = source as i16 - sample as i16;
            }
            let steps = [(0, 0), (down, right), (-down, -right)];
            for (values, (down, right)) in values.iter_mut().zip(steps) {
                let y = (y << shift_y).saturating_add_signed(down).min(rows - 1);
                let row = luma.row(y, 0..columns);
                for (x, value) in values.iter_mut().enumerate() {
                    let x = (x << shift_x).saturating_add_signed(right).min(columns - 1);
                    *value = row[x] as i16;
                }
            }
            handle(y << shift_y, &errors, values.each_ref().map(Vec::as_slice));
        }
    }

    /// Finds the offsets that are best for all units in `choices`.
    fn find_offsets(
        &self,
        header: &FrameHeader,
        plane: usize,
        luma: &Grid<u16>,
        samples: &Grid<u16>,
        (unit_log2, choices): (usize, &Grid<bool>),
    ) -> Option<SampleOffsets> {
        let shift_x = if plane > 0 { self.sequence.info.layout.shifts().0 } else { 0 };
        let bit_depth = u32::from(self.sequence.info.bit_depth);
        let thresholds = thresholds();
        // The kind of each difference, starting with the lowest one
        const REACH: i32 = 257;
        let kinds: Vec<u8> = (-REACH..=REACH)
            .map(|difference| {
                let count = thresholds.iter().filter(|t| difference.abs() > t.0).count() as i32;
                (THRESHOLDS as i32 + count * difference.signum()) as u8
            })
            .collect();
        let kind = |difference: i16| {
            usize::from(kinds[(i32::from(difference).clamp(-REACH, REACH) + REACH) as usize])
        };
        let weight = 2.0 * self.weights[plane];
        let mut best = Best { cost: 0.0, offsets: None };
        for direction in 0..NEIGHBORS.len() {
            let mut sums = vec![(0.0, 0.0); BANDS * KINDS * KINDS];
            let mut only_bands = [(0.0, 0.0); ONLY_BANDS];
            let handle = |y: usize, errors: &[i16], [middle, first, second]: [&[i16]; 3]| {
                let samples = errors.iter().zip(middle).zip(first.iter().zip(second));
                for (x, ((&error, &middle), (&first, &second))) in samples.enumerate() {
                    if !choices[(y >> unit_log2, x << shift_x >> unit_log2)] {
                        continue;
                    }
                    let band = (middle >> (bit_depth - 3)) as usize;
                    let (first, second) = (kind(first - middle), kind(second - middle));
                    let weight = self.visibility_at(plane, (x << shift_x, y));
                    let sum: &mut Sum = &mut sums[(band * KINDS + first) * KINDS + second];
                    sum.0 += weight;
                    sum.1 += weight * f32::from(error);
                    if direction == 0 {
                        let sum: &mut Sum = &mut only_bands[(middle >> (bit_depth - 6)) as usize];
                        sum.0 += weight;
                        sum.1 += weight * f32::from(error);
                    }
                }
            };
            self.for_each_row(header, plane, luma, samples, direction, handle);
            if direction == 0 {
                best.compare_bands(&only_bands, weight);
            }
            best.compare_thresholds(&sums, &thresholds, direction, weight);
        }
        best.offsets
    }

    /// Finds the units in which offsets help, and how much the cost of all units changes.
    fn find_units(
        &self,
        header: &FrameHeader,
        plane: usize,
        luma: &Grid<u16>,
        samples: &Grid<u16>,
        unit_log2: usize,
        offsets: &SampleOffsets,
    ) -> (Grid<bool>, f32) {
        let shift_x = if plane > 0 { self.sequence.info.layout.shifts().0 } else { 0 };
        let band_shift = u32::from(self.sequence.info.bit_depth) - offsets.bands_log2;
        let (rows, columns) = (4 * header.size.rows, 4 * header.size.columns);
        let unit_columns = columns.div_ceil(1 << unit_log2);
        let mut gains = vec![0.0; rows.div_ceil(1 << unit_log2) * unit_columns];
        let handle = |y: usize, errors: &[i16], [middle, first, second]: [&[i16]; 3]| {
            let row = &mut gains[(y >> unit_log2) * unit_columns..][..unit_columns];
            let samples = errors.iter().zip(middle).zip(first.iter().zip(second));
            for (x, ((&error, &middle), (&first, &second))) in samples.enumerate() {
                let differences = [first, second].map(|other| i32::from(other - middle));
                let offset =
                    i32::from(offsets.offset((middle >> band_shift) as usize, differences));
                let gain = &mut row[x << shift_x >> unit_log2];
                let weight = self.visibility_at(plane, (x << shift_x, y));
                *gain += weight * (offset * (offset - 2 * i32::from(error))) as f32;
            }
        };
        self.for_each_row(header, plane, luma, samples, offsets.direction, handle);
        let weight = 2.0 * self.weights[plane];
        // It takes about a bit to say whether a unit has them.
        let total = gains.iter().map(|gain| (gain * weight).min(0.0) + 1.0).sum();
        let choices = gains.iter().map(|&gain| gain < 0.0).collect();
        (Grid::from_data(unit_columns, choices), total)
    }
}

impl Best {
    /// Tries all numbers of bands without differences.
    fn compare_bands(&mut self, sums: &[Sum; ONLY_BANDS], weight: f32) {
        for bands_log2 in 0..=6 {
            let merged: Vec<Sum> = sums.chunks(ONLY_BANDS >> bands_log2).map(add_up).collect();
            for scale in 0..4 {
                let (mut cost, mut offsets) = (1.0 + 2.0 + 3.0, Vec::new());
                for sum in &merged {
                    let (index, own) = best_offset(*sum, scale, weight);
                    cost += own;
                    offsets.push([[SampleOffsets::OFFSETS[index] * (scale as i8 + 1); 3]; 3]);
                }
                if cost < self.cost {
                    self.cost = cost;
                    self.offsets = Some(SampleOffsets {
                        band_only: true,
                        threshold: SampleOffsets::THRESHOLDS[scale][0],
                        direction: 0,
                        darker_only: false,
                        bands_log2,
                        offsets,
                        units_from: None,
                    });
                }
            }
        }
    }

    /// Tries all thresholds for a direction, with all numbers of bands.
    fn compare_thresholds(
        &mut self,
        sums: &[Sum],
        thresholds: &[(i32, usize); THRESHOLDS],
        direction: usize,
        weight: f32,
    ) {
        // The sums over all kinds that come before others
        let mut before = vec![(0.0, 0.0); BANDS * (KINDS + 1) * (KINDS + 1)];
        let at = |band: usize, first: usize, second: usize| {
            (band * (KINDS + 1) + first) * (KINDS + 1) + second
        };
        for band in 0..BANDS {
            for first in 0..KINDS {
                let mut row: Sum = (0.0, 0.0);
                for second in 0..KINDS {
                    let sum = sums[(band * KINDS + first) * KINDS + second];
                    row = (row.0 + sum.0, row.1 + sum.1);
                    let above = before[at(band, first, second + 1)];
                    before[at(band, first + 1, second + 1)] = (above.0 + row.0, above.1 + row.1);
                }
            }
        }
        for (i, &(threshold, scale)) in thresholds.iter().enumerate() {
            // Where the kinds of differences for this threshold start and end
            let (low, high) = (THRESHOLDS - i, THRESHOLDS + 1 + i);
            for darker_only in [false, true] {
                if darker_only && threshold == 0 {
                    continue;
                }
                let ends = [0, low, if darker_only { KINDS } else { high }, KINDS];
                let kinds = if darker_only { 2 } else { 3 };
                let mut all = [[[(0.0, 0.0); 3]; 3]; BANDS];
                for (band, all) in all.iter_mut().enumerate() {
                    for first in 0..kinds {
                        for second in 0..kinds {
                            let corner = |i: usize, j: usize| {
                                before[at(band, ends[first + i], ends[second + j])]
                            };
                            let (a, b, c, d) =
                                (corner(0, 0), corner(0, 1), corner(1, 0), corner(1, 1));
                            all[first][second] = (d.0 - b.0 - c.0 + a.0, d.1 - b.1 - c.1 + a.1);
                        }
                    }
                }
                for bands_log2 in 0..=3 {
                    let step = BANDS >> bands_log2;
                    let mut cost = 1.0 + 2.0 + 2.0 + 3.0 + 1.0 + 2.0;
                    let mut offsets = vec![[[0; 3]; 3]; 1 << bands_log2];
                    for (offsets, all) in offsets.iter_mut().zip(all.chunks(step)) {
                        for first in 0..kinds {
                            for second in 0..kinds {
                                let sum = all.iter().fold((0.0, 0.0), |sum: Sum, all| {
                                    let next = all[first][second];
                                    (sum.0 + next.0, sum.1 + next.1)
                                });
                                let (index, own) = best_offset(sum, scale, weight);
                                cost += own;
                                offsets[first][second] =
                                    SampleOffsets::OFFSETS[index] * (scale as i8 + 1);
                            }
                        }
                    }
                    if cost < self.cost {
                        self.cost = cost;
                        self.offsets = Some(SampleOffsets {
                            band_only: false,
                            threshold,
                            direction,
                            darker_only,
                            bands_log2,
                            offsets,
                            units_from: None,
                        });
                    }
                }
            }
        }
    }
}

fn add_up(sums: &[Sum]) -> Sum {
    sums.iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
}

/// Finds the best offset for some samples: its number, and what the cost changes by.
fn best_offset((count, errors): Sum, scale: usize, weight: f32) -> (usize, f32) {
    let cost = |index: usize| {
        let offset = f32::from(SampleOffsets::OFFSETS[index]) * (scale + 1) as f32;
        let change = offset * (offset * count - 2.0 * errors);
        change * weight + (index + 1).min(7) as f32
    };
    let costs = (0..SampleOffsets::OFFSETS.len()).map(|index| (index, cost(index)));
    costs.min_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or_default()
}

/// About how many bits the offsets take in the header.
fn bits_of(offsets: &SampleOffsets) -> f32 {
    let scale = SampleOffsets::THRESHOLDS.iter().position(|t| t.contains(&offsets.threshold));
    let scale = scale.unwrap_or(0) as i8 + 1;
    let bits = |&offset: &i8| {
        let index = SampleOffsets::OFFSETS.iter().position(|&known| known * scale == offset);
        (index.unwrap_or(7) + 1).min(7)
    };
    let kinds = offsets.kinds();
    let used = offsets.offsets.iter().flat_map(|band| band[..kinds].iter());
    let sum: usize = used.flat_map(|row| &row[..kinds]).map(bits).sum();
    sum as f32 + if offsets.band_only { 6.0 } else { 11.0 }
}
