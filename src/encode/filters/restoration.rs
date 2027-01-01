//! Chooses the Wiener filters for loop restoration.
//!
//! The filters for luma are the same in the whole frame, with one for each class of blocks that look
//! alike. In the color planes, each unit has its own filter.

use super::FilterSearch;
use crate::filter::restoration::{self, parts_of_stripe, unit_of, Source, PART};
use crate::filter::stripe::Stripe;
use crate::filter::wiener::{Classifier, CHROMA_PLACES, LUMA_PLACES, PRECISION};
use crate::filter::{tiles, Area, Context};
use crate::grid::Grid;
use crate::header::{
    coefficient_count, filter_shape, has_coefficient, unit_fits, FrameFilters, FrameHeader,
    Restoration, RestorationKind, WienerFilter, FRAME_FILTER_COUNTS, WIENER_RANGES,
};
use crate::tile::{bits_of_coefficient, Decoded, FilterBank, FilterChoices, UnitFilter};
use std::ops::Range;

/// The number of coefficients for luma and for chroma.
const LUMA: usize = 16;
const CHROMA: usize = 18;

/// The most filters that a frame has for the classes of luma blocks.
const CLASSES: usize = 16;

/// The sizes of the units that can have their own settings, in luma samples. The first one always
/// fits into the tiles.
const UNIT_SIZES: [usize; 4] = [64, 128, 256, 512];

/// About how many bits it takes to say that a unit has no filter, or that it has one.
const UNIT_BITS: [f64; 2] = [1.8, 0.5];

/// How many samples are counted at once.
const BATCH: usize = 64;

/// What each of `N` coefficients changes in some samples, and the errors of these.
struct Samples<const N: usize> {
    changes: [[i16; BATCH]; N],
    errors: [i16; BATCH],
    count: usize,
    /// The sum of the weights of groups of four samples.
    weight: f32,
}

impl<const N: usize> Default for Samples<N> {
    fn default() -> Self {
        Samples { changes: [[0; BATCH]; N], errors: [0; BATCH], count: 0, weight: 0.0 }
    }
}

/// The sums that tell how close filters with `N` coefficients bring some samples to the source.
#[derive(Clone)]
struct Sums<const N: usize> {
    /// The products of what each two coefficients change. The first number is never above the
    /// second one.
    products: [[f64; N]; N],
    /// The products with the errors.
    targets: [f64; N],
    /// The squares of the errors.
    error: f64,
}

impl<const N: usize> Default for Sums<N> {
    fn default() -> Self {
        Sums { products: [[0.0; N]; N], targets: [0.0; N], error: 0.0 }
    }
}

impl<const N: usize> Sums<N> {
    /// Takes four samples of a row, and counts them as soon as there are enough others.
    #[inline(always)]
    fn add_later(&mut self, row: &Samples<N>, start: usize, weight: f32, waiting: &mut Samples<N>) {
        waiting.weight += weight;
        let count = waiting.count;
        let copy = |from: &[i16; BATCH], to: &mut [i16; BATCH]| {
            to[count..count + 4].copy_from_slice(&from[start..start + 4]);
        };
        row.changes.iter().zip(&mut waiting.changes).for_each(|(from, to)| copy(from, to));
        copy(&row.errors, &mut waiting.errors);
        waiting.count += 4;
        if waiting.count == BATCH {
            self.add_all(waiting);
        }
    }

    /// Counts the samples that wait for it.
    fn add_all(&mut self, waiting: &mut Samples<N>) {
        let Samples { changes, errors, count, weight } = waiting;
        changes.iter_mut().for_each(|changes| changes[*count..].fill(0));
        errors[*count..].fill(0);
        // Samples next to each other have similar weights.
        let factor = f64::from(*weight) / (*count / 4).max(1) as f64;
        (*count, *weight) = (0, 0.0);
        for i in 0..N {
            for j in i..N {
                self.products[i][j] += factor * f64::from(dot(&changes[i], &changes[j]));
            }
            self.targets[i] += factor * f64::from(dot(&changes[i], errors));
        }
        self.error += factor * f64::from(dot(errors, errors));
    }

    fn add(&mut self, other: &Self) {
        let others = other.products.as_flattened().iter().chain(&other.targets);
        let own = self.products.as_flattened_mut().iter_mut().chain(&mut self.targets);
        own.zip(others).for_each(|(own, other)| *own += other);
        self.error += other.error;
    }

    /// The squared error that is left with a filter.
    fn error_with(&self, filter: &WienerFilter) -> f64 {
        let values: [f64; N] = std::array::from_fn(|i| f64::from(filter[i]) / ONE);
        let mut error = self.error;
        for i in 0..N {
            let others: f64 = (i + 1..N).map(|j| self.products[i][j] * values[j]).sum();
            let own = self.products[i][i] * values[i];
            error += values[i] * (own + 2.0 * (others - self.targets[i]));
        }
        error
    }

    /// Finds good coefficients for some groups. The others are zero. It takes fewer bits if they are
    /// close to those of another filter.
    fn fit(&self, groups: &[Vec<usize>], expected: &WienerFilter, weight: f64) -> WienerFilter {
        let product = |i: usize, j: usize| self.products[i.min(j)][i.max(j)];
        let row = |first: &Vec<usize>| -> Vec<f64> {
            let sum = |second: &Vec<usize>| {
                first.iter().flat_map(|&i| second.iter().map(move |&j| product(i, j))).sum()
            };
            groups.iter().map(sum).collect()
        };
        let products: Vec<Vec<f64>> = groups.iter().map(row).collect();
        let target = |group: &Vec<usize>| group.iter().map(|&i| self.targets[i]).sum();
        let targets: Vec<f64> = groups.iter().map(target).collect();

        let is_chroma = N == CHROMA;
        let range = |group: &[usize]| {
            let (min, bits) = WIENER_RANGES[usize::from(is_chroma)][group[0]];
            (f64::from(min), f64::from(min) + f64::from((1 << bits) - 1))
        };
        let bits = |group: &[usize], value: f64| {
            let i = group[0];
            f64::from(bits_of_coefficient(is_chroma, i, value as i8, expected[i]))
        };
        let exact = solve(&products, &targets);
        let rounded = exact.iter().zip(groups).map(|(value, group)| {
            let (min, max) = range(group);
            (value * ONE).round().clamp(min, max)
        });
        let mut values: Vec<f64> = rounded.collect();

        // Rounding one coefficient makes other values better for the rest.
        const MAX_ROUNDS: usize = 8;
        for _ in 0..MAX_ROUNDS {
            let before = values.clone();
            for (i, group) in groups.iter().enumerate() {
                let sum: f64 = products[i].iter().zip(&values).map(|(a, b)| a * b).sum();
                let slope = sum / ONE - targets[i];
                let own = products[i][i].max(1.0);
                let lowest = values[i] - slope * ONE / own;
                let (min, max) = range(group);
                let cost = |value: f64| {
                    let change = (value - values[i]) / ONE;
                    change * (2.0 * slope + change * own) * weight + bits(group, value)
                };
                let choices = [lowest.floor(), lowest.ceil(), f64::from(expected[group[0]])];
                let costs = choices.map(|value| value.clamp(min, max)).map(|v| (v, cost(v)));
                let best = costs.into_iter().min_by(|a, b| a.1.total_cmp(&b.1));
                values[i] = best.map_or(values[i], |best| best.0);
            }
            if values == before {
                break;
            }
        }
        let mut filter = [0; 18];
        for (group, &value) in groups.iter().zip(&values) {
            group.iter().for_each(|&i| filter[i] = value as i8);
        }
        filter
    }

    /// Finds the filter with the lowest cost, which can be the same as one from before or start from
    /// it. `bits` tells how many bits a filter takes.
    fn best_filter(
        &self,
        earlier: impl Iterator<Item = WienerFilter>,
        weight: f64,
        bits: impl Fn(&WienerFilter) -> f32,
    ) -> (WienerFilter, f64) {
        let cost =
            |filter: &WienerFilter| self.error_with(filter) * weight + f64::from(bits(filter));
        let costs = earlier.map(|filter| (filter, cost(&filter)));
        let least = |a: (WienerFilter, f64), b: (WienerFilter, f64)| if b.1 < a.1 { b } else { a };
        let known = costs.fold(([0; 18], f64::INFINITY), least);
        let new = shapes(N == CHROMA).into_iter().map(|groups| {
            let filter = self.fit(&groups, &known.0, weight);
            (filter, cost(&filter))
        });
        new.fold(known, least)
    }
}

/// The value of a coefficient that stands for the number one.
const ONE: f64 = (1 << PRECISION) as f64;

/// The sum of the products of samples.
fn dot(a: &[i16; BATCH], b: &[i16; BATCH]) -> i32 {
    a.iter().zip(b).map(|(&a, &b)| i32::from(a) * i32::from(b)).sum()
}

/// The groups of coefficients that filters can have, see `has_coefficient`. In filters for chroma,
/// luma samples on opposite sides can have the same coefficient.
fn shapes(is_chroma: bool) -> Vec<Vec<Vec<usize>>> {
    let mut shapes = Vec::new();
    for length in 0..if is_chroma { 3 } else { 4 } {
        let used =
            (0..coefficient_count(is_chroma)).filter(|&i| has_coefficient(is_chroma, length, i));
        shapes.push(used.clone().map(|i| vec![i]).collect());
        if is_chroma && length > 0 {
            let pairs = used.filter(|&i| i < 6 || i % 2 == 0);
            shapes.push(pairs.map(|i| if i < 6 { vec![i] } else { vec![i, i + 1] }).collect());
        }
    }
    shapes
}

/// Solves linear equations whose matrix is symmetric.
fn solve(products: &[Vec<f64>], targets: &[f64]) -> Vec<f64> {
    let count = targets.len();
    // This makes sure that there is a solution.
    let extra = (0..count).map(|i| products[i][i]).sum::<f64>() / count as f64 * 1e-5 + 1.0;
    let mut lower = vec![vec![0.0; count]; count];
    let mut values = vec![0.0; count];
    for i in 0..count {
        for j in 0..=i {
            let known: f64 = (0..j).map(|k| lower[i][k] * lower[j][k]).sum();
            let rest = products[i][j] - known;
            lower[i][j] = if i == j { (rest + extra).max(0.1).sqrt() } else { rest / lower[j][j] };
        }
        let known: f64 = (0..i).map(|k| lower[i][k] * values[k]).sum();
        values[i] = (targets[i] - known) / lower[i][i];
    }
    for i in (0..count).rev() {
        let known: f64 = (i + 1..count).map(|k| lower[k][i] * values[k]).sum();
        values[i] = (values[i] - known) / lower[i][i];
    }
    values
}

/// Finds out what the coefficients for pairs of samples change in a row.
fn changes_from_pairs(
    source: &Stripe,
    places: &[(isize, isize)],
    place: (usize, usize),
    width: usize,
    changes: &mut [[i16; BATCH]],
) {
    let middle = source.row(place, (0, 0), width);
    for (&(down, right), changes) in places.iter().zip(changes) {
        let first = source.row(place, (down, right), width);
        let second = source.row(place, (-down, -right), width);
        let samples = first.iter().zip(second).zip(middle);
        for (change, ((&first, &second), &middle)) in changes.iter_mut().zip(samples) {
            *change = (first + second) as i16 - 2 * middle as i16;
        }
    }
}

/// Finds out what the coefficients for luma samples change in a row of a chroma plane.
fn changes_from_luma(
    luma: &Stripe,
    place: (usize, usize),
    width: usize,
    changes: &mut [[i16; BATCH]],
) {
    let middle = luma.row(place, (0, 0), width);
    let places = CHROMA_PLACES.iter().flat_map(|&(row, column)| [(row, column), (-row, -column)]);
    for (step, changes) in places.zip(changes) {
        let samples = luma.row(place, step, width).iter().zip(middle);
        for (change, (&sample, &middle)) in changes.iter_mut().zip(samples) {
            *change = sample as i16 - middle as i16;
        }
    }
}

/// A part of the frame that is filtered at once.
struct Part {
    area: Area,
    /// The number of its tile.
    tile: usize,
    /// For the two color planes.
    sums: [Sums<CHROMA>; 2],
}

impl FilterSearch<'_> {
    /// Finds the filters that bring the frame closest to the source, and runs them. After that, the
    /// corrections of the guided detail filter are added to luma.
    pub(super) fn choose_restoration(
        &self,
        header: &mut FrameHeader,
        decoded: &mut Decoded,
        deblocked: &[Grid<u16>],
        planes: &mut [Grid<u16>],
        corrections: Option<&Grid<i8>>,
    ) {
        let (classes, parts) = self.measure_all(header, decoded, deblocked, planes, corrections);
        let filters = self.choose_luma_filters(header.quantization.base_index, &classes);
        header.filters.restoration[0] = Some(Restoration {
            kind: RestorationKind::Wiener,
            unit_size: UNIT_SIZES[0],
            frame_filters: Some(filters),
        });
        let mut choices = std::array::from_fn(|_| Grid::new(0, 0, UnitFilter::None));
        if planes.len() > 1 {
            self.choose_chroma_filters(header, &parts, &mut choices);
        }
        decoded.filters.restoration = choices;
        decoded.filters.restoration[0] = self.units(header, 0).map(|_| UnitFilter::Wiener([0; 18]));

        // The other filter would see samples that are filtered already.
        let guided = header.filters.guided.take();
        let mut luma = planes[0].clone();
        let context = Context::new(self.sequence, header, decoded);
        restoration::filter(&context, deblocked, planes);
        header.filters.guided = guided;
        if let Some(corrections) = corrections {
            self.add_corrections(&mut luma, corrections);
            self.add_corrections(&mut planes[0], corrections);
        }
        decoded.filters.restoration[0] = self.choose_luma_units(header, &parts, &luma, planes);
    }

    /// Collects the sums for each class of luma blocks, and those for the color planes in all parts
    /// of the frame.
    fn measure_all(
        &self,
        header: &FrameHeader,
        decoded: &Decoded,
        deblocked: &[Grid<u16>],
        planes: &[Grid<u16>],
        corrections: Option<&Grid<i8>>,
    ) -> (Vec<Sums<LUMA>>, Vec<Part>) {
        let context = Context::new(self.sequence, header, decoded);
        let base_index = header.quantization.base_index;
        let classifier = Classifier::new(base_index, context.bit_depth);
        let map = FrameFilters::new(vec![[0; 18]; CLASSES], base_index).choices;
        let tiles = tiles(header);
        let measure = |region: &Area, rows: &Range<usize>| {
            let source = Source::new(
                &context,
                deblocked,
                planes,
                region,
                rows,
                planes.len() > 1,
                Source::default(),
            );
            let mut classes = Vec::new();
            classes.resize_with(CLASSES, <(Sums<LUMA>, Samples<LUMA>)>::default);
            let mut parts = Vec::new();
            for (tile, area) in parts_of_stripe(&tiles, region, rows) {
                let numbers = classifier.classify(&context, &source.luma, &area, &tiles[tile]);
                let mut row = Samples::default();
                for (i, y) in area.y.clone().enumerate() {
                    let place = (area.x.start, y);
                    let width = area.x.len();
                    changes_from_pairs(&source.luma, &LUMA_PLACES, place, width, &mut row.changes);
                    self.find_errors(0, &planes[0], y, &area.x, corrections, &mut row.errors);
                    for (j, &class) in numbers[i / 4][..width / 4].iter().enumerate() {
                        let class = usize::from(map[usize::from(class)]);
                        let (sums, waiting) = &mut classes[class];
                        let weight = self.visibility_at(0, (area.x.start + 4 * j, y));
                        sums.add_later(&row, 4 * j, weight, waiting);
                    }
                }
                let mut sums = [Sums::default(), Sums::default()];
                for (i, sums) in sums.iter_mut().enumerate().take(planes.len() - 1) {
                    let area = area.shifted(context.shifts(1));
                    self.measure_chroma(&source, &planes[i + 1], i + 1, &area, sums);
                }
                parts.push(Part { area, tile, sums });
            }
            let finish = |(mut sums, mut waiting): (Sums<LUMA>, Samples<LUMA>)| {
                sums.add_all(&mut waiting);
                sums
            };
            (classes.into_iter().map(finish).collect::<Vec<_>>(), parts)
        };
        let mut classes = vec![Sums::default(); CLASSES];
        let mut parts = Vec::new();
        for (stripe, more) in self.for_each_stripe(&context, measure) {
            classes.iter_mut().zip(&stripe).for_each(|(sums, stripe)| sums.add(stripe));
            parts.extend(more);
        }
        (classes, parts)
    }

    fn measure_chroma(
        &self,
        source: &Source,
        samples: &Grid<u16>,
        plane: usize,
        area: &Area,
        sums: &mut Sums<CHROMA>,
    ) {
        let luma = &source.luma_for_chroma;
        let (mut row, mut waiting) = (Samples::default(), Samples::default());
        let width = area.x.len();
        let (shift_x, shift_y) = self.sequence.info.layout.shifts();
        for y in area.y.clone() {
            let place = (area.x.start, y);
            let (own, others) = row.changes.split_at_mut(CHROMA_PLACES.len());
            changes_from_pairs(&source.chroma[plane - 1], &CHROMA_PLACES, place, width, own);
            changes_from_luma(luma, place, width, others);
            self.find_errors(plane, samples, y, &area.x, None, &mut row.errors);
            for start in (0..width).step_by(4) {
                let place = ((area.x.start + start) << shift_x, y << shift_y);
                let weight = self.visibility_at(plane, place);
                sums.add_later(&row, start, weight, &mut waiting);
            }
        }
        sums.add_all(&mut waiting);
    }

    /// The differences between the source and a row of samples with corrections.
    fn find_errors(
        &self,
        plane: usize,
        samples: &Grid<u16>,
        y: usize,
        columns: &Range<usize>,
        corrections: Option<&Grid<i8>>,
        errors: &mut [i16; BATCH],
    ) {
        let samples = samples.row(y, columns.clone());
        let source = self.source[plane].row(y, columns.clone());
        for ((error, &source), &sample) in errors.iter_mut().zip(source).zip(samples) {
            *error = source as i16 - sample as i16;
        }
        if let Some(corrections) = corrections {
            let corrections = corrections.row(y, columns.clone());
            for (error, &correction) in errors.iter_mut().zip(corrections) {
                *error -= i16::from(correction);
            }
        }
    }

    /// Finds the best number of filters for the classes of luma blocks, and their coefficients.
    fn choose_luma_filters(&self, base_index: usize, classes: &[Sums<LUMA>]) -> FrameFilters {
        let weight = f64::from(self.weights[0]);
        let map = |count: usize| FrameFilters::new(vec![[0; 18]; count], base_index);
        let finest = map(CLASSES).choices;
        let filters = FRAME_FILTER_COUNTS.map(|count| {
            // With fewer filters, several classes share one.
            let mut frame = map(count);
            let mut merged = vec![Sums::<LUMA>::default(); count];
            for (i, sums) in classes.iter().enumerate() {
                let kind = finest.iter().position(|&class| usize::from(class) == i);
                let class = kind.map_or(0, |kind| frame.choices[kind]);
                merged[usize::from(class)].add(sums);
            }
            let mut cost = 0.0;
            for (i, sums) in merged.iter().enumerate() {
                let known: Vec<WienerFilter> =
                    std::iter::once([0; 18]).chain(frame.filters[..i].iter().copied()).collect();
                let bits = |filter: &WienerFilter| bits_of_frame_filter(filter, &known);
                let (filter, own) = sums.best_filter(known.iter().copied(), weight, bits);
                frame.filters[i] = filter;
                cost += own;
            }
            (cost, frame)
        });
        let best = filters.into_iter().min_by(|a, b| a.0.total_cmp(&b.0));
        best.map_or_else(|| map(1), |best| best.1)
    }

    /// All restoration units of a plane.
    fn units(&self, header: &FrameHeader, plane: usize) -> Grid<UnitFilter> {
        let mut choices = FilterChoices::new(self.sequence, header, &[]);
        std::mem::replace(&mut choices.restoration[plane], Grid::new(0, 0, UnitFilter::None))
    }

    /// Finds out where the filters for luma help. In the other units, the samples stay as they are.
    fn choose_luma_units(
        &self,
        header: &mut FrameHeader,
        parts: &[Part],
        before: &Grid<u16>,
        planes: &mut [Grid<u16>],
    ) -> Grid<UnitFilter> {
        let weight = f64::from(self.weights[0]);
        let costs: Vec<[f64; 2]> = parts
            .iter()
            .map(|part| {
                [before, &planes[0]].map(|samples| {
                    let mut errors = [0; BATCH];
                    let error = |y| {
                        self.find_errors(0, samples, y, &part.area.x, None, &mut errors);
                        let squares = errors[..part.area.x.len()].chunks(8).enumerate();
                        let squares = squares.map(|(i, errors)| {
                            let sum: i32 =
                                errors.iter().map(|&e| i32::from(e) * i32::from(e)).sum();
                            let weight = self.visibility_at(0, (part.area.x.start + 8 * i, y));
                            f64::from(weight * sum as f32)
                        });
                        squares.sum::<f64>()
                    };
                    part.area.y.clone().map(error).sum::<f64>() * weight
                })
            })
            .collect();
        let tiles = tiles(header);
        let off: f64 = costs.iter().map(|costs| costs[0]).sum();
        let mut best = (off, None);
        let settings = header.filters.restoration[0].take();
        for unit_size in UNIT_SIZES.into_iter().filter(|&size| unit_fits(size, &header.tiles)) {
            let restoration =
                settings.clone().map(|settings| Restoration { unit_size, ..settings });
            header.filters.restoration[0] = restoration.clone();
            let mut units = self.units(header, 0);
            let mut sums = units.map(|_| UNIT_BITS);
            for (part, costs) in parts.iter().zip(&costs) {
                let unit = unit_of(&part.area, &tiles[part.tile], unit_size, (0, 0));
                let sum = &mut sums[unit];
                *sum = [sum[0] + costs[0], sum[1] + costs[1]];
            }
            units = sums.map(|costs| match costs[1] < costs[0] {
                true => UnitFilter::Wiener([0; 18]),
                false => UnitFilter::None,
            });
            let frame = restoration.as_ref().and_then(|settings| settings.frame_filters.as_ref());
            let bits = frame.map_or(0.0, |frame| bits_of_frame_filters(&frame.filters));
            let cost = sums.map(|costs| costs[0].min(costs[1]));
            let cost = cost.values().sum::<f64>() + bits;
            if cost < best.0 {
                best = (cost, Some((restoration, units)));
            }
        }
        let (restoration, units) = best.1.unwrap_or((None, Grid::new(0, 0, UnitFilter::None)));
        for part in parts {
            let is_on = restoration.as_ref().is_some_and(|settings| {
                let unit = unit_of(&part.area, &tiles[part.tile], settings.unit_size, (0, 0));
                matches!(units[unit], UnitFilter::Wiener(_))
            });
            if !is_on {
                for y in part.area.y.clone() {
                    let row = planes[0].row_mut(y, part.area.x.clone());
                    row.copy_from_slice(before.row(y, part.area.x.clone()));
                }
            }
        }
        header.filters.restoration[0] = restoration;
        units
    }

    /// Finds filters for all units of the color planes, and the best size of these. It is the same
    /// for both planes, but one of them can go without filters.
    fn choose_chroma_filters(
        &self,
        header: &mut FrameHeader,
        parts: &[Part],
        choices: &mut [Grid<UnitFilter>; 3],
    ) {
        let shifts = self.sequence.info.layout.shifts();
        let sizes = UNIT_SIZES.into_iter().filter(|&size| unit_fits(size, &header.tiles));
        let sizes = sizes.map(|size| size >> shifts.0.max(shifts.1));
        let sizes: Vec<usize> = sizes.filter(|size| PART >> shifts.1 <= *size).collect();
        let all = sizes.iter().flat_map(|&size| [(size, 1), (size, 2)]).collect();
        let found = self.threads.in_parallel(all, |(unit_size, plane)| {
            self.find_chroma_filters(header, parts, unit_size, plane)
        });
        let cost = |both: &[(f64, Option<_>)]| both[0].0 + both[1].0;
        let best = sizes.into_iter().zip(found.chunks(2));
        let best = best.min_by(|a, b| cost(a.1).total_cmp(&cost(b.1)));
        let Some((unit_size, both)) = best else { return };
        for (plane, (_, units)) in (1..).zip(both) {
            if let Some(units) = units {
                header.filters.restoration[plane] = Some(own_filters(unit_size));
                choices[plane] = units.clone();
            }
        }
    }

    /// Finds filters for all units of a plane, if these have a certain size. Gives the cost, and
    /// nothing else if the plane is better without filters.
    fn find_chroma_filters(
        &self,
        header: &FrameHeader,
        parts: &[Part],
        unit_size: usize,
        plane: usize,
    ) -> (f64, Option<Grid<UnitFilter>>) {
        let shifts = self.sequence.info.layout.shifts();
        let weight = f64::from(self.weights[plane]);
        let mut header = header.clone();
        header.filters.restoration[plane] = Some(own_filters(unit_size));
        let mut units = self.units(&header, plane);
        let mut sums = vec![Sums::<CHROMA>::default(); units.values().len()];
        let tiles = tiles(&header);
        for part in parts {
            let (row, column) = unit_of(&part.area, &tiles[part.tile], unit_size, shifts);
            sums[row * units.stride() + column].add(&part.sums[plane - 1]);
        }
        let mut bank = FilterBank::new(true);
        let (mut cost, mut without) = (0.0, 0.0);
        for (unit, sums) in units.values_mut().zip(&sums) {
            let bits = |filter: &WienerFilter| bank.code_for(filter).bits;
            let (filter, with) = sums.best_filter(bank.earlier(), weight, bits);
            let costs = [sums.error * weight + UNIT_BITS[0], with + UNIT_BITS[1]];
            if costs[1] < costs[0] {
                *unit = UnitFilter::Wiener(filter);
                bank.add(filter, bank.code_for(&filter).is_merged);
            }
            cost += costs[0].min(costs[1]);
            without += sums.error * weight;
        }
        if cost < without {
            (cost, Some(units))
        } else {
            (without, None)
        }
    }

    /// Adds what the guided detail filter changes.
    pub(super) fn add_corrections(&self, luma: &mut Grid<u16>, corrections: &Grid<i8>) {
        let max = (1 << self.sequence.info.bit_depth) - 1;
        let columns = 0..corrections.stride();
        for y in 0..corrections.values().len() / columns.len() {
            let samples = luma.row_mut(y, columns.clone()).iter_mut();
            for (sample, &correction) in samples.zip(corrections.row(y, columns.clone())) {
                *sample = (*sample as i16 + i16::from(correction)).clamp(0, max) as u16;
            }
        }
    }
}

/// The settings of a plane in which each unit has its own filter.
fn own_filters(unit_size: usize) -> Restoration {
    Restoration { kind: RestorationKind::Wiener, unit_size, frame_filters: None }
}

/// About how many bits it takes to say which filter another one starts from, and whether both are
/// the same.
const REFERENCE_BITS: f32 = 4.0;

/// About how many bits a filter for the whole frame takes, if it starts from the best of some
/// others.
fn bits_of_frame_filter(filter: &WienerFilter, known: &[WienerFilter]) -> f32 {
    let (length, _) = filter_shape(filter, false);
    let bits = known.iter().map(|known| {
        if known == filter {
            return 0.0;
        }
        let used = (0..LUMA).filter(|&i| has_coefficient(false, length, i));
        let bits = used.map(|i| bits_of_coefficient(false, i, filter[i], known[i]));
        length as f32 + 1.0 + bits.sum::<f32>()
    });
    REFERENCE_BITS + bits.fold(f32::INFINITY, f32::min)
}

fn bits_of_frame_filters(filters: &[WienerFilter]) -> f64 {
    let mut known = vec![[0; 18]];
    let mut bits = 0.0;
    for filter in filters {
        bits += f64::from(bits_of_frame_filter(filter, &known));
        known.push(*filter);
    }
    bits
}
