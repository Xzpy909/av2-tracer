//! Reads which filters to use for each part of the frame, or writes it.

use super::{Block, Coder, Tile, Tree};
use crate::bits::{distance_to, undo_distance};
use crate::grid::Grid;
use crate::header::{
    coefficient_count, filter_shape, has_coefficient, FrameHeader, RestorationKind, SequenceHeader,
    Slot, WienerFilter, WIENER_RANGES,
};

/// CDEF works with squares of this size, in units of four samples.
const CDEF_UNITS: usize = 16;

/// What loop restoration does with a unit.
#[derive(Clone, Copy, Debug)]
pub(crate) enum UnitFilter {
    None,
    Classified,
    /// The filter is for frames that do not have their own ones.
    Wiener(WienerFilter),
}

/// What the tiles say about filters.
pub(crate) struct FilterChoices {
    /// The number of the CDEF strength for each square of 64x64 luma samples.
    pub cdef: Grid<Option<u8>>,
    /// Whether to use the guided detail filter for each of its units.
    pub guided: Grid<bool>,
    /// Whether to use sample offsets for each unit, by plane.
    pub offsets: [Grid<bool>; 3],
    /// The filters of all restoration units, by plane.
    pub restoration: [Grid<UnitFilter>; 3],
}

impl FilterChoices {
    /// No choices at all, for frames without filters.
    pub fn none() -> Self {
        FilterChoices {
            cdef: Grid::default(),
            guided: Grid::default(),
            offsets: Default::default(),
            restoration: std::array::from_fn(|_| Grid::new(0, 0, UnitFilter::None)),
        }
    }

    pub fn new(sequence: &SequenceHeader, header: &FrameHeader, references: &[Slot]) -> Self {
        let filters = &header.filters;
        let (width, height) = (4 * header.size.columns, 4 * header.size.rows);
        let offset_size = 1 << filters.offset_unit_log2;
        FilterChoices {
            cdef: match filters.cdef {
                // Superblocks can reach over the end of the frame.
                Some(_) => Grid::new(height.div_ceil(64) + 1, width.div_ceil(64) + 1, None),
                None => Grid::default(),
            },
            guided: match filters.guided {
                Some(guided) => {
                    let size = guided.unit_size;
                    Grid::new(height.div_ceil(size), width.div_ceil(size), !guided.has_choice)
                }
                None => Grid::default(),
            },
            offsets: std::array::from_fn(|plane| {
                let Some(offsets) = &filters.sample_offsets[plane] else { return Grid::default() };
                let known = offsets.units_from.and_then(|index| references.get(index));
                let known = known.map(|slot| &slot.frame.offset_units[plane]);
                let (rows, columns) = (height.div_ceil(offset_size), width.div_ceil(offset_size));
                match known {
                    Some(known) if known.has_size(rows, columns) => known.clone(),
                    _ => Grid::new(rows, columns, false),
                }
            }),
            restoration: std::array::from_fn(|plane| match &filters.restoration[plane] {
                Some(restoration) => {
                    let (x, y) = if plane > 0 { sequence.info.layout.shifts() } else { (0, 0) };
                    let size = restoration.unit_size;
                    let (rows, columns) =
                        ((height >> y).div_ceil(size), (width >> x).div_ceil(size));
                    Grid::new(rows, columns, UnitFilter::None)
                }
                None => Grid::new(0, 0, UnitFilter::None),
            }),
        }
    }
}

impl FilterChoices {
    /// Takes over the choices of a tile that was read on its own. All others are still as at the
    /// start there.
    pub fn add(&mut self, tile: &FilterChoices) {
        for (choice, &other) in self.cdef.values_mut().zip(tile.cdef.values()) {
            *choice = choice.or(other);
        }
        for (choice, &other) in self.guided.values_mut().zip(tile.guided.values()) {
            *choice |= other;
        }
        for (choices, others) in self.offsets.iter_mut().zip(&tile.offsets) {
            choices.values_mut().zip(others.values()).for_each(|(choice, &other)| *choice |= other);
        }
        for (filters, others) in self.restoration.iter_mut().zip(&tile.restoration) {
            for (filter, &other) in filters.values_mut().zip(others.values()) {
                if !matches!(other, UnitFilter::None) {
                    *filter = other;
                }
            }
        }
    }
}

/// How many restoration units there are for some length. The last one can be larger.
pub(crate) fn count_units(length: usize, unit_size: usize) -> usize {
    ((length + unit_size / 2) / unit_size).max(1)
}

/// The last few filters for loop restoration, which the next ones start from.
#[derive(Clone)]
pub(crate) struct FilterBank {
    is_chroma: bool,
    filters: [WienerFilter; 4],
    count: usize,
    last: usize,
}

/// How a filter is written.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FilterCode {
    /// Whether it is the same as the earlier one.
    pub is_merged: bool,
    /// Which of the earlier filters it starts from, counted back from the last one.
    back: usize,
    /// How many coefficients there are, see `has_coefficient`.
    length: usize,
    /// Whether luma samples on opposite sides have the same coefficient in chroma filters.
    is_symmetric: bool,
    /// About how many bits this takes.
    pub bits: f32,
}

impl FilterBank {
    pub fn new(is_chroma: bool) -> Self {
        let ranges = &WIENER_RANGES[usize::from(is_chroma)];
        let middle = std::array::from_fn(|i| ranges[i].0 + (1 << ranges[i].1 >> 1) as i8);
        FilterBank { is_chroma, filters: [middle; 4], count: 0, last: 0 }
    }

    /// One of the earlier filters, counted back from the last one.
    fn filter(&self, back: usize) -> WienerFilter {
        self.filters[(self.last + 4 - back) % 4]
    }

    /// Remembers the filter of a unit. `is_merged` means that it is one of the earlier ones.
    pub fn add(&mut self, filter: WienerFilter, is_merged: bool) {
        if is_merged {
            self.count = self.count.max(1);
            return;
        }
        if self.count < 4 {
            self.last = self.count;
            self.count += 1;
        } else {
            self.last = (self.last + 1) % 4;
        }
        self.filters[self.last] = filter;
    }

    /// The filters that can be used again.
    pub fn earlier(&self) -> impl Iterator<Item = WienerFilter> + '_ {
        (0..self.count.max(1)).map(|back| self.filter(back))
    }

    /// The bits for the choice of an earlier filter, and for whether to use it as it is.
    pub fn bits_for_earlier(&self, back: usize) -> f32 {
        (1 + back + usize::from(back + 1 < self.count)) as f32
    }

    /// Finds the shortest way to write a filter.
    pub fn code_for(&self, filter: &WienerFilter) -> FilterCode {
        let is_chroma = self.is_chroma;
        let count = coefficient_count(is_chroma);
        let (length, is_symmetric) = filter_shape(filter, is_chroma);
        let code_from = |(back, earlier): (usize, WienerFilter)| {
            let is_merged = earlier[..count] == filter[..count];
            let mut bits = self.bits_for_earlier(back);
            if !is_merged {
                bits += length as f32 + 1.0;
                let coefficients = (0..count).filter(|&i| has_coefficient(is_chroma, length, i));
                for i in coefficients.filter(|i| !is_symmetric || *i < 6 || i % 2 == 0) {
                    bits += bits_of_coefficient(is_chroma, i, filter[i], earlier[i]);
                }
            }
            FilterCode { is_merged, back, length, is_symmetric, bits }
        };
        let codes = self.earlier().enumerate().map(code_from);
        codes.min_by(|a, b| a.bits.total_cmp(&b.bits)).unwrap_or_default()
    }
}

impl<S: Coder> Tile<'_, S> {
    /// Reads what comes with the first block of a unit.
    pub(super) fn read_filter_choices(&mut self, block: &Block) {
        self.read_guided_choice(block);
        self.read_cdef_choice(block);
        self.read_offset_choices(block);
    }

    /// Like `read_filter_choices`, for blocks that are just copies of a reference.
    pub(super) fn read_copy_choices(&mut self, block: &Block) {
        self.read_guided_choice(block);
        self.read_offset_choices(block);
    }

    fn read_guided_choice(&mut self, block: &Block) {
        let Some(guided) = self.header.filters.guided.filter(|guided| guided.has_choice) else {
            return;
        };
        let units = guided.unit_size / 4;
        if block.row % units == 0 && block.column % units == 0 {
            let unit = (block.row / units, block.column / units);
            let known = self.symbols.chosen_filters().is_some_and(|known| known.guided[unit]);
            self.output.filters.guided[unit] =
                self.symbols.code_flag(&mut self.cdfs.filters.use_gdf, known);
        }
    }

    fn read_cdef_choice(&mut self, block: &Block) {
        let Some(cdef) = &self.header.filters.cdef else { return };
        if block.info.skip && !cdef.filters_skipped {
            return;
        }
        let (row, column) = (block.row / CDEF_UNITS, block.column / CDEF_UNITS);
        if self.output.filters.cdef[(row, column)].is_some() {
            return;
        }
        let choices = &self.output.filters.cdef;
        let mut choice = 0;
        if cdef.strengths.len() > 1 {
            let superblock_rows = self.header.superblock_size / 4 / CDEF_UNITS;
            let left =
                (column > self.columns.start / CDEF_UNITS).then(|| choices[(row, column - 1)]);
            let above = (row % superblock_rows != 0).then(|| choices[(row - 1, column)]);
            let is_first = |choice: Option<Option<u8>>| choice.map(|choice| choice == Some(0));
            let context = match (is_first(left), is_first(above)) {
                (Some(true), Some(true)) => 3,
                (Some(true), None) | (None, Some(true)) => 2,
                (Some(true), _) | (_, Some(true)) => 1,
                _ => 0,
            };
            let cdfs = &mut self.cdfs.filters;
            let symbols = &mut self.symbols;
            let known = symbols.chosen_filters().and_then(|known| known.cdef[(row, column)]);
            let known = usize::from(known.unwrap_or(0));
            if !symbols.code_flag(&mut cdfs.cdef_index0[context], known == 0) {
                let known = known.saturating_sub(1);
                choice = 1 + match cdef.strengths.len() {
                    2 => 0,
                    3 => symbols.code(&mut cdfs.cdef_index_minus1_with3, known),
                    4 => symbols.code(&mut cdfs.cdef_index_minus1_with4, known),
                    5 => symbols.code(&mut cdfs.cdef_index_minus1_with5, known),
                    6 => symbols.code(&mut cdfs.cdef_index_minus1_with6, known),
                    7 => symbols.code(&mut cdfs.cdef_index_minus1_with7, known),
                    _ => symbols.code(&mut cdfs.cdef_index_minus1_with8, known),
                };
            }
        }
        let rows = row..row + block.size.rows().div_ceil(CDEF_UNITS);
        let columns = column..column + block.size.columns().div_ceil(CDEF_UNITS);
        self.output.filters.cdef.fill(rows, columns, Some(choice as u8));
    }

    fn read_offset_choices(&mut self, block: &Block) {
        let filters = &self.header.filters;
        if filters.sample_offsets.iter().all(Option::is_none) {
            return;
        }
        let units = 1 << (filters.offset_unit_log2 - 2);
        if block.row % units != 0 || block.column % units != 0 {
            return;
        }
        let (row, column) = (block.row / units, block.column / units);
        for plane in 0..3 {
            let offsets = filters.sample_offsets[plane].as_ref();
            if offsets.is_some_and(|offsets| offsets.units_from.is_none()) {
                let choices = &mut self.output.filters.offsets[plane];
                let has_left = block.column >= self.columns.start + units;
                let context = 2 * usize::from(has_left && choices[(row, column - 1)]);
                let cdf = &mut self.cdfs.filters.ccso_blk[plane][context];
                let known = self.symbols.chosen_filters();
                let known = known.is_some_and(|known| known.offsets[plane][(row, column)]);
                choices[(row, column)] = self.symbols.code_flag(cdf, known);
            }
        }
    }

    /// Reads the filters of all restoration units that start in a superblock.
    pub(super) fn read_restoration(&mut self, row: usize, column: usize, tree: Tree) {
        let planes = match tree {
            Tree::Shared => 0..3,
            Tree::Luma => 0..1,
            Tree::Chroma => 1..3,
        };
        for plane in planes {
            let Some(restoration) = &self.header.filters.restoration[plane] else { continue };
            let size = restoration.unit_size;
            let (shift_x, shift_y) = self.shifts(plane);
            // The units along one direction, counted from the start of the tile.
            let units = |start: usize, tile: &std::ops::Range<usize>, shift: usize| {
                let samples = |units: usize| (4 * units) >> shift;
                let end = start + self.header.superblock_size / 4;
                let count = count_units(samples(tile.len()), size);
                let offset = samples(tile.start) / size;
                let first = samples(start - tile.start).div_ceil(size);
                let last = samples(end - tile.start).div_ceil(size).min(count);
                offset + first..offset + last
            };
            let (rows, columns) =
                (units(row, &self.rows, shift_y), units(column, &self.columns, shift_x));
            for unit_row in rows {
                for unit_column in columns.clone() {
                    let unit = (unit_row, unit_column);
                    let known = self.symbols.chosen_filters();
                    let known =
                        known.map_or(UnitFilter::None, |known| known.restoration[plane][unit]);
                    let filter = self.read_unit_filter(plane, restoration.kind, known);
                    self.output.filters.restoration[plane][unit] = filter;
                }
            }
        }
    }

    fn read_unit_filter(
        &mut self,
        plane: usize,
        kind: RestorationKind,
        known: UnitFilter,
    ) -> UnitFilter {
        let cdfs = &mut self.cdfs.filters;
        let symbols = &mut self.symbols;
        let is_known_wiener = matches!(known, UnitFilter::Wiener(_));
        let is_wiener = match kind {
            RestorationKind::Classified => {
                let known = matches!(known, UnitFilter::Classified);
                let is_used = symbols.code_flag(&mut cdfs.use_pc_wiener, known);
                return if is_used { UnitFilter::Classified } else { UnitFilter::None };
            }
            RestorationKind::Wiener => symbols.code_flag(&mut cdfs.use_wiener_ns, is_known_wiener),
            RestorationKind::Switchable => {
                let [none, classified] = &mut cdfs.flex_restoration_type;
                if symbols.code_flag(&mut none[plane], matches!(known, UnitFilter::None)) {
                    false
                } else if symbols.code_flag(&mut classified[plane], !is_known_wiener) {
                    return UnitFilter::Classified;
                } else {
                    true
                }
            }
        };
        if !is_wiener {
            return UnitFilter::None;
        }
        let restoration = self.header.filters.restoration[plane].as_ref();
        if restoration.is_some_and(|restoration| restoration.frame_filters.is_some()) {
            return UnitFilter::Wiener([0; 18]);
        }
        let known = if let UnitFilter::Wiener(filter) = known { filter } else { [0; 18] };
        UnitFilter::Wiener(self.read_wiener_filter(plane, &known))
    }

    fn read_wiener_filter(&mut self, plane: usize, known: &WienerFilter) -> WienerFilter {
        let is_chroma = plane > 0;
        let bank = &mut self.filter_banks[plane];
        let cdfs = &mut self.cdfs.filters;
        let symbols = &mut self.symbols;
        let code = if S::IS_ENCODER { bank.code_for(known) } else { FilterCode::default() };
        let is_merged = symbols.code_bit(code.is_merged);
        let mut back = 0;
        while back + 1 < bank.count && !symbols.code_bit(back == code.back) {
            back += 1;
        }
        let mut filter = bank.filter(back);
        if is_merged {
            bank.add(filter, true);
            return filter;
        }

        let mut length = 0;
        while length < if is_chroma { 2 } else { 3 }
            && symbols
                .code_flag(&mut cdfs.wiener_ns_length[usize::from(is_chroma)], length < code.length)
        {
            length += 1;
        }
        let is_symmetric = is_chroma
            && length > 0
            && symbols.code_flag(&mut cdfs.wiener_ns_uv_sym, code.is_symmetric);
        let mut i = 0;
        while i < coefficient_count(is_chroma) {
            let (min, bits) = WIENER_RANGES[usize::from(is_chroma)][i];
            let min = i32::from(min);
            filter[i] = if has_coefficient(is_chroma, length, i) {
                let expected = i32::from(filter[i]) - min;
                let known = if S::IS_ENCODER {
                    distance_to(i32::from(known[i]) - min, 1 << bits, expected)
                } else {
                    0
                };
                let range = symbols.code(&mut cdfs.wiener_ns_base, distance_range(known, bits));
                let (start, width) = range_of_distances(range, bits);
                let distance = start + symbols.code_bits(width, (known - start) as u32) as i32;
                (min + undo_distance(distance, 1 << bits, expected)) as i8
            } else {
                0
            };
            if is_symmetric && i >= 6 {
                filter[i + 1] = filter[i];
                i += 1;
            }
            i += 1;
        }
        bank.add(filter, false);
        filter
    }
}

/// About how many bits it takes to write a coefficient of a filter that starts from another one.
pub(crate) fn bits_of_coefficient(is_chroma: bool, i: usize, value: i8, expected: i8) -> f32 {
    // What the choice of the range takes with the usual probabilities
    const RANGE_BITS: [f32; 4] = [1.0, 2.1, 2.6, 3.4];
    let (min, bits) = WIENER_RANGES[usize::from(is_chroma)][i];
    let [value, expected] = [value, expected].map(|value| i32::from(value) - i32::from(min));
    let range = distance_range(distance_to(value, 1 << bits, expected), bits);
    RANGE_BITS[range] + range_of_distances(range, bits).1 as f32
}

/// The smallest distance in one of the four ranges for coefficients with so many bits, and how many
/// bits it takes to choose one of them. Each range after the first one is twice as large.
fn range_of_distances(range: usize, bits: u32) -> (i32, u32) {
    let width = bits - 4 + (range as u32).max(1);
    (if range == 0 { 0 } else { 1 << width }, width)
}

/// The range that a distance is in.
fn distance_range(distance: i32, bits: u32) -> usize {
    (1..4).rev().find(|&range| distance >= range_of_distances(range, bits).0).unwrap_or(0)
}
