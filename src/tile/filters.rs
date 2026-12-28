//! Reads which filters to use for each part of the frame.

use super::{Block, Coder, Tile, Tree};
use crate::bits::undo_distance;
use crate::grid::Grid;
use crate::header::{
    coefficient_count, has_coefficient, FrameHeader, RestorationKind, SequenceHeader, Slot,
    WienerFilter, WIENER_RANGES,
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

/// How many restoration units there are for some length. The last one can be larger.
pub(crate) fn count_units(length: usize, unit_size: usize) -> usize {
    ((length + unit_size / 2) / unit_size).max(1)
}

/// The last few filters for loop restoration, which the next ones start from.
pub(super) struct FilterBank {
    filters: [WienerFilter; 4],
    count: usize,
    last: usize,
}

impl FilterBank {
    pub fn new(is_chroma: bool) -> Self {
        let ranges = &WIENER_RANGES[usize::from(is_chroma)];
        let middle = std::array::from_fn(|i| ranges[i].0 + (1 << ranges[i].1 >> 1) as i8);
        FilterBank { filters: [middle; 4], count: 0, last: 0 }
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
            self.output.filters.guided[(block.row / units, block.column / units)] =
                self.symbols.flag(&mut self.cdfs.filters.use_gdf);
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
            if !symbols.flag(&mut cdfs.cdef_index0[context]) {
                choice = 1 + match cdef.strengths.len() {
                    2 => 0,
                    3 => symbols.symbol(&mut cdfs.cdef_index_minus1_with3),
                    4 => symbols.symbol(&mut cdfs.cdef_index_minus1_with4),
                    5 => symbols.symbol(&mut cdfs.cdef_index_minus1_with5),
                    6 => symbols.symbol(&mut cdfs.cdef_index_minus1_with6),
                    7 => symbols.symbol(&mut cdfs.cdef_index_minus1_with7),
                    _ => symbols.symbol(&mut cdfs.cdef_index_minus1_with8),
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
                choices[(row, column)] =
                    self.symbols.flag(&mut self.cdfs.filters.ccso_blk[plane][context]);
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
                    let filter = self.read_unit_filter(plane, restoration.kind);
                    self.output.filters.restoration[plane][(unit_row, unit_column)] = filter;
                }
            }
        }
    }

    fn read_unit_filter(&mut self, plane: usize, kind: RestorationKind) -> UnitFilter {
        let cdfs = &mut self.cdfs.filters;
        let symbols = &mut self.symbols;
        let is_wiener = match kind {
            RestorationKind::Classified => {
                let is_used = symbols.flag(&mut cdfs.use_pc_wiener);
                return if is_used { UnitFilter::Classified } else { UnitFilter::None };
            }
            RestorationKind::Wiener => symbols.flag(&mut cdfs.use_wiener_ns),
            RestorationKind::Switchable => {
                let [none, classified] = &mut cdfs.flex_restoration_type;
                if symbols.flag(&mut none[plane]) {
                    false
                } else if symbols.flag(&mut classified[plane]) {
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
        UnitFilter::Wiener(self.read_wiener_filter(plane))
    }

    fn read_wiener_filter(&mut self, plane: usize) -> WienerFilter {
        let is_chroma = plane > 0;
        let bank = &mut self.filter_banks[plane];
        let cdfs = &mut self.cdfs.filters;
        let symbols = &mut self.symbols;
        let is_merged = symbols.bit();
        let mut back = 0;
        while back + 1 < bank.count && !symbols.bit() {
            back += 1;
        }
        let mut filter = bank.filters[(bank.last + 4 - back) % 4];
        if is_merged {
            bank.count = bank.count.max(1);
            return filter;
        }

        let mut length = 0;
        while length < if is_chroma { 2 } else { 3 }
            && symbols.flag(&mut cdfs.wiener_ns_length[usize::from(is_chroma)])
        {
            length += 1;
        }
        let is_symmetric = is_chroma && length > 0 && symbols.flag(&mut cdfs.wiener_ns_uv_sym);
        let mut i = 0;
        while i < coefficient_count(is_chroma) {
            let (min, bits) = WIENER_RANGES[usize::from(is_chroma)][i];
            let min = i32::from(min);
            filter[i] = if has_coefficient(is_chroma, length, i) {
                // Each of the four ranges after the first one is twice as large.
                let range = symbols.symbol(&mut cdfs.wiener_ns_base) as u32;
                let width = bits - 4 + range.max(1);
                let start = if range == 0 { 0 } else { 1 << width };
                let distance = start + symbols.bits(width) as i32;
                (min + undo_distance(distance, 1 << bits, i32::from(filter[i]) - min)) as i8
            } else {
                0
            };
            if is_symmetric && i >= 6 {
                filter[i + 1] = filter[i];
                i += 1;
            }
            i += 1;
        }
        if bank.count < 4 {
            bank.last = bank.count;
            bank.count += 1;
        } else {
            bank.last = (bank.last + 1) % 4;
        }
        bank.filters[bank.last] = filter;
        filter
    }
}
