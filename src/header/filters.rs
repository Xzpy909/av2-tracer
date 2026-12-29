//! The settings of the filters that run after all tiles are decoded.

use super::multi::MultiFrameHeader;
use super::references::Slot;
use super::sequence::{Choice, SequenceHeader};
use super::tiles::TileInfo;
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};
use crate::tables::filters::{MERGED_CLASSES, WIENER_FILTERS};

/// The largest area with its own settings for loop restoration.
const MAX_RESTORATION_UNIT: usize = 512;

/// The settings of all filters. Those that a frame does not use are `None`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Filters {
    /// What to add to the quantizer index for the strength of the deblocking filter: at vertical
    /// and horizontal edges in luma, then in U and in V.
    pub deblocking: [Option<i32>; 4],
    /// Whether to deblock between parts of a block that have different vectors.
    pub deblocks_parts: bool,
    pub guided: Option<GuidedFilter>,
    pub cdef: Option<Cdef>,
    /// For each plane.
    pub restoration: [Option<Restoration>; 3],
    pub sample_offsets: [Option<SampleOffsets>; 3],
    /// The size of the areas that can go without sample offsets, as a base two logarithm.
    pub offset_unit_log2: usize,
}

/// The settings of the guided detail filter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GuidedFilter {
    pub unit_size: usize,
    /// Whether some units can go without the filter.
    pub has_choice: bool,
    pub strength: usize,
    pub scale: i32,
}

/// The settings of the constrained directional enhancement filter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Cdef {
    pub damping: u32,
    /// At most eight, from which each square of 64x64 samples chooses one.
    pub strengths: Vec<CdefStrength>,
    /// Whether to filter blocks without coefficients too.
    pub filters_skipped: bool,
}

/// The primary and the secondary strength for luma and for chroma.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CdefStrength {
    pub luma: (i32, i32),
    pub chroma: (i32, i32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestorationKind {
    /// Wiener filters that depend on what the area looks like.
    Classified,
    /// Wiener filters whose coefficients are in the stream.
    Wiener,
    /// Each unit chooses one of the two.
    Switchable,
}

/// The coefficients of a Wiener filter. For luma there are only 16.
pub(crate) type WienerFilter = [i8; 18];

/// The settings of loop restoration for a plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Restoration {
    pub kind: RestorationKind,
    /// The size of the areas with their own settings, in samples of the plane.
    pub unit_size: usize,
    pub frame_filters: Option<FrameFilters>,
}

/// Wiener filters for the whole frame, in place of those for each unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FrameFilters {
    pub filters: Vec<WienerFilter>,
    /// The filter for each class of blocks.
    pub choices: &'static [u8; 256],
}

/// The settings of the cross-component sample offset for a plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SampleOffsets {
    /// Whether to look at the brightness only, and not at the samples around.
    pub band_only: bool,
    /// How large differences have to be to count.
    pub threshold: i32,
    /// Which neighbors to look at.
    pub direction: usize,
    /// Whether to treat brighter neighbors like those that are the same.
    pub darker_only: bool,
    pub bands_log2: u32,
    /// What to add, by band and by how the two neighbors differ.
    pub offsets: Vec<[[i8; 3]; 3]>,
    /// The number of the reference that says where to use the offsets, if tiles do not.
    pub units_from: Option<usize>,
}

/// What the settings of filters depend on.
pub(crate) struct FilterContext<'a> {
    pub sequence: &'a SequenceHeader,
    pub multi: Option<&'a MultiFrameHeader>,
    pub superblock_size: usize,
    pub tiles: &'a TileInfo,
    pub base_index: usize,
    pub is_inter: bool,
    /// The references whose settings can be used again.
    pub references: &'a [&'a Slot],
}

impl Filters {
    pub fn parse(r: &mut BitReader, context: &FilterContext) -> Result<Self> {
        let FilterContext { sequence, multi, superblock_size, tiles, .. } = *context;
        let deblocks_parts = context.is_inter && sequence.motion.deblocks_parts && r.flag()?;
        let deblocking = parse_deblocking(r, sequence, multi)?;
        let guided = GuidedFilter::parse(r, sequence, superblock_size, tiles)?;
        let cdef = Cdef::parse(r, sequence)?;
        let restoration = parse_restoration(r, context)?;
        check_units(&restoration, sequence, tiles)?;
        let (offset_unit_log2, sample_offsets) = parse_sample_offsets(r, context)?;
        Ok(Filters {
            deblocking,
            deblocks_parts,
            guided,
            cdef,
            restoration,
            sample_offsets,
            offset_unit_log2,
        })
    }
}

fn parse_deblocking(
    r: &mut BitReader,
    sequence: &SequenceHeader,
    multi: Option<&MultiFrameHeader>,
) -> Result<[Option<i32>; 4]> {
    let known = multi.and_then(|multi| multi.deblocking);
    let has_chroma = sequence.info.layout.planes() > 1;
    let mut edges = [false; 4];
    for i in 0..4 {
        if i < 2 || has_chroma && (edges[0] || edges[1]) {
            edges[i] = match known {
                Some(known) => known[i],
                None => r.flag()?,
            };
        }
    }
    let bits = sequence.filters.deblocking_bits;
    let mut changes = [None; 4];
    for i in 0..4 {
        if edges[i] {
            changes[i] = Some(if r.flag()? {
                r.bits(bits)? as i32 - (1 << (bits - 1))
            } else if i == 1 {
                changes[0].unwrap_or(0)
            } else {
                0
            });
        }
    }
    Ok(changes)
}

/// All bits that are set in a position where a tile starts, in units of four samples.
fn start_bits(tiles: &TileInfo) -> usize {
    let columns = &tiles.column_starts[..tiles.columns()];
    let rows = &tiles.row_starts[..tiles.rows()];
    columns.iter().chain(rows).fold(0, |bits, start| bits | start)
}

impl GuidedFilter {
    /// The size of its units, and whether some of them can go without the filter.
    pub fn units(
        sequence: &SequenceHeader,
        superblock_size: usize,
        tiles: &TileInfo,
    ) -> (usize, bool) {
        let tools = &sequence.filters;
        let is_small =
            tools.guided_unit_is_superblock || superblock_size == 64 && start_bits(tiles) & 16 != 0;
        let unit_size = if is_small { superblock_size } else { superblock_size.max(128) };
        let end = |starts: &[usize]| starts.last().map_or(0, |end| 4 * end);
        let can_choose = end(&tiles.column_starts) > unit_size
            || end(&tiles.row_starts) > unit_size
            || !tools.across_tiles && tiles.count() > 1;
        (unit_size, can_choose)
    }

    fn parse(
        r: &mut BitReader,
        sequence: &SequenceHeader,
        superblock_size: usize,
        tiles: &TileInfo,
    ) -> Result<Option<Self>> {
        if !sequence.filters.guided || !sequence.single_picture && !r.flag()? {
            return Ok(None);
        }
        let (unit_size, can_choose) = Self::units(sequence, superblock_size, tiles);
        let has_choice = can_choose && r.flag()?;
        let strength = r.bits(2)? as usize;
        let scale = r.bits(2)? as i32 + 1;
        Ok(Some(GuidedFilter { unit_size, has_choice, strength, scale }))
    }
}

impl Cdef {
    fn parse(r: &mut BitReader, sequence: &SequenceHeader) -> Result<Option<Self>> {
        if !sequence.filters.cdef || !sequence.single_picture && !r.flag()? {
            return Ok(None);
        }
        let damping = r.bits(2)? + 3;
        let count = r.bits(3)? + 1;
        let filters_skipped = match sequence.filters.cdef_skipped {
            Choice::Off => false,
            Choice::On => true,
            Choice::PerFrame => r.flag()?,
        };
        let mut read = || -> Result<(i32, i32)> {
            let primary = if r.flag()? { 0 } else { r.bits(4)? as i32 };
            let secondary = r.bits(2)? as i32;
            Ok((primary, secondary + i32::from(secondary == 3)))
        };
        let mut strengths = Vec::new();
        for _ in 0..count {
            let mut strength = CdefStrength { luma: read()?, ..Default::default() };
            if sequence.info.layout.planes() > 1 {
                strength.chroma = read()?;
            }
            strengths.push(strength);
        }
        Ok(Some(Cdef { damping, strengths, filters_skipped }))
    }
}

/// The kinds of restoration that a plane can have, in the order of their numbers.
pub(crate) fn restoration_kinds(sequence: &SequenceHeader, plane: usize) -> Vec<RestorationKind> {
    let allowed = sequence.filters.restoration_kinds[usize::from(plane > 0)];
    let kinds = [
        (RestorationKind::Classified, allowed[0]),
        (RestorationKind::Wiener, allowed[1]),
        (RestorationKind::Switchable, allowed[0] && allowed[1]),
    ];
    kinds.iter().filter(|kind| kind.1).map(|kind| kind.0).collect()
}

/// How many filters for the whole frame there can be.
pub(crate) const FRAME_FILTER_COUNTS: [usize; 8] = [1, 2, 3, 4, 6, 8, 12, 16];

impl FrameFilters {
    /// Lets each class of blocks use one of the filters.
    pub fn new(filters: Vec<WienerFilter>, base_index: usize) -> Self {
        let number = FRAME_FILTER_COUNTS.iter().position(|&count| count == filters.len());
        let choices = &MERGED_CLASSES[filter_set(base_index)][number.unwrap_or(0)];
        FrameFilters { filters, choices }
    }
}

fn parse_restoration(
    r: &mut BitReader,
    context: &FilterContext,
) -> Result<[Option<Restoration>; 3]> {
    let FilterContext { sequence, superblock_size, references, .. } = *context;
    let mut planes = [None, None, None];
    if !sequence.filters.restoration {
        return Ok(planes);
    }
    let layout = sequence.info.layout;
    let mut has_frame_filters = [false; 3];
    let mut classes = 0;
    let mut known_filters = [const { None }; 3];
    for plane in 0..layout.planes() {
        let kinds = restoration_kinds(sequence, plane);
        let Some(choice) = (r.below(kinds.len() as u32 + 1)? as usize).checked_sub(1) else {
            continue;
        };
        let kind = kinds[choice];
        has_frame_filters[plane] = kind != RestorationKind::Classified && r.flag()?;
        if has_frame_filters[plane] {
            if !references.is_empty() && r.flag()? {
                let slot = read_reference(r, references)?;
                known_filters[plane] = frame_filters(slot, plane).next().cloned();
                if known_filters[plane].is_none() {
                    return Err(DecodeError::Invalid("a reference has no filters"));
                }
            } else if plane == 0 {
                classes = r.bits(3)? as usize;
            }
        }
        planes[plane] = Some(Restoration { kind, unit_size: 0, frame_filters: None });
    }

    let mut read_size = |is_used: bool| -> Result<usize> {
        if !is_used {
            return Ok(0);
        }
        let shift = if r.flag()? {
            1
        } else if superblock_size == 256 || r.flag()? {
            0
        } else if superblock_size == 128 || r.flag()? {
            2
        } else {
            3
        };
        Ok(MAX_RESTORATION_UNIT >> shift)
    };
    let (shift_x, shift_y) = layout.shifts();
    let luma_size = read_size(planes[0].is_some())?;
    let chroma_size = read_size(planes[1].is_some() || planes[2].is_some())?;
    let sizes = [luma_size, chroma_size >> shift_x.max(shift_y)];

    for (plane, restoration) in planes.iter_mut().enumerate() {
        let Some(restoration) = restoration else { continue };
        restoration.unit_size = sizes[usize::from(plane > 0)];
        if has_frame_filters[plane] {
            let filters = match known_filters[plane].take() {
                Some(filters) => filters,
                None => {
                    let count = if plane == 0 { FRAME_FILTER_COUNTS[classes] } else { 1 };
                    let has_known = sequence.filters.restoration_kinds[0][0];
                    let earlier = earlier_filters(references.iter().copied(), plane);
                    parse_frame_filters(r, plane > 0, count, earlier, has_known)?
                }
            };
            restoration.frame_filters = Some(FrameFilters::new(filters, context.base_index));
        }
    }
    Ok(planes)
}

/// Reads the number of one of the references.
fn read_reference<'a>(r: &mut BitReader, references: &[&'a Slot]) -> Result<&'a Slot> {
    let bits = references.len().next_power_of_two().ilog2();
    let index = r.bits(bits)? as usize;
    references.get(index).copied().ok_or(DecodeError::Invalid("a reference does not exist"))
}

/// The filters that a reference used for a plane. Color planes can use those of the other one.
fn frame_filters(slot: &Slot, plane: usize) -> impl Iterator<Item = &Vec<WienerFilter>> {
    let planes = [Some(plane), (plane > 0).then(|| 3 - plane)];
    let restoration = &slot.frame.filters.restoration;
    let filters =
        |plane: usize| Some(&restoration[plane].as_ref()?.frame_filters.as_ref()?.filters);
    planes.into_iter().flatten().filter_map(filters)
}

/// The filters for the whole frame that all references used for a plane.
pub(crate) fn earlier_filters<'a>(
    references: impl Iterator<Item = &'a Slot>,
    plane: usize,
) -> Vec<WienerFilter> {
    let with_order = references.filter(|slot| slot.order.is_some());
    with_order.flat_map(|slot| frame_filters(slot, plane)).flatten().copied().collect()
}

/// Whether units of loop restoration with this size in luma samples never reach over the end of a
/// tile.
pub(crate) fn unit_fits(size: usize, tiles: &TileInfo) -> bool {
    4 * start_bits(tiles) % size == 0
}

/// Checks that units do not reach over the end of a tile, and are not lower than the rows that
/// are filtered together.
fn check_units(
    restoration: &[Option<Restoration>; 3],
    sequence: &SequenceHeader,
    tiles: &TileInfo,
) -> Result<()> {
    let (shift_x, shift_y) = sequence.info.layout.shifts();
    for (plane, restoration) in restoration.iter().enumerate() {
        let Some(Restoration { unit_size, .. }) = restoration else { continue };
        let shift = if plane > 0 { shift_x.max(shift_y) } else { 0 };
        let is_too_low = plane > 0 && 64 >> shift_y > *unit_size;
        if is_too_low || !unit_fits(unit_size << shift, tiles) {
            return Err(DecodeError::Invalid("the units of loop restoration do not fit"));
        }
    }
    Ok(())
}

/// Which set of filters goes with a quantizer index.
pub(crate) fn filter_set(base_index: usize) -> usize {
    match base_index {
        0..=129 => 0,
        130..=189 => 1,
        190..=219 => 2,
        _ => 3,
    }
}

/// The smallest value of each coefficient, and the number of bits, for luma and for chroma.
pub(crate) const WIENER_RANGES: [[(i8, u32); 18]; 2] = {
    let (large, medium, tall, small) = ((-24, 6), (-14, 5), (-16, 5), (-8, 4));
    let mut ranges = [[small; 18]; 2];
    let mut plane = 0;
    while plane < 2 {
        let ends = if plane == 0 { [2, 4, 6] } else { [2, 4, 10] };
        let mut i = 0;
        while i < ends[2] {
            ranges[plane][i] = match i {
                0 | 1 => large,
                2 | 3 => medium,
                _ => tall,
            };
            i += 1;
        }
        plane += 1;
    }
    ranges
};

/// Whether a coefficient is there, by the number that says how many of them are.
pub(crate) fn has_coefficient(is_chroma: bool, length: usize, i: usize) -> bool {
    match (is_chroma, length) {
        (false, 0) | (true, 0) => i < 6,
        (false, 1) => i < 2 || (6..12).contains(&i),
        (false, 2) => i < 12,
        (false, _) => i < 16,
        (true, 1) => i < 10,
        (true, _) => true,
    }
}

/// The number of coefficients of a filter.
pub(crate) fn coefficient_count(is_chroma: bool) -> usize {
    if is_chroma {
        18
    } else {
        16
    }
}

/// The shortest way to write the coefficients of a filter: how many there are for
/// `has_coefficient`, and whether pairs of luma coefficients in a chroma filter are the same.
pub(crate) fn filter_shape(filter: &WienerFilter, is_chroma: bool) -> (usize, bool) {
    let is_possible = |length: usize| {
        let mut others =
            (0..coefficient_count(is_chroma)).filter(|&i| !has_coefficient(is_chroma, length, i));
        others.all(|i| filter[i] == 0)
    };
    let max = if is_chroma { 2 } else { 3 };
    let length = (0..max).find(|&length| is_possible(length)).unwrap_or(max);
    let is_symmetric =
        is_chroma && length > 0 && filter[6..].chunks(2).all(|pair| pair[0] == pair[1]);
    (length, is_symmetric)
}

/// The filters that those of a frame can start from. There are three groups: the filters of the
/// same frame that come before, starting with one that is zero, those of earlier frames, and the
/// filters for classes.
pub(crate) struct FilterSources {
    earlier: Vec<WienerFilter>,
    /// How many filters for classes there are.
    known: usize,
    /// How often each group was used.
    hits: [usize; 3],
    /// The number of the next filter.
    next: usize,
}

impl FilterSources {
    /// `count` is the number of filters that the frame has.
    pub fn new(
        is_chroma: bool,
        count: usize,
        mut earlier: Vec<WienerFilter>,
        has_known: bool,
    ) -> Self {
        const TOTAL: usize = 64;
        let max_earlier = match (has_known, is_chroma) {
            (true, true) => TOTAL - count,
            (true, false) => TOTAL - count - 16,
            (false, _) => 16 - count,
        };
        earlier.truncate(max_earlier);
        let known = if is_chroma || !has_known { 0 } else { TOTAL - count - earlier.len() };
        FilterSources { earlier, known, hits: [0; 3], next: 0 }
    }

    /// How many filters there are in each group for the next one.
    pub fn sizes(&self) -> [usize; 3] {
        [self.next + 1, self.earlier.len(), self.known]
    }

    /// The groups that are not empty. The first one is likely.
    pub fn groups(&self) -> impl Iterator<Item = usize> {
        let most = |counts: [usize; 3]| {
            let second = usize::from(counts[1] > counts[0]);
            if counts[2] > counts[second] {
                2
            } else {
                second
            }
        };
        let sizes = self.sizes();
        let guess = match self.next {
            0 if self.earlier.len() > 2 => 1,
            0 => most(sizes),
            _ => most(self.hits),
        };
        let others = (0..3).filter(move |&group| group != guess && sizes[group] > 0);
        std::iter::once(guess).chain(others)
    }

    /// Goes on to the next filter, after one that starts from a group.
    pub fn advance(&mut self, group: usize) {
        self.hits[group] += 1;
        self.next += 1;
    }

    /// A filter from one of the groups. `filters` are those of the same frame.
    pub fn get(&self, filters: &[WienerFilter], (group, number): (usize, usize)) -> WienerFilter {
        match group {
            0 => number.checked_sub(1).map_or([0; 18], |number| filters[number]),
            1 => self.earlier[number],
            _ => known_filter(number),
        }
    }
}

/// Reads the filters of a frame.
fn parse_frame_filters(
    r: &mut BitReader,
    is_chroma: bool,
    count: usize,
    earlier: Vec<WienerFilter>,
    has_known: bool,
) -> Result<Vec<WienerFilter>> {
    let mut sources = FilterSources::new(is_chroma, count, earlier, has_known);
    let mut references = Vec::new();
    for _ in 0..count {
        let mut groups = sources.groups();
        let (guess, others) = (groups.next(), (groups.next(), groups.next()));
        let group = match others {
            (Some(first), Some(second)) if r.flag()? => {
                if r.flag()? {
                    second
                } else {
                    first
                }
            }
            (Some(first), None) if r.flag()? => first,
            _ => guess.unwrap_or(0),
        };
        let size = sources.sizes()[group] as i32;
        let number = if size > 1 { r.near(size, size / 2, 4)? as usize } else { 0 };
        references.push((group, number));
        sources.advance(group);
    }
    let mut is_merged = Vec::new();
    for _ in 0..count {
        is_merged.push(r.flag()?);
    }

    let mut filters: Vec<WienerFilter> = Vec::new();
    for (reference, is_merged) in references.into_iter().zip(is_merged) {
        let mut filter = sources.get(&filters, reference);
        if !is_merged {
            let mut length = 0;
            while length < if is_chroma { 2 } else { 3 } && r.flag()? {
                length += 1;
            }
            let is_symmetric = is_chroma && length > 0 && r.flag()?;
            let mut i = 0;
            while i < coefficient_count(is_chroma) {
                let (min, bits) = WIENER_RANGES[usize::from(is_chroma)][i];
                let min = i32::from(min);
                filter[i] = if has_coefficient(is_chroma, length, i) {
                    (min + r.near(1 << bits, i32::from(filter[i]) - min, bits - 3)?) as i8
                } else {
                    0
                };
                if is_symmetric && i >= 6 {
                    filter[i + 1] = filter[i];
                    i += 1;
                }
                i += 1;
            }
        }
        filters.push(filter);
    }
    Ok(filters)
}

/// One of the filters for classes, with the precision of those in the stream.
fn known_filter(number: usize) -> WienerFilter {
    const ORDER: [u8; 64] = [
        16, 7, 58, 21, 12, 61, 26, 38, 18, 30, 50, 45, 23, 49, 43, 62, 42, 54, 27, 36, 17, 44, 32,
        34, 4, 24, 52, 31, 37, 11, 33, 19, 35, 6, 22, 53, 63, 25, 41, 47, 1, 59, 0, 28, 40, 55, 48,
        8, 5, 51, 9, 46, 56, 60, 15, 2, 13, 14, 57, 29, 3, 20, 39, 10,
    ];
    let coefficients = &WIENER_FILTERS[0][usize::from(ORDER[number])];
    let mut filter = [0; 18];
    for i in 0..12 {
        let (min, bits) = WIENER_RANGES[0][i];
        let min = i16::from(min);
        filter[i] = coefficients[i].clamp(min, min + (1 << bits) - 1) as i8;
    }
    filter
}

/// The size of the areas that can go without sample offsets, as a base two logarithm.
pub(crate) fn offset_unit_log2(
    sequence: &SequenceHeader,
    superblock_size: usize,
    tiles: &TileInfo,
) -> usize {
    if sequence.filters.offset_unit_is_superblock {
        superblock_size.ilog2() as usize
    } else {
        // As large as possible, so that each unit belongs to one tile.
        (start_bits(tiles).trailing_zeros() as usize + 2).clamp(6, 8)
    }
}

type AllSampleOffsets = [Option<SampleOffsets>; 3];

fn parse_sample_offsets(
    r: &mut BitReader,
    context: &FilterContext,
) -> Result<(usize, AllSampleOffsets)> {
    let FilterContext { sequence, superblock_size, tiles, references, .. } = *context;
    let tools = &sequence.filters;
    let mut planes = [None, None, None];
    if !tools.sample_offset {
        return Ok((0, planes));
    }
    let unit_log2 = offset_unit_log2(sequence, superblock_size, tiles);
    if sequence.single_picture || r.flag()? {
        for (i, plane) in planes[..sequence.info.layout.planes()].iter_mut().enumerate() {
            if !r.flag()? {
                continue;
            }
            let (mut reuses_offsets, mut reuses_units) = (false, false);
            if context.is_inter {
                (reuses_offsets, reuses_units) = (r.flag()?, r.flag()?);
            }
            let mut known = None;
            let mut units_from = None;
            if reuses_offsets || reuses_units {
                let bits = references.len().next_power_of_two().ilog2();
                let index = r.bits(bits)? as usize;
                let slot = references.get(index);
                known = slot.and_then(|slot| slot.frame.filters.sample_offsets[i].as_ref());
                if known.is_none() {
                    return Err(DecodeError::Invalid("a reference has no sample offsets"));
                }
                units_from = reuses_units.then_some(index);
            }
            let offsets = match known.filter(|_| reuses_offsets) {
                Some(known) => known.clone(),
                None => SampleOffsets::parse(r)?,
            };
            *plane = Some(SampleOffsets { units_from, ..offsets });
        }
    }
    Ok((unit_log2, planes))
}

impl SampleOffsets {
    /// How large differences have to be, for each scale of the offsets.
    pub const THRESHOLDS: [[i32; 4]; 4] =
        [[16, 8, 32, 0], [56, 40, 64, 128], [48, 24, 96, 192], [80, 112, 160, 256]];
    /// The offsets of the first scale. The others have multiples of them.
    pub const OFFSETS: [i8; 8] = [0, 1, -1, 3, -3, 7, -7, -10];

    /// How many kinds of differences there are for each of the two neighbors.
    pub fn kinds(&self) -> usize {
        match (self.band_only, self.darker_only) {
            (true, _) => 1,
            (_, true) => 2,
            _ => 3,
        }
    }

    /// The offset for a sample, by the band that luma is in and how the two neighbors differ.
    #[inline]
    pub fn offset(&self, band: usize, differences: [i32; 2]) -> i8 {
        if self.band_only {
            return self.offsets[band][0][0];
        }
        let [first, second] = differences.map(|difference| {
            if difference < -self.threshold {
                0
            } else if difference > self.threshold && !self.darker_only {
                2
            } else {
                1
            }
        });
        self.offsets[band][first][second]
    }

    fn parse(r: &mut BitReader) -> Result<Self> {
        let band_only = r.flag()?;
        let scale = r.bits(2)? as usize;
        let (mut threshold, mut direction, mut darker_only) =
            (Self::THRESHOLDS[scale][0], 0, false);
        if !band_only {
            threshold = Self::THRESHOLDS[scale][r.bits(2)? as usize];
            direction = r.bits(3)? as usize;
            darker_only = threshold != 0 && r.flag()?;
        }
        let bands_log2 = r.bits(2 + u32::from(band_only))?;
        if direction == 7 || bands_log2 > 6 {
            return Err(DecodeError::Invalid("the sample offsets are damaged"));
        }
        let mut output = SampleOffsets {
            band_only,
            threshold,
            direction,
            darker_only,
            bands_log2,
            offsets: vec![[[0; 3]; 3]; 1 << bands_log2],
            units_from: None,
        };
        for first in 0..output.kinds() {
            for second in 0..output.kinds() {
                for band in &mut output.offsets {
                    let mut index = 0;
                    while index < 7 && r.flag()? {
                        index += 1;
                    }
                    band[first][second] = Self::OFFSETS[index] * (scale as i8 + 1);
                }
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_of_coefficients() {
        let chroma = WIENER_RANGES[1];
        assert_eq!(WIENER_RANGES[0][4..7], [(-16, 5), (-16, 5), (-8, 4)]);
        assert_eq!((chroma[3], chroma[9], chroma[10]), ((-14, 5), (-16, 5), (-8, 4)));
    }

    #[test]
    fn frame_filter_without_coefficients() {
        let r = &mut BitReader::new(&[0b1000_0000]);
        let merged = parse_frame_filters(r, true, 1, Vec::new(), false);
        assert_eq!(merged.unwrap(), [[0; 18]]);
    }
}
