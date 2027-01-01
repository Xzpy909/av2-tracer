//! Loop restoration, which makes the picture more like the original with filters that were made for
//! it. The guided detail filter runs together with it.

use super::guided::Guided;
use super::stripe::Stripe;
use super::wiener::{Classifier, Kernel};
use super::{tiles, Area, Context};
use crate::grid::{Band, Grid, HasRows};
use crate::header::{filter_set, Restoration};
use crate::tables::filters::{CLASS_FILTERS, WIENER_FILTERS};
use crate::tile::{count_units, UnitFilter};
use std::ops::Range;

/// The size of the parts that are filtered at once, in luma samples.
pub(crate) const PART: usize = 64;

/// Stripes start this many rows above those of superblocks.
const STRIPE_OFFSET: usize = 8;

/// The settings of a plane, and the filters of the frame if it has some.
struct PlaneFilters<'a> {
    restoration: &'a Restoration,
    frame: Option<(Vec<Kernel>, &'a [u8; 256])>,
}

/// Everything that is the same in the whole frame.
pub(crate) struct Restorer<'a> {
    context: &'a Context<'a>,
    tiles: Vec<Area>,
    planes: Vec<Option<PlaneFilters<'a>>>,
    class_kernels: Vec<Kernel>,
    class_choices: &'static [u8; 256],
    classifier: Classifier,
    guided: Option<Guided>,
    has_lossless: bool,
    max: i32,
}

/// The samples of a stripe in all planes.
#[derive(Default)]
pub(crate) struct Source {
    pub luma: Stripe,
    /// There are none if they are not needed.
    pub chroma: [Stripe; 2],
    /// Luma samples at the places of those in the chroma planes.
    pub luma_for_chroma: Stripe,
}

/// The rows of all stripes in a region.
pub(crate) fn stripes(region: &Area) -> impl Iterator<Item = Range<usize>> {
    let end = region.y.end;
    let next = move |start: usize| {
        let next = ((start + STRIPE_OFFSET) / PART + 1) * PART - STRIPE_OFFSET;
        start..next.min(end)
    };
    let first = Some(next(region.y.start)).filter(|rows| !rows.is_empty());
    std::iter::successors(first, move |rows| (rows.end < end).then(|| next(rows.end)))
}

/// The parts of a stripe that are filtered at once, each with the number of its tile.
pub(crate) fn parts_of_stripe<'a>(
    tiles: &'a [Area],
    region: &'a Area,
    rows: &'a Range<usize>,
) -> impl Iterator<Item = (usize, Area)> + 'a {
    let is_inside = |tile: &Area| tile.x.start >= region.x.start && tile.x.end <= region.x.end;
    tiles.iter().enumerate().filter(move |(_, tile)| is_inside(tile)).flat_map(|(i, tile)| {
        let y = rows.start.max(tile.y.start)..rows.end.min(tile.y.end);
        let columns = if y.is_empty() { 0..0 } else { tile.x.clone() };
        columns
            .step_by(PART)
            .map(move |x| (i, Area { x: x..(x + PART).min(tile.x.end), y: y.clone() }))
    })
}

/// The row that decides which unit a part of a stripe belongs to. The rows above a unit that are in
/// its first stripe count as part of it.
fn main_row(part: &Area) -> usize {
    (part.y.start + STRIPE_OFFSET) / PART * PART
}

/// The restoration unit that a part of a tile belongs to, as a row and a column.
pub(crate) fn unit_of(
    part: &Area,
    tile: &Area,
    unit_size: usize,
    (shift_x, shift_y): (usize, usize),
) -> (usize, usize) {
    let unit = |start: usize, tile: &Range<usize>, shift: usize| {
        let last = count_units(tile.len() >> shift, unit_size) - 1;
        (tile.start >> shift) / unit_size + (((start - tile.start) >> shift) / unit_size).min(last)
    };
    (unit(part.y.start + STRIPE_OFFSET, &tile.y, shift_y), unit(part.x.start, &tile.x, shift_x))
}

/// The same for the guided detail filter.
pub(crate) fn guided_unit_of(part: &Area, tile: &Area, unit_size: usize) -> (usize, usize) {
    (main_row(part).min(tile.y.end - 1) / unit_size, part.x.start / unit_size)
}

/// Filters all planes of a frame.
pub(crate) fn filter(context: &Context, deblocked: &[Grid<u16>], planes: &mut [Grid<u16>]) {
    let restorer = Restorer::new(context);
    let mut planes: Vec<_> = planes.iter_mut().map(Grid::band).collect();
    let mut source = Source::default();
    for rows in context.all_stripes() {
        restorer.filter(deblocked, &mut planes, &rows, &mut source);
    }
}

impl Source {
    /// Takes the samples of a stripe with these rows. This uses the memory of an old one.
    pub fn new(
        context: &Context,
        deblocked: &[Grid<u16>],
        planes: &[impl HasRows<u16>],
        region: &Area,
        rows: &Range<usize>,
        has_chroma: bool,
        old: Source,
    ) -> Self {
        let luma = Stripe::new(&deblocked[0], &planes[0], region, rows.clone(), old.luma);
        if !has_chroma {
            return Source { luma, ..old };
        }
        let shifts = context.shifts(1);
        let region = region.shifted(shifts);
        let rows = rows.start >> shifts.1..rows.end >> shifts.1;
        let [first, second] = old.chroma;
        let stripe = |plane: usize, old| {
            Stripe::new(&deblocked[plane], &planes[plane], &region, rows.clone(), old)
        };
        let chroma = [stripe(1, first), stripe(2, second)];
        // The same choice as when chroma is predicted from luma.
        let places = match context.sequence.intra.luma_filter {
            _ if shifts != (1, 1) => [(0, 0); 4],
            0 | 3 => [(0, 0), (0, 1), (1, 0), (1, 1)],
            1 => [(0, 0), (0, 0), (1, 0), (1, 0)],
            _ => [(0, 0); 4],
        };
        let height = 4 * context.header.size.rows;
        let area = Area { x: region.x, y: rows };
        let luma_for_chroma = luma.subsampled(&area, shifts, places, height, old.luma_for_chroma);
        Source { luma, chroma, luma_for_chroma }
    }
}

impl<'a> Restorer<'a> {
    pub fn new(context: &'a Context) -> Self {
        let header = context.header;
        let filters = &header.filters;
        let base_index = header.quantization.base_index;
        let planes = (0..context.sequence.info.layout.planes()).map(|plane| {
            let restoration = filters.restoration[plane].as_ref()?;
            let frame = restoration.frame_filters.as_ref().map(|frame| {
                let kernels = frame.filters.iter().map(|filter| Kernel::new(filter, plane > 0));
                (kernels.collect(), frame.choices)
            });
            Some(PlaneFilters { restoration, frame })
        });
        let set = filter_set(base_index);
        let guided = |filter| Guided::new(&filter, header, context.bit_depth);
        Restorer {
            context,
            tiles: tiles(header),
            planes: planes.collect(),
            class_kernels: WIENER_FILTERS[set].iter().map(Kernel::for_class).collect(),
            class_choices: &CLASS_FILTERS[set],
            classifier: Classifier::new(base_index, context.bit_depth),
            guided: filters.guided.map(guided),
            has_lossless: header.quantization.lossless.contains(&true),
            max: (1 << context.bit_depth) - 1,
        }
    }

    /// Filters the stripes with these rows. `deblocked` has the samples before all other filters.
    /// The memory of `source` is used, and what is in it does not matter.
    pub fn filter(
        &self,
        deblocked: &[Grid<u16>],
        planes: &mut [Band<u16>],
        rows: &Range<usize>,
        source: &mut Source,
    ) {
        let context = self.context;
        let has_chroma = self.planes[1..].iter().any(Option::is_some);
        let is_inside = |region: &&Area| region.y.contains(&rows.start);
        for region in context.regions.iter().filter(is_inside) {
            // The planes change while the stripe is filtered, so it needs its own samples.
            let old = std::mem::take(source);
            *source = Source::new(context, deblocked, planes, region, rows, has_chroma, old);
            for (tile, part) in parts_of_stripe(&self.tiles, region, rows) {
                let tile = &self.tiles[tile];
                let place = (main_row(&part).min(tile.y.end - 1) / 4, part.x.start / 4);
                if context.decoded.is_active(context.header, place) {
                    self.filter_part(source, planes, tile, &part);
                }
            }
        }
    }

    /// Filters a part of a stripe that belongs to one restoration unit in each plane.
    fn filter_part(&self, source: &Source, planes: &mut [Band<u16>], tile: &Area, part: &Area) {
        for (plane, output) in planes.iter_mut().enumerate() {
            let Some(filters) = &self.planes[plane] else { continue };
            let unit = self.unit_filter(plane, filters.restoration, tile, part);
            if plane == 0 {
                self.filter_luma(&source.luma, output, unit, filters, tile, part);
            } else if let UnitFilter::Wiener(filter) = unit {
                let own = Kernel::new(&filter, true);
                let kernel = filters.frame.as_ref().map_or(&own, |(kernels, _)| &kernels[0]);
                let luma = Some(&source.luma_for_chroma);
                for block in self.blocks(plane, part) {
                    let block = block.shifted(self.context.shifts(plane));
                    kernel.filter(&source.chroma[plane - 1], luma, output, &block, self.max);
                }
            }
        }

        let Some(guided) = &self.guided else { return };
        let unit = guided_unit_of(part, tile, guided.unit_size);
        if self.context.decoded.filters.guided[unit] {
            guided.filter(&source.luma, &mut planes[0], part, &self.blocks(0, part));
        }
    }

    fn filter_luma(
        &self,
        source: &Stripe,
        output: &mut Band<u16>,
        unit: UnitFilter,
        filters: &PlaneFilters,
        tile: &Area,
        part: &Area,
    ) {
        let blocks = self.blocks(0, part);
        let (kernels, choices) = match (unit, &filters.frame) {
            (UnitFilter::None, _) => return,
            (UnitFilter::Classified, _) => (&self.class_kernels, self.class_choices),
            (UnitFilter::Wiener(_), Some((kernels, choices))) if kernels.len() > 1 => {
                (kernels, *choices)
            }
            (UnitFilter::Wiener(filter), frame) => {
                let own = Kernel::new(&filter, false);
                let kernel = frame.as_ref().map_or(&own, |(kernels, _)| &kernels[0]);
                for block in blocks {
                    kernel.filter(source, None, output, &block, self.max);
                }
                return;
            }
        };
        // Each square of 4x4 samples has its own class.
        let classes = self.classifier.classify(self.context, source, part, tile);
        for block in blocks {
            for y in block.y.clone().step_by(4) {
                for x in block.x.clone().step_by(4) {
                    let class = classes[(y - part.y.start) / 4][(x - part.x.start) / 4];
                    let kernel = &kernels[usize::from(choices[usize::from(class)])];
                    let block = Area { x: x..x + 4, y: y..y + 4 };
                    kernel.filter(source, None, output, &block, self.max);
                }
            }
        }
    }

    /// The filter of the restoration unit that a part of the frame belongs to.
    fn unit_filter(
        &self,
        plane: usize,
        restoration: &Restoration,
        tile: &Area,
        part: &Area,
    ) -> UnitFilter {
        let unit = unit_of(part, tile, restoration.unit_size, self.context.shifts(plane));
        self.context.decoded.filters.restoration[plane][unit]
    }

    /// The blocks of a part that can change. Those without loss have to stay as they are.
    fn blocks(&self, plane: usize, part: &Area) -> Vec<Area> {
        if !self.has_lossless {
            return vec![part.clone()];
        }
        let places = part.y.clone().step_by(4).flat_map(|y| {
            let columns = part.x.clone().step_by(4);
            columns.map(move |x| (x, y))
        });
        places
            .filter(|(x, y)| !self.context.is_lossless(plane, y / 4, x / 4))
            .map(|(x, y)| Area { x: x..x + 4, y: y..y + 4 })
            .collect()
    }
}
