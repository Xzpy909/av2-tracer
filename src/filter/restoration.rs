//! Loop restoration, which makes the picture more like the original with filters that were made for
//! it. The guided detail filter runs together with it.

use super::guided::Guided;
use super::stripe::Stripe;
use super::wiener::{Classifier, Kernel};
use super::{tiles, Area, Context};
use crate::grid::Grid;
use crate::header::{filter_set, Restoration};
use crate::tables::filters::{CLASS_FILTERS, WIENER_FILTERS};
use crate::tile::{count_units, UnitFilter};
use std::ops::Range;

/// The size of the parts that are filtered at once, in luma samples.
const PART: usize = 64;

/// Stripes start this many rows above those of superblocks.
const STRIPE_OFFSET: usize = 8;

/// The settings of a plane, and the filters of the frame if it has some.
struct PlaneFilters<'a> {
    restoration: &'a Restoration,
    frame: Option<(Vec<Kernel>, &'a [u8; 256])>,
}

/// Everything that is the same in the whole frame.
struct Restorer<'a> {
    context: &'a Context<'a>,
    planes: Vec<Option<PlaneFilters<'a>>>,
    class_kernels: Vec<Kernel>,
    class_choices: &'static [u8; 256],
    classifier: Classifier,
    guided: Option<Guided>,
    has_lossless: bool,
    max: i32,
}

/// The samples of a stripe in all planes.
struct Source {
    luma: Stripe,
    chroma: Vec<Stripe>,
    /// Luma samples at the places of those in the chroma planes.
    luma_for_chroma: Option<Stripe>,
}

pub(super) fn filter(context: &Context, deblocked: &[Grid<u16>], planes: &mut [Grid<u16>]) {
    let restorer = Restorer::new(context, planes.len());
    let tiles = tiles(context.header);
    for region in &context.regions {
        let mut start = region.y.start;
        while start < region.y.end {
            let end = ((start + STRIPE_OFFSET) / PART + 1) * PART - STRIPE_OFFSET;
            let rows = start..end.min(region.y.end);
            start = rows.end;
            // The planes change while the stripe is filtered, so it needs its own samples.
            let source = restorer.source(deblocked, planes, region, &rows);
            for tile in &tiles {
                let y = rows.start.max(tile.y.start)..rows.end.min(tile.y.end);
                if y.is_empty() || tile.x.start < region.x.start || tile.x.end > region.x.end {
                    continue;
                }
                for x in tile.x.clone().step_by(PART) {
                    let row = (y.start + STRIPE_OFFSET) / PART * PART;
                    let place = (row.min(tile.y.end - 1) / 4, x / 4);
                    if !context.decoded.is_active(context.header, place) {
                        continue;
                    }
                    let part = Area { x: x..(x + PART).min(tile.x.end), y: y.clone() };
                    restorer.filter_part(&source, planes, tile, &part);
                }
            }
        }
    }
}

impl<'a> Restorer<'a> {
    fn new(context: &'a Context, count: usize) -> Self {
        let header = context.header;
        let filters = &header.filters;
        let base_index = header.quantization.base_index;
        let planes = (0..count).map(|plane| {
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
            planes: planes.collect(),
            class_kernels: WIENER_FILTERS[set].iter().map(Kernel::for_class).collect(),
            class_choices: &CLASS_FILTERS[set],
            classifier: Classifier::new(base_index, context.bit_depth),
            guided: filters.guided.map(guided),
            has_lossless: header.quantization.lossless.contains(&true),
            max: (1 << context.bit_depth) - 1,
        }
    }

    fn source(
        &self,
        deblocked: &[Grid<u16>],
        planes: &[Grid<u16>],
        region: &Area,
        rows: &Range<usize>,
    ) -> Source {
        let luma = Stripe::new(&deblocked[0], &planes[0], region, rows.clone());
        let mut source = Source { luma, chroma: Vec::new(), luma_for_chroma: None };
        if self.planes.iter().skip(1).all(Option::is_none) {
            return source;
        }
        let shifts = self.context.shifts(1);
        let region = region.shifted(shifts);
        let rows = rows.start >> shifts.1..rows.end >> shifts.1;
        for (deblocked, current) in deblocked.iter().zip(planes).skip(1) {
            source.chroma.push(Stripe::new(deblocked, current, &region, rows.clone()));
        }
        // The same choice as when chroma is predicted from luma.
        let places = match self.context.sequence.intra.luma_filter {
            _ if shifts != (1, 1) => [(0, 0); 4],
            0 | 3 => [(0, 0), (0, 1), (1, 0), (1, 1)],
            1 => [(0, 0), (0, 0), (1, 0), (1, 0)],
            _ => [(0, 0); 4],
        };
        let height = 4 * self.context.header.size.rows;
        let area = Area { x: region.x, y: rows };
        source.luma_for_chroma = Some(source.luma.subsampled(&area, shifts, places, height));
        source
    }

    /// Filters a part of a stripe that belongs to one restoration unit in each plane.
    fn filter_part(&self, source: &Source, planes: &mut [Grid<u16>], tile: &Area, part: &Area) {
        for (plane, output) in planes.iter_mut().enumerate() {
            let Some(filters) = &self.planes[plane] else { continue };
            let unit = self.unit_filter(plane, filters.restoration, tile, part);
            if plane == 0 {
                self.filter_luma(&source.luma, output, unit, filters, tile, part);
            } else if let UnitFilter::Wiener(filter) = unit {
                let own = Kernel::new(&filter, true);
                let kernel = filters.frame.as_ref().map_or(&own, |(kernels, _)| &kernels[0]);
                let luma = source.luma_for_chroma.as_ref();
                for block in self.blocks(plane, part) {
                    let block = block.shifted(self.context.shifts(plane));
                    kernel.filter(&source.chroma[plane - 1], luma, output, &block, self.max);
                }
            }
        }

        let Some(guided) = &self.guided else { return };
        // The rows above a unit that belong to its first stripe count as part of it.
        let row = (part.y.start + STRIPE_OFFSET) / PART * PART;
        let row = row.min(tile.y.end - 1) / guided.unit_size;
        if self.context.decoded.filters.guided[(row, part.x.start / guided.unit_size)] {
            guided.filter(&source.luma, &mut planes[0], part, &self.blocks(0, part));
        }
    }

    fn filter_luma(
        &self,
        source: &Stripe,
        output: &mut Grid<u16>,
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
        let size = restoration.unit_size;
        let (shift_x, shift_y) = self.context.shifts(plane);
        let unit = |start: usize, tile: &Range<usize>, shift: usize| {
            let last = count_units(tile.len() >> shift, size) - 1;
            (tile.start >> shift) / size + (((start - tile.start) >> shift) / size).min(last)
        };
        let row = unit(part.y.start + STRIPE_OFFSET, &tile.y, shift_y);
        let column = unit(part.x.start, &tile.x, shift_x);
        self.context.decoded.filters.restoration[plane][(row, column)]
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
