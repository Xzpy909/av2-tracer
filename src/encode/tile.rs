//! Decides how to encode the blocks of a tile.

use super::headers::SUPERBLOCK;
use super::plan::{Modes, Plan};
use super::progress::ImageProgress;
use super::transform::{shrink, transform, transform_lossless, Buffers, MAX_AREA};
use crate::block::{Mode, Partition, TxSize, TxType};
use crate::grid::Grid;
use crate::symbol::Symbols;
use crate::tile::{Block, Coder, Order, Part, Tile, Tree};

/// Blocks are split until they have at most this many samples in a direction.
const LARGEST_SIDE: usize = 16;

/// The modes to compare, with their numbers in the stream.
const LUMA_MODES: [(u8, Mode); 13] = [
    (0, Mode::Dc),
    (1, Mode::Smooth),
    (2, Mode::SmoothVertical),
    (3, Mode::SmoothHorizontal),
    (4, Mode::Paeth),
    (8, Mode::D45),
    (15, Mode::D67),
    (22, Mode::Vertical),
    (29, Mode::D113),
    (36, Mode::D135),
    (43, Mode::D157),
    (50, Mode::Horizontal),
    (57, Mode::D203),
];

/// Goes through a tile and decides about its blocks. This also gives the samples that a decoder
/// gets, before the filters.
pub(super) struct Planner<'a> {
    source: &'a [Grid<u16>],
    /// The steps between coefficients in each plane, for coefficients of the size that
    /// `transform` gives them.
    steps: [f32; 3],
    progress: &'a ImageProgress,
    pub plan: Plan,
    whole: Box<[f32; 64 * 64]>,
    differences: Box<[f32; MAX_AREA]>,
    output: Box<[f32; MAX_AREA]>,
    buffers: Box<Buffers>,
}

impl<'a> Planner<'a> {
    pub fn new(source: &'a [Grid<u16>], steps: [f32; 3], progress: &'a ImageProgress) -> Self {
        Planner {
            source,
            steps,
            progress,
            plan: Plan::default(),
            whole: Box::new([0.0; 64 * 64]),
            differences: Box::new([0.0; MAX_AREA]),
            output: Box::new([0.0; MAX_AREA]),
            buffers: Box::default(),
        }
    }
}

/// Nothing is written yet.
impl Symbols for Planner<'_> {
    #[inline(always)]
    fn code<const N: usize>(&mut self, _: &mut [u16; N], known: usize) -> usize {
        known
    }

    #[inline(always)]
    fn code_bit(&mut self, known: bool) -> bool {
        known
    }
}

/// The sum of squared differences between two planes in an area.
fn squared_error(
    a: &Grid<u16>,
    b: &Grid<u16>,
    (x, y): (usize, usize),
    (width, height): (usize, usize),
) -> u64 {
    let rows = (y..y + height).map(|y| {
        let samples = a.row(y, x..x + width).iter().zip(b.row(y, x..x + width));
        samples.map(|(&a, &b)| (i32::from(a) - i32::from(b)).pow(2) as u32).sum::<u32>()
    });
    rows.map(u64::from).sum()
}

impl Coder for Planner<'_> {
    const IS_ENCODER: bool = true;

    fn partition(tile: &mut Tile<Self>, part: &Part, tree: Tree) -> Partition {
        if tree != Tree::Chroma && part.size.width().min(part.size.height()) == SUPERBLOCK {
            tile.symbols.progress.add_superblock();
        }
        let shifts = if tree == Tree::Chroma { tile.shifts(1) } else { (0, 0) };
        let (width, height) = (part.size.width() >> shifts.0, part.size.height() >> shifts.1);
        let partition = match width.max(height) > LARGEST_SIDE {
            false => Partition::None,
            true if width == height => Partition::Split,
            true if width > height => Partition::Vertical,
            true => Partition::Horizontal,
        };
        tile.symbols.plan.partitions.push(partition);
        partition
    }

    fn set_modes(tile: &mut Tile<Self>, block: &mut Block) {
        let mut modes = Modes::default();
        let lossless = tile.header.quantization.all_lossless;
        if block.tree != Tree::Chroma {
            let size = if lossless { TxSize::T4X4 } else { block.size.largest_transform() };
            let place = (4 * block.column, 4 * block.row);
            let mut best = u64::MAX;
            for (joint_mode, mode) in LUMA_MODES {
                block.info.mode = mode;
                tile.predict_luma(block, (0, 0), size, false);
                let (source, planes) = (tile.symbols.source, &tile.output.planes);
                let error =
                    squared_error(&source[0], &planes[0], place, (size.width(), size.height()));
                if error < best {
                    best = error;
                    modes.joint_mode = joint_mode;
                }
            }
            modes.tx_partition = usize::from(lossless);
        }
        modes.apply(block);
        tile.symbols.plan.modes.push(modes);
    }

    fn set_coefficients(
        tile: &mut Tile<Self>,
        block: &Block,
        planes: &[usize],
        place: (usize, usize),
        size: TxSize,
    ) {
        for &plane in planes {
            let kind = match plane {
                0 => TxType::DctDct,
                _ => tile.chroma_transform_type(block, place, size),
            };
            let coded = size.coded();
            let area = coded.width() * coded.height();
            let planner = &mut tile.symbols;
            let (source, prediction) = (&planner.source[plane], &tile.output.planes[plane]);
            let columns = 4 * place.0..4 * place.0 + size.width();
            for (y, row) in
                planner.whole.chunks_exact_mut(size.width()).enumerate().take(size.height())
            {
                let y = 4 * place.1 + y;
                let samples = source.row(y, columns.clone()).iter();
                let samples = samples.zip(prediction.row(y, columns.clone()));
                for (difference, (&source, &prediction)) in row.iter_mut().zip(samples) {
                    *difference = f32::from(source) - f32::from(prediction);
                }
            }
            let coefficients = &mut tile.coefficients[plane];
            coefficients.kind = kind;
            coefficients.secondary = None;
            let values = &mut coefficients.values[..area];
            if block.lossless {
                let differences = std::array::from_fn(|i| planner.whole[i] as i32);
                values.copy_from_slice(&transform_lossless(&differences));
            } else {
                shrink(size, &planner.whole[..], &mut planner.differences[..]);
                let output = &mut planner.output[..];
                transform(size, kind, &mut planner.differences[..], output, &mut planner.buffers);
                let scale = 1.0 / planner.steps[plane];
                for (value, &coefficient) in values.iter_mut().zip(&*output) {
                    let level = (coefficient.abs() * scale + 0.35) as i32;
                    *value = if coefficient < 0.0 { -level } else { level };
                }
            }
            let order = Order::new(coded, kind.class());
            let count = (0..area).rev().find(|&i| values[order.position(i)] != 0);
            coefficients.count = count.map_or(0, |last| last + 1);
            if coefficients.count <= 1 && plane == 0 && !block.lossless {
                // One coefficient alone always belongs to this type.
                coefficients.kind = TxType::DctDct;
            }
            planner.plan.add(coefficients, 0, size);
        }
        tile.chroma_rotation = 0;
    }
}
