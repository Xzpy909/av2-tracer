//! What the encoder has decided about a tile, and how that is written.

use super::symbol::SymbolEncoder;
use crate::block::{
    reference, BlockSize, InterpolationFilter, Mode, MotionMode, Partition, TxSize, TxType, Vector,
};
use crate::symbol::Symbols;
use crate::tile::{
    Accumulate, Block, Choice, ChromaFromLuma, Coder, Coefficients, FilterChoices, Part, Tile, Tree,
};

/// The choices for a tile, in the order of the stream.
#[derive(Default)]
pub(super) struct Plan {
    /// One for each part of a superblock, also if there is only one possibility.
    pub partitions: Vec<Partition>,
    pub modes: Vec<Modes>,
    pub transforms: Vec<TransformPlan>,
    /// The places and values of all coefficients that are not zero.
    pub values: Vec<(u16, i32)>,
    /// The palettes of the blocks that have one, and the number of the color of each sample.
    pub palettes: Vec<[u16; 8]>,
    pub color_maps: Vec<u8>,
}

/// What a block is copied from: other frames, or another place in the same one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Motion {
    pub references: [i8; 2],
    pub vectors: [Vector; 2],
    pub mode: MotionMode,
    pub filter: InterpolationFilter,
    /// Which of the expected vectors this starts from.
    pub choice: Choice,
}

impl Motion {
    /// A copy from the same frame. `choice` is the number of an expected vector.
    pub fn copy(vector: Vector, choice: usize) -> Self {
        Motion {
            references: [reference::SAME_FRAME, reference::NONE],
            vectors: [vector, Vector::default()],
            mode: MotionMode::New,
            filter: InterpolationFilter::Bilinear,
            choice: Choice { indices: [choice, 0], ..Choice::default() },
        }
    }
}

/// How a block is predicted, and how it is split into transforms.
#[derive(Clone, Copy, Debug)]
pub(super) struct Modes {
    /// The luma mode together with the change of its angle.
    pub joint_mode: u8,
    /// The number of the group with the same quantizer.
    pub segment: u8,
    pub skip_coding: bool,
    pub line: usize,
    pub second_line: bool,
    pub accumulate: Accumulate,
    pub accumulate_chroma: Accumulate,
    /// The number of a matrix that predicts the block, and whether to swap rows and columns.
    pub matrix: Option<(usize, bool)>,
    pub chroma_mode: Mode,
    pub from_luma: Option<ChromaFromLuma>,
    pub tx_partition: usize,
    /// The number of colors, or 0 without a palette, and the direction in which they are written.
    pub palette_size: u8,
    pub colors_by_columns: bool,
    pub motion: Option<Motion>,
    /// Whether a block that is copied has no coefficients.
    pub skip: bool,
}

impl Default for Modes {
    fn default() -> Self {
        Modes {
            joint_mode: 0,
            segment: 0,
            skip_coding: false,
            line: 0,
            second_line: false,
            accumulate: Accumulate::No,
            accumulate_chroma: Accumulate::No,
            matrix: None,
            chroma_mode: Mode::Dc,
            from_luma: None,
            tx_partition: 0,
            palette_size: 0,
            colors_by_columns: false,
            motion: None,
            skip: false,
        }
    }
}

impl Modes {
    /// Tells a block what was decided about it.
    pub fn apply(&self, block: &mut Block) {
        block.info.joint_mode = self.joint_mode;
        block.info.segment = self.segment;
        block.info.skip_coding = self.skip_coding;
        block.info.matrix = self.matrix.is_some();
        (block.matrix_mode, block.matrix_transposed) = self.matrix.unwrap_or_default();
        block.line = self.line;
        block.second_line = self.second_line;
        block.accumulate = self.accumulate;
        block.accumulate_chroma = self.accumulate_chroma;
        block.chroma_mode = self.chroma_mode;
        block.from_luma = self.from_luma;
        block.tx_partition = self.tx_partition;
        block.info.palette_size = self.palette_size;
        block.colors_by_columns = self.colors_by_columns;
        block.info.skip = self.skip;
        if let Some(motion) = self.motion {
            block.motion.references = motion.references;
            block.motion.vectors = motion.vectors;
            block.motion.mode = motion.mode;
            block.motion.filter = motion.filter;
            block.choice = motion.choice;
        }
    }
}

/// The coefficients of a transform, without their values.
#[derive(Clone, Copy, Debug)]
pub(super) struct TransformPlan {
    /// See `Coefficients`.
    count: u16,
    kind: TxType,
    secondary: Option<(u8, u8)>,
    /// How the two color planes are mixed.
    rotation: u8,
    /// How many values are not zero.
    values: u16,
}

/// A place in a plan: how many entries of each kind come before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PlanPosition {
    partitions: usize,
    modes: usize,
    transforms: usize,
    values: usize,
    palettes: usize,
    color_maps: usize,
}

impl Plan {
    /// Remembers the coefficients of a transform.
    pub fn add(&mut self, coefficients: &Coefficients, rotation: usize, size: TxSize) {
        let area = size.coded().width() * size.coded().height();
        let first = self.values.len();
        if coefficients.count > 0 {
            let values = coefficients.values[..area].iter().enumerate();
            let values = values.filter(|(_, &value)| value != 0);
            self.values.extend(values.map(|(position, &value)| (position as u16, value)));
        }
        self.transforms.push(TransformPlan {
            count: coefficients.count as u16,
            kind: coefficients.kind,
            secondary: coefficients.secondary.map(|(set, number)| (set as u8, number as u8)),
            rotation: rotation as u8,
            values: (self.values.len() - first) as u16,
        });
    }

    /// Remembers the palette of a block. The map has 64 numbers for each line, and those outside of
    /// the block do not matter.
    pub fn add_palette(&mut self, palette: [u16; 8], map: &[u8], size: BlockSize) {
        self.palettes.push(palette);
        for line in map.chunks(64).take(size.height()) {
            self.color_maps.extend_from_slice(&line[..size.width()]);
        }
    }

    /// The end of the plan.
    pub fn position(&self) -> PlanPosition {
        PlanPosition {
            partitions: self.partitions.len(),
            modes: self.modes.len(),
            transforms: self.transforms.len(),
            values: self.values.len(),
            palettes: self.palettes.len(),
            color_maps: self.color_maps.len(),
        }
    }

    /// Forgets everything after a position.
    pub fn truncate(&mut self, end: &PlanPosition) {
        self.partitions.truncate(end.partitions);
        self.modes.truncate(end.modes);
        self.transforms.truncate(end.transforms);
        self.values.truncate(end.values);
        self.palettes.truncate(end.palettes);
        self.color_maps.truncate(end.color_maps);
    }

    /// Takes everything after a position from another plan, and nothing else.
    pub fn copy_from(&mut self, other: &Plan, start: &PlanPosition) {
        self.truncate(&PlanPosition::default());
        self.partitions.extend_from_slice(&other.partitions[start.partitions..]);
        self.modes.extend_from_slice(&other.modes[start.modes..]);
        self.transforms.extend_from_slice(&other.transforms[start.transforms..]);
        self.values.extend_from_slice(&other.values[start.values..]);
        self.palettes.extend_from_slice(&other.palettes[start.palettes..]);
        self.color_maps.extend_from_slice(&other.color_maps[start.color_maps..]);
    }

    /// Adds another plan at the end.
    pub fn append(&mut self, other: &Plan) {
        self.partitions.extend_from_slice(&other.partitions);
        self.modes.extend_from_slice(&other.modes);
        self.transforms.extend_from_slice(&other.transforms);
        self.values.extend_from_slice(&other.values);
        self.palettes.extend_from_slice(&other.palettes);
        self.color_maps.extend_from_slice(&other.color_maps);
    }
}

/// Goes through a plan again.
#[derive(Default)]
pub(super) struct PlanReader {
    next: PlanPosition,
    /// How the color planes of the last transform are mixed.
    pub rotation: usize,
}

impl PlanReader {
    pub fn partition(&mut self, plan: &Plan) -> Partition {
        self.next.partitions += 1;
        plan.partitions[self.next.partitions - 1]
    }

    pub fn modes(&mut self, plan: &Plan) -> Modes {
        self.next.modes += 1;
        plan.modes[self.next.modes - 1]
    }

    /// Gives the palette of a block, and fills a map with the numbers of the colors.
    pub fn palette(&mut self, plan: &Plan, size: BlockSize, map: &mut [u8]) -> [u16; 8] {
        for line in map.chunks_mut(64).take(size.height()) {
            let numbers = &plan.color_maps[self.next.color_maps..][..size.width()];
            line[..size.width()].copy_from_slice(numbers);
            self.next.color_maps += numbers.len();
        }
        self.next.palettes += 1;
        plan.palettes[self.next.palettes - 1]
    }

    /// Sets the coefficients of a transform in one or two planes.
    pub fn transforms(
        &mut self,
        plan: &Plan,
        planes: &[usize],
        size: TxSize,
        output: &mut [Coefficients; 3],
    ) {
        let area = size.coded().width() * size.coded().height();
        for (i, &plane) in planes.iter().enumerate() {
            let transform = plan.transforms[self.next.transforms];
            self.next.transforms += 1;
            if i == 0 {
                self.rotation = transform.rotation.into();
            }
            let coefficients = &mut output[plane];
            coefficients.count = transform.count.into();
            coefficients.kind = transform.kind;
            coefficients.secondary =
                transform.secondary.map(|(set, number)| (set.into(), number.into()));
            if transform.count > 0 {
                coefficients.values[..area].fill(0);
                let values = &plan.values[self.next.values..][..transform.values.into()];
                for &(position, value) in values {
                    coefficients.values[usize::from(position)] = value;
                }
                self.next.values += values.len();
            }
        }
    }

    /// Whether this is the end of the plan.
    pub fn is_finished(&self, plan: &Plan) -> bool {
        self.next == plan.position()
    }
}

/// Goes through a tile and writes what was planned for it.
pub(super) struct Writer<'a> {
    pub encoder: SymbolEncoder,
    plan: &'a Plan,
    reader: PlanReader,
    filters: &'a FilterChoices,
}

impl<'a> Writer<'a> {
    pub fn new(plan: &'a Plan, filters: &'a FilterChoices) -> Self {
        Writer { encoder: SymbolEncoder::new(), plan, reader: PlanReader::default(), filters }
    }

    /// Whether everything was written.
    pub fn is_finished(&self) -> bool {
        self.reader.is_finished(self.plan)
    }
}

impl Symbols for Writer<'_> {
    #[inline(always)]
    fn code<const N: usize>(&mut self, cdf: &mut [u16; N], known: usize) -> usize {
        self.encoder.code(cdf, known)
    }

    #[inline(always)]
    fn code_bit(&mut self, known: bool) -> bool {
        self.encoder.code_bit(known)
    }
}

impl Coder for Writer<'_> {
    const IS_ENCODER: bool = true;
    const HAS_SAMPLES: bool = false;

    fn partition(tile: &mut Tile<Self>, _: &Part, _: Tree) -> Partition {
        tile.symbols.reader.partition(tile.symbols.plan)
    }

    fn set_modes(tile: &mut Tile<Self>, block: &mut Block) {
        let writer = &mut tile.symbols;
        let modes = writer.reader.modes(writer.plan);
        modes.apply(block);
        if modes.palette_size > 0 {
            tile.palette = writer.reader.palette(writer.plan, block.size, &mut tile.color_map[..]);
        }
    }

    fn set_coefficients(
        tile: &mut Tile<Self>,
        _: &Block,
        planes: &[usize],
        _: (usize, usize),
        size: TxSize,
    ) {
        let writer = &mut tile.symbols;
        writer.reader.transforms(writer.plan, planes, size, &mut tile.coefficients);
        tile.chroma_rotation = writer.reader.rotation;
    }

    fn chosen_filters(&self) -> Option<&FilterChoices> {
        Some(self.filters)
    }
}
