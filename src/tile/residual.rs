//! Predicts blocks and adds what their coefficients stand for.

use super::coefficients::diagonal_order;
use super::modes::ChromaFromLuma;
use super::transforms::LINE_ANGLES;
use super::{Accumulate, Block, ChromaBlock, Coder, Tile, Tree, TxPart};
use crate::block::{wide_angle, BlockSize, Mode, TxClass, TxEdge, TxInfo, TxSize, TxType};
use crate::grid::Grid;
use crate::header::{max_index, MATRIX_NONE};
use crate::predict::{self, Around, Direction, FromLuma, LumaReference, Method};
use crate::transform::{self, Scale, Secondary};

/// Transforms and larger blocks are decoded in squares of this size, in units of four samples.
const CHUNK: usize = 16;

/// How many degrees one step of the angle is.
const ANGLE_STEP: i32 = 3;

/// What to do with a transform in the color planes.
#[derive(Clone, Copy)]
struct Steps {
    read: bool,
    predict: bool,
}

impl<S: Coder> Tile<'_, S> {
    /// Reads the coefficients of a block and computes its samples.
    pub(super) fn decode_samples(&mut self, block: &Block) {
        let is_large = block.size.width() > 64 || block.size.height() > 64;
        let chunks_wide = block.size.columns().div_ceil(CHUNK);
        let chunks_high = block.size.rows().div_ceil(CHUNK);
        // The transforms of color planes can cover the luma samples of two chunks.
        let (shift_x, shift_y) = self.layout.shifts();
        let double_x = shift_x > 0 && chunks_wide > 1 && !block.lossless;
        let double_y = shift_y > 0 && chunks_high > 1 && !block.lossless;
        // Prediction from luma has to wait for all of these luma samples.
        let waits = block.from_luma.is_some() && (double_x || double_y);
        let chunks = (0..chunks_high).step_by(2).flat_map(|row| {
            (0..chunks_wide).step_by(2).flat_map(move |column| {
                (row..(row + 2).min(chunks_high)).flat_map(move |row| {
                    (column..(column + 2).min(chunks_wide)).map(move |column| (row, column))
                })
            })
        });
        for (row, column) in chunks {
            let is_visible = self.has_rows_from(block.row + CHUNK * row)
                && self.has_columns_from(block.column + CHUNK * column);
            if block.tree != Tree::Chroma && is_visible {
                for i in 0..self.parts.len() {
                    let part = self.parts[i];
                    self.decode_luma_part(block, &part, (CHUNK * row, CHUNK * column));
                }
            }

            let Some(chroma) = block.chroma else { continue };
            let is_first = (!double_x || column % 2 == 0) && (!double_y || row % 2 == 0);
            let is_last = (!double_x || column % 2 == 1) && (!double_y || row % 2 == 1);
            if is_first && is_visible {
                let size = if is_large && chroma.size == block.size {
                    BlockSize::B64X64.subsampled((shift_x, shift_y)).unwrap_or(chroma.plane_size)
                } else {
                    chroma.plane_size
                };
                let columns = size.columns() << usize::from(double_x);
                let rows = size.rows() << usize::from(double_y);
                let place = ((CHUNK * row) >> shift_y, (CHUNK * column) >> shift_x);
                let steps = Steps { read: true, predict: !waits };
                self.decode_chroma_chunk(block, &chroma, place, (rows, columns), steps);
            }
            if waits && is_last {
                let first_row = row - usize::from(double_y);
                let first_column = column - usize::from(double_x);
                if self.has_rows_from(block.row + CHUNK * first_row)
                    && self.has_columns_from(block.column + CHUNK * first_column)
                {
                    let place = ((CHUNK * first_row) >> shift_y, (CHUNK * first_column) >> shift_x);
                    let steps = Steps { read: false, predict: true };
                    self.decode_chroma_chunk(block, &chroma, place, (1, 1), steps);
                }
            }
        }
    }

    /// Decodes a luma transform. The chunk is given by its distance from the start of the block.
    fn decode_luma_part(&mut self, block: &Block, part: &TxPart, chunk: (usize, usize)) {
        let (inner_row, inner_column) = (chunk.0 + part.row, chunk.1 + part.column);
        let (row, column) = (block.row + inner_row, block.column + inner_column);
        if !self.has_rows_from(row) || !self.has_columns_from(column) {
            return;
        }
        if block.info.has_motion() || !S::HAS_SAMPLES {
            // The whole block was predicted at once, or nobody needs it.
        } else if block.info.palette_size > 0 {
            self.predict_palette(part.size, (row, column), (inner_row, inner_column));
        } else {
            self.predict_luma(block, (inner_row, inner_column), part.size, part.after_first);
        }
        if !block.info.skip {
            S::set_coefficients(self, block, &[0], (column, row), part.size);
        }
        self.read_coefficients(block, 0, (column, row), part.size);
        if self.coefficients[0].count > 0 && S::HAS_SAMPLES {
            self.scale_coefficients(block, 0, part.size);
            self.add_residual(block, 0, (column, row), part.size);
        }
        self.mark_decoded(0, (column, row), part.size);
        self.store_transform(block, 0, (inner_row, inner_column), part.size);
    }

    /// Predicts the samples of a luma transform from those around it. The place is relative to the
    /// start of the block, in units of four samples.
    fn predict_luma(
        &mut self,
        block: &Block,
        inner: (usize, usize),
        size: TxSize,
        after_first: bool,
    ) {
        let (around, method) = self.luma_prediction(block, inner, size, after_first);
        let bit_depth = self.sequence.info.bit_depth;
        let plane = &mut self.output.planes[0];
        predict::predict(
            plane,
            &around,
            method,
            bit_depth,
            &mut self.predictor,
            &mut self.prediction,
        );
    }

    /// How to predict the samples of a luma transform.
    pub fn luma_prediction(
        &self,
        block: &Block,
        inner: (usize, usize),
        size: TxSize,
        after_first: bool,
    ) -> (Around, Method) {
        let (row, column) = (block.row + inner.0, block.column + inner.1);
        let has_above = block.has_above || inner.0 > 0;
        let has_left = block.has_left || inner.1 > 0;
        let line = block.line;
        let is_first_row = row % (self.header.superblock_size / 4) == 0;
        let around = Around {
            line,
            line_above: if is_first_row { 0 } else { line },
            ..self.around(0, (column, row), size, has_above, has_left, !after_first)
        };
        (around, self.luma_method(block, size))
    }

    /// Decodes the color planes of a part of a block. The place and size are in units of four
    /// samples of these planes.
    fn decode_chroma_chunk(
        &mut self,
        block: &Block,
        chroma: &ChromaBlock,
        place: (usize, usize),
        (rows, columns): (usize, usize),
        steps: Steps,
    ) {
        let size =
            if block.lossless { TxSize::T4X4 } else { chroma.plane_size.largest_transform() };
        let is_together = self.can_rotate_chroma(block);
        let planes: &[&[usize]] = if is_together { &[&[1, 2]] } else { &[&[1], &[2]] };
        for &planes in planes {
            for row in (0..rows).step_by(size.rows()) {
                for column in (0..columns).step_by(size.columns()) {
                    let inner = (place.0 + row, place.1 + column);
                    self.decode_chroma_transform(block, chroma, planes, inner, size, steps);
                }
            }
        }
    }

    /// Decodes a transform in one color plane, or in both if they depend on each other.
    fn decode_chroma_transform(
        &mut self,
        block: &Block,
        chroma: &ChromaBlock,
        planes: &[usize],
        inner: (usize, usize),
        size: TxSize,
        steps: Steps,
    ) {
        let (shift_x, shift_y) = self.layout.shifts();
        let x = (chroma.column >> shift_x) + inner.1;
        let y = (chroma.row >> shift_y) + inner.0;
        let frame = &self.header.size;
        if x >= frame.columns >> shift_x || y >= frame.rows >> shift_y {
            return;
        }
        if steps.read && S::IS_ENCODER {
            // The decoder predicts later, because it may have to wait for luma.
            for &plane in planes.iter().filter(|_| S::HAS_SAMPLES && !block.info.has_motion()) {
                self.predict_chroma(block, chroma, plane, (x, y), inner, size);
            }
            if !block.info.skip {
                S::set_coefficients(self, block, planes, (x, y), size);
            }
        }
        if steps.read && planes.len() > 1 {
            for &plane in planes {
                self.read_coefficients(block, plane, (x, y), size);
                if S::HAS_SAMPLES {
                    self.scale_coefficients(block, plane, size);
                }
            }
            self.rotate_chroma(size);
        }
        if steps.read && planes[0] == 1 {
            self.store_transform(block, 1, inner, size);
        }
        for &plane in planes {
            if S::HAS_SAMPLES && steps.predict && !block.info.has_motion() && !S::IS_ENCODER {
                self.predict_chroma(block, chroma, plane, (x, y), inner, size);
            }
            if steps.read && planes.len() == 1 {
                self.read_coefficients(block, plane, (x, y), size);
                if S::HAS_SAMPLES {
                    self.scale_coefficients(block, plane, size);
                }
            }
            if steps.predict {
                if self.coefficients[plane].count > 0 && S::HAS_SAMPLES {
                    self.add_residual(block, plane, (x, y), size);
                }
                self.mark_decoded(plane, (x, y), size);
            }
        }
    }

    fn mark_decoded(&mut self, plane: usize, place: (usize, usize), size: TxSize) {
        let (x, y) = self.place_in_superblock(plane, place);
        self.decoded_units[plane].mark(x, y, size.columns(), size.rows());
    }

    /// Remembers a transform for the filters. The place is relative to the start of the block.
    fn store_transform(
        &mut self,
        block: &Block,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
    ) {
        if self.output.transforms[plane].stride() == 0 {
            return;
        }
        let (mut first_row, mut first_column) = (block.row, block.column);
        let mut is_skipped = block.info.skip;
        if let Some(chroma) = block.chroma.filter(|_| plane > 0) {
            let (shift_x, shift_y) = self.layout.shifts();
            (first_row, first_column) = (chroma.row >> shift_y, chroma.column >> shift_x);
            is_skipped &= block.tree == Tree::Shared;
        }
        let edge = |place| match place {
            0 => TxEdge::Block,
            _ if is_skipped => TxEdge::Skipped,
            _ => TxEdge::Transform,
        };
        let info = TxInfo {
            width: size.width() as u8,
            height: size.height() as u8,
            row_edge: TxEdge::None,
            column_edge: TxEdge::None,
            is_zero: self.coefficients[plane].count == 0,
            kind: match self.coefficients[plane].count {
                0 => TxType::DctDct,
                _ => self.coefficients[plane].kind,
            },
        };
        let transforms = &mut self.output.transforms[plane];
        let start = first_column + column;
        for i in 0..size.rows() {
            let cells = transforms.row_mut(first_row + row + i, start..start + size.columns());
            cells.fill(TxInfo { row_edge: if i == 0 { edge(row) } else { TxEdge::None }, ..info });
            cells[0].column_edge = edge(column);
        }
    }

    pub(super) fn place_in_superblock(
        &self,
        plane: usize,
        (x, y): (usize, usize),
    ) -> (usize, usize) {
        let (shift_x, shift_y) = self.shifts(plane);
        let units = self.header.superblock_size / 4;
        (x % (units >> shift_x), y % (units >> shift_y))
    }

    /// Finds out which samples around a transform there are.
    pub fn around(
        &self,
        plane: usize,
        (x, y): (usize, usize),
        size: TxSize,
        has_above: bool,
        has_left: bool,
        use_corners: bool,
    ) -> Around {
        let (shift_x, shift_y) = self.shifts(plane);
        let units = &self.decoded_units[plane];
        let (inner_x, inner_y) = self.place_in_superblock(plane, (x, y));
        let has_corner = |length| use_corners && !(plane > 0 && length > 32);
        let count_right = || units.top_right(inner_x, inner_y, size.columns());
        let count_below = || units.bottom_left(inner_x, inner_y, size.rows());
        let top_right = if has_corner(size.width()) { count_right() } else { 0 };
        let bottom_left = if has_corner(size.height()) { count_below() } else { 0 };
        Around {
            x: 4 * x,
            y: 4 * y,
            width: size.width(),
            height: size.height(),
            has_above,
            has_left,
            top_right: 4 * top_right,
            bottom_left: 4 * bottom_left,
            plane_size: (
                (4 * self.header.size.columns) >> shift_x,
                (4 * self.header.size.rows) >> shift_y,
            ),
            line: 0,
            line_above: 0,
        }
    }

    pub fn luma_method(&self, block: &Block, size: TxSize) -> Method {
        let info = &block.info;
        if info.matrix {
            return Method::Matrix {
                number: block.matrix_mode,
                transposed: block.matrix_transposed,
            };
        }
        let (row, column) = (block.row, block.column);
        let is_smooth = |row, column| self.output.blocks[(row, column)].mode.is_smooth();
        let direction = Direction {
            angle: LINE_ANGLES[block.line],
            is_luma: true,
            is_smooth_above: block.has_above && is_smooth(row.wrapping_sub(1), column),
            is_smooth_left: block.has_left && is_smooth(row, column.wrapping_sub(1)),
            second_line: block.second_line,
            ..self.direction()
        };
        self.method(info.mode, info.angle_delta, size, direction)
    }

    /// The settings for directional prediction that are the same for all blocks.
    fn direction(&self) -> Direction {
        Direction {
            angle: 0,
            is_luma: false,
            bidirectional: self.sequence.intra.bidirectional,
            is_even: false,
            smooth_edges: self.sequence.intra.edge_filter,
            is_smooth_above: false,
            is_smooth_left: false,
            second_line: false,
        }
    }

    /// The method for an intra prediction that is blended with another one.
    pub(super) fn plain_method(&self, mode: Mode, size: TxSize, is_luma: bool) -> Method {
        self.method(mode, 0, size, Direction { is_luma, ..self.direction() })
    }

    /// Finds the method for a mode. The angle in `direction` is added to that of the mode.
    fn method(&self, mode: Mode, delta: i8, size: TxSize, mut direction: Direction) -> Method {
        if mode.is_directional() {
            let angle = mode.angle() + ANGLE_STEP * i32::from(delta) + direction.angle;
            (_, direction.angle) = wide_angle(mode, size, angle);
            direction.is_even = delta % 2 == 0;
            return Method::Directional(direction);
        }
        match mode {
            Mode::Dc => {
                let blend = self.sequence.intra.bidirectional && size != TxSize::T4X4;
                Method::Dc { skip_samples: false, blend }
            }
            _ => Method::Plain(mode),
        }
    }

    /// Predicts the samples of a transform in a color plane. The place is that in the plane, and
    /// `inner` is relative to the start of the block.
    pub fn predict_chroma(
        &mut self,
        block: &Block,
        chroma: &ChromaBlock,
        plane: usize,
        place: (usize, usize),
        inner: (usize, usize),
        size: TxSize,
    ) {
        let has_above = chroma.has_above || inner.0 > 0;
        let has_left = chroma.has_left || inner.1 > 0;
        let around = self.around(plane, place, size, has_above, has_left, true);
        self.predict_chroma_from(block, chroma, plane, &around, size);
    }

    /// Predicts the samples of a transform in a color plane, if the place of the samples around it
    /// is known.
    pub fn predict_chroma_from(
        &mut self,
        block: &Block,
        chroma: &ChromaBlock,
        plane: usize,
        around: &Around,
        size: TxSize,
    ) {
        let bit_depth = self.sequence.info.bit_depth;
        let method = self.chroma_method(block, chroma, size);
        let output = &mut self.output.planes[plane];
        predict::predict(
            output,
            around,
            method,
            bit_depth,
            &mut self.predictor,
            &mut self.prediction,
        );
        let Some(from_luma) = block.from_luma else { return };
        let method = match from_luma {
            ChromaFromLuma::Scaled(factors) => FromLuma::Scaled(factors[plane - 1]),
            ChromaFromLuma::Derived => FromLuma::Derived,
            ChromaFromLuma::Filtered(neighbor) => FromLuma::Filtered(neighbor),
        };
        let mut planes = std::mem::take(&mut self.output.planes);
        let (luma, others) = planes.split_at_mut(1);
        let (luma, output) = (self.luma_reference(block, &luma[0]), &mut others[plane - 1]);
        let buffer = &mut self.prediction;
        predict::predict_from_luma(output, &luma, around, method, bit_depth, buffer);
        self.output.planes = planes;
    }

    /// How to predict the samples of a transform in a color plane, before they get details from luma.
    pub fn chroma_method(&self, block: &Block, chroma: &ChromaBlock, size: TxSize) -> Method {
        if block.from_luma.is_some() {
            return Method::Dc { skip_samples: true, blend: false };
        }
        let (row, column) = (chroma.row, chroma.column);
        let is_smooth = |row, column| self.output.chroma[(row, column)].is_smooth;
        let direction = Direction {
            is_smooth_above: chroma.has_above && is_smooth(row.wrapping_sub(1), column),
            is_smooth_left: chroma.has_left && is_smooth(row, column.wrapping_sub(1)),
            ..self.direction()
        };
        self.method(block.chroma_mode, block.chroma_angle_delta, size, direction)
    }

    /// The luma samples that predict chroma.
    pub fn luma_reference<'b>(&self, block: &Block, plane: &'b Grid<u16>) -> LumaReference<'b> {
        let superblock = self.header.superblock_size;
        LumaReference {
            plane,
            shifts: self.layout.shifts(),
            // The last number is not in use, and means the first filter.
            filter: usize::from(self.sequence.intra.luma_filter) % 3,
            first_row: 4 * block.row / superblock * superblock,
            end: (4 * self.columns.end, 4 * self.rows.end),
        }
    }

    fn predict_palette(&mut self, size: TxSize, place: (usize, usize), inner: (usize, usize)) {
        for i in 0..size.height() {
            let columns = 4 * place.1..4 * place.1 + size.width();
            let row = self.output.planes[0].row_mut(4 * place.0 + i, columns);
            let numbers = &self.color_map[(4 * inner.0 + i) * 64 + 4 * inner.1..];
            for (sample, &number) in row.iter_mut().zip(numbers) {
                *sample = self.palette[usize::from(number)];
            }
        }
    }

    /// Scales the coefficients that were just read for a plane.
    fn scale_coefficients(&mut self, block: &Block, plane: usize, size: TxSize) {
        let bit_depth = self.sequence.info.bit_depth;
        let coefficients = &mut self.coefficients[plane];
        let area = size.coded().width() * size.coded().height();
        let values = &mut coefficients.values[..area];
        if coefficients.count == 0 {
            // The other color plane may need them.
            values.fill(0);
            return;
        }
        let kind = coefficients.kind;
        let is_one_dimensional = kind.class() != TxClass::TwoD;
        let quantization = &self.header.quantization;
        let is_flat = kind == TxType::Identity || is_one_dimensional;
        let is_large = size.width() > 8 || size.height() > 8;
        let matrix = quantization.matrix_levels.as_ref().filter(|_| !is_flat).map(|levels| {
            if is_large {
                quantization.large_matrix_levels[plane]
            } else {
                levels[usize::from(block.info.segment)][plane]
            }
        });
        let is_skip_coded = kind == TxType::Identity
            && self.sequence.transform.skip_coding
            && (block.info.skip_coding || block.info.has_motion());
        let has_states = quantization.trellis
            && plane == 0
            && !block.lossless
            && !is_one_dimensional
            && !is_skip_coded;
        let whole_area = size.width() * size.height();
        let index = quantization.segment_index(
            self.quantizer_index,
            self.sequence,
            &self.header.segmentation,
            block.info.segment,
        );
        let matrix = matrix.filter(|&level| level < MATRIX_NONE).map(|level| {
            let own = self.own_matrices.get(level, plane, size);
            own.unwrap_or_else(|| transform::matrix(level, plane > 0, size))
        });
        let step = |change| transform::quantizer_step(index, change, max_index(bit_depth));
        let scale = Scale {
            dc: step(quantization.dc_change[plane]),
            ac: step(quantization.ac_change[plane]),
            matrix,
            shift: u32::from(whole_area > 256)
                + u32::from(whole_area > 1024)
                + u32::from(has_states),
        };
        transform::scale(&scale, bit_depth, values);
    }

    /// Mixes the coefficients of the color planes, if the block does that.
    fn rotate_chroma(&mut self, size: TxSize) {
        if self.chroma_rotation == 0 {
            return;
        }
        let area = size.coded().width() * size.coded().height();
        let bit_depth = self.sequence.info.bit_depth;
        let [_, u, v] = &mut self.coefficients;
        if S::HAS_SAMPLES {
            let (values_u, values_v) = (&mut u.values[..area], &mut v.values[..area]);
            transform::rotate_chroma(self.chroma_rotation, bit_depth, values_u, values_v);
        }
        // Now there may be coefficients in both planes, which always have the same type.
        if v.count == 0 {
            v.kind = u.kind;
        }
        (u.count, v.count) = (u.count.max(1), v.count.max(1));
    }

    /// Adds what the coefficients stand for to the prediction.
    fn add_residual(&mut self, block: &Block, plane: usize, (x, y): (usize, usize), size: TxSize) {
        let bit_depth = self.sequence.info.bit_depth;
        let coded = size.coded();
        if let Some((set, number)) = self.coefficients[plane].secondary.filter(|_| plane == 0) {
            let mode = self.mode_for_transforms(block, size);
            let coefficients = &mut self.coefficients[plane];
            let kind = coefficients.kind;
            let secondary = Secondary { mode, set, number, kind };
            let (scan, values) = (diagonal_order(coded), &mut coefficients.values);
            transform::invert_secondary(size, &secondary, scan, bit_depth, values);
        }
        let coefficients = &mut self.coefficients[plane];
        let residual = &mut self.residual[..];
        let values = &coefficients.values;
        let has_motion_sines = self.sequence.transform.inter_sines
            && block.info.has_motion()
            && !block.motion.is_copy();
        let kind = coefficients.kind;
        transform::invert(
            size,
            kind,
            has_motion_sines,
            block.lossless,
            bit_depth,
            values,
            residual,
        );

        let stride = coded.width();
        let accumulate = if plane == 0 { block.accumulate } else { block.accumulate_chroma };
        match accumulate {
            Accumulate::No => {}
            Accumulate::Vertical => {
                for i in stride..stride * coded.height() {
                    residual[i] += residual[i - stride];
                }
            }
            Accumulate::Horizontal => {
                for row in residual.chunks_exact_mut(stride).take(coded.height()) {
                    for i in 1..stride {
                        row[i] += row[i - 1];
                    }
                }
            }
        }

        let max = (1 << bit_depth) - 1;
        let output = &mut self.output.planes[plane];
        // Transforms with more than 32 samples in a direction repeat values.
        let repeat_x = size.width() / coded.width();
        let repeat_y = size.height() / coded.height();
        for i in 0..size.height() {
            let row = output.row_mut(4 * y + i, 4 * x..4 * x + size.width());
            let differences = &residual[i / repeat_y * stride..][..stride];
            if repeat_x == 1 {
                transform::add_differences(differences, max, row);
                continue;
            }
            for (samples, &difference) in row.chunks_exact_mut(repeat_x).zip(differences) {
                for sample in samples {
                    *sample = (i32::from(*sample) + difference).clamp(0, max) as u16;
                }
            }
        }
    }
}
