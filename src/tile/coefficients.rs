//! Reads the coefficients of transforms.

use super::{Block, Coder, Tile, Tree};
use crate::block::{TxClass, TxSize, TxType};
use crate::symbol::Symbols;
use std::sync::LazyLock;

/// The largest value of a coefficient that symbols can give, before the bits that follow.
const BASE_LEVELS: usize = 2;
const BASE_LEVELS_LOW: usize = 4;
const LEVEL_RANGE: usize = 3;

/// After this many coefficients, the parity of the first one is hidden in the others.
const HIDING_THRESHOLD: usize = 4;

/// Columns in `Levels`. There is one more than needed before each row, and four after it.
const STRIDE: usize = 40;

/// The levels of the coefficients, with zeros around them.
pub(super) struct Levels {
    levels: [u8; STRIDE * 37],
    /// For coefficients without a transform: -1, 0 or 1.
    signs: [i8; STRIDE * 37],
    /// For transforms in both directions, see [`Place::cell`]: each level up to 3, and 256 times
    /// the level up to 5. Sums of some of them do not mix.
    cells: [u16; CELLS],
    /// The levels in the order of the stream.
    sorted: [u8; 1024],
}

/// More than enough for 32x32 coefficients, with two more columns and two more rows.
const CELLS: usize = 2048;

/// What the contexts of a coefficient depend on, for transforms in both directions.
#[derive(Clone, Copy)]
struct Place {
    /// The position in the transform.
    position: u16,
    /// The place in `Levels::cells`, which have two more columns than the transform.
    cell: u16,
    /// Where the contexts start, and the largest one after that.
    context: u8,
    most: u8,
    is_low: bool,
}

type Places = [[Vec<Place>; 4]; 4];

/// The places in the order of the stream for luma, like [`DIAGONAL_SCANS`].
static LUMA_PLACES: LazyLock<Places> = LazyLock::new(|| places(0));
static CHROMA_PLACES: LazyLock<Places> = LazyLock::new(|| places(1));

fn places(plane: usize) -> Places {
    let places = |width_log2: usize, height_log2: usize| {
        let coded = TxSize::new(width_log2 + 2, height_log2 + 2);
        let place = |&position: &u16| {
            let (row, column) = split_position(usize::from(position), coded);
            let is_low = is_low_frequency(row, column, TxClass::TwoD, plane);
            let (context, most) = match row + column {
                _ if plane > 0 => (0, 3),
                0 => (0, 8),
                1 => (9, 6),
                2..=3 => (16, 4),
                4..=5 => (0, 4),
                6..=7 => (5, 4),
                _ => (10, 4),
            };
            let cell = (row * (coded.width() + 2) + column) as u16;
            Place { position, cell, context, most, is_low }
        };
        diagonal_order(coded).iter().map(place).collect()
    };
    std::array::from_fn(|width| std::array::from_fn(|height| places(width, height)))
}

impl Default for Box<Levels> {
    fn default() -> Self {
        Box::new(Levels {
            levels: [0; STRIDE * 37],
            signs: [0; STRIDE * 37],
            cells: [0; CELLS],
            sorted: [0; 1024],
        })
    }
}

impl Levels {
    #[inline(always)]
    fn index(row: usize, column: usize) -> usize {
        (row + 1) * STRIDE + column + 1
    }

    /// The sum of some levels, each up to a limit, at these offsets from a position.
    #[inline(always)]
    fn sum<const N: usize>(&self, at: usize, offsets: [usize; N], limit: u8) -> usize {
        offsets.iter().map(|offset| usize::from(self.levels[at + offset].min(limit))).sum()
    }
}

/// The order of coefficients along diagonals, by the base two logarithms of width and height
/// minus two.
static DIAGONAL_SCANS: LazyLock<[[Vec<u16>; 4]; 4]> = LazyLock::new(|| {
    std::array::from_fn(|width| {
        std::array::from_fn(|height| diagonal_scan(4 << width, 4 << height))
    })
});

/// The order of the coefficients in the stream, if the transform works in both directions.
pub(crate) fn diagonal_order(coded: TxSize) -> &'static [u16] {
    &DIAGONAL_SCANS[coded.width_log2() - 2][coded.height_log2() - 2]
}

/// The order of the coefficients of a transform in the stream.
#[derive(Clone, Copy)]
pub(crate) struct Order {
    diagonals: &'static [u16],
    class: TxClass,
    coded: TxSize,
}

impl Order {
    pub fn new(coded: TxSize, class: TxClass) -> Self {
        Order { diagonals: diagonal_order(coded), class, coded }
    }

    /// The place of a coefficient, given its number in the stream.
    #[inline(always)]
    pub fn position(&self, i: usize) -> usize {
        match self.class {
            TxClass::TwoD => usize::from(self.diagonals[i]),
            TxClass::Vertical => i,
            TxClass::Horizontal => {
                let row = i & (self.coded.height() - 1);
                (row << self.coded.width_log2()) + (i >> self.coded.height_log2())
            }
        }
    }
}

fn diagonal_scan(width: usize, height: usize) -> Vec<u16> {
    let mut scan = Vec::with_capacity(width * height);
    for diagonal in 0..width + height - 1 {
        // Each diagonal goes from the bottom left to the top right.
        for column in diagonal.saturating_sub(height - 1)..=diagonal.min(width - 1) {
            scan.push(((diagonal - column) * width + column) as u16);
        }
    }
    scan
}

/// The state that chooses one of two quantizers for each coefficient, by the last state and the
/// parity of the coefficient.
pub(crate) const NEXT_STATE: [[u8; 2]; 8] =
    [[0, 4], [4, 0], [1, 5], [5, 1], [6, 2], [2, 6], [7, 3], [3, 7]];

/// Bits that follow large levels adapt to the last ones.
struct LargeLevels {
    average: u32,
}

impl<S: Coder> Tile<'_, S> {
    /// Reads the coefficients of a transform into `self.coefficients`. The position is that in
    /// the plane, in units of four samples.
    pub(super) fn read_coefficients(
        &mut self,
        block: &Block,
        plane: usize,
        (x, y): (usize, usize),
        size: TxSize,
    ) {
        if S::take_coefficients(self, block, plane, size) {
            return;
        }
        if block.info.skip {
            self.skip_coefficients(plane, (x, y), size);
            return;
        }
        let is_copy = block.info.has_motion();
        let is_skip_coded = block.info.skip_coding && block.tree != Tree::Chroma;
        let contexts = self.contexts(block, plane, (x, y), size);
        let ZeroContext { kind, size: size_context, context } = contexts.all_zero;
        let known = self.coefficients[plane].count;
        let cdfs = &mut self.cdfs.coeffs;
        let cdf = match plane {
            2 => &mut cdfs.v_txb_skip[context],
            _ => &mut cdfs.txb_skip[kind][size_context][context],
        };
        let all_zero = self.symbols.code_flag(cdf, known == 0);

        let mut level_sum = 0;
        let mut dc_sign = 0;
        if all_zero {
            self.coefficients[plane].count = 0;
            if plane == 1 {
                self.chroma_rotation = 0;
            }
        } else {
            let kind = if plane > 0 { 2 } else { usize::from(is_copy) };
            let count = self.read_count(kind, size, known);
            let mut coefficients = std::mem::take(&mut self.coefficients[plane]);
            coefficients.count = count;
            if plane == 0 {
                self.read_transform_type(block, size, &mut coefficients);
            } else {
                coefficients.kind = self.chroma_transform_type(block, (x, y), size);
                coefficients.secondary = None;
                if plane == 1 {
                    let has_rotation = (count != 1 || is_copy) && self.can_rotate_chroma(block);
                    let cdf = &mut self.cdfs.modes.cctx_type;
                    let known = self.chroma_rotation;
                    self.chroma_rotation =
                        if has_rotation { self.symbols.code(cdf, known) } else { 0 };
                }
            }
            let coded = size.coded();
            let area = coded.width() * coded.height();
            if S::HAS_SAMPLES && !S::IS_ENCODER {
                coefficients.values[..area].fill(0);
            }
            let class = coefficients.kind.class();
            let dc_context = contexts.dc_sign;
            let reader = Reader { coded, plane, size_context, dc_context };
            let is_identity = coefficients.kind == TxType::Identity;
            (level_sum, dc_sign) = if is_identity
                && plane == 0
                && (is_skip_coded || is_copy)
                && self.sequence.transform.skip_coding
            {
                self.levels.levels[..(coded.height() + 5) * STRIDE].fill(0);
                self.levels.signs[..(coded.height() + 1) * STRIDE].fill(0);
                coefficients.count = area;
                self.read_samples(&reader, count, &mut coefficients.values)
            } else {
                let kind = coefficients.kind;
                let is_lossless = block.lossless;
                let values = &mut coefficients.values;
                if class == TxClass::TwoD {
                    self.read_square_levels(&reader, count, kind, is_lossless, values)
                } else {
                    self.levels.levels[..(coded.height() + 5) * STRIDE].fill(0);
                    self.read_levels(&reader, count, kind, is_lossless, values)
                }
            };
            self.coefficients[plane] = coefficients;
        }

        self.symbols.keep_transform(&self.coefficients[plane], self.chroma_rotation);

        self.above.levels[plane][x..][..size.columns()].fill(level_sum);
        self.above.dc_signs[plane][x..][..size.columns()].fill(dc_sign);
        self.left.levels[plane][y..][..size.rows()].fill(level_sum);
        self.left.dc_signs[plane][y..][..size.rows()].fill(dc_sign);
    }

    /// Finds the contexts for a transform from those around it.
    pub fn contexts(
        &self,
        block: &Block,
        plane: usize,
        (x, y): (usize, usize),
        size: TxSize,
    ) -> Contexts {
        let is_skip_coded = block.info.skip_coding && block.tree != Tree::Chroma;
        let (shift_x, shift_y) = self.shifts(plane);
        // Contexts ignore what is outside the frame.
        let visible_columns = size.columns().min((self.header.size.columns >> shift_x) - x);
        let visible_rows = size.rows().min((self.header.size.rows >> shift_y) - y);
        let collect = |values: &[u8]| values.iter().fold(0, |all, value| all | value);
        let above_levels = collect(&self.above.levels[plane][x..][..visible_columns]);
        let left_levels = collect(&self.left.levels[plane][y..][..visible_rows]);
        let above_signs = &self.above.dc_signs[plane][x..][..visible_columns];
        let left_signs = &self.left.dc_signs[plane][y..][..visible_rows];
        let context = if plane == 0 {
            let block_size = (block.size.width(), block.size.height());
            if is_skip_coded && self.sequence.transform.skip_coding {
                9
            } else if block_size == (size.width(), size.height()) {
                0
            } else {
                usize::from(above_levels.min(4) + left_levels.min(4) + 3) >> 1
            }
        } else {
            let context = usize::from(above_levels | collect(above_signs) != 0)
                + usize::from(left_levels | collect(left_signs) != 0);
            if plane == 1 {
                context + 6
            } else {
                let area = 1 << (size.width_log2() + size.height_log2());
                let is_split = block
                    .chroma
                    .is_some_and(|c| c.plane_size.width() * c.plane_size.height() > area);
                context
                    + 3 * usize::from(is_split)
                    + 6 * usize::from(self.coefficients[1].count != 0)
            }
        };
        let all_zero = ZeroContext {
            kind: usize::from(is_skip_coded || block.info.has_motion()),
            size: (size.inner_square() + size.outer_square() + 1) >> 1,
            context,
        };
        let signs = above_signs.iter().chain(left_signs).fold(0, |sum, &sign| match sign {
            1 => sum - 1,
            2 => sum + 1,
            _ => sum,
        });
        let dc_sign = match signs {
            ..=-1 => 1,
            0 => 0,
            _ => 2,
        };
        Contexts { all_zero, dc_sign }
    }

    /// Goes on without coefficients for a transform.
    fn skip_coefficients(&mut self, plane: usize, (x, y): (usize, usize), size: TxSize) {
        self.coefficients[plane].count = 0;
        self.chroma_rotation = 0;
        self.above.levels[plane][x..][..size.columns()].fill(0);
        self.above.dc_signs[plane][x..][..size.columns()].fill(0);
        self.left.levels[plane][y..][..size.rows()].fill(0);
        self.left.dc_signs[plane][y..][..size.rows()].fill(0);
    }

    /// Reads the number of coefficients up to the last one that is not zero. The context is 0 for
    /// luma, 1 for luma in copied blocks and 2 for chroma.
    fn read_count(&mut self, context: usize, size: TxSize, known: usize) -> usize {
        let coded = size.coded();
        let cdfs = &mut self.cdfs.coeffs;
        let symbols = &mut self.symbols;
        // The class of a number is about its base two logarithm.
        let known_class = count_class(known);
        let mut class = match coded.width_log2() + coded.height_log2() - 4 {
            0 => symbols.code_up_to(&mut cdfs.eob_pt_16[context], known_class),
            1 => symbols.code_up_to(&mut cdfs.eob_pt_32[context], known_class),
            2 => symbols.code_up_to(&mut cdfs.eob_pt_64[context], known_class),
            3 => symbols.code_up_to(&mut cdfs.eob_pt_128[context], known_class),
            4 => symbols.code_up_to(&mut cdfs.eob_pt_256[context], known_class),
            5 => symbols.code_up_to(&mut cdfs.eob_pt_512[context], known_class),
            _ => symbols.code_up_to(&mut cdfs.eob_pt_1024[context], known_class),
        };
        if class == 7 {
            let area_log2 = coded.width_log2() + coded.height_log2();
            let known = known_class.wrapping_sub(7) as u32;
            class += match area_log2 {
                ..=7 => 0,
                8 => symbols.code_bits(1, known) as usize,
                _ => symbols.code_bits(2, known) as usize,
            };
            class = class.min(area_log2);
        }
        if class < 2 {
            return class + 1;
        }
        let mut count = (1 << (class - 1)) + 1;
        if symbols.code_flag(&mut cdfs.eob_extra, known >= count + (1 << (class - 2))) {
            count += 1 << (class - 2);
        }
        count + symbols.code_bits(class as u32 - 2, known.wrapping_sub(count) as u32) as usize
    }

    /// Whether the two chroma planes can be mixed.
    pub(super) fn can_rotate_chroma(&self, block: &Block) -> bool {
        let is_small = |size: crate::block::BlockSize| size.width().min(size.height()) < 32;
        self.sequence.transform.cross_chroma
            && !block.lossless
            && (self.layout.shifts() == (1, 1)
                || block.chroma.is_some_and(|chroma| is_small(chroma.plane_size)))
    }

    /// Reads coefficients that stand for samples. They go from the first one to the end.
    ///
    /// Gives the sum of the levels and the kind of sign of the first coefficient.
    fn read_samples(&mut self, reader: &Reader, count: usize, values: &mut [i32]) -> (u8, u8) {
        let coded = reader.coded;
        let area = coded.width() * coded.height();
        let first = area - count;
        let size_context = reader.size_context.min(2);
        let cdfs = &mut self.cdfs.coeffs;
        let scan = diagonal_order(coded);
        let around = [STRIDE - 1, 0];
        for (i, &position) in scan.iter().enumerate().skip(first) {
            let position = usize::from(position);
            let (row, column) = split_position(position, coded);
            let index = Levels::index(row, column);
            let known = values[position].unsigned_abs() as usize;
            let mut level = if i == first {
                let context = if first <= area >> 3 {
                    0
                } else if first <= area >> 2 {
                    1
                } else {
                    2
                };
                let cdf = &mut cdfs.coeff_base_bob[size_context][context];
                1 + self.symbols.code_up_to(cdf, known.wrapping_sub(1))
            } else {
                let context = self.levels.sum(index - STRIDE, around, 3);
                let cdf = &mut cdfs.coeff_base_idtx[size_context][context];
                self.symbols.code_up_to(cdf, known)
            };
            if level > BASE_LEVELS {
                let context = self.levels.sum(index - STRIDE, around, 5).min(6);
                let cdf = &mut cdfs.coeff_br_idtx[size_context][context];
                level += self.symbols.code_up_to(cdf, known.wrapping_sub(level));
            }
            self.levels.levels[index] = level as u8;
        }

        let mut large = LargeLevels { average: 0 };
        let mut level_sum = 0;
        let mut dc_sign = 0;
        for &position in scan.iter() {
            let position = usize::from(position);
            let (row, column) = split_position(position, coded);
            let index = Levels::index(row, column);
            let level = u32::from(self.levels.levels[index]);
            if level == 0 {
                continue;
            }
            let signs = &mut self.levels.signs;
            let sum = signs[index - 1] + signs[index - STRIDE] + signs[index - STRIDE - 1];
            let mut context = match sum {
                3.. => 5,
                1..=2 => 1,
                0 => 0,
                -2..=-1 => 2,
                _ => 6,
            };
            if level as usize > LEVEL_RANGE && context != 0 {
                context += 2;
            }
            let cdf = &mut cdfs.idtx_sign[size_context][context];
            let is_negative = self.symbols.code_flag(cdf, values[position] < 0);
            signs[index] = if is_negative { -1 } else { 1 };
            let max = BASE_LEVELS + LEVEL_RANGE + 1;
            let known = values[position].unsigned_abs();
            let value = large.finish(&mut self.symbols, level, max as u32, (0, 0), known);
            if position == 0 {
                dc_sign = if is_negative { 1 } else { 2 };
            }
            level_sum = (level_sum + value).min(4);
            let value = if is_negative { -(value as i32) } else { value as i32 };
            values[position] = value;
            self.symbols.keep_coefficient(position, value);
        }
        (level_sum as u8, dc_sign)
    }

    /// Does the same as `read_levels` for transforms that work in both directions. Most do, so this
    /// one is made to be fast.
    fn read_square_levels(
        &mut self,
        reader: &Reader,
        count: usize,
        kind: TxType,
        is_lossless: bool,
        values: &mut [i32],
    ) -> (u8, u8) {
        let &Reader { coded, plane, size_context, dc_context } = reader;
        let is_luma = plane == 0;
        let quantization = &self.header.quantization;
        let hides_parity =
            quantization.parity_hiding && !is_lossless && is_luma && kind != TxType::Identity;
        let has_states = quantization.trellis && !is_lossless && is_luma;
        let places = if is_luma { &LUMA_PLACES } else { &CHROMA_PLACES };
        let places = &places[coded.width_log2() - 2][coded.height_log2() - 2][..count];

        let level_of = |value: i32, state: u8, is_hidden: bool| {
            let value = value.unsigned_abs() as usize;
            match has_states {
                true => (value + usize::from(state >> 1 & 1)) >> 1,
                false => value >> usize::from(is_hidden),
            }
        };
        let symbols_of = |level: usize, is_low: bool| {
            let max = if is_low { BASE_LEVELS_LOW } else { BASE_LEVELS } + LEVEL_RANGE;
            match has_states && level > max {
                true => max + (level - max) % 2,
                false => level,
            }
        };

        let down = coded.width() + 2;
        let Levels { cells, sorted, .. } = &mut *self.levels;
        cells[..(coded.height() + 2) * down].fill(0);
        let sorted = &mut sorted[..count];
        let (symbols, cdfs) = (&mut self.symbols, &mut self.cdfs.coeffs);
        let mut state = 0;
        let mut parity = 0;
        let mut nonzero = 0;
        for (i, (place, sorted)) in places.iter().zip(&mut *sorted).enumerate().rev() {
            let &Place { position, cell, context, most, is_low } = place;
            let is_hidden = i == 0 && hides_parity && nonzero >= HIDING_THRESHOLD;
            let known = match S::IS_ENCODER {
                true => {
                    symbols_of(level_of(values[usize::from(position)], state, is_hidden), is_low)
                }
                false => 0,
            };
            // The next ones to the right, below, and below to the right
            let cell = usize::from(cell);
            let at = |place: usize| u32::from(cells[place % CELLS]);
            let near = at(cell + 1) + at(cell + down) + at(cell + down + 1);
            let mut level = if i == count - 1 {
                let context = last_context(coded, i);
                let known = known.wrapping_sub(1);
                1 + match (is_luma, is_low) {
                    (true, true) => symbols
                        .code_up_to(&mut cdfs.coeff_base_lf_eob[size_context][context], known),
                    (true, false) => {
                        symbols.code_up_to(&mut cdfs.coeff_base_eob[size_context][context], known)
                    }
                    (false, true) => {
                        symbols.code_up_to(&mut cdfs.coeff_base_lf_eob_uv[context], known)
                    }
                    (false, false) => {
                        symbols.code_up_to(&mut cdfs.coeff_base_eob_uv[context], known)
                    }
                }
            } else if is_luma {
                let sum = near + at(cell + 2) + at(cell + 2 * down);
                let choice = usize::from(state >> 1 & 1);
                // Nearby levels at low frequencies can be larger.
                let sum = if is_low && !is_hidden { sum >> 8 } else { sum & 255 };
                let sum = (sum + 1) >> 1;
                let context = sum.min(most.into()) as usize + usize::from(context);
                if is_hidden {
                    symbols.code_up_to(&mut cdfs.coeff_base_ph[sum.min(4) as usize], known)
                } else if is_low {
                    let cdf = &mut cdfs.coeff_base_lf[size_context][context][choice];
                    symbols.code_up_to(cdf, known)
                } else {
                    let cdf = &mut cdfs.coeff_base[size_context][context][choice];
                    symbols.code_up_to(cdf, known)
                }
            } else {
                let sum = if is_low { near >> 8 } else { near & 255 };
                let context = ((sum + 1) >> 1).min(3) as usize + 4 * (plane - 1);
                match is_low {
                    true => symbols.code_up_to(&mut cdfs.coeff_base_lf_uv[context], known),
                    false => symbols.code_up_to(&mut cdfs.coeff_base_uv[context], known),
                }
            };
            let base = if is_low { BASE_LEVELS_LOW } else { BASE_LEVELS };
            if level > base && (is_luma || !is_low) {
                let context = (((near >> 8) + 1) >> 1).min(6) as usize;
                let known = known.wrapping_sub(level);
                level += if !is_luma {
                    symbols.code_up_to(&mut cdfs.coeff_br_uv[context.min(3)], known)
                } else if is_low {
                    let context = if i == 0 { context } else { context + 7 };
                    symbols.code_up_to(&mut cdfs.coeff_br_lf[context], known)
                } else {
                    symbols.code_up_to(&mut cdfs.coeff_br[context], known)
                };
            }
            if has_states {
                state = NEXT_STATE[usize::from(state)][level & 1];
            }
            if i > 0 {
                parity ^= level.min(BASE_LEVELS + LEVEL_RANGE + 1) & 1;
                nonzero += usize::from(level != 0);
            }
            cells[cell % CELLS] = (level.min(3) | level.min(5) << 8) as u16;
            *sorted = level as u8;
        }

        let is_hidden_first = hides_parity && nonzero >= HIDING_THRESHOLD;
        state = 0;
        let mut large = LargeLevels { average: 0 };
        let mut level_sum = 0;
        let mut dc_sign = 0;
        for (i, (place, &level)) in places.iter().zip(&*sorted).enumerate().rev() {
            let level = u32::from(level);
            let is_hidden = i == 0 && is_hidden_first;
            if level == 0 && !(is_hidden && parity > 0) {
                if has_states {
                    state = NEXT_STATE[usize::from(state)][0];
                }
                continue;
            }
            let position = usize::from(place.position);
            let known = S::IS_ENCODER && values[position] < 0;
            let is_negative = if i == 0 && is_luma {
                let signs = &mut cdfs.dc_sign[0][usize::from(is_hidden_first)];
                symbols.code_flag(&mut signs[dc_context], known)
            } else {
                symbols.code_bit(known)
            };
            let max = if is_hidden {
                BASE_LEVELS + 1
            } else if !place.is_low {
                BASE_LEVELS + LEVEL_RANGE + 1
            } else if is_luma {
                BASE_LEVELS_LOW + LEVEL_RANGE + 1
            } else {
                BASE_LEVELS_LOW + 1
            };
            let shifts = (u32::from(is_hidden), u32::from(has_states));
            let known = match S::IS_ENCODER {
                true => level_of(values[position], state, is_hidden) as u32,
                false => 0,
            };
            let mut value = large.finish(symbols, level, max as u32, shifts, known);
            if is_hidden {
                value = 2 * value + parity as u32;
            }
            if i == 0 && value > 0 {
                dc_sign = if is_negative { 1 } else { 2 };
            }
            level_sum = (level_sum + value).min(4);
            if has_states {
                let is_shifted = u32::from(state) >> 1 & 1;
                state = NEXT_STATE[usize::from(state)][value as usize & 1];
                if value > 0 {
                    value = 2 * value - is_shifted;
                }
            }
            let value = if is_negative { -(value as i32) } else { value as i32 };
            values[position] = value;
            symbols.keep_coefficient(position, value);
        }
        (level_sum as u8, dc_sign)
    }

    /// Reads the coefficients of a transform, from the last one to the first.
    ///
    /// Gives the sum of the levels and the kind of sign of the first coefficient.
    fn read_levels(
        &mut self,
        reader: &Reader,
        count: usize,
        kind: TxType,
        is_lossless: bool,
        values: &mut [i32],
    ) -> (u8, u8) {
        let &Reader { coded, plane, dc_context, .. } = reader;
        let class = kind.class();
        let quantization = &self.header.quantization;
        let hides_parity =
            quantization.parity_hiding && !is_lossless && plane == 0 && kind != TxType::Identity;
        let has_states =
            quantization.trellis && !is_lossless && plane == 0 && class == TxClass::TwoD;
        let order = Order::new(coded, class);

        // The levels that values stand for. This undoes what follows below.
        let level_of = |value: i32, state: u8, is_hidden: bool| {
            let value = value.unsigned_abs() as usize;
            match has_states {
                true => (value + usize::from(state >> 1 & 1)) >> 1,
                false => value >> usize::from(is_hidden),
            }
        };
        // What the symbols say about a level. The next state needs to know whether it is even.
        let symbols_of = |level: usize, is_low: bool| {
            let max = if is_low { BASE_LEVELS_LOW } else { BASE_LEVELS } + LEVEL_RANGE;
            match has_states && level > max {
                true => max + (level - max) % 2,
                false => level,
            }
        };

        let mut state = 0;
        let mut parity = 0;
        let mut nonzero = 0;
        for i in (0..count).rev() {
            let position = order.position(i);
            let (row, column) = split_position(position, coded);
            let is_low = is_low_frequency(row, column, class, plane);
            let is_hidden = i == 0 && hides_parity && nonzero >= HIDING_THRESHOLD;
            let coefficient = Coefficient { row, column, class, is_low, is_hidden };
            let known = symbols_of(level_of(values[position], state, is_hidden), is_low);
            let mut level = if i == count - 1 {
                1 + self.read_last_level(reader, &coefficient, i, known.wrapping_sub(1))
            } else {
                self.read_level(reader, &coefficient, state, known)
            };
            let base = if is_low { BASE_LEVELS_LOW } else { BASE_LEVELS };
            if level > base && !(is_low && plane > 0) {
                level += self.read_level_increase(reader, &coefficient, known.wrapping_sub(level));
            }
            if has_states {
                state = NEXT_STATE[usize::from(state)][level & 1];
            }
            if hides_parity && i > 0 && level != 0 {
                parity ^= level.min(BASE_LEVELS + LEVEL_RANGE + 1) & 1;
                nonzero += 1;
            }
            self.levels.levels[Levels::index(row, column)] = level as u8;
        }

        state = 0;
        let mut large = LargeLevels { average: 0 };
        let mut level_sum = 0;
        let mut dc_sign = 0;
        for i in (0..count).rev() {
            let position = order.position(i);
            let (row, column) = split_position(position, coded);
            let level = u32::from(self.levels.levels[Levels::index(row, column)]);
            let is_hidden = i == 0 && hides_parity && nonzero >= HIDING_THRESHOLD;
            if level == 0 && !(is_hidden && parity > 0) {
                if has_states {
                    state = NEXT_STATE[usize::from(state)][0];
                }
                continue;
            }
            let is_first_of_line = match class {
                TxClass::TwoD => false,
                TxClass::Horizontal => column == 0,
                TxClass::Vertical => row == 0,
            };
            let signs = &mut self.cdfs.coeffs.dc_sign[usize::from(plane > 0)];
            let signs = &mut signs[usize::from(hides_parity && nonzero >= HIDING_THRESHOLD)];
            let known = values[position] < 0;
            let is_negative = if position == 0 && plane == 0 {
                self.symbols.code_flag(&mut signs[dc_context], known)
            } else if is_first_of_line && plane == 0 {
                self.symbols.code_flag(&mut signs[0], known)
            } else {
                self.symbols.code_bit(known)
            };
            let max = if is_hidden {
                BASE_LEVELS + 1
            } else if !is_low_frequency(row, column, class, plane) {
                BASE_LEVELS + LEVEL_RANGE + 1
            } else if plane == 0 {
                BASE_LEVELS_LOW + LEVEL_RANGE + 1
            } else {
                BASE_LEVELS_LOW + 1
            };
            let shift = u32::from(is_hidden && position == 0);
            let doubling = u32::from(has_states);
            let known = level_of(values[position], state, is_hidden) as u32;
            let mut value =
                large.finish(&mut self.symbols, level, max as u32, (shift, doubling), known);
            if is_hidden {
                value = 2 * value + parity as u32;
            }
            if position == 0 && value > 0 {
                dc_sign = if is_negative { 1 } else { 2 };
            }
            level_sum = (level_sum + value).min(4);
            if has_states {
                let is_shifted = u32::from(state) >> 1 & 1;
                state = NEXT_STATE[usize::from(state)][value as usize & 1];
                if value > 0 {
                    value = 2 * value - is_shifted;
                }
            }
            let value = if is_negative { -(value as i32) } else { value as i32 };
            values[position] = value;
            self.symbols.keep_coefficient(position, value);
        }
        (level_sum as u8, dc_sign)
    }

    /// The first part of the last level, minus one. It is known not to be zero.
    fn read_last_level(
        &mut self,
        reader: &Reader,
        at: &Coefficient,
        index: usize,
        known: usize,
    ) -> usize {
        let context = last_context(reader.coded, index);
        let cdfs = &mut self.cdfs.coeffs;
        let size = reader.size_context;
        match (reader.plane > 0, at.is_low) {
            (true, true) => self.symbols.code_up_to(&mut cdfs.coeff_base_lf_eob_uv[context], known),
            (true, false) => self.symbols.code_up_to(&mut cdfs.coeff_base_eob_uv[context], known),
            (false, true) => {
                self.symbols.code_up_to(&mut cdfs.coeff_base_lf_eob[size][context], known)
            }
            (false, false) => {
                self.symbols.code_up_to(&mut cdfs.coeff_base_eob[size][context], known)
            }
        }
    }

    /// The first part of a level.
    #[inline]
    fn read_level(&mut self, reader: &Reader, at: &Coefficient, state: u8, known: usize) -> usize {
        const DOWN: usize = STRIDE;
        let index = Levels::index(at.row, at.column);
        let levels = &self.levels;
        // Nearby levels at low frequencies can be larger.
        let limit = if at.is_low && !at.is_hidden { 5 } else { 3 };
        let plane = reader.plane;
        let mut sum = levels.sum(index, [1, DOWN], limit);
        sum += match (at.class, plane) {
            (TxClass::TwoD, 0) => levels.sum(index, [DOWN + 1, 2, 2 * DOWN], limit),
            (TxClass::TwoD, _) => levels.sum(index, [DOWN + 1], limit),
            (_, 1..) => 0,
            (TxClass::Horizontal, _) => levels.sum(index, [2, 3, 4], 3),
            (TxClass::Vertical, _) => levels.sum(index, [2 * DOWN, 3 * DOWN, 4 * DOWN], 3),
        };
        let context = (sum + 1) >> 1;
        let cdfs = &mut self.cdfs.coeffs;
        if at.is_hidden {
            return self.symbols.code_up_to(&mut cdfs.coeff_base_ph[context.min(4)], known);
        }
        if plane > 0 {
            let context = context.min(3)
                + match at.class {
                    TxClass::TwoD => 4 * (plane - 1),
                    _ => 8,
                };
            return match at.is_low {
                true => self.symbols.code_up_to(&mut cdfs.coeff_base_lf_uv[context], known),
                false => self.symbols.code_up_to(&mut cdfs.coeff_base_uv[context], known),
            };
        }
        let choice = usize::from(state >> 1 & 1);
        let size = reader.size_context;
        let distance = at.row + at.column;
        if at.is_low {
            let line = if at.class == TxClass::Horizontal { at.column } else { at.row };
            let context = match (at.class, distance) {
                (TxClass::TwoD, 0) => context.min(8),
                (TxClass::TwoD, 1) => context.min(6) + 9,
                (TxClass::TwoD, _) => context.min(4) + 16,
                _ if line == 0 => context.min(6) + 21,
                _ => context.min(4) + 28,
            };
            let cdf = &mut cdfs.coeff_base_lf[size][context][choice];
            return self.symbols.code_up_to(cdf, known);
        }
        let context = context.min(4)
            + match (at.class, distance) {
                (TxClass::TwoD, ..=5) => 0,
                (TxClass::TwoD, 6..=7) => 5,
                (TxClass::TwoD, _) => 10,
                _ => 15,
            };
        self.symbols.code_up_to(&mut cdfs.coeff_base[size][context][choice], known)
    }

    /// What to add to a level that is not complete.
    fn read_level_increase(&mut self, reader: &Reader, at: &Coefficient, known: usize) -> usize {
        const DOWN: usize = STRIDE;
        let index = Levels::index(at.row, at.column);
        let levels = &self.levels;
        let mut sum = levels.sum(index, [1, DOWN], 5);
        sum += match at.class {
            TxClass::TwoD => levels.sum(index, [DOWN + 1], 5),
            _ if reader.plane > 0 => 0,
            TxClass::Horizontal => levels.sum(index, [2], 5),
            TxClass::Vertical => levels.sum(index, [2 * DOWN], 5),
        };
        let context = ((sum + 1) >> 1).min(6);
        let cdfs = &mut self.cdfs.coeffs;
        if reader.plane > 0 {
            return self.symbols.code_up_to(&mut cdfs.coeff_br_uv[context.min(3)], known);
        }
        let is_dc = at.row + at.column == 0;
        if at.is_low {
            let context = if is_dc && at.class == TxClass::TwoD { context } else { context + 7 };
            return self.symbols.code_up_to(&mut cdfs.coeff_br_lf[context], known);
        }
        self.symbols.code_up_to(&mut cdfs.coeff_br[context], known)
    }
}

/// The first part of the number of coefficients. Each class has twice as many as the one before.
#[inline(always)]
pub(crate) fn count_class(count: usize) -> usize {
    match count {
        ..=1 => 0,
        _ => (count - 1).ilog2() as usize + 1,
    }
}

/// Which probabilities the symbols of a transform have.
pub(crate) struct Contexts {
    pub all_zero: ZeroContext,
    pub dc_sign: usize,
}

impl Contexts {
    /// Those of a luma transform for a whole block without anything around it.
    pub fn for_draft(size: TxSize) -> Self {
        let size = (size.inner_square() + size.outer_square() + 1) >> 1;
        Contexts { all_zero: ZeroContext { kind: 0, size, context: 0 }, dc_sign: 0 }
    }
}

/// The context for whether a transform has no coefficients.
pub(crate) struct ZeroContext {
    pub kind: usize,
    pub size: usize,
    pub context: usize,
}

/// What stays the same for all coefficients of a transform.
struct Reader {
    coded: TxSize,
    plane: usize,
    size_context: usize,
    dc_context: usize,
}

struct Coefficient {
    row: usize,
    column: usize,
    class: TxClass,
    is_low: bool,
    is_hidden: bool,
}

/// The context for the last level that is not zero, given its number.
#[inline(always)]
fn last_context(coded: TxSize, index: usize) -> usize {
    let area = 1 << (coded.width_log2() + coded.height_log2());
    match index {
        0 => 0,
        _ if index <= area / 8 => 1,
        _ if index <= area / 4 => 2,
        _ => 3,
    }
}

#[inline(always)]
fn split_position(position: usize, coded: TxSize) -> (usize, usize) {
    (position >> coded.width_log2(), position & (coded.width() - 1))
}

#[inline(always)]
fn is_low_frequency(row: usize, column: usize, class: TxClass, plane: usize) -> bool {
    match class {
        TxClass::TwoD => row + column < if plane == 0 { 4 } else { 1 },
        TxClass::Horizontal => column < if plane == 0 { 2 } else { 1 },
        TxClass::Vertical => row < if plane == 0 { 2 } else { 1 },
    }
}

impl LargeLevels {
    /// Reads the rest of a level, if it is as large as the symbols allow. The shifts say how much
    /// smaller the rest is than usual, and how much larger it becomes.
    #[inline]
    fn finish(
        &mut self,
        symbols: &mut impl Symbols,
        level: u32,
        max: u32,
        (shift, doubling): (u32, u32),
        known: u32,
    ) -> u32 {
        const MAX_ZEROS: u32 = 20;
        if level < max - doubling {
            return level;
        }
        let expected = self.average >> shift;
        let bits = expected.checked_ilog2().unwrap_or(0).clamp(1, 6);
        let limit = (bits + 4).min(6);
        let known = known.wrapping_sub(level) >> doubling;
        let mut prefix = 0;
        while prefix < limit && !symbols.code_bit(prefix == known >> bits) {
            prefix += 1;
        }
        let mut base = prefix << bits;
        let mut length = bits;
        if prefix == limit {
            // Each length goes on where the last one ends.
            base = base.wrapping_sub(2 << bits);
            let known_length = known.wrapping_sub(base).checked_ilog2().unwrap_or(0);
            length = bits + 1;
            while length < bits + 1 + MAX_ZEROS && !symbols.code_bit(length == known_length) {
                length += 1;
            }
            base = base.wrapping_add(1 << length);
        }
        let rest = base + symbols.code_bits(length, known.wrapping_sub(base));
        self.average = ((rest << shift) + self.average) >> 1;
        level + (rest << doubling)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagonals() {
        assert_eq!(diagonal_scan(4, 4)[..7], [0, 4, 1, 8, 5, 2, 12]);
        assert_eq!(diagonal_scan(4, 8)[26..], [29, 26, 23, 30, 27, 31]);
        let mut scan = diagonal_scan(32, 8);
        scan.sort();
        assert!(scan.into_iter().eq(0..256));
    }
}
