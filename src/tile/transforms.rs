//! Reads the sizes and types of transforms.

use super::{Block, Coder, Coefficients, Tile, TxPart};
use crate::block::{wide_angle, Mode, TxClass, TxSize, TxType};
use crate::error::{DecodeError, Result};
use crate::tables::sizes::{SIZE_GROUPS, TX_PARTITION_GROUPS, TX_PARTITION_TYPE_GROUPS};
use crate::tables::transforms::INTRA_TX_TYPES;
use crate::transform::secondary_limit;

/// How much the distance of the reference samples changes the direction, in degrees.
pub(super) const LINE_ANGLES: [i32; 4] = [0, 1, -1, 0];

/// Which transform types a block of some size can have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TxSet {
    OnlyDct,
    /// The long side always has a cosine transform. The types are different for blocks that are
    /// wide and those that are high.
    Long64 {
        is_wide: bool,
    },
    /// The long side can also go without a transform.
    Long32 {
        is_wide: bool,
    },
    Full,
    Reduced,
    /// For copied blocks: no or a cosine transform in both directions.
    DctIdentity,
    /// Like `DctIdentity`, but the directions can be different.
    DctIdentityMixed,
}

impl TxSet {
    fn new(size: TxSize, is_reduced: bool) -> Self {
        let is_wide = size.width() > size.height();
        match (size.inner_square(), size.outer_square()) {
            (3.., 4) => TxSet::OnlyDct,
            (_, 4) => TxSet::Long64 { is_wide },
            (3, 3) => TxSet::OnlyDct,
            (_, 3) => TxSet::Long32 { is_wide },
            _ if is_reduced => TxSet::Reduced,
            _ => TxSet::Full,
        }
    }

    /// The types that a block can have if it is a copy.
    fn for_copy(size: TxSize, reduced: u8) -> Self {
        match TxSet::new(size, false) {
            TxSet::OnlyDct if size.outer_square() == 3 => TxSet::DctIdentity,
            TxSet::Full if reduced == 3 => TxSet::DctIdentityMixed,
            TxSet::Full if reduced != 0 => TxSet::DctIdentity,
            set => set,
        }
    }

    fn contains(self, kind: TxType) -> bool {
        use TxType::*;
        let has_long_dct = |is_wide| match is_wide {
            true => matches!(kind, DctDct | AdstDct | FlipDct | IdentityDct),
            false => matches!(kind, DctDct | DctAdst | DctFlip | DctIdentity),
        };
        match self {
            TxSet::OnlyDct => kind == DctDct,
            TxSet::Long64 { is_wide } => has_long_dct(is_wide),
            TxSet::Long32 { is_wide } => {
                has_long_dct(is_wide)
                    || kind == Identity
                    || match is_wide {
                        true => matches!(kind, DctIdentity | AdstIdentity | FlipIdentity),
                        false => matches!(kind, IdentityDct | IdentityAdst | IdentityFlip),
                    }
            }
            TxSet::DctIdentity => matches!(kind, DctDct | Identity),
            TxSet::DctIdentityMixed => {
                matches!(kind, DctDct | Identity | DctIdentity | IdentityDct)
            }
            TxSet::Full | TxSet::Reduced => true,
        }
    }
}

/// The types that a luma transform can have.
#[derive(Clone, Copy, Debug)]
pub(crate) enum TypeChoice {
    OnlyDct,
    /// One of the types from `long_types`. The long side can lack a cosine transform.
    Long {
        square: usize,
        is_wide: bool,
        can_lack_dct: bool,
    },
    /// One of the types with these numbers. In the reduced set, there are only the first two.
    Listed {
        square: usize,
        kinds: &'static [u8; 7],
        is_reduced: bool,
    },
}

/// The types of transforms with one side that is much longer than the other one.
pub(crate) fn long_types(has_long_dct: bool, is_wide: bool) -> [TxType; 4] {
    use TxType::*;
    match (has_long_dct, is_wide) {
        (false, true) => [DctIdentity, AdstIdentity, FlipIdentity, Identity],
        (false, false) => [IdentityDct, IdentityAdst, IdentityFlip, Identity],
        (true, true) => [DctDct, AdstDct, FlipDct, IdentityDct],
        (true, false) => [DctDct, DctAdst, DctFlip, DctIdentity],
    }
}

/// The context for the type of a transform with some coefficients in a copied block.
pub(crate) fn copy_type_context(size: TxSize, count: usize) -> usize {
    // The diagonal of the last coefficient, if they were in rows.
    let coded = size.coded();
    let last = count - 1;
    let diagonal = (last >> coded.width_log2()) + (last & (coded.width() - 1));
    match diagonal {
        0..=1 => 1,
        _ if diagonal > coded.width() + coded.height() - 4 => 2,
        _ => 0,
    }
}

/// Copied blocks always use the first secondary transform. For the mode they have, that is this
/// number in the list of the most probable ones.
const COPY_SECONDARY_SET: usize = 2;

impl<S: Coder> Tile<'_, S> {
    /// Reads how the luma coefficients of a block are split. Blocks of more than 64 samples have
    /// the same transforms in each square of 64x64 samples.
    pub(super) fn read_transform_sizes(&mut self, block: &mut Block) -> Result<()> {
        let size = block.size;
        let whole = size.largest_transform();
        let group = usize::from(block.info.skip_coding);
        let is_copy = usize::from(block.info.has_motion());
        self.parts.clear();
        if block.lossless {
            let context = usize::from(SIZE_GROUPS[size.index()]);
            let cdf = &mut self.cdfs.modes.lossless_tx_size[context][is_copy];
            let is_large = size.index() > 0
                && (block.info.skip_coding || is_copy == 1)
                && !block.info.skip
                && self.symbols.code_flag(cdf, block.tx_partition == 0);
            let step = if is_large { whole.coded() } else { TxSize::T4X4 };
            for row in (0..whole.rows()).step_by(step.rows()) {
                for column in (0..whole.columns()).step_by(step.columns()) {
                    self.parts.push(TxPart { row, column, size: step, after_first: false });
                }
            }
            return Ok(());
        }

        let can_split = size.index() > 0
            && self.header.select_transform_size
            && !block.info.skip
            && size.width() <= 64
            && size.height() <= 64;
        let cdfs = &mut self.cdfs.modes;
        let context = usize::from(TX_PARTITION_GROUPS[size.index()]);
        let mut partition = 0;
        let known = block.tx_partition;
        let cdf = &mut cdfs.tx_do_partition[group][is_copy][context];
        if can_split && self.symbols.code_flag(cdf, known > 0) {
            let (can_halve_height, can_halve_width) =
                (whole.can_halve_height(), whole.can_halve_width());
            if can_halve_height && can_halve_width {
                let context = usize::from(TX_PARTITION_TYPE_GROUPS[size.index()]);
                let cdf = &mut cdfs.tx_partition_type[group][is_copy][context];
                partition = 1 + self.symbols.code(cdf, known.wrapping_sub(1));
            } else {
                // Only the thinnest blocks can be split into four parts.
                let context = match (size.width(), size.height()) {
                    (4, 4 | 8) | (8, 4) => 0,
                    (4, _) => 1,
                    _ => 2,
                };
                let is_four = context > 0 && !self.sequence.transform.reduced_partitions && {
                    let cdf = &mut cdfs.tx_2or3_partition_type[group][is_copy][context - 1];
                    self.symbols.code_flag(cdf, known > 3)
                };
                partition = 2 + usize::from(!can_halve_height) + 2 * usize::from(is_four);
            }
        }

        block.tx_partition = partition;

        // The place and size of each part, in quarters of the whole.
        let parts: &[[usize; 4]] = match partition {
            0 => &[[0, 0, 4, 4]],
            1 => &[[0, 0, 2, 2], [0, 2, 2, 2], [2, 0, 2, 2], [2, 2, 2, 2]],
            2 => &[[0, 0, 2, 4], [2, 0, 2, 4]],
            3 => &[[0, 0, 4, 2], [0, 2, 4, 2]],
            4 => &[[0, 0, 1, 4], [1, 0, 1, 4], [2, 0, 1, 4], [3, 0, 1, 4]],
            5 => &[[0, 0, 4, 1], [0, 1, 4, 1], [0, 2, 4, 1], [0, 3, 4, 1]],
            6 => &[[0, 0, 1, 2], [0, 2, 1, 2], [1, 0, 2, 4], [3, 0, 1, 2], [3, 2, 1, 2]],
            _ => &[[0, 0, 2, 1], [2, 0, 2, 1], [0, 1, 4, 2], [0, 3, 2, 1], [2, 3, 2, 1]],
        };
        for (i, &[row, column, rows, columns]) in parts.iter().enumerate() {
            let (width, height) = (columns * whole.width() / 4, rows * whole.height() / 4);
            if width < 4 || height < 4 {
                return Err(DecodeError::Invalid("a transform is too small"));
            }
            self.parts.push(TxPart {
                row: row * whole.rows() / 4,
                column: column * whole.columns() / 4,
                size: TxSize::new(width.ilog2() as usize, height.ilog2() as usize),
                after_first: partition >= 6 && i > 0,
            });
        }
        Ok(())
    }

    /// Reads the type of a luma transform with `coefficients.count` coefficients.
    pub(super) fn read_transform_type(
        &mut self,
        block: &Block,
        size: TxSize,
        coefficients: &mut Coefficients,
    ) {
        let count = coefficients.count;
        let known = coefficients.secondary.take();
        if block.info.has_motion() {
            coefficients.kind = self.read_copy_type(block, size, count, coefficients.kind);
            let is_large = size.width().min(size.height()) >= 16;
            if coefficients.kind == TxType::DctDct
                && is_large
                && (4..=32).contains(&count)
                && self.sequence.transform.inter_secondary
                && !block.lossless
            {
                let cdf = &mut self.cdfs.modes.sec_tx_type[1][size.inner_square()];
                let number = self.symbols.symbol(cdf);
                coefficients.secondary = (number > 0).then_some((COPY_SECONDARY_SET, number));
            }
            return;
        }
        coefficients.kind = self.read_primary_type(block, size, count, coefficients.kind);
        if block.lossless || !self.sequence.transform.intra_secondary {
            return;
        }
        let is_large = size.width().min(size.height()) >= 8;
        let is_sine = coefficients.kind == TxType::AdstAdst;
        if !(is_sine || coefficients.kind == TxType::DctDct)
            || block.info.mode == Mode::Paeth
            || !(2..=secondary_limit(size, coefficients.kind)).contains(&count)
        {
            return;
        }
        let cdfs = &mut self.cdfs.modes;
        let (known_set, known) = known.unwrap_or_default();
        let number = self.symbols.code(&mut cdfs.sec_tx_type[0][size.inner_square()], known);
        if number == 0 {
            return;
        }
        let set = if is_large && is_sine {
            self.symbols.code(&mut cdfs.most_probable_stx_set_adst, known_set)
        } else {
            self.symbols.code(&mut cdfs.most_probable_stx_set, known_set)
        };
        coefficients.secondary = Some((set, number));
    }

    fn read_primary_type(
        &mut self,
        block: &Block,
        size: TxSize,
        count: usize,
        known: TxType,
    ) -> TxType {
        if block.info.skip_coding {
            return TxType::Identity;
        }
        if count == 1 {
            return TxType::DctDct;
        }
        let choice = self.type_choice(block, size);
        let cdfs = &mut self.cdfs.modes;
        match choice {
            TypeChoice::OnlyDct => TxType::DctDct,
            TypeChoice::Long { square, is_wide, can_lack_dct } => {
                let has_dct = long_types(true, is_wide).contains(&known);
                let cdf = &mut cdfs.is_long_side_dct[0];
                let has_dct = !can_lack_dct || self.symbols.code_flag(cdf, has_dct);
                let kinds = long_types(has_dct, is_wide);
                let known = S::index_of(kinds.len(), |number| kinds[number] == known);
                kinds[self.symbols.code(&mut cdfs.intra_tx_type_long[square], known)]
            }
            TypeChoice::Listed { square, kinds, is_reduced } => {
                let kind = |number: usize| TxType::ALL[usize::from(kinds[number])];
                let known = S::index_of(kinds.len(), |number| kind(number) == known);
                kind(match is_reduced {
                    false => self.symbols.code(&mut cdfs.intra_tx_type_set1[square], known),
                    true => self.symbols.code(&mut cdfs.intra_tx_type_set2[square], known),
                })
            }
        }
    }

    /// Which types a luma transform with more than one coefficient can have, if the block has no
    /// motion.
    pub fn type_choice(&self, block: &Block, size: TxSize) -> TypeChoice {
        let reduced = self.header.reduced_transforms;
        if block.lossless || reduced == 2 {
            return TypeChoice::OnlyDct;
        }
        let square = size.inner_square();
        let set = TxSet::new(size, reduced != 0);
        match set {
            TxSet::OnlyDct => TypeChoice::OnlyDct,
            TxSet::Long64 { is_wide } => TypeChoice::Long { square, is_wide, can_lack_dct: false },
            TxSet::Long32 { is_wide } => TypeChoice::Long { square, is_wide, can_lack_dct: true },
            _ => {
                let class = (size.width_log2() + size.height_log2()) / 2 - 2;
                let kinds = &INTRA_TX_TYPES[class][self.mode_for_transforms(block, size) as usize];
                TypeChoice::Listed { square, kinds, is_reduced: set == TxSet::Reduced }
            }
        }
    }

    /// The luma mode that decides about transforms. It depends on the angle of the prediction.
    pub fn mode_for_transforms(&self, block: &Block, size: TxSize) -> Mode {
        let info = &block.info;
        if !info.mode.is_directional() {
            return info.mode;
        }
        let angle = info.mode.angle() + 3 * i32::from(info.angle_delta) + LINE_ANGLES[block.line];
        wide_angle(info.mode, size, angle).0
    }

    /// Reads the type of a transform in a copied block.
    pub fn read_copy_type(
        &mut self,
        block: &Block,
        size: TxSize,
        count: usize,
        known: TxType,
    ) -> TxType {
        use TxType::*;
        const ALL: [TxType; 16] = [
            Identity,
            DctIdentity,
            IdentityDct,
            AdstIdentity,
            IdentityAdst,
            FlipIdentity,
            IdentityFlip,
            DctDct,
            AdstDct,
            DctAdst,
            FlipDct,
            DctFlip,
            AdstAdst,
            FlipFlip,
            AdstFlip,
            FlipAdst,
        ];
        /// For larger transforms.
        const MANY: [TxType; 12] = [
            Identity,
            DctIdentity,
            IdentityDct,
            DctDct,
            AdstDct,
            DctAdst,
            FlipDct,
            DctFlip,
            AdstAdst,
            FlipFlip,
            AdstFlip,
            FlipAdst,
        ];
        const MIXED: [TxType; 4] = [DctDct, DctIdentity, IdentityDct, Identity];
        let cdfs = &mut self.cdfs.modes;
        let symbols = &mut self.symbols;
        if block.lossless {
            let is_identity = size != TxSize::T4X4
                || symbols.code_flag(&mut cdfs.lossless_inter_tx_type, known == Identity);
            return if is_identity { Identity } else { DctDct };
        }
        let context = copy_type_context(size, count);
        let place = |kinds: &[TxType]| S::index_of(kinds.len(), |number| kinds[number] == known);
        let square = size.inner_square();
        let set = TxSet::for_copy(size, self.header.reduced_transforms);
        let (is_wide, has_long_dct) = match set {
            TxSet::OnlyDct => return DctDct,
            TxSet::DctIdentity => {
                let cdf = &mut cdfs.inter_tx_type_set3[context][square];
                let is_dct = symbols.code_flag(cdf, known == DctDct);
                return if is_dct { DctDct } else { Identity };
            }
            TxSet::DctIdentityMixed => {
                let cdf = &mut cdfs.inter_tx_type_set4[context][square];
                return MIXED[symbols.code(cdf, place(&MIXED))];
            }
            TxSet::Full | TxSet::Reduced if square < 2 => {
                let known = place(&ALL);
                let cdf = &mut cdfs.inter_tx_type_set1[context][square];
                return ALL[if symbols.code_flag(cdf, known >= 8) {
                    let cdf = &mut cdfs.inter_tx_type_offset_set1[context];
                    8 + symbols.code(cdf, known.saturating_sub(8))
                } else {
                    symbols.code(&mut cdfs.inter_tx_type_index_set1[context], known)
                }];
            }
            TxSet::Full | TxSet::Reduced => {
                let known = place(&MANY);
                let cdf = &mut cdfs.inter_tx_type_set2[context];
                return MANY[if symbols.code_flag(cdf, known >= 8) {
                    let cdf = &mut cdfs.inter_tx_type_offset_set2[context];
                    8 + symbols.code(cdf, known.saturating_sub(8))
                } else {
                    symbols.code(&mut cdfs.inter_tx_type_index_set2[context], known)
                }];
            }
            TxSet::Long64 { is_wide } => (is_wide, true),
            TxSet::Long32 { is_wide } => {
                let has_dct = long_types(true, is_wide).contains(&known);
                (is_wide, symbols.code_flag(&mut cdfs.is_long_side_dct[1], has_dct))
            }
        };
        let kinds = long_types(has_long_dct, is_wide);
        kinds[symbols.code(&mut cdfs.inter_tx_type_long[context][square], place(&kinds))]
    }

    /// The type of the transforms in color planes, which is not in the stream.
    pub fn chroma_transform_type(
        &self,
        block: &Block,
        (x, y): (usize, usize),
        size: TxSize,
    ) -> TxType {
        if block.info.has_motion() {
            // The type of the luma transform at the same place, if it is in this block.
            let (shift_x, shift_y) = self.layout.shifts();
            let place = ((y << shift_y).max(block.row), (x << shift_x).max(block.column));
            let luma = self.output.transforms[0][place];
            if block.lossless {
                if (luma.width, luma.height) != (4, 4) {
                    return TxType::Identity;
                }
                // Blocks that share their color with earlier ones use only their first transform.
                let starts_chroma = block
                    .chroma
                    .is_some_and(|chroma| (chroma.row, chroma.column) == (block.row, block.column));
                return if self.header.inter.is_some() && starts_chroma {
                    luma.kind
                } else {
                    self.output.transforms[0][(block.row, block.column)].kind
                };
            }
            let set = TxSet::for_copy(size, 0);
            // Some types are only for small transforms.
            let is_possible = set.contains(luma.kind)
                && !(set == TxSet::Full
                    && size.inner_square() == 2
                    && luma.kind.class() != TxClass::TwoD
                    && !matches!(luma.kind, TxType::DctIdentity | TxType::IdentityDct));
            let is_used = is_possible && !self.sequence.transform.chroma_dct_only;
            return if is_used { luma.kind } else { TxType::DctDct };
        }
        if block.lossless {
            return if block.info.skip_coding { TxType::Identity } else { TxType::DctDct };
        }
        if self.sequence.transform.chroma_dct_only || block.from_luma.is_some() {
            return TxType::DctDct;
        }
        let mut mode = block.chroma_mode;
        if mode.is_directional() {
            let angle = mode.angle() + 3 * i32::from(block.chroma_angle_delta);
            (mode, _) = wide_angle(mode, size, angle);
        }
        let kind = mode.transform_type();
        let set = TxSet::new(size, false);
        if set.contains(kind) {
            kind
        } else {
            TxType::DctDct
        }
    }
}
