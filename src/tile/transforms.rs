//! Reads the sizes and types of transforms.

use super::{Block, Coefficients, Tile, TxPart};
use crate::block::{wide_angle, Mode, TxClass, TxSize, TxType};
use crate::error::{DecodeError, Result};
use crate::tables::sizes::{SIZE_GROUPS, TX_PARTITION_GROUPS, TX_PARTITION_TYPE_GROUPS};
use crate::tables::transforms::INTRA_TX_TYPES;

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

/// The types of transforms with one side that is much longer than the other one.
fn long_types(has_long_dct: bool, is_wide: bool) -> [TxType; 4] {
    use TxType::*;
    match (has_long_dct, is_wide) {
        (false, true) => [DctIdentity, AdstIdentity, FlipIdentity, Identity],
        (false, false) => [IdentityDct, IdentityAdst, IdentityFlip, Identity],
        (true, true) => [DctDct, AdstDct, FlipDct, IdentityDct],
        (true, false) => [DctDct, DctAdst, DctFlip, DctIdentity],
    }
}

/// Copied blocks always use the first secondary transform. For the mode they have, that is this
/// number in the list of the most probable ones.
const COPY_SECONDARY_SET: usize = 2;

impl Tile<'_> {
    /// Reads how the luma coefficients of a block are split. Blocks of more than 64 samples have
    /// the same transforms in each square of 64x64 samples.
    pub(super) fn read_transform_sizes(&mut self, block: &Block) -> Result<()> {
        let size = block.size;
        let whole = size.largest_transform();
        let group = usize::from(block.info.skip_coding);
        let is_copy = usize::from(block.info.has_motion());
        self.parts.clear();
        if block.lossless {
            let is_large = size.index() > 0
                && (block.info.skip_coding || is_copy == 1)
                && !block.info.skip
                && self.symbols.flag(
                    &mut self.cdfs.modes.lossless_tx_size[usize::from(SIZE_GROUPS[size.index()])]
                        [is_copy],
                );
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
        if can_split && self.symbols.flag(&mut cdfs.tx_do_partition[group][is_copy][context]) {
            let (can_halve_height, can_halve_width) =
                (whole.can_halve_height(), whole.can_halve_width());
            if can_halve_height && can_halve_width {
                let context = usize::from(TX_PARTITION_TYPE_GROUPS[size.index()]);
                let cdf = &mut cdfs.tx_partition_type[group][is_copy][context];
                partition = 1 + self.symbols.symbol(cdf);
            } else {
                // Only the thinnest blocks can be split into four parts.
                let context = match (size.width(), size.height()) {
                    (4, 4 | 8) | (8, 4) => 0,
                    (4, _) => 1,
                    _ => 2,
                };
                let can_be_four = context > 0 && !self.sequence.transform.reduced_partitions;
                let is_four = can_be_four
                    && self
                        .symbols
                        .flag(&mut cdfs.tx_2or3_partition_type[group][is_copy][context - 1]);
                partition = 2 + usize::from(!can_halve_height) + 2 * usize::from(is_four);
            }
        }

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
        coefficients.secondary = None;
        if block.info.has_motion() {
            coefficients.kind = self.read_copy_type(block, size, count);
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
        coefficients.kind = self.read_primary_type(block, size, count);
        if block.lossless || !self.sequence.transform.intra_secondary {
            return;
        }
        let is_large = size.width().min(size.height()) >= 8;
        let is_sine = coefficients.kind == TxType::AdstAdst;
        let max_count = match is_large {
            false => 8,
            true if is_sine || size.width() * size.height() == 64 => 20,
            true => 32,
        };
        if !(is_sine || coefficients.kind == TxType::DctDct)
            || block.info.mode == Mode::Paeth
            || !(2..=max_count).contains(&count)
        {
            return;
        }
        let cdfs = &mut self.cdfs.modes;
        let number = self.symbols.symbol(&mut cdfs.sec_tx_type[0][size.inner_square()]);
        if number == 0 {
            return;
        }
        let set = if is_large && is_sine {
            self.symbols.symbol(&mut cdfs.most_probable_stx_set_adst)
        } else {
            self.symbols.symbol(&mut cdfs.most_probable_stx_set)
        };
        coefficients.secondary = Some((set, number));
    }

    fn read_primary_type(&mut self, block: &Block, size: TxSize, count: usize) -> TxType {
        use TxType::*;
        if block.info.skip_coding {
            return Identity;
        }
        let reduced = self.header.reduced_transforms;
        if count == 1 || block.lossless || reduced == 2 {
            return DctDct;
        }
        let cdfs = &mut self.cdfs.modes;
        let square = size.inner_square();
        let (is_wide, has_long_dct) = match TxSet::new(size, reduced != 0) {
            TxSet::OnlyDct => return DctDct,
            TxSet::Long64 { is_wide } => (is_wide, true),
            TxSet::Long32 { is_wide } => {
                (is_wide, self.symbols.flag(&mut cdfs.is_long_side_dct[0]))
            }
            set => {
                let number = if set == TxSet::Full {
                    self.symbols.symbol(&mut cdfs.intra_tx_type_set1[square])
                } else {
                    self.symbols.symbol(&mut cdfs.intra_tx_type_set2[square])
                };
                let info = &block.info;
                let mut mode = info.mode;
                if mode.is_directional() {
                    let angle =
                        mode.angle() + 3 * i32::from(info.angle_delta) + LINE_ANGLES[block.line];
                    (mode, _) = wide_angle(mode, size, angle);
                }
                let class = (size.width_log2() + size.height_log2()) / 2 - 2;
                let kind = INTRA_TX_TYPES[class][mode as usize][number];
                return TxType::ALL[usize::from(kind)];
            }
        };
        let number = self.symbols.symbol(&mut cdfs.intra_tx_type_long[square]);
        long_types(has_long_dct, is_wide)[number]
    }

    /// Reads the type of a transform in a copied block.
    fn read_copy_type(&mut self, block: &Block, size: TxSize, count: usize) -> TxType {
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
        let cdfs = &mut self.cdfs.modes;
        let symbols = &mut self.symbols;
        if block.lossless {
            let is_identity =
                size != TxSize::T4X4 || symbols.flag(&mut cdfs.lossless_inter_tx_type);
            return if is_identity { Identity } else { DctDct };
        }
        // The diagonal of the last coefficient, if they were in rows.
        let coded = size.coded();
        let last = count - 1;
        let diagonal = (last >> coded.width_log2()) + (last & (coded.width() - 1));
        let context = match diagonal {
            0..=1 => 1,
            _ if diagonal > coded.width() + coded.height() - 4 => 2,
            _ => 0,
        };
        let square = size.inner_square();
        let set = TxSet::for_copy(size, self.header.reduced_transforms);
        let (is_wide, has_long_dct) = match set {
            TxSet::OnlyDct => return DctDct,
            TxSet::DctIdentity => {
                let is_dct = symbols.flag(&mut cdfs.inter_tx_type_set3[context][square]);
                return if is_dct { DctDct } else { Identity };
            }
            TxSet::DctIdentityMixed => {
                let number = symbols.symbol(&mut cdfs.inter_tx_type_set4[context][square]);
                return [DctDct, DctIdentity, IdentityDct, Identity][number];
            }
            TxSet::Full | TxSet::Reduced if square < 2 => {
                return if symbols.flag(&mut cdfs.inter_tx_type_set1[context][square]) {
                    ALL[8 + symbols.symbol(&mut cdfs.inter_tx_type_offset_set1[context])]
                } else {
                    ALL[symbols.symbol(&mut cdfs.inter_tx_type_index_set1[context])]
                };
            }
            TxSet::Full | TxSet::Reduced => {
                return if symbols.flag(&mut cdfs.inter_tx_type_set2[context]) {
                    MANY[8 + symbols.symbol(&mut cdfs.inter_tx_type_offset_set2[context])]
                } else {
                    MANY[symbols.symbol(&mut cdfs.inter_tx_type_index_set2[context])]
                };
            }
            TxSet::Long64 { is_wide } => (is_wide, true),
            TxSet::Long32 { is_wide } => (is_wide, symbols.flag(&mut cdfs.is_long_side_dct[1])),
        };
        let number = symbols.symbol(&mut cdfs.inter_tx_type_long[context][square]);
        long_types(has_long_dct, is_wide)[number]
    }

    /// The type of the transforms in color planes, which is not in the stream.
    pub(super) fn chroma_transform_type(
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
