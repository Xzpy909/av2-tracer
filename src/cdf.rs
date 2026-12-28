//! How likely each value of each symbol is. The decoder adapts these numbers as it goes.
//!
//! A row for a symbol with N possible values holds N - 1 probabilities, then a number for how fast
//! they adapt, and a counter for how often the symbol was read.

use crate::tables::coeff_cdfs::COEFFS;
use crate::tables::filters::FILTERS;
use crate::tables::mode_cdfs::{MODES, REDUCED_TX_PARTITION_TYPE};
use crate::tables::vector_cdfs::VECTORS;

/// Groups of rows with probabilities.
trait Rows {
    /// Changes all rows with the help of those of another group.
    fn combine(&mut self, other: &Self, change: &mut impl FnMut(&mut [u16], &[u16]));
}

impl<const N: usize> Rows for [u16; N] {
    fn combine(&mut self, other: &Self, change: &mut impl FnMut(&mut [u16], &[u16])) {
        change(self, other);
    }
}

impl<T: Rows, const N: usize> Rows for [T; N] {
    fn combine(&mut self, other: &Self, change: &mut impl FnMut(&mut [u16], &[u16])) {
        self.iter_mut().zip(other).for_each(|(rows, other)| rows.combine(other, change));
    }
}

/// Declares symbols with their rows.
macro_rules! rows {
    ($(#[$doc:meta])* $name:ident { $($(#[$note:meta])* pub $symbol:ident: $rows:ty,)* }) => {
        $(#[$doc])*
        #[derive(Clone)]
        pub(crate) struct $name {
            $($(#[$note])* pub $symbol: $rows,)*
        }

        impl Rows for $name {
            fn combine(&mut self, other: &Self, change: &mut impl FnMut(&mut [u16], &[u16])) {
                $(self.$symbol.combine(&other.$symbol, change);)*
            }
        }
    };
}

rows! {
    /// Symbols that describe blocks. The names are those of the syntax elements in the
    /// specification.
    ModeCdfs {
        pub do_split: [[[u16; 3]; 64]; 2],
        pub do_square_split: [[[u16; 3]; 8]; 2],
        pub rect_type: [[[u16; 3]; 64]; 2],
        pub do_ext_partition: [[[u16; 3]; 64]; 2],
        pub do_uneven_4way: [[[u16; 3]; 64]; 2],
        pub y_mode_set: [u16; 5],
        pub y_mode_index: [[u16; 9]; 3],
        pub y_mode_offset: [[u16; 7]; 3],
        pub use_dpcm_y: [u16; 3],
        pub dpcm_mode_y: [u16; 3],
        pub use_dpcm_uv: [u16; 3],
        pub dpcm_mode_uv: [u16; 3],
        pub fsc_mode: [[[u16; 3]; 6]; 4],
        pub mrl_index: [[u16; 5]; 3],
        pub mrl_sec_index: [[u16; 3]; 3],
        pub uv_mode: [[u16; 9]; 2],
        pub is_cfl: [[u16; 3]; 3],
        pub cfl_index: [u16; 3],
        pub cfl_mhccp: [u16; 3],
        pub cfl_mh_dir: [[u16; 4]; 4],
        pub cfl_sign: [u16; 9],
        pub cfl_alpha: [[u16; 9]; 6],
        pub use_dip: [[u16; 3]; 3],
        pub dip_mode: [u16; 7],
        pub intrabc: [[u16; 3]; 3],
        pub intrabc_mode: [u16; 3],
        pub intrabc_precision: [u16; 3],
        pub morph_pred: [[u16; 3]; 3],
        pub skip: [[u16; 3]; 6],
        pub segment_id: [[u16; 9]; 3],
        pub segment_id_ext: [[u16; 9]; 3],
        pub seg_id_ext_flag: [[u16; 3]; 3],
        pub delta_q: [u16; 9],
        pub palette_y_mode: [u16; 3],
        pub palette_y_size: [u16; 8],
        pub identity_row_y: [[u16; 4]; 4],
        pub palette_color_2: [[u16; 3]; 5],
        pub palette_color_3: [[u16; 4]; 5],
        pub palette_color_4: [[u16; 5]; 5],
        pub palette_color_5: [[u16; 6]; 5],
        pub palette_color_6: [[u16; 7]; 5],
        pub palette_color_7: [[u16; 8]; 5],
        pub palette_color_8: [[u16; 9]; 5],
        pub tx_do_partition: [[[[u16; 3]; 9]; 2]; 2],
        pub tx_partition_type: [[[[u16; 8]; 14]; 2]; 2],
        pub tx_2or3_partition_type: [[[[u16; 3]; 2]; 2]; 2],
        pub lossless_tx_size: [[[u16; 3]; 2]; 4],
        pub intra_tx_type_long: [[u16; 5]; 4],
        pub is_long_side_dct: [[u16; 3]; 2],
        pub intra_tx_type_set1: [[u16; 8]; 3],
        pub intra_tx_type_set2: [[u16; 3]; 3],
        pub inter_tx_type_long: [[[u16; 5]; 4]; 3],
        pub inter_tx_type_set1: [[[u16; 3]; 2]; 3],
        pub inter_tx_type_set2: [[u16; 3]; 3],
        pub inter_tx_type_set3: [[[u16; 3]; 4]; 3],
        pub inter_tx_type_set4: [[[u16; 5]; 4]; 3],
        pub inter_tx_type_index_set1: [[u16; 9]; 3],
        pub inter_tx_type_index_set2: [[u16; 9]; 3],
        pub inter_tx_type_offset_set1: [[u16; 9]; 3],
        pub inter_tx_type_offset_set2: [[u16; 5]; 3],
        pub lossless_inter_tx_type: [u16; 3],
        pub sec_tx_type: [[[u16; 5]; 5]; 2],
        pub most_probable_stx_set: [u16; 8],
        pub most_probable_stx_set_adst: [u16; 5],
        pub cctx_type: [u16; 8],
        pub bru_mode: [u16; 4],
        pub region_type: [[u16; 3]; 4],
        pub segment_id_predicted: [[u16; 3]; 3],
        pub is_inter: [[u16; 3]; 4],
        pub skip_mode: [[u16; 3]; 3],
        pub tip_mode: [[u16; 3]; 3],
        pub tip_pred_mode: [u16; 3],
        pub comp_mode: [[u16; 3]; 5],
        pub comp_ref0: [[[u16; 3]; 6]; 3],
        pub comp_ref1: [[[[u16; 3]; 6]; 2]; 3],
        pub single_ref: [[[u16; 3]; 6]; 3],
        pub single_mode: [[u16; 4]; 5],
        pub is_joint: [[u16; 3]; 2],
        pub compound_mode_non_joint: [[u16; 6]; 5],
        pub compound_mode_same_refs: [[u16; 5]; 5],
        pub use_optflow: [[u16; 3]; 2],
        pub use_refinemv: [[u16; 3]; 24],
        pub is_warp: [[u16; 3]; 5],
        pub warp_mv: [u16; 3],
        pub warp_idx: [[u16; 3]; 3],
        pub warp_with_mvd: [u16; 3],
        pub warp_precision: [[u16; 3]; 29],
        pub warp_delta_param_low: [[u16; 9]; 2],
        pub warp_delta_param_high: [[u16; 9]; 2],
        pub warp_delta_param_sign: [u16; 3],
        pub use_local_warp: [[u16; 3]; 4],
        pub use_extend_warp: [[u16; 3]; 3],
        pub use_amvd: [[[u16; 3]; 3]; 9],
        pub mv_joint_adaptive: [u16; 5],
        pub amvd_indices: [[u16; 9]; 2],
        pub jmvd_scale_mode: [u16; 6],
        pub jmvd_adaptive_scale_mode: [u16; 4],
        pub use_most_probable_precision: [[u16; 3]; 3],
        pub pb_mv_precision: [[[u16; 4]; 3]; 2],
        pub use_bawp: [u16; 3],
        pub use_bawp_chroma: [u16; 3],
        pub explicit_bawp: [[u16; 3]; 3],
        pub explicit_bawp_scale: [u16; 3],
        pub cwp_idx: [[u16; 3]; 4],
        pub drl_mode: [[[u16; 3]; 5]; 3],
        pub tip_drl_mode: [[u16; 3]; 3],
        pub skip_drl_mode: [[u16; 3]; 3],
        pub interp_filter: [[u16; 4]; 16],
        pub inter_intra: [[u16; 3]; 4],
        pub inter_intra_mode: [[u16; 5]; 4],
        pub warp_inter_intra: [[u16; 3]; 4],
        pub wedge_inter_intra: [u16; 3],
        pub wedge_quad: [u16; 5],
        pub wedge_angle: [[u16; 6]; 4],
        pub wedge_dist1: [u16; 5],
        pub wedge_dist2: [u16; 4],
        pub comp_group_idx: [[u16; 3]; 12],
        pub compound_type: [u16; 3],
    }
}

rows! {
    /// Symbols that say how a motion vector differs from the expected one. The numbers after `shell`
    /// stand for the precision of the vector.
    VectorCdfs {
        pub joint_shell_set: [u16; 3],
        pub joint_shell0_class0: [u16; 6],
        pub joint_shell0_class1: [u16; 7],
        pub joint_shell1_class0: [u16; 7],
        pub joint_shell1_class1: [u16; 7],
        pub joint_shell3_class0: [u16; 8],
        pub joint_shell3_class1: [u16; 8],
        pub joint_shell4_class0: [u16; 8],
        pub joint_shell4_class1: [u16; 9],
        pub joint_shell5_class0: [u16; 9],
        pub joint_shell5_class1: [u16; 9],
        pub joint_shell6_class0: [u16; 9],
        pub joint_shell6_class1: [u16; 9],
        pub joint_shell_last_two_classes: [u16; 3],
        pub shell_offset_low_class: [[u16; 3]; 2],
        pub shell_offset_class2: [u16; 3],
        pub shell_offset_other_class: [[u16; 3]; 16],
        pub col_mv_greater: [[u16; 3]; 2],
        pub col_mv_index: [[u16; 3]; 4],
    }
}

rows! {
    /// Symbols of transform coefficients.
    CoeffCdfs {
        pub txb_skip: [[[[u16; 3]; 10]; 5]; 2],
        pub v_txb_skip: [[u16; 3]; 12],
        pub eob_pt_16: [[u16; 6]; 3],
        pub eob_pt_32: [[u16; 7]; 3],
        pub eob_pt_64: [[u16; 8]; 3],
        pub eob_pt_128: [[u16; 9]; 3],
        pub eob_pt_256: [[u16; 9]; 3],
        pub eob_pt_512: [[u16; 9]; 3],
        pub eob_pt_1024: [[u16; 9]; 3],
        pub eob_extra: [u16; 3],
        pub dc_sign: [[[[u16; 3]; 3]; 2]; 2],
        pub coeff_base: [[[[u16; 5]; 2]; 20]; 5],
        pub coeff_base_eob: [[[u16; 4]; 4]; 5],
        pub coeff_base_lf: [[[[u16; 7]; 2]; 33]; 5],
        pub coeff_base_lf_eob: [[[u16; 6]; 4]; 5],
        pub coeff_base_uv: [[u16; 5]; 12],
        pub coeff_base_eob_uv: [[u16; 4]; 4],
        pub coeff_base_lf_uv: [[u16; 7]; 12],
        pub coeff_base_lf_eob_uv: [[u16; 6]; 4],
        pub coeff_base_ph: [[u16; 5]; 5],
        pub coeff_base_bob: [[[u16; 4]; 3]; 3],
        pub coeff_br: [[u16; 5]; 7],
        pub coeff_br_lf: [[u16; 5]; 14],
        pub coeff_br_uv: [[u16; 5]; 4],
        pub coeff_base_idtx: [[[u16; 5]; 7]; 3],
        pub coeff_br_idtx: [[[u16; 5]; 7]; 3],
        pub idtx_sign: [[[u16; 3]; 9]; 3],
    }
}

rows! {
    /// Symbols that say where to use filters.
    FilterCdfs {
        pub use_gdf: [u16; 3],
        pub cdef_index0: [[u16; 3]; 4],
        pub cdef_index_minus1_with3: [u16; 3],
        pub cdef_index_minus1_with4: [u16; 4],
        pub cdef_index_minus1_with5: [u16; 5],
        pub cdef_index_minus1_with6: [u16; 6],
        pub cdef_index_minus1_with7: [u16; 7],
        pub cdef_index_minus1_with8: [u16; 8],
        pub ccso_blk: [[[u16; 3]; 4]; 3],
        pub use_wiener_ns: [u16; 3],
        pub use_pc_wiener: [u16; 3],
        pub flex_restoration_type: [[[u16; 3]; 3]; 2],
        pub wiener_ns_length: [[u16; 3]; 2],
        pub wiener_ns_uv_sym: [u16; 3],
        pub wiener_ns_base: [u16; 5],
    }
}

/// The probabilities of all symbols.
#[derive(Clone)]
pub(crate) struct Cdfs {
    pub modes: ModeCdfs,
    pub coeffs: CoeffCdfs,
    pub filters: FilterCdfs,
    /// For blocks that copy from the same frame.
    pub block_vectors: VectorCdfs,
    pub vectors: VectorCdfs,
}

impl Cdfs {
    /// The numbers to start with, given the quantizer index of the frame.
    pub fn new(base_index: usize, reduced_partitions: bool) -> Self {
        let set = match base_index {
            0..=90 => 0,
            91..=140 => 1,
            141..=190 => 2,
            _ => 3,
        };
        let mut modes = MODES.clone();
        if reduced_partitions {
            modes.tx_partition_type = REDUCED_TX_PARTITION_TYPE;
        }
        Cdfs {
            modes,
            coeffs: COEFFS[set].clone(),
            filters: FILTERS.clone(),
            block_vectors: VECTORS.clone(),
            vectors: VECTORS.clone(),
        }
    }
}

/// The number that stands for a probability of one.
const ONE: u32 = 1 << 15;

impl Cdfs {
    /// Changes all rows. The numbers are split into the probabilities, the rate and the counter.
    fn combine(&mut self, other: &Self, mut change: impl FnMut(&mut [u16], &[u16])) {
        self.modes.combine(&other.modes, &mut change);
        self.coeffs.combine(&other.coeffs, &mut change);
        self.filters.combine(&other.filters, &mut change);
        self.block_vectors.combine(&other.block_vectors, &mut change);
        self.vectors.combine(&other.vectors, &mut change);
    }

    /// Mixes in an eighth of other probabilities.
    pub fn blend(&mut self, other: &Self) {
        self.combine(other, |row, other| {
            let [probabilities @ .., _, count] = row else { return };
            for (value, &other) in probabilities.iter_mut().zip(other) {
                let rest = ONE - u32::from(other) + 7 * (ONE - u32::from(*value));
                *value = (ONE - ((rest + 4) >> 3)) as u16;
            }
            *count = (other[other.len() - 1] + 7 * *count + 4) >> 3;
        });
    }

    /// The probabilities at the end of a frame, from those at the end of its tiles.
    pub fn average(tiles: &[Cdfs]) -> Option<Cdfs> {
        let mut average = tiles.first()?.clone();
        let shift = tiles.len().ilog2();
        let first = average.clone();
        average.combine(&first, |row, _| {
            let [probabilities @ .., _, count] = row else { return };
            probabilities.fill(ONE as u16);
            *count = 0;
        });
        for tile in &tiles[..1 << shift] {
            average.combine(tile, |row, tile| {
                let [probabilities @ .., _, count] = row else { return };
                for (value, &tile) in probabilities.iter_mut().zip(tile) {
                    *value -= (ONE as u16 - tile) >> shift;
                }
                *count += tile[tile.len() - 1] >> shift;
            });
        }
        Some(average)
    }

    /// Makes the probabilities ready for another frame, where they adapt faster again.
    pub fn forget_some_uses(&mut self) {
        let other = self.clone();
        self.combine(&other, |row, _| {
            if let Some(count) = row.last_mut() {
                *count = (3 * *count) >> 2;
            }
        });
    }
}
