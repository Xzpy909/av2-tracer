//! How likely each value of each symbol is. The decoder adapts these numbers as it goes.
//!
//! A row for a symbol with N possible values holds N - 1 probabilities, then a number for how fast
//! they adapt, and a counter for how often the symbol was read.

use crate::tables::coeff_cdfs::COEFFS;
use crate::tables::filters::FILTERS;
use crate::tables::mode_cdfs::{MODES, REDUCED_TX_PARTITION_TYPE};
use crate::tables::vector_cdfs::VECTORS;

/// Symbols that describe blocks. The names are those of the syntax elements in the
/// specification.
#[derive(Clone)]
pub(crate) struct ModeCdfs {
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
}

/// Symbols that say how a motion vector differs from the expected one. The numbers after `shell`
/// stand for the precision of the vector.
#[derive(Clone)]
pub(crate) struct VectorCdfs {
    pub joint_shell_set: [u16; 3],
    pub joint_shell3_class0: [u16; 8],
    pub joint_shell3_class1: [u16; 8],
    pub joint_shell5_class0: [u16; 9],
    pub joint_shell5_class1: [u16; 9],
    pub shell_offset_low_class: [[u16; 3]; 2],
    pub shell_offset_class2: [u16; 3],
    pub shell_offset_other_class: [[u16; 3]; 16],
    pub col_mv_greater: [[u16; 3]; 2],
    pub col_mv_index: [[u16; 3]; 4],
}

/// Symbols of transform coefficients.
#[derive(Clone)]
pub(crate) struct CoeffCdfs {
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

/// Symbols that say where to use filters.
#[derive(Clone)]
pub(crate) struct FilterCdfs {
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

/// The probabilities of all symbols.
#[derive(Clone)]
pub(crate) struct Cdfs {
    pub modes: ModeCdfs,
    pub coeffs: CoeffCdfs,
    pub filters: FilterCdfs,
    /// For blocks that copy from the same frame.
    pub block_vectors: VectorCdfs,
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
        }
    }
}
