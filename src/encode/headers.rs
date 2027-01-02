//! Writes the headers of videos and frames. The parsers in `crate::header` read them again.

use super::bits::BitWriter;
use super::effort::Effort;
use super::quality::usual_segments;
use crate::block::Precision;
use crate::error::EncodeError;
use crate::header::{
    coefficient_count, earlier_filters, filter_shape, has_coefficient, restoration_kinds,
    CandidateOrder, Cdef, Choice, ChromaLayout, ChromaPosition, ColorInfo, Cropping, FilterSources,
    FilterTools, Filters, FrameFields, FrameHeader, FrameKind, GuidedFilter, InterHeader,
    IntraTools, Layers, MotionTools, PartitionTools, Quantization, Restoration, RestorationKind,
    SampleOffsets, Segment, Segmentation, SequenceHeader, Slot, Slots, StreamInfo, TileInfo,
    TileLimits, TransformTools, WienerFilter, FRAME_FILTER_COUNTS, WIENER_RANGES,
};

/// The width and height of superblocks.
pub(super) const SUPERBLOCK: usize = 64;

/// The smallest change of the quantizer index for color that the sequence header can have.
const BASE_CHANGE_MIN: i32 = -23;

/// The lowest level for a frame size. It tells players how much work the video is.
fn level_for(width: usize, height: usize) -> u8 {
    /// The number of each level, the largest number of samples, and the largest side.
    const LEVELS: [(u8, usize, usize); 9] = [
        (0, 147_456, 640),
        (1, 278_784, 880),
        (2, 665_856, 1360),
        (3, 1_065_024, 1720),
        (4, 2_359_296, 2560),
        (6, 8_912_896, 4975),
        (10, 35_651_584, 9951),
        (14, 142_606_336, 19902),
        (18, 530_841_600, 38400),
    ];
    /// This one has no limits.
    const HIGHEST: u8 = 31;
    let fits = |&(_, samples, side): &(u8, usize, usize)| {
        width * height <= samples && width.max(height) <= side
    };
    LEVELS.iter().find(|level| fits(level)).map_or(HIGHEST, |level| level.0)
}

/// Describes a video or a single picture whose frames have the given size and format, with all
/// tools that the encoder uses. Videos have a largest number of frames from one key frame to the
/// next.
pub(super) fn sequence_header(
    (width, height): (usize, usize),
    bit_depth: u8,
    layout: ChromaLayout,
    key_distance: Option<usize>,
    effort: &Effort,
) -> SequenceHeader {
    let has_chroma = layout != ChromaLayout::Monochrome;
    let bits = |length: usize| (usize::BITS - (length - 1).leading_zeros()).max(1);
    let single_picture = key_distance.is_none();
    // Decoders need all bits of the numbers if no earlier frame that was shown at once is left.
    let order_hint_bits = key_distance.map_or(0, |distance| bits(distance).max(7));
    SequenceHeader {
        id: 0,
        info: StreamInfo {
            profile: match layout {
                ChromaLayout::Yuv444 => 4,
                ChromaLayout::Yuv422 => 3,
                _ => 0,
            },
            level: level_for(width, height),
            high_tier: false,
            max_width: width as u32,
            max_height: height as u32,
            bit_depth,
            layout,
            still_picture: single_picture,
            film_grain: false,
        },
        single_picture,
        layers: Layers::single(),
        cropping: Cropping::default(),
        fields: FrameFields {
            width_bits: bits(width),
            height_bits: bits(height),
            order_hint_bits,
            references: if single_picture { 2 } else { 8 },
            short_refresh_flags: !single_picture,
            monotonic_output: true,
            ..Default::default()
        },
        superblock_size: SUPERBLOCK,
        partition: PartitionTools {
            separate_chroma: has_chroma && effort.separate_chroma,
            separate_chroma_inter: false,
            extended: effort.thirds,
            uneven_4way: false,
            max_aspect_ratio: effort.max_ratio,
        },
        max_segments: 8,
        segments: (!single_picture).then(usual_segments),
        segments_can_change: !single_picture,
        intra: IntraTools {
            matrix: false,
            edge_filter: true,
            multiple_lines: effort.lines > 0,
            chroma_from_luma: true,
            luma_filter: 0,
            cross_component: effort.chroma_filters,
            bidirectional: true,
        },
        motion: MotionTools {
            vector_bits: 1,
            block_vector_bits: 1,
            vector_bank: true,
            explicit_references: true,
            ..Default::default()
        }
        .without_vectors(single_picture),
        screen_content: Choice::PerFrame,
        integer_motion: Choice::PerFrame,
        transform: TransformTools {
            // Single pictures only have these if they need them.
            skip_coding: !single_picture,
            intra_identity: !single_picture,
            intra_secondary: effort.secondary_sets > 0,
            inter_secondary: false,
            chroma_dct_only: false,
            inter_sines: false,
            reduced_partitions: false,
            cross_chroma: has_chroma,
            trellis: if effort.trellis { Choice::On } else { Choice::Off },
            parity_hiding: false,
            average_cdfs: true,
            blend_cdfs: false,
            separate_uv_delta: false,
            equal_ac_dc: true,
            base_y_dc: 0,
            base_uv_dc: 0,
            base_uv_ac: 0,
            frame_y_dc: false,
            frame_uv_dc: false,
            frame_uv_ac: has_chroma,
        },
        filters: FilterTools {
            across_tiles: true,
            cdef: true,
            cdef_skipped: Choice::PerFrame,
            guided: true,
            guided_unit_is_superblock: false,
            restoration: true,
            // Only Wiener filters: the kind that classifies the samples helps very little.
            restoration_kinds: [[false, true]; 2],
            sample_offset: true,
            offset_unit_is_superblock: false,
            deblocking_bits: 5,
        },
        tiles: None,
        tiles_can_change: false,
    }
}

impl MotionTools {
    /// Leaves out what single pictures do not have.
    fn without_vectors(self, single_picture: bool) -> Self {
        match single_picture {
            true => MotionTools { vector_bits: 0, explicit_references: false, ..self },
            false => self,
        }
    }
}

/// Turns the filters off that a picture does not use. Single pictures have to use all others.
pub(super) fn keep_used_filters(sequence: &mut SequenceHeader, filters: &Filters) {
    let tools = &mut sequence.filters;
    tools.cdef = filters.cdef.is_some();
    tools.guided = filters.guided.is_some();
    tools.restoration = filters.restoration.iter().any(Option::is_some);
    tools.sample_offset = filters.sample_offsets.iter().any(Option::is_some);
}

/// The payload of a sequence header.
pub(super) fn write_sequence(sequence: &SequenceHeader) -> Vec<u8> {
    let w = &mut BitWriter::default();
    let SequenceHeader { info, single_picture, fields, .. } = sequence;
    let single_picture = *single_picture;
    let monochrome = info.layout == ChromaLayout::Monochrome;
    w.variable_length(sequence.id);
    w.bits(info.profile.into(), 5);
    w.flag(single_picture);
    w.bits(info.level.into(), 5);
    if info.level > 3 && !single_picture {
        w.flag(info.high_tier);
    }
    w.variable_length(match info.layout {
        ChromaLayout::Yuv420 => 0,
        ChromaLayout::Monochrome => 1,
        ChromaLayout::Yuv444 => 2,
        ChromaLayout::Yuv422 => 3,
    });
    w.variable_length(u32::from(info.bit_depth == 8));
    if !single_picture {
        w.bits(0, 3); // The layer configuration
        w.flag(info.still_picture);
        w.bits(0, 2 + 3); // The highest layer
        w.flag(fields.monotonic_output);
    }
    w.bits(fields.width_bits - 1, 4);
    w.bits(fields.height_bits - 1, 4);
    w.bits(info.max_width - 1, fields.width_bits);
    w.bits(info.max_height - 1, fields.height_bits);
    w.flag(false); // Cropping
    if !single_picture {
        w.bits(0, 2); // Timing
    }

    w.flag(sequence.superblock_size == 256);
    if sequence.superblock_size < 256 {
        w.flag(sequence.superblock_size == 128);
    }
    let partition = &sequence.partition;
    if !monochrome {
        w.flag(partition.separate_chroma);
        if partition.separate_chroma && !single_picture {
            w.flag(partition.separate_chroma_inter);
        }
    }
    w.flag(partition.extended);
    if partition.extended {
        w.flag(partition.uneven_4way);
    }
    w.flag(partition.max_aspect_ratio < 8);
    if partition.max_aspect_ratio < 8 {
        w.flag(partition.max_aspect_ratio == 4);
    }
    w.flag(sequence.max_segments == 16);
    w.flag(sequence.segments.is_some());
    if let Some(segments) = &sequence.segments {
        w.flag(sequence.segments_can_change);
        write_segments(w, &segments[..sequence.max_segments]);
    }
    let intra = &sequence.intra;
    w.flag(intra.matrix);
    w.flag(intra.edge_filter);
    w.flag(intra.multiple_lines);
    w.flag(intra.chroma_from_luma);
    if !monochrome {
        w.bits(intra.luma_filter.into(), 2);
    }
    w.flag(intra.cross_component);
    w.flag(intra.bidirectional);
    write_motion(w, sequence);
    if !single_picture {
        write_choice(w, sequence.screen_content);
        if sequence.screen_content != Choice::Off {
            write_choice(w, sequence.integer_motion);
        }
    }
    write_transform(w, sequence);
    write_filter_tools(w, sequence);
    w.flag(false); // Tiles
    w.flag(info.film_grain);
    w.flag(false); // Extensions
    std::mem::take(w).finish_with_one()
}

/// Writes whether frames decide about a tool, or else the decision.
fn write_choice(w: &mut BitWriter, choice: Choice) {
    w.flag(choice == Choice::PerFrame);
    if choice != Choice::PerFrame {
        w.flag(choice == Choice::On);
    }
}

/// Writes the settings for copied blocks. The ones for inter frames are all turned off.
fn write_motion(w: &mut BitWriter, sequence: &SequenceHeader) {
    const MAX_VECTORS: u32 = 6;
    const MAX_BLOCK_VECTORS: u32 = 4;
    let motion = &sequence.motion;
    let write_order = |w: &mut BitWriter| {
        w.flag(motion.candidate_order == CandidateOrder::Unchanged);
        if motion.candidate_order != CandidateOrder::Unchanged {
            w.flag(motion.candidate_order == CandidateOrder::Constrained);
        }
    };
    let write_block_vectors = |w: &mut BitWriter| {
        w.below(motion.block_vector_bits as u32 - 1, MAX_BLOCK_VECTORS - 1);
        w.flag(motion.block_vector_bits_can_change);
    };
    if sequence.single_picture {
        w.flag(motion.vector_bank);
        write_order(w);
        write_block_vectors(w);
        w.flag(motion.adapted_brightness);
        return;
    }
    w.bits(0, 4); // Modes for blocks that move
    w.flag(false); // Masks
    w.flag(false); // Vectors of earlier frames
    w.bits(sequence.fields.order_hint_bits - 1, 4);
    w.flag(motion.vector_bank);
    write_order(w);
    w.flag(motion.explicit_references);
    w.flag(false); // Another number of references than eight
    w.bits(sequence.fields.long_term_id_bits, 3);
    w.below(motion.vector_bits as u32 - 1, MAX_VECTORS - 1);
    w.flag(motion.vector_bits_can_change);
    write_block_vectors(w);
    w.bits(0, 2); // Pairs of the same reference
    w.flag(false); // Interpolation
    w.flag(false); // Trajectories
    w.flag(motion.adapted_brightness);
    w.flag(false); // Weights
    w.flag(false); // Implicit masks
    w.flag(false); // Deblocking inside of blocks
    w.bits(0, 2); // Optical flow
    w.flag(false); // Refinement
    w.flag(false); // Partial updates
    w.flag(false); // Adaptive differences
    w.flag(false); // Derived signs
    w.flag(false); // The precision of blocks
    w.flag(false); // Global motion
    w.flag(sequence.fields.short_refresh_flags);
}

fn write_transform(w: &mut BitWriter, sequence: &SequenceHeader) {
    let tools = &sequence.transform;
    let single_picture = sequence.single_picture;
    let monochrome = sequence.info.layout == ChromaLayout::Monochrome;
    w.flag(tools.skip_coding);
    if !tools.skip_coding {
        w.flag(tools.intra_identity);
    }
    w.flag(tools.intra_secondary);
    w.flag(tools.inter_secondary);
    if !monochrome {
        w.flag(tools.chroma_dct_only);
    }
    if !single_picture {
        w.flag(tools.inter_sines);
    }
    w.flag(tools.reduced_partitions);
    if !monochrome {
        w.flag(tools.cross_chroma);
    }
    w.flag(tools.trellis != Choice::Off);
    if tools.trellis != Choice::Off && !single_picture {
        w.flag(tools.trellis == Choice::PerFrame);
    }
    if tools.trellis != Choice::On {
        w.flag(tools.parity_hiding);
    }
    if !single_picture {
        w.flag(tools.average_cdfs || tools.blend_cdfs);
        if tools.average_cdfs || tools.blend_cdfs {
            w.flag(tools.average_cdfs);
        }
    }
    if !monochrome {
        w.flag(tools.separate_uv_delta);
    }
    w.flag(tools.equal_ac_dc);
    let mut write_base = |change: i32, can_change: bool| {
        w.bits((change - BASE_CHANGE_MIN) as u32, 5);
        w.flag(can_change);
    };
    if !tools.equal_ac_dc {
        write_base(tools.base_y_dc, tools.frame_y_dc);
    }
    if !monochrome {
        if !tools.equal_ac_dc {
            write_base(tools.base_uv_dc, tools.frame_uv_dc);
        }
        write_base(tools.base_uv_ac, tools.frame_uv_ac);
    }
}

fn write_filter_tools(w: &mut BitWriter, sequence: &SequenceHeader) {
    let tools = &sequence.filters;
    w.flag(!tools.across_tiles);
    w.flag(tools.cdef);
    w.flag(tools.guided);
    if tools.guided && sequence.superblock_size == 64 {
        w.flag(tools.guided_unit_is_superblock);
    }
    w.flag(tools.restoration);
    if tools.restoration {
        let [luma, chroma] = tools.restoration_kinds;
        w.flag(!luma[0]);
        w.flag(!luma[1]);
        w.flag(chroma[1] != luma[1]);
        if chroma[1] != luma[1] {
            w.flag(!chroma[1]);
        }
    }
    w.flag(tools.sample_offset);
    if tools.sample_offset {
        w.flag(tools.offset_unit_is_superblock);
    }
    if !sequence.single_picture {
        w.flag(tools.cdef_skipped == Choice::On);
        if tools.cdef_skipped != Choice::On {
            w.flag(tools.cdef_skipped == Choice::Off);
        }
    }
    w.bits(tools.deblocking_bits - 2, 2);
}

/// Prepares the header of a key frame that is shown at once.
pub(super) fn key_frame_header(
    sequence: &SequenceHeader,
    order: i32,
    size: (usize, usize),
    quantization: Quantization,
) -> Result<FrameHeader, EncodeError> {
    let limits = sequence.tile_limits();
    let (tiles, _) = fewest_tiles(size, sequence, limits)?;
    let references = sequence.fields.references;
    let mut changes = quantization.dc_change.iter().chain(&quantization.ac_change);
    let all_lossless = quantization.base_index == 0
        && quantization.block_change_shift.is_none()
        && changes.all(|&change| change <= 0);
    let lossless = std::array::from_fn(|segment| all_lossless && segment < sequence.max_segments);
    Ok(FrameHeader {
        is_shown_now: true,
        refreshes: u32::MAX >> (32 - references),
        superblock_size: sequence.superblock_size.min(128),
        adapt_cdfs: true,
        tiles,
        quantization: Quantization { lossless, all_lossless, ..quantization },
        select_transform_size: !all_lossless,
        ..FrameHeader::new(FrameKind::Key, order, size, sequence)
    })
}

/// Whether frames of this size can be encoded.
pub(super) fn check_size(sequence: &SequenceHeader) -> Result<(), EncodeError> {
    let size = (sequence.info.max_width as usize, sequence.info.max_height as usize);
    fewest_tiles(size, sequence, sequence.tile_limits()).map(|_| ())
}

fn fewest_tiles(
    size: (usize, usize),
    sequence: &SequenceHeader,
    limits: TileLimits,
) -> Result<(TileInfo, [bool; 2]), EncodeError> {
    TileInfo::fewest(size, sequence.superblock_size, limits)
        .map_err(|_| EncodeError::Unsupported("frames of this size"))
}

/// Prepares the header of a frame that is predicted from others. `references` are their slots, with
/// the best ones first. Only these have to be there. The frame is shown at once, and does not go to
/// any slot.
pub(super) fn inter_frame_header(
    sequence: &SequenceHeader,
    order: i32,
    size: (usize, usize),
    quantization: Quantization,
    references: &[usize],
    slots: &Slots,
) -> Result<FrameHeader, EncodeError> {
    let wrong = |_| EncodeError::Unsupported("frames that are predicted from these ones");
    let mut inter = InterHeader::new(references, order, slots).map_err(wrong)?;
    inter.vector_bits = sequence.motion.vector_bits;
    inter.precision = Precision::QUARTER;
    inter.pairs = inter.references.len() > 1;
    let base_index = quantization.base_index;
    inter.choose_origins(FrameKind::Inter, order, base_index, slots, None).map_err(wrong)?;
    if !sequence.transform.blend_cdfs {
        inter.origins.blended_cdfs = None;
    }
    let header = key_frame_header(sequence, order, size, quantization)?;
    Ok(FrameHeader {
        kind: FrameKind::Inter,
        refreshes: 0,
        superblock_size: sequence.superblock_size,
        inter: Some(inter),
        ..header
    })
}

/// The payload of the only tile group of a frame: its header and all tiles. The references are
/// those in the header.
pub(super) fn write_frame(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    references: &[Slot],
    tiles: &[Vec<u8>],
) -> Result<Vec<u8>, EncodeError> {
    let w = &mut BitWriter::default();
    w.flag(true); // The first tile group
    w.variable_length(0); // A header for several frames
    w.variable_length(sequence.id);
    if !header.is_intra() {
        w.flag(true); // Predicted from other frames
    }
    if !sequence.single_picture {
        let fields = &sequence.fields;
        if header.is_intra() {
            w.bits(0, fields.long_term_id_bits);
        }
        w.flag(header.is_shown_now);
        w.flag(false); // Another size
        w.bits(order_hint(sequence, header.order), fields.order_hint_bits);
        if !header.is_intra() {
            w.flag(false); // A choice of the frame that the probabilities come from
            w.flag(false); // Other probabilities than those of earlier frames
            write_refreshes(w, fields, header.refreshes);
            write_references(w, sequence, header);
        }
    }
    write_with_blocks(w, sequence, header, references)?;
    if tiles.len() > 1 {
        w.flag(false); // All tiles are here.
    }
    w.align();
    let mut data = std::mem::take(w).finish();
    for (i, tile) in tiles.iter().enumerate() {
        if i + 1 < tiles.len() {
            let size = (tile.len() - 1).to_le_bytes();
            data.extend_from_slice(&size[..header.tiles.size_bytes]);
        }
        data.extend_from_slice(tile);
    }
    Ok(data)
}

/// Writes which slot the frame goes to, if there is one.
fn write_refreshes(w: &mut BitWriter, fields: &FrameFields, refreshes: u32) {
    debug_assert!(fields.short_refresh_flags && refreshes.count_ones() <= 1);
    w.flag(refreshes != 0);
    if refreshes != 0 {
        w.bits(refreshes.trailing_zeros(), fields.slot_bits());
    }
}

/// Writes the slots of the frames that this one is predicted from. Without this list, decoders choose
/// them, and that depends on all frames in the slots.
fn write_references(w: &mut BitWriter, sequence: &SequenceHeader, header: &FrameHeader) {
    const COUNT_BITS: u32 = 3;
    debug_assert!(sequence.motion.explicit_references);
    let references = header.inter.iter().flat_map(|inter| &inter.references);
    w.flag(true);
    w.bits(references.clone().count() as u32, COUNT_BITS);
    references.for_each(|other| w.bits(other.slot as u32, sequence.fields.slot_bits()));
}

/// The lowest bits of the place of a frame in the order.
fn order_hint(sequence: &SequenceHeader, order: i32) -> u32 {
    order as u32 & ((1 << sequence.fields.order_hint_bits) - 1)
}

/// The payload of a unit that shows an earlier frame. It can have a new place in the order of frames,
/// to show it once more in place of another one.
pub(super) fn write_existing_frame(
    sequence: &SequenceHeader,
    slot: usize,
    order: Option<i32>,
) -> Vec<u8> {
    let w = &mut BitWriter::default();
    w.variable_length(0); // A header for several frames
    w.variable_length(sequence.id);
    w.bits(slot as u32, sequence.fields.slot_bits());
    w.flag(order.is_none());
    if let Some(order) = order {
        w.bits(order_hint(sequence, order), sequence.fields.order_hint_bits);
    }
    std::mem::take(w).finish_with_one()
}

fn write_with_blocks(
    w: &mut BitWriter,
    sequence: &SequenceHeader,
    header: &FrameHeader,
    references: &[Slot],
) -> Result<(), EncodeError> {
    if sequence.screen_content == Choice::PerFrame {
        w.flag(header.screen_content);
    }
    if header.screen_content && sequence.integer_motion == Choice::PerFrame {
        w.flag(header.whole_vectors);
    }
    w.flag(header.block_copy.is_some());
    if header.block_copy.is_some() {
        if header.is_intra() {
            // Copies can come from everywhere, also from places nearby.
            w.flag(true);
            w.flag(true);
        }
        if sequence.motion.block_vector_bits_can_change {
            w.flag(false);
        }
    }
    if let Some(inter) = &header.inter {
        write_vectors(w, sequence, header, inter);
    }
    w.flag(!header.adapt_cdfs);

    let size = (header.size.width, header.size.height);
    let (_, could_be_more) = fewest_tiles(size, sequence, sequence.tile_limits())?;
    w.flag(true); // Tiles of the same size
    could_be_more.into_iter().filter(|&more| more).for_each(|_| w.flag(false));
    if header.tiles.count() > 1 {
        w.bits(header.tiles.size_bytes as u32 - 1, 2);
    }

    let quantization = &header.quantization;
    write_quantization(w, sequence, quantization);
    let has_map = header.inter.as_ref().is_some_and(|inter| inter.origins.segments.is_some());
    write_segmentation(w, sequence, &header.segmentation, has_map);
    w.flag(quantization.matrix_levels.is_some());
    if quantization.matrix_levels.is_some() {
        // All segments have the same matrices.
        if header.segmentation.enabled {
            w.bits(0, 2);
        }
        let [y, u, v] = quantization.large_matrix_levels;
        w.bits(y.into(), 4);
        if sequence.info.layout.planes() > 1 {
            let is_same = [u, v] == [y; 2];
            w.flag(is_same);
            if !is_same {
                w.bits(u.into(), 4);
            }
            if !is_same && sequence.transform.separate_uv_delta {
                w.bits(v.into(), 4);
            }
        }
    }
    if quantization.base_index > 0 {
        w.flag(quantization.block_change_shift.is_some());
        if let Some(shift) = quantization.block_change_shift {
            w.bits(shift, 2);
        }
    }
    if !quantization.all_lossless {
        if sequence.transform.trellis == Choice::PerFrame {
            w.flag(quantization.trellis);
        }
        if sequence.transform.parity_hiding && !quantization.trellis {
            w.flag(quantization.parity_hiding);
        }
        write_filters(w, sequence, header, references);
        w.flag(header.select_transform_size);
    }
    if let Some(inter) = &header.inter {
        w.flag(inter.pairs);
        w.flag(inter.skip_mode.is_some());
    }
    w.bits(header.reduced_transforms.into(), 2);
    Ok(())
}

/// Writes which vectors and filters blocks can have.
fn write_vectors(
    w: &mut BitWriter,
    sequence: &SequenceHeader,
    header: &FrameHeader,
    inter: &InterHeader,
) {
    debug_assert!(!sequence.motion.vector_bits_can_change && !sequence.motion.modes_can_change);
    if !header.whole_vectors {
        w.flag(inter.precision == Precision::QUARTER);
        if inter.precision != Precision::QUARTER {
            w.flag(inter.precision == Precision::EIGHTH);
        }
    }
    w.flag(inter.filter.is_none());
    if let Some(filter) = inter.filter {
        w.bits(filter as u32, 2);
    }
}

fn write_quantization(w: &mut BitWriter, sequence: &SequenceHeader, settings: &Quantization) {
    let tools = &sequence.transform;
    let bits = if sequence.info.bit_depth == 8 { 8 } else { 9 };
    w.bits(settings.base_index as u32, bits);
    debug_assert!(tools.equal_ac_dc);
    if sequence.info.layout.planes() > 1 && tools.frame_uv_ac {
        let [_, u, v] = settings.ac_change;
        debug_assert!(u == v || tools.separate_uv_delta);
        if tools.separate_uv_delta {
            w.flag(u != v);
        }
        for change in [u, v].into_iter().take(if u == v { 1 } else { 2 }) {
            let change = change - tools.base_uv_ac;
            w.flag(change != 0);
            if change != 0 {
                w.signed(change, 7);
            }
        }
    }
}

/// `has_map` says if there is an earlier frame with segments that blocks could keep.
fn write_segmentation(
    w: &mut BitWriter,
    sequence: &SequenceHeader,
    segmentation: &Segmentation,
    has_map: bool,
) {
    w.flag(segmentation.enabled);
    if !segmentation.enabled {
        return;
    }
    let is_known = sequence.segments == Some(segmentation.segments);
    if sequence.segments_can_change {
        w.flag(is_known);
    }
    if !is_known {
        write_segments(w, &segmentation.segments[..sequence.max_segments]);
    }
    if has_map {
        w.flag(segmentation.updates);
        if segmentation.updates {
            w.flag(segmentation.temporal);
        }
    }
}

fn write_segments(w: &mut BitWriter, segments: &[Segment]) {
    for segment in segments {
        w.flag(segment.quantizer_change.is_some());
        if let Some(change) = segment.quantizer_change {
            w.signed(change, 10);
        }
        w.flag(segment.skip);
        w.flag(segment.global_motion);
    }
}

fn write_filters(
    w: &mut BitWriter,
    sequence: &SequenceHeader,
    header: &FrameHeader,
    references: &[Slot],
) {
    let filters = &header.filters;
    write_deblocking(w, sequence, filters);
    let tools = &sequence.filters;
    // Single pictures use all of the filters that are turned on.
    let write_use = |w: &mut BitWriter, is_used: bool| {
        debug_assert!(is_used || !sequence.single_picture);
        if !sequence.single_picture {
            w.flag(is_used);
        }
    };
    if tools.guided {
        write_use(w, filters.guided.is_some());
        if let Some(guided) = &filters.guided {
            if GuidedFilter::units(sequence, header.superblock_size, &header.tiles).1 {
                w.flag(guided.has_choice);
            }
            w.bits(guided.strength as u32, 2);
            w.bits(guided.scale as u32 - 1, 2);
        }
    }
    if tools.cdef {
        write_use(w, filters.cdef.is_some());
        if let Some(cdef) = &filters.cdef {
            write_cdef(w, sequence, cdef);
        }
    }
    if tools.restoration {
        write_restoration(w, sequence, header, references);
    }
    if tools.sample_offset {
        write_use(w, filters.sample_offsets.iter().any(Option::is_some));
        if sequence.single_picture || filters.sample_offsets.iter().any(Option::is_some) {
            for offsets in &filters.sample_offsets[..sequence.info.layout.planes()] {
                w.flag(offsets.is_some());
                if let Some(offsets) = offsets {
                    if !header.is_intra() {
                        w.bits(0, 2); // Offsets and their places from earlier frames
                    }
                    write_sample_offsets(w, offsets);
                }
            }
        }
    }
}

fn write_deblocking(w: &mut BitWriter, sequence: &SequenceHeader, filters: &Filters) {
    let has_chroma = sequence.info.layout.planes() > 1;
    let edges = filters.deblocking;
    w.flag(edges[0].is_some());
    w.flag(edges[1].is_some());
    if has_chroma && (edges[0].is_some() || edges[1].is_some()) {
        w.flag(edges[2].is_some());
        w.flag(edges[3].is_some());
    }
    let bits = sequence.filters.deblocking_bits;
    for (i, change) in edges.iter().enumerate() {
        let Some(change) = *change else { continue };
        let expected = if i == 1 { edges[0].unwrap_or(0) } else { 0 };
        w.flag(change != expected);
        if change != expected {
            w.bits((change + (1 << (bits - 1))) as u32, bits);
        }
    }
}

fn write_cdef(w: &mut BitWriter, sequence: &SequenceHeader, cdef: &Cdef) {
    w.bits(cdef.damping - 3, 2);
    w.bits(cdef.strengths.len() as u32 - 1, 3);
    if sequence.filters.cdef_skipped == Choice::PerFrame {
        w.flag(cdef.filters_skipped);
    }
    let mut write = |(primary, secondary): (i32, i32)| {
        w.flag(primary == 0);
        if primary > 0 {
            w.bits(primary as u32, 4);
        }
        w.bits(secondary.min(3) as u32, 2);
    };
    for strength in &cdef.strengths {
        write(strength.luma);
        if sequence.info.layout.planes() > 1 {
            write(strength.chroma);
        }
    }
}

fn write_restoration(
    w: &mut BitWriter,
    sequence: &SequenceHeader,
    header: &FrameHeader,
    references: &[Slot],
) {
    let planes = &header.filters.restoration[..sequence.info.layout.planes()];
    for (plane, restoration) in planes.iter().enumerate() {
        let kinds = restoration_kinds(sequence, plane);
        let kind = restoration.as_ref().map(|restoration| restoration.kind);
        let number = kinds.iter().position(|&other| kind == Some(other)).map_or(0, |i| i + 1);
        w.below(number as u32, kinds.len() as u32 + 1);
        let Some(restoration) = restoration else { continue };
        if restoration.kind != RestorationKind::Classified {
            w.flag(restoration.frame_filters.is_some());
            if restoration.frame_filters.is_some() && !references.is_empty() {
                w.flag(false); // All filters of an earlier frame
            }
        }
        if let Some(frame) = restoration.frame_filters.as_ref().filter(|_| plane == 0) {
            let count = frame.filters.len();
            let number = FRAME_FILTER_COUNTS.iter().position(|&other| other == count);
            w.bits(number.unwrap_or(0) as u32, 3);
        }
    }

    let (shift_x, shift_y) = sequence.info.layout.shifts();
    let mut write_size = |size: Option<usize>| {
        let Some(size) = size else { return };
        w.flag(size == 256);
        if size == 256 || header.superblock_size == 256 {
            return;
        }
        w.flag(size == 512);
        if size == 512 || header.superblock_size == 128 {
            return;
        }
        w.flag(size == 128);
    };
    let size_of = |restoration: &Option<Restoration>| restoration.as_ref().map(|r| r.unit_size);
    write_size(size_of(&planes[0]));
    let chroma_size = planes.iter().skip(1).find_map(size_of);
    write_size(chroma_size.map(|size| size << shift_x.max(shift_y)));

    for (plane, restoration) in planes.iter().enumerate() {
        let frame = restoration.as_ref().and_then(|restoration| restoration.frame_filters.as_ref());
        if let Some(frame) = frame {
            let has_known = sequence.filters.restoration_kinds[0][0];
            let earlier = earlier_filters(references.iter(), plane);
            write_frame_filters(w, plane > 0, &frame.filters, earlier, has_known);
        }
    }
}

/// Writes filters for the whole frame. Each one starts from the filter that makes this shortest.
fn write_frame_filters(
    w: &mut BitWriter,
    is_chroma: bool,
    filters: &[WienerFilter],
    earlier: Vec<WienerFilter>,
    has_known: bool,
) {
    let mut sources = FilterSources::new(is_chroma, filters.len(), earlier, has_known);
    let mut references = Vec::new();
    for (i, filter) in filters.iter().enumerate() {
        let groups: Vec<usize> = sources.groups().collect();
        let mut best: Option<(usize, usize, WienerFilter)> = None;
        for (choice, &group) in groups.iter().enumerate() {
            let size = sources.sizes()[group] as i32;
            for number in 0..size {
                let reference = sources.get(&filters[..i], (group, number as usize));
                let mut own = BitWriter::default();
                write_source(&mut own, choice, groups.len(), number, size);
                write_frame_filter(&mut own, is_chroma, filter, &reference);
                if best.as_ref().map_or(true, |best| own.len() < best.0) {
                    best = Some((own.len(), group, reference));
                    references.truncate(i);
                    references.push((reference, choice, groups.len(), number, size));
                }
            }
        }
        sources.advance(best.map_or(0, |best| best.1));
    }
    for &(_, choice, count, number, size) in &references {
        write_source(w, choice, count, number, size);
    }
    for (filter, (reference, ..)) in filters.iter().zip(&references) {
        w.flag(filter == reference);
    }
    for (filter, (reference, ..)) in filters.iter().zip(&references) {
        write_frame_filter(w, is_chroma, filter, reference);
    }
}

/// Writes which filter another one starts from: the number of its group and its place in there.
fn write_source(w: &mut BitWriter, choice: usize, groups: usize, number: i32, size: i32) {
    if groups > 1 {
        w.flag(choice > 0);
        if choice > 0 && groups > 2 {
            w.flag(choice > 1);
        }
    }
    if size > 1 {
        w.near(number, size, size / 2, 4);
    }
}

/// Writes the coefficients of a filter, unless they are the same as those of its reference.
fn write_frame_filter(
    w: &mut BitWriter,
    is_chroma: bool,
    filter: &WienerFilter,
    reference: &WienerFilter,
) {
    if filter == reference {
        return;
    }
    let (length, is_symmetric) = filter_shape(filter, is_chroma);
    let max = if is_chroma { 2 } else { 3 };
    (0..length).for_each(|_| w.flag(true));
    if length < max {
        w.flag(false);
    }
    if is_chroma && length > 0 {
        w.flag(is_symmetric);
    }
    for i in 0..coefficient_count(is_chroma) {
        let is_copy = is_symmetric && i > 6 && i % 2 == 1;
        if has_coefficient(is_chroma, length, i) && !is_copy {
            let (min, bits) = WIENER_RANGES[usize::from(is_chroma)][i];
            let [value, expected] =
                [filter[i], reference[i]].map(|value| i32::from(value) - i32::from(min));
            w.near(value, 1 << bits, expected, bits - 3);
        }
    }
}

fn write_sample_offsets(w: &mut BitWriter, offsets: &SampleOffsets) {
    let thresholds = SampleOffsets::THRESHOLDS.iter().enumerate();
    let place =
        thresholds.flat_map(|(scale, row)| row.iter().map(move |value| (scale, row, value)));
    let scale = place.clone().find(|(.., &value)| value == offsets.threshold);
    let (scale, row, _) = scale.expect("the threshold is one of those in the table");
    w.flag(offsets.band_only);
    w.bits(scale as u32, 2);
    if !offsets.band_only {
        let index = row.iter().position(|&value| value == offsets.threshold).unwrap_or(0);
        w.bits(index as u32, 2);
        w.bits(offsets.direction as u32, 3);
        if offsets.threshold != 0 {
            w.flag(offsets.darker_only);
        }
    }
    w.bits(offsets.bands_log2, 2 + u32::from(offsets.band_only));
    for first in 0..offsets.kinds() {
        for second in 0..offsets.kinds() {
            for band in &offsets.offsets {
                let offset = band[first][second] / (scale as i8 + 1);
                let index = SampleOffsets::OFFSETS.iter().position(|&other| other == offset);
                let index = index.expect("the offset is one of those in the table");
                (0..index).for_each(|_| w.flag(true));
                if index < SampleOffsets::OFFSETS.len() - 1 {
                    w.flag(false);
                }
            }
        }
    }
}

/// The payload of a unit that says what the colors mean, if there is something to say.
pub(super) fn write_colors(color: &ColorInfo) -> Option<Vec<u8>> {
    if *color == ColorInfo::default() {
        return None;
    }
    let w = &mut BitWriter::default();
    w.bits(0, 2); // Whether the frames are interlaced
    let has_colors =
        ColorInfo { chroma_position: ChromaPosition::Unknown, ..*color } != ColorInfo::default();
    let position = match color.chroma_position {
        ChromaPosition::Unknown => None,
        ChromaPosition::Left => Some(0),
        ChromaPosition::Center => Some(1),
        ChromaPosition::TopLeft => Some(2),
        ChromaPosition::Top => Some(3),
        ChromaPosition::BottomLeft => Some(4),
        ChromaPosition::Bottom => Some(5),
    };
    w.flag(has_colors);
    w.flag(position.is_some());
    w.bits(0, 4); // The shape of samples, timing and others
    if has_colors {
        match (color.primaries, color.transfer, color.matrix) {
            (1, 1, 1) => w.rice(1, 2),
            (9, 16, 9) => w.rice(2, 2),
            (9, 18, 9) => w.rice(3, 2),
            (1, 13, 0) => w.rice(4, 2),
            (1, 13, 5) => w.rice(5, 2),
            (primaries, transfer, matrix) => {
                w.rice(0, 2);
                [primaries, transfer, matrix].iter().for_each(|&number| w.bits(number.into(), 8));
            }
        }
        w.flag(color.full_range);
    }
    if let Some(position) = position {
        // The second one is for the lower field of interlaced frames.
        w.variable_length(position);
        w.variable_length(position);
    }
    w.flag(false); // Extensions
    Some(std::mem::take(w).finish_with_one())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::encode::effort::{Kind, DEFAULT_SPEED};
    use crate::encode::tests::Random;
    use crate::header::{
        max_index, offset_unit_log2, CdefStrength, FilterContext, FrameFilters, KnownHeaders,
        Slots, MATRIX_NONE,
    };
    use crate::obu::ObuKind;

    /// Headers with their settings in many combinations can be read again.
    #[test]
    fn headers_can_be_read_again() {
        use ChromaLayout::*;
        for (i, size) in
            [(1, 1), (64, 3), (333, 4000), (4097, 65), (6000, 4000), (65536, 8), (20_000, 20_000)]
                .into_iter()
                .enumerate()
        {
            for layout in [Monochrome, Yuv420, Yuv422, Yuv444] {
                for (bit_depth, key_distance) in
                    [(8, Some(1)), (10, Some(1 << 16)), (8, None), (10, None)]
                {
                    let effort = Effort::new(DEFAULT_SPEED, Kind::Video);
                    let mut sequence =
                        sequence_header(size, bit_depth, layout, key_distance, &effort);
                    let single = sequence.single_picture;
                    let is_different = layout != Monochrome && i % 2 == 0;
                    sequence.transform.separate_uv_delta = is_different;
                    let parsed = SequenceHeader::parse(&write_sequence(&sequence)).unwrap();
                    assert_eq!(parsed, sequence);
                    if single {
                        keep_used_filters(&mut sequence, &Filters::default());
                    }

                    let has_chroma = layout != Monochrome;
                    let change = if has_chroma { [0, -3, 5, 40, -64, 0, 1][i] } else { 0 };
                    let [y, color] = [[1, 1], [15, 6], [14, 0]][i % 3];
                    let color = if has_chroma { color } else { y };
                    let more = i32::from(is_different && i > 0);
                    let levels = [y, color, color + more as u8];
                    let has_matrices = [true, true, false, false, true, true, false][i];
                    let mut matrix_levels = [[MATRIX_NONE; 3]; 16];
                    matrix_levels[..sequence.max_segments].fill(levels);
                    let quantization = Quantization {
                        base_index: [1, 40, 255, 0, 100, 7, 77][i].min(max_index(bit_depth)),
                        dc_change: [0, change, change + 2 * more],
                        ac_change: [0, change, change + 2 * more],
                        block_change_shift: [None, Some(2), None, None, Some(0), None, None][i],
                        matrix_levels: has_matrices.then_some(matrix_levels),
                        large_matrix_levels: if has_matrices { levels } else { [0; 3] },
                        ..Default::default()
                    };
                    let order = if single { 0 } else { 3 * i as i32 };
                    let header =
                        key_frame_header(&sequence, order, size, quantization.clone()).unwrap();
                    let filters = Filters {
                        deblocking: match i {
                            0 => [Some(0), None, None, None],
                            1 => [Some(3), Some(3), has_chroma.then_some(-2), None],
                            2 => [None, Some(-16), None, has_chroma.then_some(15)],
                            _ => [None; 4],
                        },
                        ..header.filters.clone()
                    };
                    let mut segmentation = Segmentation::default();
                    if i % 2 == 1 && quantization.base_index > 0 {
                        segmentation.enabled = true;
                        segmentation.updates = true;
                        segmentation.last_active = i;
                        for (number, segment) in
                            segmentation.segments.iter_mut().enumerate().take(i + 1)
                        {
                            segment.quantizer_change = Some(20 * number as i32 - 6);
                        }
                        if i == 1 {
                            segmentation.segments = usual_segments();
                            segmentation.last_active = 7;
                        }
                    }
                    let header =
                        FrameHeader { filters, segmentation, screen_content: i == 2, ..header };
                    let tiles = vec![vec![7]; header.tiles.count()];
                    let data = write_frame(&sequence, &header, &[], &tiles).unwrap();

                    let mut known = KnownHeaders::default();
                    known.add_sequence(sequence);
                    let mut r = BitReader::new(&data);
                    assert!(r.flag().unwrap());
                    let kind = ObuKind::ClosedLoopKey;
                    let (_, parsed) =
                        FrameHeader::parse(&mut r, kind, &known, &Slots::default()).unwrap();
                    assert_eq!(parsed.size, header.size);
                    assert_eq!(parsed.tiles, header.tiles);
                    assert_eq!(parsed.filters.deblocking, header.filters.deblocking);
                    let known = &parsed.quantization;
                    assert_eq!(known.base_index, header.quantization.base_index);
                    assert_eq!(known.ac_change, header.quantization.ac_change);
                    assert_eq!(known.block_change_shift, header.quantization.block_change_shift);
                    assert_eq!(known.matrix_levels, header.quantization.matrix_levels);
                    let known_levels = known.large_matrix_levels;
                    assert_eq!(known_levels, header.quantization.large_matrix_levels);
                    assert_eq!(parsed.segmentation, header.segmentation);
                    assert_eq!((parsed.order, parsed.refreshes), (header.order, header.refreshes));
                    assert_eq!(parsed.screen_content, header.screen_content);
                    if parsed.tiles.count() > 1 {
                        assert!(!r.flag().unwrap());
                    }
                    assert_eq!(r.remaining_bytes().len(), 5 * tiles.len() - 4);
                }
            }
        }
    }

    /// Settings for all filters that a sequence has, as far as they fit together.
    fn random_filters(random: &mut Random, sequence: &SequenceHeader, tiles: &TileInfo) -> Filters {
        let planes = sequence.info.layout.planes();
        let is_used = |random: &mut Random| sequence.single_picture || random.below(4) > 0;
        let filter = |random: &mut Random, is_chroma: bool| -> WienerFilter {
            let length = random.below(if is_chroma { 3 } else { 4 });
            let is_symmetric = random.below(2) > 0;
            let mut filter = [0; 18];
            for i in 0..coefficient_count(is_chroma) {
                if has_coefficient(is_chroma, length, i) {
                    let (min, bits) = WIENER_RANGES[usize::from(is_chroma)][i];
                    filter[i] = min + random.below(1 << bits) as i8;
                    if is_chroma && is_symmetric && i > 6 && i % 2 == 1 {
                        filter[i] = filter[i - 1];
                    }
                }
            }
            filter
        };
        let (guided_size, can_choose) = GuidedFilter::units(sequence, 64, tiles);
        let guided = is_used(random).then(|| GuidedFilter {
            unit_size: guided_size,
            has_choice: can_choose && random.below(2) > 0,
            strength: random.below(4),
            scale: 1 + random.below(4) as i32,
        });
        let strength =
            |random: &mut Random| (random.below(16) as i32, [0, 1, 2, 4][random.below(4)]);
        let cdef = is_used(random).then(|| Cdef {
            damping: 3 + random.below(4) as u32,
            strengths: (0..1 + random.below(8))
                .map(|_| CdefStrength {
                    luma: strength(random),
                    chroma: if planes > 1 { strength(random) } else { (0, 0) },
                })
                .collect(),
            filters_skipped: random.below(2) > 0,
        });
        let sizes = [64 << random.below(4), 128 << random.below(3)];
        let restoration = std::array::from_fn(|plane| {
            let kinds = restoration_kinds(sequence, plane);
            if plane >= planes || kinds.is_empty() || random.below(4) == 0 {
                return None;
            }
            let kind = kinds[random.below(kinds.len())];
            let count = if plane == 0 { FRAME_FILTER_COUNTS[random.below(8)] } else { 1 };
            let mut filters: Vec<_> = (0..count).map(|_| filter(random, plane > 0)).collect();
            if count > 2 {
                filters[2] = filters[random.below(2)];
            }
            let has_frame_filters = kind != RestorationKind::Classified && random.below(2) > 0;
            let (shift_x, shift_y) = sequence.info.layout.shifts();
            Some(Restoration {
                kind,
                unit_size: if plane == 0 { sizes[0] } else { sizes[1] >> shift_x.max(shift_y) },
                frame_filters: has_frame_filters.then(|| FrameFilters::new(filters, 100)),
            })
        });
        let sample_offsets = std::array::from_fn(|plane| {
            if plane >= planes || random.below(3) == 0 {
                return None;
            }
            let scale = random.below(4);
            let band_only = random.below(3) == 0;
            let index = if band_only { 0 } else { random.below(4) };
            let threshold = SampleOffsets::THRESHOLDS[scale][index];
            let bands_log2 = random.below(if band_only { 7 } else { 4 }) as u32;
            let mut offsets = SampleOffsets {
                band_only,
                threshold,
                direction: if band_only { 0 } else { random.below(7) },
                darker_only: !band_only && threshold != 0 && random.below(2) > 0,
                bands_log2,
                offsets: vec![[[0; 3]; 3]; 1 << bands_log2],
                units_from: None,
            };
            let kinds = offsets.kinds();
            for band in &mut offsets.offsets {
                for offset in band[..kinds].iter_mut().flat_map(|row| &mut row[..kinds]) {
                    *offset = SampleOffsets::OFFSETS[random.below(8)] * (scale as i8 + 1);
                }
            }
            Some(offsets)
        });
        let deblocks = random.below(4) > 0;
        Filters {
            deblocking: std::array::from_fn(|i| {
                let is_there = i < 2 || planes > 1 && deblocks;
                (is_there && deblocks).then(|| random.below(32) as i32 - 16)
            }),
            deblocks_parts: false,
            guided,
            cdef,
            restoration,
            sample_offsets,
            offset_unit_log2: offset_unit_log2(sequence, 64, tiles),
        }
    }

    #[test]
    fn filters_can_be_read_again() {
        let mut random = Random::new(3);
        for i in 0..2000 {
            let layout = {
                use ChromaLayout::*;
                [Monochrome, Yuv420, Yuv422, Yuv444][i % 4]
            };
            let size = (16 + random.below(400), 16 + random.below(400));
            let effort = Effort::new(DEFAULT_SPEED, Kind::Video);
            let key_distance = [None, Some(240)][random.below(2)];
            let mut sequence = sequence_header(size, 10, layout, key_distance, &effort);
            let mut flag = || random.below(3) > 0;
            let has_kinds = [[flag(), flag()], [false, flag()]];
            sequence.filters = FilterTools {
                cdef: flag(),
                cdef_skipped: match sequence.single_picture {
                    true => Choice::PerFrame,
                    false => [Choice::PerFrame, Choice::On][usize::from(flag())],
                },
                guided: flag(),
                guided_unit_is_superblock: flag(),
                restoration: true,
                restoration_kinds: has_kinds,
                sample_offset: flag(),
                offset_unit_is_superblock: flag(),
                ..sequence.filters
            };
            let tools = &mut sequence.filters;
            tools.guided_unit_is_superblock &= tools.guided;
            tools.offset_unit_is_superblock &= tools.sample_offset;
            let quantization = Quantization { base_index: 100, ..Default::default() };
            let mut header = key_frame_header(&sequence, 0, size, quantization).unwrap();
            let mut filters = random_filters(&mut random, &sequence, &header.tiles);
            let tools = &sequence.filters;
            filters.guided = filters.guided.filter(|_| tools.guided);
            filters.cdef = filters.cdef.filter(|_| tools.cdef);
            if let Some(cdef) = &mut filters.cdef {
                cdef.filters_skipped |= tools.cdef_skipped == Choice::On;
            }
            if !tools.sample_offset {
                (filters.offset_unit_log2, filters.sample_offsets) = (0, [None, None, None]);
            } else if filters.sample_offsets.iter().all(Option::is_none) && sequence.single_picture
            {
                continue;
            }
            header.filters = filters;
            let mut w = BitWriter::default();
            write_filters(&mut w, &sequence, &header, &[]);
            let count = w.len();
            let data = w.finish();
            let mut r = BitReader::new(&data);
            let context = FilterContext {
                sequence: &sequence,
                multi: None,
                superblock_size: 64,
                tiles: &header.tiles,
                base_index: 100,
                is_inter: false,
                references: &[],
            };
            assert_eq!(Filters::parse(&mut r, &context).unwrap(), header.filters, "{i}");
            assert_eq!(r.remaining_bytes().len(), 0, "{count} bits");
        }
    }

    #[test]
    fn colors_can_be_read_again() {
        for position in 0..7 {
            for numbers in [(1, 1, 1), (9, 16, 9), (2, 2, 2), (1, 13, 6), (1, 13, 0), (12, 8, 0)] {
                for full_range in [false, true] {
                    use ChromaPosition::*;
                    let color = ColorInfo {
                        primaries: numbers.0,
                        transfer: numbers.1,
                        matrix: numbers.2,
                        full_range,
                        chroma_position: [Unknown, Left, Center, TopLeft, Top, BottomLeft, Bottom]
                            [position],
                    };
                    match write_colors(&color) {
                        Some(data) => assert_eq!(ColorInfo::parse(&data), Ok(color)),
                        None => assert_eq!(color, ColorInfo::default()),
                    }
                }
            }
        }
    }
}
