//! Writes the headers of videos and frames. The parsers in `crate::header` read them again.

use super::bits::BitWriter;
use crate::error::EncodeError;
use crate::header::{
    CandidateOrder, Choice, ChromaLayout, ChromaPosition, ColorInfo, Cropping, FilterTools,
    Filters, FrameFields, FrameHeader, FrameKind, IntraTools, Layers, MotionTools, PartitionTools,
    Quantization, SequenceHeader, StreamInfo, TileInfo, TileLimits, TransformTools,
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
/// tools that the encoder uses.
pub(super) fn sequence_header(
    (width, height): (usize, usize),
    bit_depth: u8,
    layout: ChromaLayout,
    single_picture: bool,
) -> SequenceHeader {
    let has_chroma = layout != ChromaLayout::Monochrome;
    let bits = |length: usize| (usize::BITS - (length - 1).leading_zeros()).max(1);
    let order_hint_bits = if single_picture { 0 } else { 7 };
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
            monotonic_output: true,
            ..Default::default()
        },
        superblock_size: SUPERBLOCK,
        partition: PartitionTools {
            separate_chroma: has_chroma,
            separate_chroma_inter: false,
            extended: false,
            uneven_4way: false,
            max_aspect_ratio: 8,
        },
        max_segments: 8,
        segments: None,
        segments_can_change: false,
        intra: IntraTools {
            matrix: false,
            edge_filter: true,
            multiple_lines: false,
            chroma_from_luma: true,
            luma_filter: 0,
            cross_component: false,
            bidirectional: true,
        },
        motion: MotionTools { vector_bits: 1, block_vector_bits: 1, ..Default::default() }
            .without_vectors(single_picture),
        screen_content: Choice::PerFrame,
        integer_motion: Choice::PerFrame,
        transform: TransformTools {
            skip_coding: false,
            intra_identity: false,
            intra_secondary: false,
            inter_secondary: false,
            chroma_dct_only: false,
            inter_sines: false,
            reduced_partitions: false,
            cross_chroma: false,
            trellis: Choice::Off,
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
            cdef: false,
            cdef_skipped: Choice::PerFrame,
            guided: false,
            guided_unit_is_superblock: false,
            restoration: false,
            restoration_kinds: [[false; 2]; 2],
            sample_offset: false,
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
        MotionTools { vector_bits: if single_picture { 0 } else { self.vector_bits }, ..self }
    }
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
    w.flag(false); // Segments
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
    w.flag(false); // Explicit references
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

fn fewest_tiles(
    size: (usize, usize),
    sequence: &SequenceHeader,
    limits: TileLimits,
) -> Result<(TileInfo, [bool; 2]), EncodeError> {
    TileInfo::fewest(size, sequence.superblock_size, limits)
        .map_err(|_| EncodeError::Unsupported("frames of this size"))
}

/// The payload of the only tile group of a key frame: its header and all tiles.
pub(super) fn write_key_frame(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    tiles: &[Vec<u8>],
) -> Result<Vec<u8>, EncodeError> {
    let w = &mut BitWriter::default();
    w.flag(true); // The first tile group
    w.variable_length(0); // A header for several frames
    w.variable_length(sequence.id);
    if !sequence.single_picture {
        let fields = &sequence.fields;
        w.bits(0, fields.long_term_id_bits);
        w.flag(header.is_shown_now);
        w.flag(false); // Another size
        w.bits(header.order as u32 & ((1 << fields.order_hint_bits) - 1), fields.order_hint_bits);
    }
    write_with_blocks(w, sequence, header)?;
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

fn write_with_blocks(
    w: &mut BitWriter,
    sequence: &SequenceHeader,
    header: &FrameHeader,
) -> Result<(), EncodeError> {
    if sequence.screen_content == Choice::PerFrame {
        w.flag(header.screen_content);
    }
    if header.screen_content && sequence.integer_motion == Choice::PerFrame {
        w.flag(header.whole_vectors);
    }
    w.flag(header.block_copy.is_some());
    if header.block_copy.is_some() {
        w.flag(false); // How far vectors can go
        if sequence.motion.block_vector_bits_can_change {
            w.flag(false);
        }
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
    w.flag(false); // Segments
    w.flag(false); // Matrices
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
        write_filters(w, sequence, &header.filters);
        w.flag(header.select_transform_size);
    }
    w.bits(header.reduced_transforms.into(), 2);
    Ok(())
}

fn write_quantization(w: &mut BitWriter, sequence: &SequenceHeader, settings: &Quantization) {
    let tools = &sequence.transform;
    let bits = if sequence.info.bit_depth == 8 { 8 } else { 9 };
    w.bits(settings.base_index as u32, bits);
    let mut write_change = |change: i32| {
        w.flag(change != 0);
        if change != 0 {
            w.signed(change, 7);
        }
    };
    debug_assert!(tools.equal_ac_dc && !tools.separate_uv_delta);
    if sequence.info.layout.planes() > 1 && tools.frame_uv_ac {
        write_change(settings.ac_change[1] - tools.base_uv_ac);
    }
}

fn write_filters(w: &mut BitWriter, sequence: &SequenceHeader, filters: &Filters) {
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
    use crate::header::{max_index, KnownHeaders, Slots};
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
                for (bit_depth, single) in [(8, false), (10, false), (8, true), (10, true)] {
                    let sequence = sequence_header(size, bit_depth, layout, single);
                    let parsed = SequenceHeader::parse(&write_sequence(&sequence)).unwrap();
                    assert_eq!(parsed, sequence);

                    let has_chroma = layout != Monochrome;
                    let change = if has_chroma { [0, -3, 5, 40, -64, 0, 1][i] } else { 0 };
                    let quantization = Quantization {
                        base_index: [1, 40, 255, 0, 100, 7, 77][i].min(max_index(bit_depth)),
                        dc_change: [0, change, change],
                        ac_change: [0, change, change],
                        block_change_shift: [None, Some(2), None, None, Some(0), None, None][i],
                        ..Default::default()
                    };
                    let order = if single { 0 } else { 3 * i as i32 };
                    let header = key_frame_header(&sequence, order, size, quantization).unwrap();
                    let filters = Filters {
                        deblocking: match i {
                            0 => [Some(0), None, None, None],
                            1 => [Some(3), Some(3), has_chroma.then_some(-2), None],
                            2 => [None, Some(-16), None, has_chroma.then_some(15)],
                            _ => [None; 4],
                        },
                        ..header.filters.clone()
                    };
                    let header = FrameHeader { filters, screen_content: i == 2, ..header };
                    let tiles = vec![vec![7]; header.tiles.count()];
                    let data = write_key_frame(&sequence, &header, &tiles).unwrap();

                    let mut known = KnownHeaders::default();
                    known.add_sequence(parsed);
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
