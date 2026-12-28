//! The sequence header: what all frames of a video have in common.

use super::segmentation::{Segment, SegmentFeatures};
use super::tiles::{TileLayout, TileLimits};
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};

/// How large the two color planes are compared to the luma plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromaLayout {
    /// There are no color planes.
    Monochrome,
    /// 4:2:0. Color planes have half the width and half the height.
    Yuv420,
    /// 4:2:2. Color planes have half the width and the full height.
    Yuv422,
    /// 4:4:4. All planes have the same size.
    Yuv444,
}

impl ChromaLayout {
    /// By how many bits the luma width and height are shifted to get the size of a color plane.
    ///
    /// Monochrome video counts as 4:2:0 here.
    pub const fn shifts(self) -> (usize, usize) {
        match self {
            ChromaLayout::Monochrome | ChromaLayout::Yuv420 => (1, 1),
            ChromaLayout::Yuv422 => (1, 0),
            ChromaLayout::Yuv444 => (0, 0),
        }
    }

    /// One plane for monochrome video, three otherwise.
    pub const fn planes(self) -> usize {
        match self {
            ChromaLayout::Monochrome => 1,
            _ => 3,
        }
    }
}

/// What the start of a stream says about the whole video.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamInfo {
    /// The profile, as the number `seq_profile_idc` of the specification.
    pub profile: u8,
    /// The level, as the number `seq_level_idx` of the specification.
    pub level: u8,
    /// Whether the video uses the High tier of its level.
    pub high_tier: bool,
    /// The largest width of a frame, before cropping.
    pub max_width: u32,
    /// The largest height of a frame, before cropping.
    pub max_height: u32,
    /// Bits per sample: 8 or 10.
    pub bit_depth: u8,
    /// The size of the color planes.
    pub layout: ChromaLayout,
    /// Whether the stream holds a single picture.
    pub still_picture: bool,
    /// Whether frames may come with film grain.
    pub film_grain: bool,
}

/// The tools that a header may turn on, leave out, or leave to each frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Choice {
    Off,
    On,
    PerFrame,
}

/// How many samples to cut off at each side.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Cropping {
    pub left: usize,
    pub right: usize,
    pub top: usize,
    pub bottom: usize,
}

/// Lengths of fields in frame headers, and which fields there are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FrameFields {
    pub width_bits: u32,
    pub height_bits: u32,
    pub order_hint_bits: u32,
    pub long_term_id_bits: u32,
    pub references: u32,
    pub short_refresh_flags: bool,
    pub monotonic_output: bool,
}

/// When to move the best candidate for a motion vector to the front.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CandidateOrder {
    Unchanged,
    /// Only if there are many candidates next to the block.
    Constrained,
    Sorted,
}

/// Tools for blocks that are copied from somewhere else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MotionTools {
    /// The last few vectors are candidates for the next blocks.
    pub vector_bank: bool,
    pub candidate_order: CandidateOrder,
    /// How many bits there can be for the choice of a candidate when a block is a copy from the
    /// same frame, and whether frames can change that.
    pub block_vector_bits: usize,
    pub block_vector_bits_can_change: bool,
    /// Copied blocks can be adapted to the brightness around them.
    pub adapted_brightness: bool,
}

/// How blocks can be split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PartitionTools {
    /// Luma and chroma can be split in different ways.
    pub separate_chroma: bool,
    pub extended: bool,
    pub uneven_4way: bool,
    /// The largest ratio of the longer side of a block to the shorter one.
    pub max_aspect_ratio: usize,
}

/// Tools that predict blocks from the samples around them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IntraTools {
    /// Prediction with matrices.
    pub matrix: bool,
    pub edge_filter: bool,
    /// Prediction from lines that do not touch the block.
    pub multiple_lines: bool,
    pub chroma_from_luma: bool,
    /// Which filter gives luma samples at the chroma positions.
    pub luma_filter: u8,
    pub cross_component: bool,
    /// Prediction from both sides at once.
    pub bidirectional: bool,
}

/// Tools for the coefficients, and how they are scaled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TransformTools {
    /// Forward skip coding, which goes without a transform.
    pub skip_coding: bool,
    pub intra_identity: bool,
    pub intra_secondary: bool,
    pub inter_secondary: bool,
    pub chroma_dct_only: bool,
    pub reduced_partitions: bool,
    pub cross_chroma: bool,
    pub trellis: Choice,
    pub parity_hiding: bool,
    /// One set of probabilities is made from all tiles, instead of being taken from one tile.
    pub average_cdfs: bool,
    pub separate_uv_delta: bool,
    pub equal_ac_dc: bool,
    pub base_y_dc: i32,
    pub base_uv_dc: i32,
    pub base_uv_ac: i32,
    pub frame_y_dc: bool,
    pub frame_uv_dc: bool,
    pub frame_uv_ac: bool,
}

/// The filters that frames can use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FilterTools {
    /// Whether filters use samples of other tiles.
    pub across_tiles: bool,
    pub cdef: bool,
    /// Whether CDEF is for blocks without coefficients too.
    pub cdef_skipped: Choice,
    pub guided: bool,
    pub guided_unit_is_superblock: bool,
    pub restoration: bool,
    /// Whether luma and chroma can use each of the two kinds of restoration.
    pub restoration_kinds: [[bool; 2]; 2],
    pub sample_offset: bool,
    pub offset_unit_is_superblock: bool,
    /// The length of numbers for the deblocking filter.
    pub deblocking_bits: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SequenceHeader {
    pub id: u32,
    pub info: StreamInfo,
    /// The headers leave out everything that a single picture does not need.
    pub single_picture: bool,
    /// There can be several versions of each frame.
    pub has_layers: bool,
    pub cropping: Cropping,
    pub fields: FrameFields,
    /// The width of a superblock: 64, 128 or 256.
    pub superblock_size: usize,
    pub partition: PartitionTools,
    /// 8 or 16.
    pub max_segments: usize,
    pub segments: Option<SegmentFeatures>,
    pub segments_can_change: bool,
    pub intra: IntraTools,
    pub motion: MotionTools,
    pub screen_content: Choice,
    pub integer_motion: Choice,
    pub transform: TransformTools,
    pub filters: FilterTools,
    pub tiles: Option<TileLayout>,
    pub tiles_can_change: bool,
}

impl SequenceHeader {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let r = &mut BitReader::new(data);
        let id = r.variable_length()?;
        let profile = r.small(5)?;
        let single_picture = r.flag()?;
        let level = r.small(5)?;
        let high_tier = level > 3 && !single_picture && r.flag()?;
        let layout = match r.variable_length()? {
            0 => ChromaLayout::Yuv420,
            1 => ChromaLayout::Monochrome,
            2 => ChromaLayout::Yuv444,
            3 => ChromaLayout::Yuv422,
            _ => return Err(DecodeError::Unsupported("an unknown chroma format")),
        };
        let bit_depth = match r.variable_length()? {
            0 => 10,
            1 => 8,
            _ => return Err(DecodeError::Unsupported("an unknown bit depth")),
        };
        let mut fields = FrameFields { monotonic_output: true, ..Default::default() };
        let mut still_picture = true;
        let (mut temporal_layers, mut layers) = (0, 0);
        if !single_picture {
            r.bits(3)?; // The layer configuration
            still_picture = r.flag()?;
            temporal_layers = r.small(2)?;
            layers = r.small(3)?;
            if layers > 0 {
                r.bits(u32::from(layers + 1).next_power_of_two().ilog2())?;
            }
            fields.monotonic_output = r.flag()?;
        }
        fields.width_bits = r.bits(4)? + 1;
        fields.height_bits = r.bits(4)? + 1;
        let max_width = r.bits(fields.width_bits)? + 1;
        let max_height = r.bits(fields.height_bits)? + 1;
        let mut cropping = Cropping::default();
        if r.flag()? {
            cropping.left = r.variable_length()? as usize;
            cropping.right = r.variable_length()? as usize;
            cropping.top = r.variable_length()? as usize;
            cropping.bottom = r.variable_length()? as usize;
        }
        if cropping.left.saturating_add(cropping.right) >= max_width as usize
            || cropping.top.saturating_add(cropping.bottom) >= max_height as usize
        {
            return Err(DecodeError::Invalid("nothing is left after cropping"));
        }
        if !single_picture {
            skip_timing(r)?;
        }
        skip_dependencies(r, u32::from(temporal_layers), u32::from(layers))?;

        let superblock_size = if r.flag()? {
            256
        } else if r.flag()? {
            128
        } else {
            64
        };
        let monochrome = layout == ChromaLayout::Monochrome;
        let partition = PartitionTools::parse(r, single_picture, monochrome)?;
        let max_segments = if r.flag()? { 16 } else { 8 };
        let mut segments = None;
        let mut segments_can_change = false;
        if r.flag()? {
            segments_can_change = r.flag()?;
            segments = Some(Segment::parse_all(r, max_segments)?);
        }
        let intra = IntraTools {
            matrix: r.flag()?,
            edge_filter: r.flag()?,
            multiple_lines: r.flag()?,
            chroma_from_luma: r.flag()?,
            luma_filter: if monochrome { 0 } else { r.small(2)? },
            cross_component: r.flag()?,
            bidirectional: r.flag()?,
        };
        let motion = MotionTools::parse(r, single_picture, &mut fields)?;
        let mut screen_content = Choice::PerFrame;
        let mut integer_motion = Choice::PerFrame;
        if !single_picture {
            screen_content = parse_choice(r)?;
            if screen_content != Choice::Off {
                integer_motion = parse_choice(r)?;
            }
        }
        let transform = TransformTools::parse(r, single_picture, monochrome)?;
        let filters = FilterTools::parse(r, single_picture, superblock_size)?;
        let limits = TileLimits { level, high_tier };
        let mut tiles = None;
        let mut tiles_can_change = false;
        if r.flag()? {
            tiles_can_change = r.flag()?;
            let size = (max_width as usize, max_height as usize);
            tiles = Some(TileLayout::parse(r, size, limits, superblock_size, superblock_size)?);
        }
        let film_grain = r.flag()?;
        Ok(SequenceHeader {
            id,
            info: StreamInfo {
                profile,
                level,
                high_tier,
                max_width,
                max_height,
                bit_depth,
                layout,
                still_picture,
                film_grain,
            },
            single_picture,
            has_layers: layers > 0,
            cropping,
            fields,
            superblock_size,
            partition,
            max_segments,
            segments,
            segments_can_change,
            intra,
            motion,
            screen_content,
            integer_motion,
            transform,
            filters,
            tiles,
            tiles_can_change,
        })
    }

    pub fn tile_limits(&self) -> TileLimits {
        TileLimits { level: self.info.level, high_tier: self.info.high_tier }
    }
}

/// A flag that says if frames decide, and otherwise another one with the decision.
fn parse_choice(r: &mut BitReader) -> Result<Choice> {
    Ok(if r.flag()? {
        Choice::PerFrame
    } else if r.flag()? {
        Choice::On
    } else {
        Choice::Off
    })
}

/// When frames should be decoded and shown.
fn skip_timing(r: &mut BitReader) -> Result<()> {
    if r.flag()? {
        r.bits(4)?;
    }
    if r.flag()? {
        r.bits(32)?;
        if r.flag()? {
            r.variable_length()?;
            r.variable_length()?;
            r.flag()?;
        }
    }
    Ok(())
}

/// Which layers need which others.
fn skip_dependencies(r: &mut BitReader, temporal_layers: u32, layers: u32) -> Result<()> {
    if layers > 0 && r.flag()? {
        for layer in 1..=layers {
            r.bits(layer + 1)?;
        }
    }
    if temporal_layers > 0 && r.flag()? {
        let for_each_layer = layers > 0 && r.flag()?;
        for _ in 0..if for_each_layer { layers + 1 } else { 1 } {
            for layer in 1..=temporal_layers {
                r.bits(layer + 1)?;
            }
        }
    }
    Ok(())
}

impl PartitionTools {
    fn parse(r: &mut BitReader, single_picture: bool, monochrome: bool) -> Result<Self> {
        let separate_chroma = !monochrome && r.flag()?;
        if separate_chroma && !single_picture {
            r.flag()?; // The same for blocks in inter frames
        }
        let extended = r.flag()?;
        let uneven_4way = extended && r.flag()?;
        let max_aspect_ratio = if r.flag()? { 2 << r.bits(1)? } else { 8 };
        Ok(PartitionTools { separate_chroma, extended, uneven_4way, max_aspect_ratio })
    }
}

impl MotionTools {
    /// Reads the settings for inter frames. Blocks that are copied from the same frame use some of
    /// them too.
    fn parse(r: &mut BitReader, single: bool, fields: &mut FrameFields) -> Result<Self> {
        const MAX_VECTORS: u32 = 6;
        const MAX_BLOCK_VECTORS: u32 = 4;
        if single {
            fields.references = 2;
            return Ok(MotionTools {
                vector_bank: r.flag()?,
                candidate_order: parse_candidate_order(r)?,
                block_vector_bits: r.below(MAX_BLOCK_VECTORS - 1)? as usize + 1,
                block_vector_bits_can_change: r.flag()?,
                adapted_brightness: r.flag()?,
            });
        }
        let motion_modes = r.bits(4)?;
        if motion_modes != 0 {
            r.flag()?;
        }
        if motion_modes & DELTA_WARP != 0 {
            r.flag()?;
        }
        r.flag()?; // Masks
        if r.flag()? {
            r.flag()?;
        }
        fields.order_hint_bits = r.bits(4)? + 1;
        let vector_bank = r.flag()?;
        let candidate_order = parse_candidate_order(r)?;
        r.flag()?; // Explicit reference frames
        fields.references = if r.flag()? { r.bits(4)? + 1 } else { 8 };
        fields.long_term_id_bits = r.bits(3)?;
        r.below(MAX_VECTORS - 1)?;
        r.flag()?;
        let block_vector_bits = r.below(MAX_BLOCK_VECTORS - 1)? as usize + 1;
        let block_vector_bits_can_change = r.flag()?;
        r.bits(2)?; // Compounds from the same frame
        let interpolated_frames = r.flag()?;
        let mut shows_interpolated = false;
        if interpolated_frames {
            shows_interpolated = !r.flag()?;
            r.flag()?;
        }
        r.flag()?; // Motion trajectories
        let adapted_brightness = r.flag()?;
        r.bits(2)?; // Weights and implicit masks
        if r.flag()? && shows_interpolated {
            r.flag()?;
        }
        let optical_flow = r.bits(2)?;
        let refinement = r.flag()?;
        if interpolated_frames && (optical_flow != 0 || refinement) {
            r.flag()?;
        }
        r.bits(5)?; // Partial updates, precision of motion vectors and global motion
        fields.short_refresh_flags = r.flag()?;
        Ok(MotionTools {
            vector_bank,
            candidate_order,
            block_vector_bits,
            block_vector_bits_can_change,
            adapted_brightness,
        })
    }
}

/// The flag for warping with a difference, in the group of flags for motion modes.
const DELTA_WARP: u32 = 1 << 1;

fn parse_candidate_order(r: &mut BitReader) -> Result<CandidateOrder> {
    Ok(if r.flag()? {
        CandidateOrder::Unchanged
    } else if r.flag()? {
        CandidateOrder::Constrained
    } else {
        CandidateOrder::Sorted
    })
}

impl TransformTools {
    fn parse(r: &mut BitReader, single_picture: bool, monochrome: bool) -> Result<Self> {
        const BASE_MIN: i32 = -23;
        let skip_coding = r.flag()?;
        let intra_identity = skip_coding || r.flag()?;
        let intra_secondary = r.flag()?;
        let inter_secondary = r.flag()?;
        let chroma_dct_only = !monochrome && r.flag()?;
        if !single_picture {
            r.flag()?; // Transforms for inter blocks
        }
        let reduced_partitions = r.flag()?;
        let cross_chroma = !monochrome && r.flag()?;
        let mut trellis = if r.flag()? { Choice::On } else { Choice::Off };
        if trellis == Choice::On && !single_picture && r.flag()? {
            trellis = Choice::PerFrame;
        }
        let parity_hiding = trellis != Choice::On && r.flag()?;
        let average_cdfs = single_picture || (r.flag()? && r.flag()?);
        let separate_uv_delta = !monochrome && r.flag()?;
        let equal_ac_dc = r.flag()?;
        let mut tools = TransformTools {
            skip_coding,
            intra_identity,
            intra_secondary,
            inter_secondary,
            chroma_dct_only,
            reduced_partitions,
            cross_chroma,
            trellis,
            parity_hiding,
            average_cdfs,
            separate_uv_delta,
            equal_ac_dc,
            base_y_dc: 0,
            base_uv_dc: 0,
            base_uv_ac: 0,
            frame_y_dc: false,
            frame_uv_dc: false,
            frame_uv_ac: false,
        };
        if !equal_ac_dc {
            tools.base_y_dc = BASE_MIN + r.bits(5)? as i32;
            tools.frame_y_dc = r.flag()?;
        }
        if !monochrome {
            if !equal_ac_dc {
                tools.base_uv_dc = BASE_MIN + r.bits(5)? as i32;
                tools.frame_uv_dc = r.flag()?;
            }
            tools.base_uv_ac = BASE_MIN + r.bits(5)? as i32;
            tools.frame_uv_ac = r.flag()?;
            if equal_ac_dc {
                tools.base_uv_dc = tools.base_uv_ac;
            }
        }
        Ok(tools)
    }
}

impl FilterTools {
    fn parse(r: &mut BitReader, single_picture: bool, superblock_size: usize) -> Result<Self> {
        let across_tiles = !r.flag()?;
        let cdef = r.flag()?;
        let guided = r.flag()?;
        let guided_unit_is_superblock = guided && superblock_size == 64 && r.flag()?;
        let restoration = r.flag()?;
        let mut restoration_kinds = [[false; 2]; 2];
        if restoration {
            restoration_kinds[0] = [!r.flag()?, !r.flag()?];
            restoration_kinds[1][1] = if r.flag()? { !r.flag()? } else { restoration_kinds[0][1] };
        }
        let sample_offset = r.flag()?;
        let offset_unit_is_superblock = sample_offset && r.flag()?;
        let cdef_skipped = if single_picture {
            Choice::PerFrame
        } else if r.flag()? {
            Choice::On
        } else if r.flag()? {
            Choice::Off
        } else {
            Choice::PerFrame
        };
        let deblocking_bits = r.bits(2)? + 2;
        Ok(FilterTools {
            across_tiles,
            cdef,
            cdef_skipped,
            guided,
            guided_unit_is_superblock,
            restoration,
            restoration_kinds,
            sample_offset,
            offset_unit_is_superblock,
            deblocking_bits,
        })
    }
}
