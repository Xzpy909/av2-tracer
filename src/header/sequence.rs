//! The sequence header: what all frames of a video have in common.

use super::segmentation::{Segment, SegmentFeatures};
use super::tiles::{TileLayout, TileLimits};
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};
use crate::obu::Layer;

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
    pub(crate) fn parse(r: &mut BitReader) -> Result<Self> {
        match r.variable_length()? {
            0 => Ok(ChromaLayout::Yuv420),
            1 => Ok(ChromaLayout::Monochrome),
            2 => Ok(ChromaLayout::Yuv444),
            3 => Ok(ChromaLayout::Yuv422),
            _ => Err(DecodeError::Unsupported("an unknown chroma format")),
        }
    }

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

impl FrameFields {
    /// The number of bits for the number of a slot.
    pub fn slot_bits(&self) -> u32 {
        self.references.next_power_of_two().ilog2()
    }
}

/// When to move the best candidate for a motion vector to the front.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum CandidateOrder {
    #[default]
    Unchanged,
    /// Only if there are many candidates next to the block.
    Constrained,
    Sorted,
}

/// The tools for blocks that move, besides plain copies. Frames can leave some of them out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MotionModes {
    /// The inter prediction is blended with an intra prediction.
    pub inter_intra: bool,
    /// The motion of the blocks around gives a warp.
    pub local_warp: bool,
    /// A warp with changes that are in the stream.
    pub delta_warp: bool,
    /// The warp of a block next to this one goes on.
    pub extended_warp: bool,
}

/// Which blocks correct their motion with the optical flow between their two references.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum OpticalFlow {
    #[default]
    Off,
    /// Each block says if it does.
    PerBlock,
    All,
    PerFrame,
}

/// Tools for blocks that are copied from somewhere else.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MotionTools {
    /// The last few vectors are candidates for the next blocks.
    pub vector_bank: bool,
    pub candidate_order: CandidateOrder,
    /// How many bits there can be for the choice of a candidate, and whether frames can change
    /// that.
    pub vector_bits: usize,
    pub vector_bits_can_change: bool,
    /// The same for blocks that are a copy from the same frame.
    pub block_vector_bits: usize,
    pub block_vector_bits_can_change: bool,
    /// Copied blocks can be adapted to the brightness around them.
    pub adapted_brightness: bool,
    pub modes: MotionModes,
    pub modes_can_change: bool,
    /// Warps in the stream can have all six parameters.
    pub six_parameters: bool,
    /// Two predictions can be blended with masks.
    pub masks: bool,
    /// Motion vectors of earlier frames are candidates.
    pub temporal_vectors: bool,
    /// Only the nearest frames give such vectors.
    pub fewer_temporal_vectors: bool,
    /// Motion can be followed through several frames.
    pub trajectories: bool,
    /// Frames can list their references instead of taking the best ones.
    pub explicit_references: bool,
    /// How many of the references can be used twice in the same block.
    pub same_reference_pairs: usize,
    /// Temporally interpolated prediction: a picture that is made from two references.
    pub interpolation: bool,
    /// The interpolated picture can be shown as a frame.
    pub interpolated_frames: bool,
    pub fills_holes: bool,
    pub interpolated_quantizer: bool,
    pub refines_interpolation: bool,
    /// The two predictions of a block can have different weights.
    pub weights: bool,
    /// Where one of the predictions lies outside of its frame, only the other one counts.
    pub implicit_masks: bool,
    /// The deblocking filter also works inside of blocks whose parts have different vectors.
    pub deblocks_parts: bool,
    pub optical_flow: OpticalFlow,
    /// Vectors can be refined by comparing the two references.
    pub refinement: bool,
    /// Frames can keep parts of a reference.
    pub partial_updates: bool,
    pub adaptive_differences: bool,
    pub derived_signs: bool,
    /// Blocks can have less precise vectors than the rest of the frame.
    pub block_precision: bool,
    pub global_motion: bool,
}

/// How blocks can be split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PartitionTools {
    /// Luma and chroma can be split in different ways.
    pub separate_chroma: bool,
    /// The same for intra blocks in inter frames.
    pub separate_chroma_inter: bool,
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
    /// Inter blocks have their own sine transforms.
    pub inter_sines: bool,
    pub reduced_partitions: bool,
    pub cross_chroma: bool,
    pub trellis: Choice,
    pub parity_hiding: bool,
    /// One set of probabilities is made from all tiles, instead of being taken from one tile.
    pub average_cdfs: bool,
    /// The probabilities that a frame starts with come from two references.
    pub blend_cdfs: bool,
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

/// Which layers there are, and which of them others are predicted from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Layers {
    /// The highest version and the highest temporal level.
    pub highest: Layer,
    /// For each version, the ones that it uses as references, as bits.
    versions: [u8; 8],
    /// The same for the temporal levels of each version.
    levels: [[u8; 4]; 8],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SequenceHeader {
    pub id: u32,
    pub info: StreamInfo,
    /// The headers leave out everything that a single picture does not need.
    pub single_picture: bool,
    pub layers: Layers,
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
        let layout = ChromaLayout::parse(r)?;
        let bit_depth = match r.variable_length()? {
            0 => 10,
            1 => 8,
            _ => return Err(DecodeError::Unsupported("an unknown bit depth")),
        };
        let mut fields = FrameFields { monotonic_output: true, ..Default::default() };
        let mut still_picture = true;
        let mut highest = Layer::default();
        if !single_picture {
            r.bits(3)?; // The layer configuration
            still_picture = r.flag()?;
            highest.level = r.small(2)?;
            highest.version = r.small(3)?;
            if highest.version > 0 {
                r.bits(u32::from(highest.version + 1).next_power_of_two().ilog2())?;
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
        let layers = Layers::parse(r, highest)?;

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
            layers,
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

impl Layers {
    /// A video with nothing but one version of each frame.
    pub fn single() -> Self {
        Layers {
            highest: Layer::default(),
            versions: std::array::from_fn(|version| u8::MAX >> (7 - version)),
            levels: [[1, 3, 7, 15]; 8],
        }
    }

    fn parse(r: &mut BitReader, highest: Layer) -> Result<Self> {
        // Layers can use all those below, unless there is a list.
        let Layers { mut versions, mut levels, .. } = Layers::single();
        if highest.version > 0 && r.flag()? {
            for (count, known) in (2..).zip(&mut versions[1..=highest.version.into()]) {
                *known = r.small(count)?;
            }
        }
        if highest.level > 0 && r.flag()? {
            let is_per_version = highest.version > 0 && r.flag()?;
            for version in 0..=usize::from(highest.version) {
                if version > 0 && !is_per_version {
                    levels[version] = levels[0];
                    continue;
                }
                let levels = &mut levels[version][1..=highest.level.into()];
                for (count, known) in (2..).zip(levels) {
                    *known = r.small(count)?;
                }
            }
        }
        Ok(Layers { highest, versions, levels })
    }

    /// Whether there can be several versions of each frame.
    pub fn has_versions(&self) -> bool {
        self.highest.version > 0
    }

    pub fn contains(&self, layer: Layer) -> bool {
        layer.version <= self.highest.version && layer.level <= self.highest.level
    }

    /// Whether frames of a layer can use those of another one as references.
    pub fn uses(&self, layer: Layer, other: Layer) -> bool {
        let version = usize::from(layer.version);
        self.versions[version] >> other.version & 1 == 1
            && self.levels[version][usize::from(layer.level)] >> other.level & 1 == 1
    }

    /// Whether a version depends on another one, maybe through others in between. Each version
    /// depends on itself.
    pub fn depends(&self, version: u8, other: u8) -> bool {
        version == other
            || (other..version)
                .filter(|&next| self.versions[usize::from(version)] >> next & 1 == 1)
                .any(|next| self.depends(next, other))
    }

    /// The place of a frame among those of all versions, which are shown one after the other.
    pub fn place(&self, order: i32, layer: Layer) -> i64 {
        i64::from(order) * (i64::from(self.highest.version) + 1) + i64::from(layer.version)
    }
}

impl PartitionTools {
    fn parse(r: &mut BitReader, single_picture: bool, monochrome: bool) -> Result<Self> {
        let separate_chroma = !monochrome && r.flag()?;
        let separate_chroma_inter = separate_chroma && !single_picture && r.flag()?;
        let extended = r.flag()?;
        let uneven_4way = extended && r.flag()?;
        let max_aspect_ratio = if r.flag()? { 2 << r.bits(1)? } else { 8 };
        Ok(PartitionTools {
            separate_chroma,
            separate_chroma_inter,
            extended,
            uneven_4way,
            max_aspect_ratio,
        })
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
                ..Default::default()
            });
        }
        let mut tools = MotionTools {
            modes: MotionModes {
                inter_intra: r.flag()?,
                local_warp: r.flag()?,
                delta_warp: r.flag()?,
                extended_warp: r.flag()?,
            },
            ..Default::default()
        };
        tools.modes_can_change = tools.modes != MotionModes::default() && r.flag()?;
        tools.six_parameters = tools.modes.delta_warp && r.flag()?;
        tools.masks = r.flag()?;
        tools.temporal_vectors = r.flag()?;
        tools.fewer_temporal_vectors = tools.temporal_vectors && r.flag()?;
        fields.order_hint_bits = r.bits(4)? + 1;
        tools.vector_bank = r.flag()?;
        tools.candidate_order = parse_candidate_order(r)?;
        tools.explicit_references = r.flag()?;
        fields.references = if r.flag()? { r.bits(4)? + 1 } else { 8 };
        fields.long_term_id_bits = r.bits(3)?;
        tools.vector_bits = r.below(MAX_VECTORS - 1)? as usize + 1;
        tools.vector_bits_can_change = r.flag()?;
        tools.block_vector_bits = r.below(MAX_BLOCK_VECTORS - 1)? as usize + 1;
        tools.block_vector_bits_can_change = r.flag()?;
        tools.same_reference_pairs = r.bits(2)? as usize;
        tools.interpolation = r.flag()?;
        if tools.interpolation {
            tools.interpolated_frames = !r.flag()?;
            tools.fills_holes = r.flag()?;
        }
        tools.trajectories = r.flag()?;
        tools.adapted_brightness = r.flag()?;
        tools.weights = r.flag()?;
        tools.implicit_masks = r.flag()?;
        tools.deblocks_parts = r.flag()?;
        tools.interpolated_quantizer =
            tools.interpolated_frames && tools.deblocks_parts && r.flag()?;
        tools.optical_flow = match r.bits(2)? {
            0 => OpticalFlow::Off,
            1 => OpticalFlow::PerBlock,
            2 => OpticalFlow::All,
            _ => OpticalFlow::PerFrame,
        };
        tools.refinement = r.flag()?;
        let refines = tools.optical_flow != OpticalFlow::Off || tools.refinement;
        tools.refines_interpolation = tools.interpolation && refines && r.flag()?;
        tools.partial_updates = r.flag()?;
        tools.adaptive_differences = r.flag()?;
        tools.derived_signs = r.flag()?;
        tools.block_precision = r.flag()?;
        tools.global_motion = r.flag()?;
        fields.short_refresh_flags = r.flag()?;
        Ok(tools)
    }
}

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
        let inter_sines = !single_picture && r.flag()?;
        let reduced_partitions = r.flag()?;
        let cross_chroma = !monochrome && r.flag()?;
        let mut trellis = if r.flag()? { Choice::On } else { Choice::Off };
        if trellis == Choice::On && !single_picture && r.flag()? {
            trellis = Choice::PerFrame;
        }
        let parity_hiding = trellis != Choice::On && r.flag()?;
        let (mut average_cdfs, mut blend_cdfs) = (single_picture, false);
        if !single_picture && r.flag()? {
            average_cdfs = r.flag()?;
            blend_cdfs = !average_cdfs;
        }
        let separate_uv_delta = !monochrome && r.flag()?;
        let equal_ac_dc = r.flag()?;
        let mut tools = TransformTools {
            skip_coding,
            intra_identity,
            intra_secondary,
            inter_secondary,
            chroma_dct_only,
            inter_sines,
            reduced_partitions,
            cross_chroma,
            trellis,
            parity_hiding,
            average_cdfs,
            blend_cdfs,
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

#[cfg(test)]
mod tests {
    use super::*;

    const fn layer(version: u8, level: u8) -> Layer {
        Layer { version, level }
    }

    #[test]
    fn layers_without_a_list() {
        let layers = Layers::parse(&mut BitReader::new(&[0]), layer(2, 1)).unwrap();
        assert!(layers.uses(layer(2, 1), layer(0, 0)) && layers.uses(layer(1, 0), layer(1, 0)));
        assert!(!layers.uses(layer(0, 0), layer(1, 0)) && !layers.uses(layer(1, 0), layer(0, 1)));
        assert!(layers.depends(2, 1) && !layers.depends(1, 2));
        assert!(layers.contains(layer(2, 1)) && !layers.contains(layer(3, 0)));
        // Three versions for each place in the order.
        assert_eq!(layers.place(4, layer(1, 1)), 13);
    }

    #[test]
    fn layers_with_a_list() {
        // Version 1 uses itself and version 0, version 2 uses itself and version 1. Then the
        // temporal levels: only those of version 1 use lower ones.
        let bits = [0b1111_1011, 0b1011_1000];
        let layers = Layers::parse(&mut BitReader::new(&bits), layer(2, 1)).unwrap();
        assert!(layers.uses(layer(2, 0), layer(1, 0)) && !layers.uses(layer(2, 0), layer(0, 0)));
        assert!(layers.depends(2, 0));
        assert!(layers.uses(layer(1, 1), layer(0, 0)) && !layers.uses(layer(0, 1), layer(0, 0)));
        assert!(!layers.uses(layer(2, 1), layer(1, 0)));
    }
}
