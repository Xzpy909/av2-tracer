//! Encodes a single frame: chooses how well each part should look, finds the best way to encode its
//! blocks, chooses filters, and writes all of it.

use super::cleaning::{clean, Others};
use super::color::Eye;
use super::copies::Finished;
use super::effort::Effort;
use super::filters::FilterSearch;
use super::group::KeptFrame;
use super::importance;
use super::lines::find_lines;
use super::logarithm::exp2;
use super::motion::{guess_motion, Guesses};
use super::plan::{Plan, Writer};
use super::progress::ImageProgress;
use super::pyramid::{Pyramid, Reference};
use super::quality::{self, bit_price, choose_index, FrameQuality, Segments, Weights};
use super::repeats::{Luma, Repeats, PICTURE_SHARES, VIDEO_SHARES};
use super::rows::Rows;
use super::search::{MotionSources, SearchedReference};
use super::threads::Threads;
use super::visibility::{self, fine_texture, Masking, WEIGHT_SIZE};
use super::{headers, search};
use crate::cdf::Cdfs;
use crate::error::EncodeError;
use crate::frame::{Frame, Picture};
use crate::grid::Grid;
use crate::header::{
    max_index, BlockCopy, ChromaLayout, ColorInfo, FrameHeader, FrameSize, Quantization,
    SequenceHeader, Slot, Slots, StoredFrame,
};
use crate::matrices::OwnMatrices;
use crate::motion::MotionField;
use crate::obu::Layer;
use crate::tile::{keeps_cdfs, start_cdfs, Decoded, FilterChoices, FrameContext, Tile};
use std::ops::Range;
use std::sync::Arc;

/// A frame as it was before.
pub(super) struct Original {
    /// The samples. The planes are filled up to whole superblocks with those at the edges.
    pub picture: Picture,
    /// Copies of the luma samples for finding motion.
    pub luma: Arc<Pyramid>,
    /// Whether this frame shows something else than the one before.
    pub starts_scene: bool,
    /// How things seem to have moved since the frame before, if there is one.
    pub motion: Option<Guesses>,
}

impl Original {
    pub fn new(frame: &Frame, threads: &Threads) -> Self {
        let size = FrameSize::whole(frame.width(), frame.height());
        let (bit_depth, layout, color) = (frame.bit_depth(), frame.layout(), frame.color());
        let planes = fill_up(frame, &size);
        Self::from_picture(Picture { size, bit_depth, layout, color, planes }, threads)
    }

    /// The same frame with other samples. The planes have the same size.
    pub fn with_planes(&self, planes: Vec<Grid<u16>>, threads: &Threads) -> Self {
        let Picture { size, bit_depth, layout, color, .. } = self.picture;
        Self::from_picture(Picture { size, bit_depth, layout, color, planes }, threads)
    }

    /// Takes a picture whose planes are filled up.
    fn from_picture(picture: Picture, threads: &Threads) -> Self {
        let size = (4 * picture.size.columns, 4 * picture.size.rows);
        let luma = Pyramid::new(&picture.planes[0], size, picture.bit_depth, threads);
        Original { picture, luma: Arc::new(luma), starts_scene: false, motion: None }
    }
}

/// A frame to encode.
#[derive(Clone, Copy)]
pub(super) struct Task<'a> {
    pub original: &'a Original,
    /// Other frames that help to remove its noise. Without them, it stays.
    pub others: Option<&'a Others<'a>>,
    /// How much errors matter in each part, because of other frames that depend on it.
    pub importance: Option<&'a Grid<f32>>,
    /// Whether weak lines need more bits, because otherwise all frames that depend on this one would
    /// lose them.
    pub keeps_lines: bool,
    pub sequence: &'a SequenceHeader,
    /// The number of frames since the last key frame.
    pub order: i32,
    /// How much detail may be lost, in the scale for 8 bits per sample. Without it, nothing is.
    pub quantizer: Option<i32>,
    /// What the frame can be predicted from. Key frames have nothing.
    pub earlier: Option<Earlier<'a>>,
    /// Whether this is a screen with text. Without this, the frame itself tells.
    pub is_screen: Option<bool>,
    pub effort: &'a Effort,
    pub threads: &'a Threads,
    pub progress: &'a ImageProgress,
}

/// The frames that another one can be predicted from.
#[derive(Clone, Copy)]
pub(super) struct Earlier<'a> {
    /// They come with their slots, and the best ones come first.
    pub references: &'a [(usize, &'a KeptFrame)],
    /// The slots that the new frame goes to, as bits.
    pub refreshes: u32,
    /// Whether the new frame is shown at once.
    pub is_shown: bool,
}

/// What a frame seems to show.
#[derive(Default)]
struct Content {
    /// Whether many of its parts look the same as others. Then it is mostly text or something else
    /// on a screen, and has sharp edges and few colors.
    is_screen: bool,
    /// These parts, if the frame can have copies.
    repeats: Option<Repeats>,
}

/// A frame that was encoded.
pub(super) struct Encoded {
    /// The payload of its unit.
    pub payload: Vec<u8>,
    /// What decoders get, and keep for later frames.
    pub stored: StoredFrame,
    /// The same prepared for finding motion, if others can be predicted from the frame.
    pub samples: Option<Reference>,
    /// The usual quantizer in the scale for 8 bits.
    pub quantizer: i32,
    /// Whether this is a screen with text.
    pub is_screen: bool,
    /// The sequence header that goes with it. For single pictures, this has just the tools that
    /// they use.
    pub sequence: SequenceHeader,
}

/// The quantizer index for a quantizer in the scale for 8 bits. With more bits, samples are larger,
/// and so are the steps for the same quantizer.
fn index_of(quantizer: i32, bit_depth: u8) -> usize {
    let max = max_index(bit_depth) as i32;
    (quantizer + max - 255).clamp(1, max) as usize
}

impl Task<'_> {
    /// Finds the best way to encode the frame, and writes it.
    pub fn run(&self) -> Result<Encoded, EncodeError> {
        let content = self.look_at_content();
        // People still see the noise in other frames, so this looks at the frame as it was before.
        let (weights, quantization) = self.choose_quality(&content);
        let cleaned = self.others.map(|others| {
            let bit_depth = self.original.picture.bit_depth;
            let step = quality::step_size(quantization.base_index, 0, bit_depth);
            clean(self.original, others, step, self.threads)
        });
        let task = Task { original: cleaned.as_ref().unwrap_or(self.original), ..*self };
        task.encode(content, weights, quantization)
    }

    /// Does this with the chosen quality.
    fn encode(
        &self,
        content: Content,
        mut weights: Weights,
        quantization: Quantization,
    ) -> Result<Encoded, EncodeError> {
        let Task { original, effort, threads, progress, .. } = *self;
        let Picture { layout, color, bit_depth, planes: ref source, .. } = original.picture;
        let size = self.size();
        let mut sequence = self.sequence.clone();
        if content.is_screen && sequence.single_picture {
            sequence.transform.skip_coding = true;
            sequence.transform.intra_identity = true;
            // Copies take all planes if these are divided into the same blocks. Palettes and other
            // sharp shapes also have the same borders in all of them.
            sequence.partition.separate_chroma &= layout != ChromaLayout::Yuv444;
        }
        let mut header = match self.earlier {
            Some(Earlier { references, refreshes, is_shown }) => {
                let mut slots = Slots::default();
                for (slot, frame) in references {
                    slots.slots[*slot] = Some(frame.slot.clone());
                }
                let list: Vec<usize> = references.iter().map(|(slot, _)| *slot).collect();
                let order = self.order;
                FrameHeader {
                    refreshes,
                    is_shown_now: is_shown,
                    ..headers::inter_frame_header(
                        &sequence,
                        order,
                        size,
                        quantization,
                        &list,
                        &slots,
                    )?
                }
            }
            None => headers::key_frame_header(&sequence, self.order, size, quantization)?,
        };
        header.screen_content = content.is_screen;
        if content.repeats.is_some() {
            header.whole_vectors = true;
            let choice_bits = sequence.motion.block_vector_bits;
            header.block_copy = Some(BlockCopy { choice_bits, whole_samples: true });
        }
        let has_usual_segments = sequence.segments.is_some();
        let segments =
            Segments::new(&header.quantization, &weights.luma, bit_depth, has_usual_segments);
        header.segmentation = segments.header();
        weights.hide_outside(size);
        let quality = FrameQuality { weights, segments };
        let earlier = self.earlier.iter().flat_map(|earlier| earlier.references);
        let references: Vec<Slot> = earlier.map(|(_, frame)| frame.slot.clone()).collect();
        let mut decoded = Decoded::new(&sequence, &header, &references);
        let (rough, details) = roughen(source, &sequence, &header, &quality, threads);

        let cdfs = start_cdfs(&sequence, &header, &references);
        let (own_matrices, motion_field) = (OwnMatrices::default(), MotionField::default());
        let context = FrameContext::new(
            &sequence,
            &header,
            (&references, &motion_field),
            (&cdfs, &own_matrices),
            &decoded.blocks,
        );
        let current = &original.luma.planes[0];
        let searched = self.searched_references(&header);
        let motion = self.earlier.map(|_| {
            let references = searched.iter().map(|(number, samples, guesses, distance)| {
                SearchedReference { number: *number, samples, guesses, distance: *distance }
            });
            MotionSources { current, references: references.collect() }
        });
        let rows = Rows {
            motion: motion.as_ref(),
            context: &context,
            source,
            rough: &rough,
            details: &details,
            quality: &quality,
            effort,
            progress,
            copies: content.repeats.as_ref().map(|repeats| {
                let units = header.superblock_size / 4;
                let (rows, columns) = (header.size.rows, header.size.columns);
                (repeats, Finished::new(rows.div_ceil(units), columns.div_ceil(units)))
            }),
        };
        let plans = rows.plan(&mut decoded, threads);

        if !header.quantization.all_lossless {
            let usual = quality.segments.usual_steps;
            let price = bit_price(header.inter.is_some());
            let weights = usual.map(|step| 1.0 / (price * step * step));
            let search = FilterSearch {
                sequence: &sequence,
                source,
                weights,
                visibility: &quality.weights,
                effort,
                threads,
            };
            search.run(&mut header, &mut decoded);
        }
        if sequence.single_picture {
            headers::keep_used_filters(&mut sequence, &header.filters);
        }

        let motion = (&references[..], &motion_field);
        let start = (&cdfs, &own_matrices);
        let (tiles, ends) = write_tiles(&sequence, &header, motion, start, &plans, &mut decoded);
        let payload = headers::write_frame(&sequence, &header, &references, &tiles)?;
        let what = (Layer::default(), color);
        let stored =
            StoredFrame::new(&sequence, &header, &references, what, (cdfs, &ends), &mut decoded);
        let more_steps = max_index(bit_depth) as i32 - 255;
        let quantizer = header.quantization.base_index as i32 - more_steps;
        let is_reference = !sequence.single_picture && header.refreshes != 0;
        let samples = is_reference.then(|| {
            let size = (4 * header.size.columns, 4 * header.size.rows);
            Reference::new(&stored.picture.planes[0], size, bit_depth, threads)
        });
        let is_screen = header.screen_content;
        Ok(Encoded { payload, stored, samples, quantizer, is_screen, sequence })
    }

    /// The width and height of the frame.
    fn size(&self) -> (usize, usize) {
        let size = &self.original.picture.size;
        (size.width, size.height)
    }

    /// The references in which blocks are searched: their numbers, their samples, a rough idea of
    /// the motion, and how many frames they are before this one.
    fn searched_references(&self, header: &FrameHeader) -> Vec<(i8, &Reference, Guesses, i32)> {
        let frames = self.earlier.iter().flat_map(|earlier| earlier.references);
        let headers = header.inter.iter().flat_map(|inter| &inter.references);
        let list = frames.zip(headers).enumerate().take(self.effort.references);
        self.threads.in_parallel(list.collect(), |(number, ((_, frame), reference))| {
            let guesses = guess_motion(&self.original.luma, &frame.samples.pyramid);
            (number as i8, &frame.samples, guesses, reference.distance)
        })
    }

    /// Finds out whether many parts of the frame look the same as others, such as letters.
    fn look_at_content(&self) -> Content {
        if let Some(is_screen) = self.is_screen {
            return Content { is_screen, repeats: None };
        }
        let Picture { layout, color, bit_depth, ref planes, .. } = self.original.picture;
        // Small color planes do not have copies, so they need blocks of their own.
        let can_have_copies = self.sequence.partition.separate_chroma
            || layout.planes() == 1
            || layout.shifts() == (0, 0);
        if !can_have_copies {
            return Content::default();
        }
        let step = match self.quantizer {
            Some(quantizer) => quality::step_size(index_of(quantizer, bit_depth), 0, bit_depth),
            None => 1.0,
        };
        let luma_bits = match color.matrix {
            // Only the other planes need more bits.
            ColorInfo::EXACT_DIFFERENCES => bit_depth - 2,
            _ => bit_depth,
        };
        let luma = Luma::new(&planes[0], self.size(), luma_bits, step);
        let min_shares = if self.sequence.single_picture { PICTURE_SHARES } else { VIDEO_SHARES };
        let is_screen = Repeats::are_common(&luma, min_shares, self.threads);
        let has_copies = is_screen && self.earlier.is_none();
        Content { is_screen, repeats: has_copies.then(|| Repeats::find(&luma, self.threads)) }
    }

    /// Chooses how much errors count in each part of the frame, and the usual steps between the
    /// levels of coefficients.
    fn choose_quality(&self, content: &Content) -> (Weights, Quantization) {
        let (sequence, threads, size) = (self.sequence, self.threads, self.size());
        let Picture { color, layout, bit_depth, planes: ref source, .. } = self.original.picture;
        let Some(quantizer) = self.quantizer else {
            let [rows, columns] = [size.1, size.0].map(|size| size.next_multiple_of(256));
            let luma = Grid::new(rows / WEIGHT_SIZE, columns / WEIGHT_SIZE, 1.0);
            return (Weights { luma, color: None }, Quantization::default());
        };
        let is_picture = sequence.single_picture;
        let masking = match (content.is_screen, is_picture) {
            (true, _) => Masking::TEXT,
            (_, true) => Masking::PHOTO,
            (_, false) => Masking::VIDEO,
        };
        let masking = masking.adapted_to(color.transfer);
        let visible = visibility::weights(&source[0], size, bit_depth, masking, threads);
        let mut weights = visible.clone();
        let mut usual = index_of(quantizer, bit_depth);
        if let Some(importance) = self.importance {
            // This counts for luma and color, but what the eye sees is different for them.
            const RATIO: usize = importance::SIZE / WEIGHT_SIZE;
            let mut importance = importance.clone();
            usual = choose_index(usual, &mut importance, bit_depth);
            let columns = importance.stride();
            let rows = importance.values().len() / columns;
            let stride = weights.stride();
            for (i, weight) in weights.values_mut().enumerate() {
                let (row, column) = (i / stride / RATIO, i % stride / RATIO);
                *weight *= importance[(row.min(rows - 1), column.min(columns - 1))];
            }
        }
        if self.keeps_lines {
            /// How much more errors count in weak lines, as a power of 2.
            const LINES: f32 = 0.75;
            let lines = find_lines(&self.original.luma.planes[0], threads);
            for row in 0..lines.rows() {
                let weights = weights.row_mut(row, 0..lines.stride()).iter_mut();
                for (weight, line) in weights.zip(lines.row(row, 0..lines.stride())) {
                    *weight *= exp2(LINES * line);
                }
            }
        }
        if let Some(repeats) = &content.repeats {
            let step = quality::step_size(usual, 0, bit_depth);
            repeats.raise_weights(&source[0], size, bit_depth, step, &mut weights, threads);
        }
        let texture = (is_picture && !content.is_screen)
            .then(|| fine_texture(&source[0], &weights, size, bit_depth));
        let index = choose_index(usual, &mut weights, bit_depth);
        let mut quantization = quality::quantization(sequence, &color, index, usual, texture);
        let mut of_color = None;
        if let (false, Some(eye)) = (is_picture, Eye::new(&color, layout)) {
            let step = quality::step_size(index, 0, bit_depth) / f32::from(1u16 << (bit_depth - 8));
            quality::change_color_steps(&mut quantization, |usual| {
                let quality = eye.judge(self.original, [&visible, &weights], step, usual, threads);
                of_color = Some(quality.weights);
                quality.steps
            });
        }
        (Weights { luma: weights, color: of_color }, quantization)
    }
}

/// For all planes, samples that are similar to those that a decoder will have, and about how many
/// bits the details in each square of 8x8 samples take.
fn roughen(
    source: &[Grid<u16>],
    sequence: &SequenceHeader,
    header: &FrameHeader,
    quality: &FrameQuality,
    threads: &Threads,
) -> (Vec<Grid<u16>>, Vec<Grid<f32>>) {
    let max = (1 << sequence.info.bit_depth) - 1;
    let rough = threads.in_parallel(source.iter().enumerate().collect(), |(plane, source)| {
        let (shift_x, shift_y) = if plane > 0 { sequence.info.layout.shifts() } else { (0, 0) };
        let rows = (4 * header.size.rows).next_multiple_of(64) >> shift_y;
        if header.quantization.all_lossless {
            return (source.clone(), Grid::new(rows / 8, source.stride() / 8, 0.0));
        }
        let step = quality.segments.usual_steps[plane];
        let step_of = |row: usize, column: usize| {
            let rows = row << shift_y..(row + 1) << shift_y;
            let columns = column << shift_x..(column + 1) << shift_x;
            let count = (rows.len() * columns.len()) as f32;
            let weights = quality.weights.of(plane);
            let weights = rows.flat_map(|row| weights.row(row, columns.clone()));
            step / (weights.sum::<f32>() / count).max(f32::MIN_POSITIVE).sqrt()
        };
        search::draft::roughen(source, rows, step_of, max)
    });
    rough.into_iter().unzip()
}

/// The areas of all tiles, as rows and columns in units of four luma samples.
pub(super) fn tile_areas(
    header: &FrameHeader,
) -> impl Iterator<Item = (Range<usize>, Range<usize>)> + '_ {
    let ranges = |starts: &[usize]| starts.windows(2).map(|ends| ends[0]..ends[1]).collect();
    let columns: Vec<Range<usize>> = ranges(&header.tiles.column_starts);
    header.tiles.row_starts.windows(2).flat_map(move |rows| {
        let rows = rows[0]..rows[1];
        columns.clone().into_iter().map(move |columns| (rows.clone(), columns))
    })
}

/// Writes the blocks of all tiles, and which filters they use. This is what `decoded.filters` has.
/// Also gives the probabilities at the end of those tiles that later frames can go on with.
fn write_tiles(
    sequence: &SequenceHeader,
    header: &FrameHeader,
    (references, motion_field): (&[Slot], &MotionField),
    (cdfs, own_matrices): (&Cdfs, &OwnMatrices),
    plans: &[Plan],
    decoded: &mut Decoded,
) -> (Vec<Vec<u8>>, Vec<Cdfs>) {
    let motion = (references, motion_field);
    let start = (cdfs, own_matrices);
    let context = FrameContext::new(sequence, header, motion, start, &decoded.blocks);
    if header.has_vectors() {
        // Blocks look for vectors in others that may not be there yet.
        decoded.forget_blocks();
    }
    let choices = FilterChoices::new(sequence, header, references);
    let choices = std::mem::replace(&mut decoded.filters, choices);
    let mut ends = Vec::new();
    let write = |(number, ((rows, columns), plan))| {
        let tile = Tile::new(&context, decoded, rows, columns, Writer::new(plan, &choices));
        let (cdfs, writer) = tile.decode(true).expect(NO_ERRORS);
        debug_assert!(writer.is_finished());
        if keeps_cdfs(header, number) {
            ends.push(*cdfs);
        }
        writer.encoder.finish()
    };
    let tiles = tile_areas(header).zip(plans).enumerate().map(write).collect();
    (tiles, ends)
}

pub(super) const NO_ERRORS: &str = "the encoder only makes choices that are possible";

/// Copies the samples of a frame. The planes are filled up to whole superblocks with the samples at
/// the edges.
fn fill_up(frame: &Frame, size: &FrameSize) -> Vec<Grid<u16>> {
    let planes = frame.planes().enumerate().map(|(i, plane)| {
        let (shift_x, shift_y) = if i > 0 { frame.layout().shifts() } else { (0, 0) };
        let height = (4 * size.rows).next_multiple_of(256) >> shift_y;
        let width = (4 * size.columns).next_multiple_of(256) >> shift_x;
        let mut output = Grid::new(height, width, 0);
        for y in 0..height {
            let samples = plane.row(y.min(plane.height() - 1));
            let (inside, outside) = output.row_mut(y, 0..width).split_at_mut(samples.len());
            inside.copy_from_slice(samples);
            outside.fill(samples[samples.len() - 1]);
        }
        output
    });
    planes.collect()
}
