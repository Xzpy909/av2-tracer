//! Encodes a single frame: chooses how well each part should look, finds the best way to encode its
//! blocks, chooses filters, and writes all of it.

use super::copies::Finished;
use super::effort::Effort;
use super::filters::FilterSearch;
use super::importance;
use super::motion::{guess_motion, Guesses};
use super::plan::{Plan, Writer};
use super::progress::ImageProgress;
use super::pyramid::{Pyramid, Reference};
use super::quality::{self, bit_price, choose_index, FrameQuality, Segments};
use super::repeats::Repeats;
use super::rows::Rows;
use super::search::{MotionSources, SearchedReference};
use super::visibility::{self, fine_texture, Masking, WEIGHT_SIZE};
use super::{headers, search};
use crate::cdf::Cdfs;
use crate::encode::threads::Threads;
use crate::error::EncodeError;
use crate::frame::Frame;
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

/// A frame of a video as it was before.
pub(super) struct Original {
    pub frame: Frame,
    /// Its luma samples, prepared for finding motion.
    pub luma: Pyramid,
}

impl Original {
    pub fn new(frame: Frame, threads: &Threads) -> Self {
        let size = FrameSize::whole(frame.width(), frame.height());
        let source = fill_up(&frame, &size, 1);
        let sides = (4 * size.columns, 4 * size.rows);
        let luma = Pyramid::new(&source[0], sides, frame.bit_depth(), threads);
        Original { frame, luma }
    }
}

/// A frame to encode.
pub(super) struct Task<'a> {
    pub frame: &'a Frame,
    /// How much errors matter in each part, because of other frames that depend on it.
    pub importance: Option<&'a Grid<f32>>,
    pub sequence: &'a SequenceHeader,
    /// The place of the frame in the video.
    pub order: i32,
    /// How much detail may be lost, in the scale for 8 bits per sample. Without it, nothing is.
    pub quantizer: Option<i32>,
    /// What the frame can be predicted from. Key frames have nothing.
    pub earlier: Option<Earlier<'a>>,
    pub effort: &'a Effort,
    pub threads: &'a Threads,
    pub progress: &'a ImageProgress,
}

/// The frames that another one can be predicted from.
#[derive(Clone, Copy)]
pub(super) struct Earlier<'a> {
    pub slots: &'a Slots,
    /// Their samples, prepared for finding motion.
    pub samples: &'a [Option<Arc<Reference>>; 8],
    /// The slots that the new frame goes to, as bits.
    pub refreshes: u32,
    /// Whether the new frame is shown at once.
    pub is_shown: bool,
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
        let Task { frame, effort, threads, progress, .. } = *self;
        let size = (frame.width(), frame.height());
        let source = fill_up(frame, &FrameSize::whole(size.0, size.1), 3);
        let bit_depth = self.sequence.info.bit_depth;
        let layout = frame.layout();
        let repeats = self.find_repeats(&source);
        let (weights, quantization) = self.choose_quality(&source, repeats.as_ref());
        let mut sequence = self.sequence.clone();
        if repeats.is_some() {
            sequence.transform.skip_coding = true;
            sequence.transform.intra_identity = true;
            // Copies take all planes if these are divided into the same blocks. Palettes and other
            // sharp shapes also have the same borders in all of them.
            sequence.partition.separate_chroma &= layout != ChromaLayout::Yuv444;
        }
        let mut header = match self.earlier {
            Some(Earlier { slots, refreshes, is_shown, .. }) => FrameHeader {
                refreshes,
                is_shown_now: is_shown,
                ..headers::inter_frame_header(&sequence, self.order, size, quantization, slots)?
            },
            None => headers::key_frame_header(&sequence, self.order, size, quantization)?,
        };
        if repeats.is_some() {
            header.screen_content = true;
            header.whole_vectors = true;
            let choice_bits = sequence.motion.block_vector_bits;
            header.block_copy = Some(BlockCopy { choice_bits, whole_samples: true });
        }
        let segments = Segments::new(&header.quantization, &weights, bit_depth);
        header.segmentation = segments.header();
        let quality = FrameQuality { weights, segments };
        let references = self.references(&header);
        let mut decoded = Decoded::new(&sequence, &header, &references);
        let (rough, details) = roughen(&source, &sequence, &header, &quality, threads);

        let cdfs = start_cdfs(&sequence, &header, &references);
        let (own_matrices, motion_field) = (OwnMatrices::default(), MotionField::default());
        let context = FrameContext::new(
            &sequence,
            &header,
            (&references, &motion_field),
            (&cdfs, &own_matrices),
            &decoded.blocks,
        );
        let motion = self.earlier.map(|earlier| {
            let size = (4 * header.size.columns, 4 * header.size.rows);
            let current = Pyramid::new(&source[0], size, bit_depth, threads);
            let searched = self.searched_references(&header, &earlier, &current);
            (current, searched)
        });
        let motion = motion.as_ref().map(|(current, references)| {
            let list = references.iter().map(|(number, samples, guesses, distance)| {
                SearchedReference { number: *number, samples, guesses, distance: *distance }
            });
            MotionSources { current: &current.planes[0], references: list.collect() }
        });
        let rows = Rows {
            motion: motion.as_ref(),
            context: &context,
            source: &source,
            rough: &rough,
            details: &details,
            quality: &quality,
            effort,
            progress,
            copies: repeats.as_ref().map(|repeats| {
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
                source: &source,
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
        let what = (Layer::default(), frame.color());
        let stored =
            StoredFrame::new(&sequence, &header, &references, what, (cdfs, &ends), &mut decoded);
        let more_steps = max_index(bit_depth) as i32 - 255;
        let quantizer = header.quantization.base_index as i32 - more_steps;
        let is_reference = !sequence.single_picture && header.refreshes != 0;
        let samples = is_reference.then(|| {
            let size = (4 * header.size.columns, 4 * header.size.rows);
            Reference::new(&stored.picture.planes[0], size, bit_depth, threads)
        });
        Ok(Encoded { payload, stored, samples, quantizer, sequence })
    }

    /// The references in which blocks are searched: their numbers, their samples, a rough idea of
    /// the motion, and how many frames they are before this one.
    fn searched_references<'b>(
        &self,
        header: &FrameHeader,
        earlier: &Earlier<'b>,
        current: &Pyramid,
    ) -> Vec<(i8, &'b Reference, Guesses, i32)> {
        let inter = header.inter.iter().flat_map(|inter| &inter.references).enumerate();
        let list: Vec<(i8, &'b Reference, i32)> = inter
            .take(self.effort.references)
            .filter_map(|(number, reference)| {
                let samples = earlier.samples[reference.slot].as_deref()?;
                Some((number as i8, samples, reference.distance))
            })
            .collect();
        self.threads.in_parallel(list, |(number, samples, distance)| {
            (number, samples, guess_motion(current, &samples.pyramid), distance)
        })
    }

    /// The references in the header, in the same order.
    fn references(&self, header: &FrameHeader) -> Vec<Slot> {
        let slot = |number: usize| {
            let slots = self.earlier.expect("the header has references").slots;
            slots.slots[number].clone().expect("references exist")
        };
        let inter = header.inter.iter().flat_map(|inter| &inter.references);
        inter.map(|reference| slot(reference.slot)).collect()
    }

    /// Finds the parts of a picture that look the same as others, if there are many.
    fn find_repeats(&self, source: &[Grid<u16>]) -> Option<Repeats> {
        let layout = self.frame.layout();
        // Small color planes do not have copies, so they need blocks of their own.
        let can_have_copies = self.sequence.partition.separate_chroma
            || layout.planes() == 1
            || layout.shifts() == (0, 0);
        if !self.sequence.single_picture || !can_have_copies {
            return None;
        }
        let bit_depth = self.sequence.info.bit_depth;
        let step = match self.quantizer {
            Some(quantizer) => quality::step_size(index_of(quantizer, bit_depth), 0, bit_depth),
            None => 1.0,
        };
        let luma_bits = match self.frame.color().matrix {
            // Only the other planes need more bits.
            ColorInfo::EXACT_DIFFERENCES => bit_depth - 2,
            _ => bit_depth,
        };
        let size = (self.frame.width(), self.frame.height());
        Repeats::find(&source[0], size, luma_bits, step, self.threads)
    }

    /// Chooses how much errors count in each part of the frame, and the usual steps between the
    /// levels of coefficients.
    fn choose_quality(
        &self,
        source: &[Grid<u16>],
        repeats: Option<&Repeats>,
    ) -> (Grid<f32>, Quantization) {
        let (sequence, threads) = (self.sequence, self.threads);
        let size = (self.frame.width(), self.frame.height());
        let Some(quantizer) = self.quantizer else {
            let [rows, columns] = [size.1, size.0].map(|size| size.next_multiple_of(256));
            let weights = Grid::new(rows / WEIGHT_SIZE, columns / WEIGHT_SIZE, 1.0);
            return (weights, Quantization::default());
        };
        let (is_picture, bit_depth) = (sequence.single_picture, sequence.info.bit_depth);
        let masking = match (repeats, is_picture) {
            (Some(_), _) => Masking::TEXT,
            (_, true) => Masking::PHOTO,
            (_, false) => Masking::VIDEO,
        };
        let mut weights = visibility::weights(&source[0], size, bit_depth, masking, threads);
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
        if let Some(repeats) = repeats {
            let step = quality::step_size(usual, 0, bit_depth);
            repeats.raise_weights(&source[0], size, bit_depth, step, &mut weights, threads);
        }
        let texture = (is_picture && repeats.is_none())
            .then(|| fine_texture(&source[0], &weights, size, bit_depth));
        let index = choose_index(usual, &mut weights, bit_depth);
        let is_rgb = self.frame.color().matrix == 0;
        (weights, quality::quantization(sequence, is_rgb, index, usual, texture))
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
            let weights = rows.flat_map(|row| quality.weights.row(row, columns.clone()));
            step / (weights.sum::<f32>() / count).sqrt()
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

/// Copies the samples of the first planes of a frame. They are filled up to whole superblocks with
/// the samples at the edges.
fn fill_up(frame: &Frame, size: &FrameSize, count: usize) -> Vec<Grid<u16>> {
    let planes = frame.planes().take(count).enumerate().map(|(i, plane)| {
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
