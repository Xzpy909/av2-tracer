//! How well the parts of a frame should look, and what bits may cost for that.

use super::logarithm::{exp2, log2};
use super::visibility::WEIGHT_SIZE;
use crate::block::TxSize;
use crate::grid::Grid;
use crate::header::{
    max_index, Choice, ChromaLayout, ColorInfo, Quantization, Segment, SegmentFeatures,
    Segmentation, SequenceHeader, MATRIX_NONE,
};
use crate::transform::{all_matrices, matrix_offset, quantizer_step};
use std::iter;

/// How much the sum of all squared errors may grow to save one bit. The unit is the square of the
/// step between the levels of coefficients. If a frame is predicted from others, most of its bits
/// are for what has changed, and people see that.
pub(super) fn bit_price(has_motion: bool) -> f32 {
    if has_motion {
        0.068
    } else {
        0.085
    }
}

/// By how much a quantizer index has to change to double the squares of the steps.
const DOUBLE: i32 = 12;

/// The step between the levels of coefficients in the scale of samples, for a quantizer index and a
/// change that some planes have.
pub(super) fn step_size(index: usize, change: i32, bit_depth: u8) -> f32 {
    quantizer_step(index, change, max_index(bit_depth)) as f32 / 64.0
}

/// Chooses the usual quantizer index of a frame. The given one is for parts with a weight of 1.
/// Smooth frames get smaller steps, and those with much texture get larger ones. After this, a
/// weight of 1 goes with the steps of the frame.
pub(super) fn choose_index(index: usize, weights: &mut Grid<f32>, bit_depth: u8) -> usize {
    let count = weights.values().len() as f32;
    let average = weights.values().map(|&weight| log2(weight)).sum::<f32>() / count;
    let change = (-average * DOUBLE as f32).round() as i32;
    let chosen = (index as i32 + change).clamp(1, max_index(bit_depth) as i32);
    let factor = exp2((chosen - index as i32) as f32 / DOUBLE as f32);
    weights.values_mut().for_each(|weight| *weight *= factor);
    chosen as usize
}

/// Chooses the steps for color, and matrices for pictures, given the strength of their
/// `fine_texture`. Matrices would do harm in frames that others are predicted from.
///
/// `usual_index` is what the quantizer index would be without looking at the texture in luma.
pub(super) fn quantization(
    sequence: &SequenceHeader,
    color: &ColorInfo,
    base_index: usize,
    usual_index: usize,
    fine_texture: Option<f32>,
) -> Quantization {
    let (layout, is_rgb) = (sequence.info.layout, color.matrix == 0);
    // Texture in luma does not hide errors in color.
    let usual = usual_index as i32 - base_index as i32;
    // Usual colors are only a part of what HDR has, so there are fewer levels for them.
    let finer = if color.is_hdr() && !is_rgb { [9, 14] } else { [0; 2] };
    // People see less detail in color. If there are fewer samples than for luma, each of them is
    // seen in a larger area.
    let change = match layout {
        ChromaLayout::Monochrome => 0,
        ChromaLayout::Yuv420 => usual - 12,
        ChromaLayout::Yuv422 => usual - 3,
        // Green takes the place of luma. It is by far the brightest of the three.
        ChromaLayout::Yuv444 if is_rgb => 17,
        ChromaLayout::Yuv444 => usual + 13,
    };
    let trellis = sequence.transform.trellis == Choice::On;
    let mut quantization = Quantization { base_index, trellis, ..Default::default() };
    set_color_changes(&mut quantization, finer.map(|finer| change - finer));
    if let Some(fine_texture) = fine_texture {
        let bit_depth = sequence.info.bit_depth;
        let step = step_size(base_index, 0, bit_depth) / f32::from(1u16 << (bit_depth - 8));
        let luma = luma_matrix(step, fine_texture);
        let color = match layout {
            ChromaLayout::Yuv444 if is_rgb => luma,
            ChromaLayout::Yuv444 => 6,
            // Without some of the samples, most of the detail is lost anyway.
            _ => 10,
        };
        let levels = [luma, color, color];
        let mut segments = [[MATRIX_NONE; 3]; 16];
        segments[..sequence.max_segments].fill(levels);
        quantization.matrix_levels = Some(segments);
        quantization.large_matrix_levels = levels;
    }
    quantization
}

/// Changes the quantizer index for U and V. The steps are those for luma if the change is 0.
fn set_color_changes(quantization: &mut Quantization, changes: [i32; 2]) {
    let [u, v] = changes.map(|change| change.clamp(-64, 63));
    (quantization.dc_change, quantization.ac_change) = ([0, u, v], [0, u, v]);
}

/// Changes the steps for U and V. `choose` gets their usual squares, compared with those for luma, and
/// gives others.
pub(super) fn change_color_steps(
    quantization: &mut Quantization,
    choose: impl FnOnce([f32; 2]) -> [f32; 2],
) {
    let [_, u, v] = quantization.ac_change;
    let steps = choose([u, v].map(|change| exp2(change as f32 / DOUBLE as f32)));
    let changes = steps.map(|step| (log2(step) * DOUBLE as f32).round() as i32);
    set_color_changes(quantization, changes);
}

/// The level of the matrices for luma. Lower levels have larger steps for high frequencies.
///
/// The larger the steps are, the more it matters that at least the coarse structures are right. If
/// there is much fine texture, it hides errors, and matrices save a lot of bits. In smooth pictures
/// only the edges have high frequencies, and it is easy to see if something is wrong with them.
fn luma_matrix(step: f32, fine_texture: f32) -> u8 {
    let change = -log2(fine_texture.max(1e-3) / 1.4);
    (16.0 - 2.0 * log2(step) + change.clamp(-3.0, 3.0)).round().clamp(1.0, 15.0) as u8
}

/// The most segments that a frame has.
const MAX_SEGMENTS: i32 = 8;

/// How many of them can have smaller steps than usual.
const FINER_SEGMENTS: i32 = 3;

/// How much larger the quantizer index is in each segment than in the one before.
const SPACING: i32 = 12;

/// How much squared errors count in each 8x8 luma samples. A weight of 1 goes with the usual steps.
pub(super) struct Weights {
    pub luma: Grid<f32>,
    /// The weights for U and V, if they are not the same as for luma.
    pub color: Option<[Grid<f32>; 2]>,
}

impl Weights {
    /// The weights for a plane.
    #[inline]
    pub fn of(&self, plane: usize) -> &Grid<f32> {
        match &self.color {
            Some(color) if plane > 0 => &color[plane - 1],
            _ => &self.luma,
        }
    }

    /// Errors outside of the frame do not count at all. Blocks can have samples there.
    pub fn hide_outside(&mut self, (width, height): (usize, usize)) {
        let (rows, columns) = (height.div_ceil(WEIGHT_SIZE), width.div_ceil(WEIGHT_SIZE));
        for weights in iter::once(&mut self.luma).chain(self.color.iter_mut().flatten()) {
            let stride = weights.stride();
            let start = rows * stride;
            weights.values_mut().skip(start).for_each(|weight| *weight = 0.0);
            for row in 0..rows {
                weights.row_mut(row, columns..stride).fill(0.0);
            }
        }
    }
}

/// How well the parts of a frame should look.
pub(super) struct FrameQuality {
    pub weights: Weights,
    pub segments: Segments,
}

/// The groups of blocks with quantizers of their own.
pub(super) struct Segments {
    /// What each of them adds to the quantizer index.
    changes: Vec<i32>,
    /// The number of the one that adds nothing.
    usual: usize,
    /// The steps between the levels of coefficients in each segment, by plane, in the scale of
    /// samples.
    pub steps: Vec<[f32; 3]>,
    /// The steps that go with a weight of 1.
    pub usual_steps: [f32; 3],
    /// One divided by how much larger the steps are for each coefficient, for transforms of all
    /// sizes: in each segment for luma and for color. Nothing if they are all the same.
    matrices: Vec<[Option<Vec<f32>>; 2]>,
}

/// The segments for all frames of a video. The header of the video has them, so that each frame only
/// has to say that it uses them.
pub(super) fn usual_segments() -> SegmentFeatures {
    let segments = -FINER_SEGMENTS..MAX_SEGMENTS - FINER_SEGMENTS;
    features(segments.map(|segment| SPACING * segment))
}

/// Segments with changes of the quantizer index.
fn features(changes: impl Iterator<Item = i32>) -> SegmentFeatures {
    let mut segments = SegmentFeatures::default();
    for (segment, change) in segments.iter_mut().zip(changes) {
        *segment = Segment { quantizer_change: Some(change), ..Default::default() };
    }
    segments
}

impl Segments {
    /// Chooses segments for the weights that the blocks of a frame can have. If `uses_all` is set,
    /// these are `usual_segments`, unless a frame needs none or cannot have all of them.
    pub fn new(
        quantization: &Quantization,
        weights: &Grid<f32>,
        bit_depth: u8,
        uses_all: bool,
    ) -> Self {
        let max = max_index(bit_depth) as i32;
        let base = quantization.base_index as i32;
        let lowest = weights.values().copied().fold(f32::INFINITY, f32::min);
        let highest = weights.values().copied().fold(0.0, f32::max);
        let limits = [-FINER_SEGMENTS, MAX_SEGMENTS - 1 - FINER_SEGMENTS];
        let mut first = wanted_segment(highest).clamp(limits[0], 0);
        let mut last = wanted_segment(lowest).clamp(0, limits[1]);
        let can_have_all = limits.iter().all(|limit| (1..=max).contains(&(base + limit * SPACING)));
        if uses_all && can_have_all && first < last {
            [first, last] = limits;
        }
        // Nothing would be lost with an index of 0.
        let change = |segment: i32| (base + segment * SPACING).clamp(base.min(1), max) - base;
        let changes: Vec<i32> = (first..=last).map(change).collect();

        let steps = |change: i32| {
            let index = (base + change) as usize;
            quantization.ac_change.map(|change| step_size(index, change, bit_depth))
        };
        let matrix = |change: i32, plane: usize| {
            let level = quantization.matrix_levels.as_ref()?[0][plane];
            // Decoders round the steps to whole numbers.
            let step = (64.0 * steps(change)[plane]) as u32;
            let inverse =
                |&factor: &u8| step as f32 / ((step * u32::from(factor) + 16) >> 5) as f32;
            (level < MATRIX_NONE)
                .then(|| all_matrices(level, plane > 0).iter().map(inverse).collect())
        };
        Segments {
            steps: changes.iter().map(|&change| steps(change)).collect(),
            usual_steps: steps(0),
            matrices: changes
                .iter()
                .map(|&change| [0, 1].map(|plane| matrix(change, plane)))
                .collect(),
            usual: -first as usize,
            changes,
        }
    }

    /// The settings for the header of the frame.
    pub fn header(&self) -> Segmentation {
        if self.changes.len() == 1 {
            return Segmentation::default();
        }
        Segmentation {
            enabled: true,
            segments: features(self.changes.iter().copied()),
            updates: true,
            last_active: self.changes.len() - 1,
            ..Default::default()
        }
    }

    /// The number of the segment with the best steps for a weight.
    pub fn find(&self, weight: f32) -> usize {
        let number = self.usual as i32 + wanted_segment(weight);
        number.clamp(0, self.steps.len() as i32 - 1) as usize
    }

    /// What it costs on average if a block with a certain weight is in a segment, and its steps are
    /// not the best ones. This is a share of the bits for its details.
    pub fn mismatch(&self, segment: usize, weight: f32) -> f32 {
        // The squared step, compared with the best one. The error grows with it, and the number of
        // bits goes down with its logarithm.
        let ratio = (self.steps[segment][0] / self.usual_steps[0]).powi(2) * weight;
        0.4 * (ratio - 1.0 - ratio.ln())
    }

    /// One divided by how much larger the steps are for each coefficient of a transform. This also
    /// says how well people see errors there. Not all types of transforms have this.
    pub fn matrix(&self, segment: u8, plane: usize, size: TxSize) -> Option<&[f32]> {
        let matrices = self.matrices[usize::from(segment)][plane.min(1)].as_ref()?;
        let coded = size.coded();
        Some(&matrices[matrix_offset(coded)..][..coded.width() * coded.height()])
    }
}

/// The segment with the best steps for a weight, where 0 is the one with the usual steps, and the
/// others before it have smaller ones.
fn wanted_segment(weight: f32) -> i32 {
    (-log2(weight) * (DOUBLE as f32 / SPACING as f32)).round() as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::effort::{Effort, Kind};
    use crate::encode::headers::sequence_header;

    const YUV: ColorInfo = ColorInfo::SRGB;

    fn sequence(bit_depth: u8, layout: ChromaLayout) -> SequenceHeader {
        sequence_header((64, 64), bit_depth, layout, None, &Effort::new(2, Kind::Picture))
    }

    #[test]
    fn nothing_outside_counts() {
        let grid = Grid::new(4, 5, 2.0);
        let mut weights = Weights { luma: grid.clone(), color: Some([grid.clone(), grid]) };
        weights.hide_outside((25, 16));
        for weights in (0..3).map(|plane| weights.of(plane)) {
            for place in (0..4).flat_map(|row| (0..5).map(move |column| (row, column))) {
                let is_inside = place.0 < 2 && place.1 < 4;
                assert_eq!(weights[place], if is_inside { 2.0 } else { 0.0 }, "{place:?}");
            }
        }
    }

    #[test]
    fn segments_go_with_weights() {
        for bit_depth in [8, 10] {
            let weights = vec![100.0, 1.9, 1.0, 0.51, 0.26, 0.001];
            let mut weights = Grid::from_data(3, weights);
            let before = weights.clone();
            let index = choose_index(120, &mut weights, bit_depth);
            // The weights change together with the steps.
            let growth = step_size(index, 0, bit_depth) / step_size(120, 0, bit_depth);
            for (after, before) in weights.values().zip(before.values()) {
                assert!((after / before / growth.powi(2) - 1.0).abs() < 0.05);
            }
            let sequence = sequence(bit_depth, ChromaLayout::Yuv444);
            let quantization = quantization(&sequence, &YUV, index, index, Some(1.0));
            let segments = Segments::new(&quantization, &weights, bit_depth, false);
            let header = segments.header();
            assert!(header.enabled && header.last_active == 7);
            for (i, &weight) in weights.values().enumerate() {
                let segment = segments.find(weight);
                let ratio = segments.steps[segment][0] / segments.usual_steps[0] * weight.sqrt();
                match i {
                    0 => assert!(segment == 0 && ratio > 1.0),
                    5 => assert!(segment == 7 && ratio < 1.0),
                    _ => assert!((0.84..1.2).contains(&ratio), "{ratio}"),
                }
                // Other segments cost more, above all those that are far away.
                let costs: Vec<f32> =
                    (0..8).map(|segment| segments.mismatch(segment, weight)).collect();
                let (finer, coarser) = costs.split_at(segment);
                assert!(finer.windows(2).all(|pair| pair[0] > pair[1]), "{costs:?}");
                assert!(coarser.windows(2).all(|pair| pair[0] < pair[1]), "{costs:?}");
                assert!(finer.last().map_or(true, |cost| cost > &coarser[0]), "{costs:?}");
            }
        }
    }

    #[test]
    fn only_the_segments_that_are_needed() {
        let sequence = sequence(8, ChromaLayout::Yuv420);
        for index in 0..=255 {
            let quantization = quantization(&sequence, &YUV, index, index, None);
            let changes = |weights: [f32; 2]| {
                let weights = Grid::from_data(2, weights.to_vec());
                let segments = Segments::new(&quantization, &weights, 8, false);
                assert_eq!(segments.changes[segments.usual], 0);
                let indexes = segments.changes.iter().map(|change| index as i32 + change);
                assert!(indexes.clone().all(|index| (0..=255).contains(&index)));
                assert!(index == 0 || indexes.clone().all(|index| index > 0));
                assert_eq!(segments.header().enabled, segments.changes.len() > 1);
                segments.changes.len()
            };
            assert_eq!(changes([1.0, 1.0]), 1);
            assert_eq!(changes([1.0, 0.5]), 2);
            assert_eq!(changes([2.0, 0.25]), 4);
            assert_eq!(changes([1000.0, 0.0001]), 8);
        }
    }

    #[test]
    fn videos_have_the_same_segments_in_all_frames() {
        let sequence = sequence(10, ChromaLayout::Yuv420);
        let find = |index: usize, weights: [f32; 2]| {
            let quantization = quantization(&sequence, &YUV, index, index, None);
            let weights = Grid::from_data(2, weights.to_vec());
            let segments = Segments::new(&quantization, &weights, 10, true);
            (segments.header(), segments.usual)
        };
        for index in [37, 120, 255] {
            let (header, usual) = find(index, [1.0, 1.5]);
            assert_eq!((header.segments, header.last_active, usual), (usual_segments(), 7, 3));
            assert_eq!(header.segments[usual].quantizer_change, Some(0));
            // One is enough here.
            assert!(!find(index, [1.0, 1.1]).0.enabled);
        }
        // This would be without any loss in the first segments.
        let (header, usual) = find(36, [1.0, 1.5]);
        assert!(header.enabled && header.segments != usual_segments() && usual < 3);
    }

    #[test]
    fn color_does_not_depend_on_texture_in_luma() {
        let color_index = |layout, is_rgb, base_index| {
            let color = ColorInfo { matrix: if is_rgb { 0 } else { 6 }, ..YUV };
            let quantization = quantization(&sequence(8, layout), &color, base_index, 100, None);
            assert_eq!(quantization.dc_change, quantization.ac_change);
            assert_eq!(quantization.ac_change[1], quantization.ac_change[2]);
            base_index as i32 + quantization.ac_change[1]
        };
        for (layout, expected) in
            [(ChromaLayout::Yuv420, 88), (ChromaLayout::Yuv422, 97), (ChromaLayout::Yuv444, 113)]
        {
            assert_eq!([80, 100, 130].map(|base| color_index(layout, false, base)), [expected; 3]);
        }
        // The change has a limit. In RGB, all planes have the same texture.
        assert_eq!(color_index(ChromaLayout::Yuv420, false, 200), 136);
        assert_eq!([80, 130].map(|base| color_index(ChromaLayout::Yuv444, true, base)), [97, 147]);
        assert_eq!(color_index(ChromaLayout::Monochrome, false, 80), 80);
    }

    #[test]
    fn color_has_finer_steps_in_hdr() {
        for layout in [ChromaLayout::Yuv420, ChromaLayout::Yuv444] {
            let sequence = sequence(10, layout);
            let [sdr, hdr] =
                [YUV, ColorInfo::HDR].map(|color| quantization(&sequence, &color, 120, 120, None));
            assert!(hdr.ac_change[0] == 0 && hdr.ac_change[1] < sdr.ac_change[1]);
            assert!(hdr.ac_change[2] < hdr.ac_change[1]);
            // Others can be chosen: here one half and twice the squares for luma.
            let mut changed = hdr;
            change_color_steps(&mut changed, |usual| {
                assert!(usual[1] < usual[0]);
                [0.5, 2.0]
            });
            assert_eq!(changed.ac_change, [0, -12, 12]);
            assert_eq!(changed.dc_change, changed.ac_change);
        }
    }

    #[test]
    fn pictures_have_matrices() {
        let sequence = sequence(8, ChromaLayout::Yuv444);
        let level = |index, texture| {
            let quantization = quantization(&sequence, &YUV, index, index, Some(texture));
            let levels = quantization.matrix_levels.unwrap();
            assert_eq!(levels[0], quantization.large_matrix_levels);
            levels[0][0]
        };
        // The steps for fine structures grow faster than those for coarse ones.
        let levels = [1, 50, 100, 150, 200, 255].map(|index| level(index, 1.4));
        assert_eq!(levels, [15, 13, 9, 5, 1, 1]);
        // More so if there are many of them.
        let levels = [0.0, 0.7, 1.4, 2.8, 100.0].map(|texture| level(120, texture));
        assert_eq!(levels, [10, 8, 7, 6, 4]);
        let quantization = quantization(&sequence, &YUV, 120, 120, None);
        assert_eq!(quantization.matrix_levels, None);
    }

    /// The matrices have the same meaning as in decoders.
    #[test]
    fn matrices_make_steps_larger() {
        for (bit_depth, index) in [(8, 60), (8, 100), (10, 200)] {
            let sequence = sequence(bit_depth, ChromaLayout::Yuv420);
            let quantization = quantization(&sequence, &YUV, index, index, Some(1.4));
            let weights = Grid::from_data(2, vec![1.0, 0.1]);
            let segments = Segments::new(&quantization, &weights, bit_depth, false);
            let size = TxSize::new(4, 3);
            for (segment, plane) in [(0, 0), (0, 1), (1, 2)] {
                let level = quantization.large_matrix_levels[plane];
                let expected = crate::transform::matrix(level, plane > 0, size);
                let matrix = segments.matrix(segment, plane, size).unwrap();
                assert_eq!(matrix.len(), 128);
                for (&inverse, &factor) in matrix.iter().zip(expected) {
                    let error = inverse * f32::from(factor) / 32.0 - 1.0;
                    assert!(error.abs() < 0.03, "{error}");
                }
            }
        }
    }
}
