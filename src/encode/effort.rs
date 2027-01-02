//! How much time the encoder takes to make files small.

/// The highest speed. The lowest one is 0.
pub(super) const FASTEST: u8 = 9;

/// The speed without a choice.
pub(crate) const DEFAULT_SPEED: u8 = 2;

/// What frames are for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Video,
    Picture,
    /// A picture without any loss
    ExactPicture,
}

/// What the search for the best way to encode a frame looks at. The more this is, the smaller the
/// files are, and the longer it takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Effort {
    /// Whether luma and color have their own blocks.
    pub separate_chroma: bool,
    /// Whether blocks can be split into three parts.
    pub thirds: bool,
    /// How many times as long as the short side of a block the other one can be.
    pub max_ratio: usize,
    /// The shortest side of luma blocks.
    pub min_side: usize,
    /// How well the amount of detail in a block has to fit its size. With 0, all sizes are tried.
    pub strictness: f32,

    /// How many directions each possible block tries at first, besides those of its parts.
    pub directions: usize,
    /// How many modes and types of transforms are looked at to correct these estimates. Without
    /// any types, they are not corrected.
    pub draft_modes: usize,
    pub draft_types: usize,
    /// How much lower than expected the estimates for blocks are.
    pub margin: f32,

    /// If a superblock can be taken from other frames with known vectors, and no coefficient would be
    /// worth more bits than this, the encoder does not look for anything else.
    pub enough: f32,

    /// For blocks with motion: how much more than the best way a way to split a superblock may seem
    /// to cost, so that the draft looks at its blocks closely. First this is a guess from the
    /// differences between samples with new vectors, and then with all ways to predict the blocks.
    /// The numbers are a part of the cost of the block, and some bits.
    pub margins: [(f32, f32); 2],
    /// How much more than the best way a way to split a superblock may seem to cost, so that it is
    /// tried too.
    pub slack: f32,
    /// Blocks with motion are tried both whole and split if one of them seems to cost only this
    /// much more than the other, as a part of the cost. With 0, this does not happen.
    pub doubt: f32,
    /// How many modes of the draft are compared for each block, and how many of them are encoded.
    pub candidates: usize,
    pub modes: usize,
    /// For how many modes other lines are tried.
    pub lines: usize,
    /// How many places to copy a block from are tried.
    pub copies: usize,

    /// In how many other frames the encoder looks for blocks.
    pub references: usize,
    /// The most vectors with whole samples that are compared for a superblock and a reference, and
    /// how many of the best ones are made more precise.
    pub vectors: usize,
    pub centers: usize,
    /// How many ways to predict a block from other frames are looked at closely, and how many of
    /// them are encoded.
    pub motions: usize,
    pub tried_motions: usize,
    /// Whether other filters for places between samples are tried.
    pub motion_filters: bool,
    /// The highest number of the ways to split the transform of such a block. The best ones of them
    /// are tried.
    pub motion_transforms: usize,

    /// How many types of transforms each mode tries.
    pub types: usize,
    /// The highest number of the ways to split the transform that are tried.
    pub transforms: usize,
    /// How many sets of secondary transforms are tried, starting with the most likely one. With 0,
    /// there are none.
    pub secondary_sets: usize,
    /// Whether levels depend on those before them in a way that makes errors smaller.
    pub trellis: bool,

    /// The same for blocks of the color planes.
    pub chroma_strictness: f32,
    pub chroma_slack: f32,
    pub chroma_modes: usize,
    /// Whether color can be predicted from luma with a filter.
    pub chroma_filters: bool,

    /// To choose the strengths of the directional filter, one of so many blocks is filtered.
    pub cdef_blocks: usize,
    pub sample_offsets: bool,
    pub guided: bool,
    pub restoration: bool,
}

impl Effort {
    pub fn new(speed: u8, kind: Kind) -> Self {
        let speed = usize::from(speed.min(FASTEST));
        let is_lossless = kind == Kind::ExactPicture;
        Effort {
            // Without loss, it helps most of all to predict color from luma. Only blocks that have
            // both can do this.
            separate_chroma: !is_lossless,
            thirds: speed < 2 && !is_lossless,
            max_ratio: if speed < 5 { 4 } else { 2 },
            min_side: if speed < 7 { 4 } else { 8 },
            strictness: [3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 6.0, 9.0, 9.0][speed],

            directions: match is_lossless {
                true => [56, 16, 4, 2, 2, 1, 1, 1, 0, 0][speed],
                false => 4,
            },
            draft_modes: if speed < 2 { 2 } else { 1 },
            draft_types: if speed < 5 { 1 } else { 0 },
            margin: if speed < 2 { 0.13 } else { 0.09 },

            enough: [9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 12.0, 12.0, 16.0][speed],

            margins: match speed {
                0 => [(1.5, 30.0); 2],
                1 => [(0.8, 12.0); 2],
                2 | 3 => [(0.5, 6.0), (0.5, 8.0)],
                4 => [(0.4, 5.0), (0.4, 8.0)],
                5 | 6 => [(0.3, 4.0), (0.4, 8.0)],
                _ => [(0.2, 3.0), (0.3, 5.0)],
            },
            slack: if speed == 0 { 2.0 } else { 0.0 },
            doubt: [0.15, 0.06, 0.05, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0][speed],
            candidates: [6, 4, 4, 2, 2, 2, 2, 1, 1, 1][speed],
            modes: [4, 3, 3, 2, 2, 2, 1, 1, 1, 1][speed],
            lines: match is_lossless {
                true => 0,
                false => [2, 2, 2, 1, 1, 1, 1, 0, 0, 0][speed],
            },
            copies: [3, 2, 2, 1, 1, 1, 1, 1, 1, 1][speed],

            references: [6, 4, 3, 3, 2, 2, 2, 2, 2, 2][speed],
            vectors: [600, 400, 300, 200, 150, 100, 80, 60, 40, 30][speed],
            centers: [64, 32, 24, 16, 12, 8, 6, 4, 3, 2][speed],
            motions: [6, 6, 5, 4, 4, 4, 2, 2, 2, 2][speed],
            tried_motions: [4, 3, 3, 2, 2, 2, 1, 1, 1, 1][speed],
            motion_filters: speed < 6,
            motion_transforms: [3, 3, 3, 3, 3, 3, 2, 1, 0, 0][speed],

            types: [6, 6, 6, 4, 4, 4, 4, 3, 3, 3][speed],
            transforms: if speed == 0 { 7 } else { 0 },
            secondary_sets: [7, 7, 7, 3, 2, 2, 1, 1, 1, 0][speed],
            trellis: speed < 9,

            chroma_strictness: [1.5, 1.5, 1.5, 3.0, 3.0, 3.0, 3.0, 6.0, 6.0, 6.0][speed],
            chroma_slack: if speed < 5 { 8.0 } else { 4.0 },
            chroma_modes: [6, 6, 4, 2, 2, 2, 2, 2, 2, 1][speed],
            chroma_filters: speed < 3,

            cdef_blocks: [1, 2, 2, 4, 4, 8, 8, 8, 8, 8][speed],
            // These make squared errors smaller, which helps frames that are predicted from this
            // one. But they do not make a picture look better for its size.
            sample_offsets: speed < 4 && kind == Kind::Video,
            guided: speed < 7 && kind == Kind::Video,
            restoration: speed < 8,
        }
    }
}

/// How the noise of a frame is removed with the help of those around it.
#[derive(Clone, Copy)]
pub(super) struct Cleaning {
    /// So many frames before and after it help.
    pub reach: usize,
    /// How far from the best vector to look for a better one, step by step, in eighths of a sample.
    pub rings: &'static [i32],
}

impl Cleaning {
    pub fn new(speed: u8) -> Self {
        match speed {
            0..8 => Cleaning { reach: 3, rings: &[4, 1] },
            _ => Cleaning { reach: 2, rings: &[2] },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn higher_speeds_do_less() {
        for kind in [Kind::Video, Kind::Picture, Kind::ExactPicture] {
            let efforts: Vec<Effort> =
                (0..=FASTEST).map(|speed| Effort::new(speed, kind)).collect();
            for pair in efforts.windows(2) {
                let [slow, fast] = [pair[0], pair[1]].map(|effort| {
                    [
                        effort.max_ratio,
                        effort.directions,
                        effort.draft_modes,
                        effort.draft_types,
                        effort.candidates,
                        effort.modes,
                        effort.lines,
                        effort.copies,
                        effort.references,
                        effort.vectors,
                        effort.centers,
                        effort.motions,
                        effort.tried_motions,
                        effort.motion_transforms,
                        effort.types,
                        effort.transforms,
                        effort.secondary_sets,
                        effort.chroma_modes,
                    ]
                });
                assert!(slow.iter().zip(fast).all(|(&slow, fast)| slow >= fast), "{pair:?}");
                assert_ne!(pair[0], pair[1]);
            }
        }
    }
}
