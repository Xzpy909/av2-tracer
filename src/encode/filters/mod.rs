//! Chooses the filters that bring a frame closer to the source after its blocks are encoded.

mod cdef;
mod guided;
mod offsets;
mod restoration;

use super::effort::Effort;
use super::quality::Weights;
use super::threads::Threads;
use super::visibility::WEIGHT_SIZE;
use crate::filter::restoration::stripes;
use crate::filter::{deblocking, Area, Context};
use crate::grid::Grid;
use crate::header::{FrameHeader, SequenceHeader};
use crate::tile::Decoded;
use std::ops::Range;

/// Frames with a smaller share of blocks with coefficients get no filters. Everything else comes
/// from frames that are filtered already, so this would hardly change anything.
const LEAST_NEW: f32 = 0.06;

/// Looks for the best filters of a frame.
pub(super) struct FilterSearch<'a> {
    pub sequence: &'a SequenceHeader,
    /// The samples to encode, by plane.
    pub source: &'a [Grid<u16>],
    /// How many bits a squared error is worth in each plane, where the visibility is 1.
    pub weights: [f32; 3],
    /// How much errors count in each square of 8x8 luma samples.
    pub visibility: &'a Weights,
    pub effort: &'a Effort,
    pub threads: &'a Threads,
}

impl FilterSearch<'_> {
    /// Filters a frame. Its header gets the settings, and `decoded` what the tiles say about them.
    pub fn run(&self, header: &mut FrameHeader, decoded: &mut Decoded) {
        if share_of_new(header, decoded) < LEAST_NEW {
            header.filters.deblocking = [None; 4];
            return;
        }
        let mut planes = std::mem::take(&mut decoded.planes);
        // The usual strength comes from the quantizer. Others help so little that the filters after
        // this one make up for it.
        let has_chroma = planes.len() > 1;
        let usual = has_chroma.then_some(0);
        header.filters.deblocking = [Some(0), Some(0), usual, usual];
        let context = Context::new(self.sequence, header, decoded);
        let changes = header.filters.deblocking;
        let changes = [[changes[0], changes[1]], [changes[2]; 2], [changes[3]; 2]];
        let filter = |(plane, samples): (usize, &mut Grid<u16>)| {
            deblocking::filter_plane(&context, samples, plane, changes[plane]);
        };
        self.threads.in_parallel(planes.iter_mut().enumerate().collect(), filter);

        let deblocked = planes.clone();
        let Effort { cdef_blocks, sample_offsets, guided, restoration, .. } = *self.effort;
        if cdef_blocks > 0 {
            self.choose_cdef(header, decoded, &mut planes);
        }
        if sample_offsets {
            self.choose_offsets(header, decoded, &deblocked[0], &mut planes);
        }
        let corrections = match guided {
            true => self.choose_guided(header, decoded, &deblocked[0], &planes[0]),
            false => None,
        };
        if restoration {
            self.choose_restoration(header, decoded, &deblocked, &mut planes, corrections.as_ref());
        } else if let Some(corrections) = &corrections {
            self.add_corrections(&mut planes[0], corrections);
        }
        decoded.planes = planes;
    }

    /// How much better some planes are than others, in bits.
    fn gain(&self, header: &FrameHeader, planes: &[Grid<u16>], others: &[Grid<u16>]) -> f32 {
        let (rows, columns) = (4 * header.size.rows, 4 * header.size.columns);
        let error = |a: &[u16], b: &[u16]| -> i32 {
            let square = |(&a, &b): (&u16, &u16)| i32::from(a as i16 - b as i16).pow(2);
            a.iter().zip(b).map(square).sum()
        };
        let squares = (0..rows.div_ceil(WEIGHT_SIZE)).collect();
        let gains = self.threads.in_parallel(squares, |square: usize| {
            let mut gain = 0.0;
            for (plane, source) in self.source.iter().enumerate() {
                let (shift_x, shift_y) = match plane {
                    0 => (0, 0),
                    _ => self.sequence.info.layout.shifts(),
                };
                let end = (WEIGHT_SIZE * (square + 1)).min(rows);
                let weights = self.visibility.of(plane);
                let weights = weights.row(square, 0..columns.div_ceil(WEIGHT_SIZE));
                for y in (WEIGHT_SIZE * square) >> shift_y..end >> shift_y {
                    let parts = [source, &planes[plane], &others[plane]].map(|samples| {
                        samples.row(y, 0..columns >> shift_x).chunks(WEIGHT_SIZE >> shift_x)
                    });
                    let [source, own, other] = parts;
                    for (((source, own), other), weight) in source.zip(own).zip(other).zip(weights)
                    {
                        let change = error(source, other) - error(source, own);
                        gain += self.weights[plane] * weight * change as f32;
                    }
                }
            }
            gain
        });
        gains.iter().sum()
    }

    /// How much errors in a plane count at a place, which is that of the same part of luma.
    #[inline]
    fn visibility_at(&self, plane: usize, (x, y): (usize, usize)) -> f32 {
        self.visibility.of(plane)[(y / WEIGHT_SIZE, x / WEIGHT_SIZE)]
    }

    /// Calls a function for all stripes that restoration and the guided detail filter work on, with
    /// the region they are in and their rows.
    fn for_each_stripe<R: Send>(
        &self,
        context: &Context,
        work: impl Fn(&Area, &Range<usize>) -> R + Sync,
    ) -> Vec<R> {
        let of_region = |region| stripes(region).map(move |rows| (region, rows));
        let all = context.regions.iter().flat_map(of_region).collect();
        self.threads.in_parallel(all, |(region, rows)| work(region, &rows))
    }
}

/// The share of blocks with coefficients.
fn share_of_new(header: &FrameHeader, decoded: &Decoded) -> f32 {
    let (rows, columns) = (header.size.rows, header.size.columns);
    let blocks = (0..rows).flat_map(|row| decoded.blocks.row(row, 0..columns));
    blocks.filter(|block| !block.skip).count() as f32 / (rows * columns) as f32
}

/// The sum of the squared differences between two rows of samples.
fn square_error(a: &[i16], b: &[i16]) -> u64 {
    let square = |(&a, &b): (&i16, &i16)| {
        let difference = i32::from(a - b);
        (difference * difference) as u32
    };
    // So many squares of 14 bits fit into a sum.
    let chunks = a.chunks(16).zip(b.chunks(16));
    chunks.map(|(a, b)| u64::from(a.iter().zip(b).map(square).sum::<u32>())).sum()
}
