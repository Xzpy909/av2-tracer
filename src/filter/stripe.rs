//! The samples that restoration filters look at.
//!
//! These filters work on stripes of 64 rows. That way decoders only have to keep few rows from
//! earlier filters: in a stripe all of them are done, but around it just the deblocking filter.

use super::Area;
use crate::grid::{Grid, HasRows};

/// How far filters can look over the edges of a stripe.
pub(crate) const BORDER: usize = 8;

/// A stripe and the samples around it.
#[derive(Clone, Debug)]
pub(crate) struct Stripe {
    samples: Grid<u16>,
    /// The place of the stripe in the plane.
    pub area: Area,
}

impl Default for Stripe {
    fn default() -> Self {
        Stripe { samples: Grid::default(), area: Area { x: 0..0, y: 0..0 } }
    }
}

impl Stripe {
    /// Behind the edges of `region` its last samples repeat, and so does the second row above and
    /// below the stripe. This uses the memory of an old stripe.
    pub fn new(
        deblocked: &Grid<u16>,
        current: &impl HasRows<u16>,
        region: &Area,
        rows: std::ops::Range<usize>,
        old: Stripe,
    ) -> Self {
        let width = region.x.len();
        // Each part of 64 columns is complete, so that filters can work with rows of a fixed size.
        let stride = width.next_multiple_of(64) + 2 * BORDER;
        let mut samples = old.samples.resized(rows.len() + 2 * BORDER, stride, 0);
        for i in 0..rows.len() + 2 * BORDER {
            let y = (rows.start + i).saturating_sub(BORDER).clamp(region.y.start, region.y.end - 1);
            let source = if rows.contains(&y) {
                current.row(y, region.x.clone())
            } else {
                let y = y.max(rows.start.saturating_sub(2)).min(rows.end + 1);
                deblocked.row(y, region.x.clone())
            };
            let row = samples.row_mut(i, 0..stride);
            row[..BORDER].fill(source[0]);
            row[BORDER..][..width].copy_from_slice(source);
            row[BORDER + width..].fill(source[width - 1]);
        }
        Stripe { samples, area: Area { x: region.x.clone(), y: rows } }
    }

    /// Luma samples at the places of chroma samples, for a plane in which the stripe covers
    /// `area`. Each is the mean of the samples at `places`, as rows and columns.
    pub fn subsampled(
        &self,
        area: &Area,
        (shift_x, shift_y): (usize, usize),
        places: [(usize, usize); 4],
        frame_height: usize,
        old: Stripe,
    ) -> Stripe {
        // Chroma filters do not look further than this.
        const REACH: usize = 2;
        let (width, height) = (area.x.len(), area.y.len());
        let mut samples = old.samples.resized(height + 2 * BORDER, width + 2 * BORDER, 0);
        // Where a luma sample is in `self.samples`.
        let last_x = self.area.x.len() - 1 - shift_x;
        let columns: Vec<usize> = (0..width + 2 * REACH)
            .map(|x| BORDER + (x << shift_x).saturating_sub(REACH << shift_x).min(last_x))
            .collect();
        for i in 0..height + 2 * REACH {
            let y = ((area.y.start + i) << shift_y).saturating_sub(REACH << shift_y);
            let y = y.min(frame_height - 1 - shift_y) + BORDER - self.area.y.start;
            let all_columns = 0..self.area.x.len() + 2 * BORDER;
            let rows = places
                .map(|(down, right)| &self.samples.row(y + down, all_columns.clone())[right..]);
            let row = samples.row_mut(i + BORDER - REACH, BORDER - REACH..BORDER + width + REACH);
            for (sample, &x) in row.iter_mut().zip(&columns) {
                *sample = rows.iter().map(|row| row[x]).sum::<u16>() >> 2;
            }
        }
        Stripe { samples, area: area.clone() }
    }

    /// Part of a row. The position is that in the plane, moved by some rows and columns.
    #[inline(always)]
    pub fn row(
        &self,
        (x, y): (usize, usize),
        (down, right): (isize, isize),
        width: usize,
    ) -> &[u16] {
        let row = (y + BORDER - self.area.y.start).wrapping_add_signed(down);
        let column = (x + BORDER - self.area.x.start).wrapping_add_signed(right);
        self.samples.row(row, column..column + width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_around_a_stripe() {
        let mut deblocked = Grid::new(200, 4, 0);
        for y in 0..200 {
            deblocked.fill(y..y + 1, 0..4, y as u16);
        }
        let mut current = deblocked.clone();
        current.fill(0..200, 0..4, 1000);
        let region = Area { x: 0..4, y: 0..200 };
        let stripe = Stripe::new(&deblocked, &current, &region, 56..120, Stripe::default());
        let at = |y, down| stripe.row((0, y), (down, -8), 20)[19];
        assert_eq!([-6, -2, -1, 0].map(|down| at(56, down)), [54, 54, 55, 1000]);
        assert_eq!([0, 1, 2, 6].map(|down| at(119, down)), [1000, 120, 121, 121]);
        // The last stripe
        let stripe = Stripe::new(&deblocked, &current, &region, 184..200, stripe);
        assert_eq!(stripe.row((0, 199), (6, 0), 1), [1000]);
    }
}
