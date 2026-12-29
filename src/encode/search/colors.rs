//! The colors of blocks, and which of them make good palettes.

use crate::grid::Grid;
use std::ops::{Deref, Range};

/// The most colors in a palette.
pub const MAX_COLORS: usize = 8;

/// The most different colors that a block with a palette can have.
const MAX_DIFFERENT: usize = 64;

/// A few different colors, from dark to bright.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Palette {
    /// The colors, and then zeros.
    pub list: [u16; MAX_COLORS],
    count: usize,
}

impl Palette {
    /// Takes up to 8 colors from dark to bright. If some of them are the same, they count once.
    pub fn new(colors: impl Iterator<Item = u16>) -> Self {
        let mut palette = Palette::default();
        for color in colors {
            if palette.last() != Some(&color) {
                palette.list[palette.count] = color;
                palette.count += 1;
            }
        }
        palette
    }
}

impl Deref for Palette {
    type Target = [u16];

    fn deref(&self) -> &[u16] {
        &self.list[..self.count]
    }
}

/// The different colors of some samples, from dark to bright, and how many samples have them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Colors(Vec<(u16, u32)>);

impl Colors {
    /// Collects the colors of a part of a plane. Gives nothing if there are too many.
    pub fn new(plane: &Grid<u16>, rows: Range<usize>, columns: Range<usize>) -> Option<Self> {
        let mut list: Vec<(u16, u32)> = Vec::with_capacity(MAX_DIFFERENT);
        for y in rows {
            // Most often, a color comes several times in a row.
            let mut last = (0, usize::MAX);
            for &sample in plane.row(y, columns.clone()) {
                if last != (sample, last.1) || last.1 == usize::MAX {
                    let place = list.partition_point(|&(color, _)| color < sample);
                    if list.get(place).map_or(true, |entry| entry.0 != sample) {
                        if list.len() == MAX_DIFFERENT {
                            return None;
                        }
                        list.insert(place, (sample, 0));
                    }
                    last = (sample, place);
                }
                list[last.1].1 += 1;
            }
        }
        Some(Colors(list))
    }

    /// Puts several lists together.
    pub fn merge<'a>(lists: impl Iterator<Item = &'a Option<Colors>>) -> Option<Self> {
        let mut all: Vec<(u16, u32)> = Vec::with_capacity(MAX_DIFFERENT);
        let mut next = Vec::with_capacity(MAX_DIFFERENT);
        for list in lists {
            next.clear();
            let (mut a, mut b) = (all.iter().peekable(), list.as_ref()?.0.iter().peekable());
            loop {
                let (first, second) = match (a.peek(), b.peek()) {
                    (Some(first), Some(second)) if first.0 == second.0 => (a.next(), b.next()),
                    (Some(first), Some(second)) if first.0 < second.0 => (a.next(), None),
                    (_, Some(_)) => (None, b.next()),
                    (Some(_), None) => (a.next(), None),
                    (None, None) => break,
                };
                let color = first.or(second).map_or(0, |entry| entry.0);
                let count = first.map_or(0, |entry| entry.1) + second.map_or(0, |entry| entry.1);
                next.push((color, count));
            }
            if next.len() > MAX_DIFFERENT {
                return None;
            }
            std::mem::swap(&mut all, &mut next);
        }
        Some(Colors(all))
    }

    /// How many different colors there are.
    pub fn count(&self) -> usize {
        self.0.len()
    }

    /// Good palettes with 2 to 8 colors. There have to be at least two different ones.
    pub fn palettes(&self) -> impl Iterator<Item = Palette> + '_ {
        // The sums over all colors before each place: how many samples have them, their values, and
        // the squares of these.
        let mut before = [[0.0f64; 3]; MAX_DIFFERENT + 1];
        for (i, &(color, count)) in self.0.iter().enumerate() {
            let (color, count) = (f64::from(color), f64::from(count));
            let sums = before[i];
            before[i + 1] =
                [sums[0] + count, sums[1] + count * color, sums[2] + count * color * color];
        }
        // The sum of the squared errors if all these colors are replaced by their average
        let division = Division::new(self.count(), |part| {
            let [count, sum, squares] =
                [0, 1, 2].map(|i| before[part.end][i] - before[part.start][i]);
            (squares - sum * sum / count) as f32
        });
        let palette = move |count: usize| {
            let parts = division.parts(count).into_iter();
            Palette::new(parts.map(|part| typical_color(&self.0[part])))
        };
        (2..=self.count().min(MAX_COLORS)).map(palette).filter(|palette| palette.len() > 1)
    }

    /// The best palette if the differences to it have to be written. If there are only a few colors,
    /// it has all of them.
    pub fn exact_palette(&self) -> Palette {
        if self.count() <= MAX_COLORS {
            return Palette::new(self.0.iter().map(|&(color, _)| color));
        }
        let most_frequent = |part: Range<usize>| most_frequent(&self.0[part]).0;
        // What it costs to replace the colors of each part by the most frequent one
        let mut costs = vec![[0.0f32; MAX_DIFFERENT + 1]; MAX_DIFFERENT];
        for (start, costs) in costs.iter_mut().enumerate().take(self.count()) {
            for (end, cost) in costs.iter_mut().enumerate().take(self.count() + 1).skip(start + 1) {
                let color = most_frequent(start..end);
                let cost_of = |&(other, count): &(u16, u32)| {
                    count as f32 * bits_of_difference(color.abs_diff(other))
                };
                *cost = self.0[start..end].iter().map(cost_of).sum();
            }
        }
        let division = Division::new(self.count(), |part| costs[part.start][part.end]);
        Palette::new(division.parts(MAX_COLORS).into_iter().map(most_frequent))
    }

    /// The sum of the squared errors with a palette.
    pub fn error(&self, palette: &Palette) -> f32 {
        let mut nearest = 0;
        let mut sum = 0;
        for &(color, count) in &self.0 {
            let error = |i: usize| palette[i].abs_diff(color);
            while nearest + 1 < palette.len() && error(nearest + 1) < error(nearest) {
                nearest += 1;
            }
            sum += u64::from(error(nearest)).pow(2) * u64::from(count);
        }
        sum as f32
    }
}

/// The best ways to divide a list into parts, by the number of parts.
struct Division {
    /// The number of entries.
    count: usize,
    /// Where the last part starts, by the number of parts minus one, and by the place where it ends.
    starts: [[usize; MAX_DIFFERENT + 1]; MAX_COLORS],
}

impl Division {
    /// Finds the ways where the sum of the costs of all parts is as low as possible.
    fn new(count: usize, cost: impl Fn(Range<usize>) -> f32) -> Self {
        let mut starts = [[0; MAX_DIFFERENT + 1]; MAX_COLORS];
        // The lowest cost of the entries before each place with the number of parts so far
        let mut lowest = [f32::INFINITY; MAX_DIFFERENT + 1];
        lowest[0] = 0.0;
        for (part, starts) in starts.iter_mut().enumerate().take(count) {
            let mut next = [f32::INFINITY; MAX_DIFFERENT + 1];
            for end in part + 1..=count {
                for (start, lowest) in lowest.iter().enumerate().take(end).skip(part) {
                    let sum = lowest + cost(start..end);
                    if sum < next[end] {
                        (next[end], starts[end]) = (sum, start);
                    }
                }
            }
            lowest = next;
        }
        Division { count, starts }
    }

    fn parts(&self, count: usize) -> Vec<Range<usize>> {
        let mut parts = Vec::with_capacity(count);
        let mut end = self.count;
        for starts in self.starts[..count].iter().rev() {
            let start = starts[end];
            parts.push(start..end);
            end = start;
        }
        parts.reverse();
        parts
    }
}

/// The color that most samples have, and their number.
fn most_frequent(list: &[(u16, u32)]) -> (u16, u32) {
    list.iter().fold((0, 0), |most, &next| if next.1 > most.1 { next } else { most })
}

/// The color that stands for a part of a list: the most frequent one if it is clearly more
/// frequent than the others, or the average. Sharp edges often have some samples with colors in
/// between, which should not change the color of the areas around.
fn typical_color(list: &[(u16, u32)]) -> u16 {
    let most = most_frequent(list);
    let (sum, count) = list.iter().fold((0, 0), |(sum, count), &(color, number)| {
        (sum + number * u32::from(color), count + number)
    });
    if 2 * most.1 > count {
        return most.0;
    }
    ((sum + count / 2) / count) as u16
}

/// About how many bits it takes to write the difference of a sample to its color.
fn bits_of_difference(difference: u16) -> f32 {
    if difference == 0 {
        0.0
    } else {
        3.0 + 1.5 * f32::from(difference).log2()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    fn colors(list: &[(u16, u32)]) -> Colors {
        Colors(list.to_vec())
    }

    /// Collecting all colors at once gives the same as collecting those of smaller parts.
    #[test]
    fn parts_and_the_whole() {
        let mut random = Random::new(3);
        for limit in [2, 30, 64, 100] {
            let samples = (0..32 * 16).map(|_| 5 * random.below(limit) as u16).collect();
            let plane = Grid::from_data(32, samples);
            let whole = Colors::new(&plane, 0..16, 3..29);
            let parts = [(0..5, 3..29), (5..16, 3..4), (5..16, 4..29)];
            let parts = parts.map(|(rows, columns)| Colors::new(&plane, rows, columns));
            assert_eq!(Colors::merge(parts.iter()), whole);
            assert_eq!(whole.is_some(), limit <= 64);
            if let Some(whole) = whole {
                let count = |color: u16| {
                    let rows = (0..16).flat_map(|y| plane.row(y, 3..29));
                    rows.filter(|&&sample| sample == color).count() as u32
                };
                assert!(whole.0.iter().all(|&(color, number)| number == count(color)));
                assert!(whole.0.windows(2).all(|pair| pair[0].0 < pair[1].0));
            }
        }
    }

    #[test]
    fn palettes_have_the_colors_of_areas() {
        // Two colors, and a few samples in between at the edges
        let colors = colors(&[(10, 50), (12, 3), (40, 2), (90, 4), (100, 70)]);
        let palettes: Vec<Palette> = colors.palettes().collect();
        assert_eq!(palettes.len(), 4);
        assert_eq!(*palettes[0], [10, 100]);
        assert_eq!(*palettes[3], [10, 12, 40, 90, 100]);
        // The more colors there are, the smaller the error is.
        let errors: Vec<f32> = palettes.iter().map(|palette| colors.error(palette)).collect();
        assert_eq!(errors[0], (3 * 4 + 2 * 900 + 4 * 100) as f32);
        assert!(errors.windows(2).all(|pair| pair[0] > pair[1]) && errors[3] == 0.0);
    }

    /// Compares with all possible palettes with two parts.
    #[test]
    fn divisions_are_the_best_ones() {
        let mut random = Random::new(4);
        for _ in 0..50 {
            let count = 2 + random.below(20);
            let costs: Vec<f32> = (0..count).map(|_| random.below(100) as f32).collect();
            let cost = |part: Range<usize>| costs[part.start] * part.len() as f32;
            let division = Division::new(count, cost);
            assert_eq!(division.parts(1), vec![0..count]);
            let sum = |middle: usize| cost(0..middle) + cost(middle..count);
            let lowest = (1..count).map(sum).fold(f32::INFINITY, f32::min);
            let parts = division.parts(2);
            assert_eq!((parts[0].start, parts[0].end, parts[1].end), (0, parts[1].start, count));
            assert_eq!(sum(parts[0].end), lowest);
        }
    }

    #[test]
    fn exact_palettes() {
        let few = colors(&[(1, 1), (2, 500), (9, 3)]);
        assert_eq!(*few.exact_palette(), [1, 2, 9]);
        // Ten colors, where two are rare and close to others. These have no place of their own.
        let mut list: Vec<(u16, u32)> = (0..8).map(|i| (100 * i, 50)).collect();
        list.insert(3, (201, 2));
        list.insert(8, (699, 1));
        let many = colors(&list);
        assert_eq!(*many.exact_palette(), [0, 100, 200, 300, 400, 500, 600, 700]);
    }
}
