//! Two-dimensional arrays.

use std::ops::{Index, IndexMut, Range};

/// An array with rows and columns.
#[derive(Clone, Debug, Default)]
pub(crate) struct Grid<T> {
    data: Vec<T>,
    stride: usize,
}

impl<T: Copy> Grid<T> {
    pub fn new(rows: usize, columns: usize, value: T) -> Self {
        Grid { data: vec![value; rows * columns], stride: columns }
    }

    /// An array with these values, row after row.
    pub fn from_data(columns: usize, data: Vec<T>) -> Self {
        debug_assert_eq!(data.len() % columns, 0);
        Grid { data, stride: columns }
    }

    #[inline]
    fn index(&self, row: usize, column: usize) -> usize {
        row * self.stride + column
    }

    /// Whether the size is the same as that of another array.
    pub fn is_like<U>(&self, other: &Grid<U>) -> bool {
        self.stride == other.stride && self.data.len() == other.data.len()
    }

    /// An array with something from each value.
    pub fn map<U: Copy>(&self, value: impl Fn(&T) -> U) -> Grid<U> {
        Grid { data: self.data.iter().map(value).collect(), stride: self.stride }
    }

    /// An array of the same size, filled with zeros or the like.
    pub fn empty_like(&self) -> Self
    where
        T: Default,
    {
        Grid { data: vec![T::default(); self.data.len()], stride: self.stride }
    }

    pub fn has_size(&self, rows: usize, columns: usize) -> bool {
        self.stride == columns && self.data.len() == rows * columns
    }

    pub fn rows(&self) -> usize {
        self.data.len() / self.stride
    }

    /// The distance between a value and the one below it in `tail`.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Everything from a position to the end of the array, row after row.
    #[inline]
    pub fn tail(&self, row: usize, column: usize) -> &[T] {
        &self.data[self.index(row, column)..]
    }

    #[inline]
    pub fn tail_mut(&mut self, row: usize, column: usize) -> &mut [T] {
        let index = self.index(row, column);
        &mut self.data[index..]
    }

    /// Part of a row.
    #[inline]
    pub fn row(&self, row: usize, columns: Range<usize>) -> &[T] {
        let index = self.index(row, columns.start);
        &self.data[index..index + columns.len()]
    }

    #[inline]
    pub fn row_mut(&mut self, row: usize, columns: Range<usize>) -> &mut [T] {
        let index = self.index(row, columns.start);
        &mut self.data[index..index + columns.len()]
    }

    /// A copy of some rows.
    pub fn part(&self, rows: Range<usize>) -> Self {
        let data = self.data[rows.start * self.stride..rows.end * self.stride].to_vec();
        Grid { data, stride: self.stride }
    }

    /// Copies some values from an array with the same number of columns.
    pub fn copy_part(
        &mut self,
        row: usize,
        other: &Self,
        rows: Range<usize>,
        columns: Range<usize>,
    ) {
        for (i, other_row) in rows.enumerate() {
            let values = other.row(other_row, columns.clone());
            self.row_mut(row + i, columns.clone()).copy_from_slice(values);
        }
    }

    /// All values, row after row.
    pub fn values(&self) -> std::slice::Iter<'_, T> {
        self.data.iter()
    }

    pub fn values_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.data.iter_mut()
    }

    pub fn fill(&mut self, rows: Range<usize>, columns: Range<usize>, value: T) {
        for row in rows {
            self.row_mut(row, columns.clone()).fill(value);
        }
    }
}

impl<T: Copy> Index<(usize, usize)> for Grid<T> {
    type Output = T;

    /// The value at a row and column.
    #[inline]
    fn index(&self, (row, column): (usize, usize)) -> &T {
        &self.data[Grid::index(self, row, column)]
    }
}

impl<T: Copy> IndexMut<(usize, usize)> for Grid<T> {
    #[inline]
    fn index_mut(&mut self, (row, column): (usize, usize)) -> &mut T {
        let index = Grid::index(self, row, column);
        &mut self.data[index]
    }
}

/// Some rows of an array that one thread can change, while others change the rest.
pub(crate) struct Band<'a, T> {
    data: &'a mut [T],
    stride: usize,
    /// The rows of the array that are in here.
    pub rows: Range<usize>,
}

/// Something with rows of values.
pub(crate) trait HasRows<T> {
    /// Part of a row. The place is that in the whole array.
    fn row(&self, row: usize, columns: Range<usize>) -> &[T];
}

impl<T: Copy> HasRows<T> for Grid<T> {
    #[inline]
    fn row(&self, row: usize, columns: Range<usize>) -> &[T] {
        self.row(row, columns)
    }
}

impl<T> HasRows<T> for Band<'_, T> {
    #[inline]
    fn row(&self, row: usize, columns: Range<usize>) -> &[T] {
        let index = (row - self.rows.start) * self.stride + columns.start;
        &self.data[index..index + columns.len()]
    }
}

impl<T: Copy> Band<'_, T> {
    /// Part of a row. The place is that in the whole array.
    #[inline]
    pub fn row_mut(&mut self, row: usize, columns: Range<usize>) -> &mut [T] {
        let index = (row - self.rows.start) * self.stride + columns.start;
        &mut self.data[index..index + columns.len()]
    }

    /// Takes over the same rows of another array with the same size.
    pub fn copy_from(&mut self, other: &Grid<T>) {
        self.data.copy_from_slice(&other.tail(self.rows.start, 0)[..self.data.len()]);
    }
}

impl<T> Grid<T> {
    /// The whole array as one band.
    pub fn band(&mut self) -> Band<'_, T> {
        let rows = 0..self.data.len() / self.stride.max(1);
        Band { data: &mut self.data, stride: self.stride, rows }
    }

    /// Divides the array. `ends` are the rows after each band, from the first to the last one.
    pub fn bands(&mut self, ends: impl IntoIterator<Item = usize>) -> Vec<Band<'_, T>> {
        let mut rest = &mut self.data[..];
        let (mut start, stride) = (0, self.stride);
        let mut bands = Vec::new();
        for end in ends {
            let (data, others) = rest.split_at_mut((end - start) * stride);
            bands.push(Band { data, stride, rows: start..end });
            (rest, start) = (others, end);
        }
        bands
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_and_columns() {
        let mut grid = Grid::new(3, 4, 0);
        grid[(2, 3)] = 7;
        grid.fill(1..3, 1..3, 9);
        assert_eq!(grid.row(0, 0..4), [0, 0, 0, 0]);
        assert_eq!(grid.row(1, 0..4), [0, 9, 9, 0]);
        assert_eq!(grid.tail(2, 1), [9, 9, 7]);
    }

    #[test]
    fn bands() {
        let mut grid = Grid::new(5, 2, 0);
        for (i, band) in grid.bands([2, 3, 5]).iter_mut().enumerate() {
            for row in band.rows.clone() {
                band.row_mut(row, 1..2)[0] = 10 * i + row;
            }
        }
        assert_eq!([0, 1, 2, 3, 4].map(|row| grid[(row, 1)]), [0, 1, 12, 23, 24]);
    }
}
