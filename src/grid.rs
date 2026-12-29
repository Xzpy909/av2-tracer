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

    pub fn has_size(&self, rows: usize, columns: usize) -> bool {
        self.stride == columns && self.data.len() == rows * columns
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
}
