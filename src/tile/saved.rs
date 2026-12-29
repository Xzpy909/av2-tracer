//! Remembers parts of a tile, so that the encoder can try several ways to encode a block.

use super::candidates::VectorBank;
use super::{Block, Coder, Decoded, Edge, Tile, Tree};
use crate::block::{BlockInfo, BlockMotion, BlockSize, ChromaInfo};
use crate::cdf::Cdfs;
use crate::grid::Grid;
use std::ops::Range;

/// The most units of four samples that a part has in a direction.
const UNITS: usize = 16;

/// The part of a tile that a block changes, in units of four luma samples.
#[derive(Clone, Debug)]
pub(crate) struct Area {
    rows: Range<usize>,
    columns: Range<usize>,
    tree: Tree,
}

impl Area {
    pub fn new((row, column): (usize, usize), size: BlockSize, tree: Tree) -> Self {
        Area { rows: row..row + size.rows(), columns: column..column + size.columns(), tree }
    }
}

impl Block {
    /// The part of the tile that belongs to the block.
    pub fn area(&self) -> Area {
        Area::new((self.row, self.column), self.size, self.tree)
    }
}

/// What is remembered of one edge.
#[derive(Clone)]
struct SavedEdge {
    sizes: [[BlockSize; UNITS]; 2],
    levels: [[u8; UNITS]; 3],
    dc_signs: [[u8; UNITS]; 3],
}

impl Default for SavedEdge {
    fn default() -> Self {
        SavedEdge {
            sizes: [[BlockSize::B4X4; UNITS]; 2],
            levels: [[0; UNITS]; 3],
            dc_signs: [[0; UNITS]; 3],
        }
    }
}

/// What the blocks after an area need to know about it.
#[derive(Clone, Default)]
pub(crate) struct SavedEdges {
    above: SavedEdge,
    left: SavedEdge,
    units: [[u128; UNITS]; 3],
    /// The palettes above and on the left.
    palettes: [[[u16; 8]; UNITS]; 2],
    /// The vectors of the last blocks.
    vector_bank: VectorBank,
}

/// Everything about the blocks in an area.
#[derive(Default)]
pub(crate) struct SavedBlocks {
    edges: SavedEdges,
    samples: Vec<u16>,
    blocks: Vec<BlockInfo>,
    chroma: Vec<ChromaInfo>,
}

/// The lower end of a row of superblocks, for the row below.
pub(crate) struct Border {
    /// How many superblocks are finished.
    pub finished: usize,
    /// The probabilities for the start of the next row, until it takes them.
    pub cdfs: Option<Box<Cdfs>>,
    edge: Edge,
    palettes: Vec<[u16; 8]>,
    /// The last lines of samples in each plane.
    samples: Vec<Grid<u16>>,
    blocks: Vec<BlockInfo>,
    /// The motion of these blocks. This is empty if none can have it.
    motions: Vec<BlockMotion>,
    chroma: Vec<ChromaInfo>,
}

/// So many lines of samples above a superblock are used for it, or fewer.
const BORDER_LINES: usize = 8;

impl Border {
    /// The border of a frame like this.
    pub fn new(frame: &Decoded, has_motion: bool) -> Self {
        let columns = frame.blocks.stride();
        let samples = frame.planes.iter().map(|plane| Grid::new(BORDER_LINES, plane.stride(), 0));
        Border {
            finished: 0,
            cdfs: None,
            edge: Edge::new(columns),
            palettes: vec![[0; 8]; columns],
            samples: samples.collect(),
            blocks: vec![BlockInfo::default(); columns],
            motions: vec![BlockMotion::default(); if has_motion { columns } else { 0 }],
            chroma: vec![ChromaInfo::default(); columns],
        }
    }
}

/// Copies a part of each list.
fn copy<T: Copy, const N: usize>(from: [&[T]; N], to: [&mut [T]; N], ranges: &[Range<usize>; N]) {
    for ((from, to), range) in from.into_iter().zip(to).zip(ranges) {
        to[range.clone()].copy_from_slice(&from[range.clone()]);
    }
}

impl<S: Coder> Tile<'_, S> {
    /// Copies some columns of what is above a row, in units of four luma samples.
    pub fn save_border(&self, row: usize, columns: Range<usize>, border: &mut Border) {
        self.copy_edge(&self.above, &mut border.edge, &columns);
        let range = columns.clone();
        border.palettes[range.clone()].copy_from_slice(&self.palettes_above[range.clone()]);
        let blocks = self.output.blocks.row(row - 1, range.clone());
        border.blocks[range.clone()].copy_from_slice(blocks);
        for (info, motion) in blocks.iter().zip(border.motions.iter_mut().skip(range.start)) {
            *motion = self.output.motions[info.motion as usize];
        }
        let chroma = self.output.chroma.row(row - 1, range.clone());
        border.chroma[range].copy_from_slice(chroma);
        for (plane, samples) in border.samples.iter_mut().enumerate() {
            let (x, y) = self.shifts(plane);
            let columns = (4 * columns.start) >> x..(4 * columns.end) >> x;
            for i in 0..BORDER_LINES {
                let row = ((4 * row) >> y) - BORDER_LINES + i;
                let line = self.output.planes[plane].row(row, columns.clone());
                samples.row_mut(i, columns.clone()).copy_from_slice(line);
            }
        }
    }

    /// Does the opposite: copies some columns of a border to the units above a row.
    pub fn load_border(&mut self, row: usize, columns: Range<usize>, border: &Border) {
        let mut above = std::mem::replace(&mut self.above, Edge::new(0));
        self.copy_edge(&border.edge, &mut above, &columns);
        self.above = above;
        let range = columns.clone();
        self.palettes_above[range.clone()].copy_from_slice(&border.palettes[range.clone()]);
        let blocks = self.output.blocks.row_mut(row - 1, range.clone());
        blocks.copy_from_slice(&border.blocks[range.clone()]);
        for (info, motion) in blocks.iter_mut().zip(border.motions.iter().skip(range.start)) {
            if info.has_motion() {
                info.motion = self.output.motions.len() as u32;
                self.output.motions.push(*motion);
            }
        }
        let chroma = self.output.chroma.row_mut(row - 1, range.clone());
        chroma.copy_from_slice(&border.chroma[range]);
        for (plane, samples) in border.samples.iter().enumerate() {
            let (x, y) = self.shifts(plane);
            let columns = (4 * columns.start) >> x..(4 * columns.end) >> x;
            for i in 0..BORDER_LINES {
                let row = ((4 * row) >> y) - BORDER_LINES + i;
                let line = self.output.planes[plane].row_mut(row, columns.clone());
                line.copy_from_slice(samples.row(i, columns.clone()));
            }
        }
    }

    /// Copies some columns of an edge, without what only matters if there are segments.
    fn copy_edge(&self, from: &Edge, to: &mut Edge, columns: &Range<usize>) {
        let x = self.shifts(1).0;
        let chroma = columns.start >> x..columns.end >> x;
        let ranges = [columns.clone(), chroma.clone(), chroma];
        let sizes = from.sizes.each_ref().map(Vec::as_slice);
        copy(
            sizes,
            to.sizes.each_mut().map(Vec::as_mut_slice),
            &[columns.clone(), columns.clone()],
        );
        for (from, to) in [(&from.levels, &mut to.levels), (&from.dc_signs, &mut to.dc_signs)] {
            let from = from.each_ref().map(Vec::as_slice);
            copy(from, to.each_mut().map(Vec::as_mut_slice), &ranges);
        }
    }

    /// The planes that a tree is for.
    fn planes_of(&self, tree: Tree) -> Range<usize> {
        match tree {
            Tree::Luma => 0..1,
            Tree::Chroma => 1..self.layout.planes(),
            Tree::Shared => 0..self.layout.planes(),
        }
    }

    /// An area in units of four samples of a plane.
    fn units_of(&self, area: &Area, plane: usize) -> (Range<usize>, Range<usize>) {
        let (x, y) = self.shifts(plane);
        let shift =
            |range: &Range<usize>, by: usize| range.start >> by..range.end.div_ceil(1 << by);
        (shift(&area.rows, y), shift(&area.columns, x))
    }

    /// Remembers what blocks after an area need to know.
    pub fn save_edges(&self, area: &Area, saved: &mut SavedEdges) {
        let save = |edge: &Edge, saved: &mut SavedEdge, range: &Range<usize>| {
            for (sizes, saved) in edge.sizes.iter().zip(&mut saved.sizes) {
                saved[..range.len()].copy_from_slice(&sizes[range.clone()]);
            }
        };
        save(&self.above, &mut saved.above, &area.columns);
        save(&self.left, &mut saved.left, &area.rows);
        for plane in self.planes_of(area.tree) {
            let (rows, columns) = self.units_of(area, plane);
            let save = |edge: &Edge, saved: &mut SavedEdge, range: Range<usize>| {
                let count = range.len();
                saved.levels[plane][..count].copy_from_slice(&edge.levels[plane][range.clone()]);
                saved.dc_signs[plane][..count].copy_from_slice(&edge.dc_signs[plane][range]);
            };
            save(&self.above, &mut saved.above, columns.clone());
            save(&self.left, &mut saved.left, rows.clone());
            let (_, y) = self.place_in_superblock(plane, (columns.start, rows.start));
            saved.units[plane][..rows.len()]
                .copy_from_slice(&self.decoded_units[plane].rows[y + 1..][..rows.len()]);
        }
        if self.header.screen_content && area.tree != Tree::Chroma {
            let (above, left) = (
                &self.palettes_above[area.columns.clone()],
                &self.palettes_left[area.rows.clone()],
            );
            saved.palettes[0][..above.len()].copy_from_slice(above);
            saved.palettes[1][..left.len()].copy_from_slice(left);
        }
        if self.sequence.motion.vector_bank && self.header.has_vectors() {
            saved.vector_bank.clone_from(&self.vector_bank);
        }
    }

    /// Goes back to what `save_edges` has remembered, and forgets the blocks in the area.
    pub fn restore_edges(&mut self, area: &Area, saved: &SavedEdges) {
        let restore = |edge: &mut Edge, saved: &SavedEdge, range: &Range<usize>| {
            for (sizes, saved) in edge.sizes.iter_mut().zip(&saved.sizes) {
                sizes[range.clone()].copy_from_slice(&saved[..range.len()]);
            }
        };
        restore(&mut self.above, &saved.above, &area.columns);
        restore(&mut self.left, &saved.left, &area.rows);
        for plane in self.planes_of(area.tree) {
            let (rows, columns) = self.units_of(area, plane);
            let restore = |edge: &mut Edge, saved: &SavedEdge, range: Range<usize>| {
                let count = range.len();
                edge.levels[plane][range.clone()].copy_from_slice(&saved.levels[plane][..count]);
                edge.dc_signs[plane][range].copy_from_slice(&saved.dc_signs[plane][..count]);
            };
            restore(&mut self.above, &saved.above, columns.clone());
            restore(&mut self.left, &saved.left, rows.clone());
            let (_, y) = self.place_in_superblock(plane, (columns.start, rows.start));
            self.decoded_units[plane].rows[y + 1..][..rows.len()]
                .copy_from_slice(&saved.units[plane][..rows.len()]);
        }
        if area.tree == Tree::Chroma {
            return;
        }
        if self.header.screen_content {
            let (rows, columns) = (area.rows.clone(), area.columns.clone());
            self.palettes_above[columns.clone()]
                .copy_from_slice(&saved.palettes[0][..columns.len()]);
            self.palettes_left[rows.clone()].copy_from_slice(&saved.palettes[1][..rows.len()]);
        }
        if self.header.has_vectors() {
            // Blocks look for vectors in others that may not be there yet.
            self.output.blocks.fill(area.rows.clone(), area.columns.clone(), BlockInfo::default());
            if self.sequence.motion.vector_bank {
                self.vector_bank.clone_from(&saved.vector_bank);
            }
        }
    }

    /// Remembers all blocks in an area.
    pub fn save_blocks(&self, area: &Area, saved: &mut SavedBlocks) {
        self.save_edges(area, &mut saved.edges);
        saved.samples.clear();
        saved.blocks.clear();
        saved.chroma.clear();
        for plane in self.planes_of(area.tree) {
            let (rows, columns) = self.units_of(area, plane);
            let samples = &self.output.planes[plane];
            for y in 4 * rows.start..4 * rows.end {
                let row = samples.row(y, 4 * columns.start..4 * columns.end);
                saved.samples.extend_from_slice(row);
            }
        }
        for row in area.rows.clone() {
            if area.tree != Tree::Chroma {
                let blocks = self.output.blocks.row(row, area.columns.clone());
                saved.blocks.extend_from_slice(blocks);
            }
            if area.tree != Tree::Luma {
                let chroma = self.output.chroma.row(row, area.columns.clone());
                saved.chroma.extend_from_slice(chroma);
            }
        }
    }

    /// Goes back to what `save_blocks` has remembered.
    pub fn restore_blocks(&mut self, area: &Area, saved: &SavedBlocks) {
        self.restore_edges(area, &saved.edges);
        let mut samples = &saved.samples[..];
        for plane in self.planes_of(area.tree) {
            let (rows, columns) = self.units_of(area, plane);
            for y in 4 * rows.start..4 * rows.end {
                let (row, others) = samples.split_at(4 * columns.len());
                self.output.planes[plane]
                    .row_mut(y, 4 * columns.start..4 * columns.end)
                    .copy_from_slice(row);
                samples = others;
            }
        }
        let width = area.columns.len();
        if area.tree != Tree::Chroma {
            for (row, blocks) in area.rows.clone().zip(saved.blocks.chunks_exact(width)) {
                self.output.blocks.row_mut(row, area.columns.clone()).copy_from_slice(blocks);
            }
        }
        if area.tree != Tree::Luma {
            for (row, chroma) in area.rows.clone().zip(saved.chroma.chunks_exact(width)) {
                self.output.chroma.row_mut(row, area.columns.clone()).copy_from_slice(chroma);
            }
        }
    }
}
