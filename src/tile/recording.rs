//! Splits the work on a tile, so that several threads can do it: one reads the symbols and takes
//! notes, and others draw the blocks from these notes.

use super::{Block, Coder, Coefficients, Tile, Tree, TxPart};
use crate::block::{reference, TxSize, TxType};
use crate::error::Result;
use crate::symbol::{SymbolDecoder, Symbols};
use crate::tile::Decoded;

/// What the symbols say about a superblock, in their order.
#[derive(Default)]
pub(crate) struct Superblock {
    blocks: Vec<NotedBlock>,
    parts: Vec<TxPart>,
    transforms: Vec<NotedTransform>,
    /// The places and values of all coefficients that are not zero.
    coefficients: Vec<(u16, i32)>,
    palettes: Vec<Palette>,
}

struct NotedBlock {
    block: Block,
    quantizer_index: usize,
    /// How many of the parts belong to the block.
    parts: usize,
}

/// A transform of a block that has some.
struct NotedTransform {
    kind: TxType,
    secondary: Option<(usize, usize)>,
    /// See `Coefficients`.
    count: usize,
    rotation: usize,
    /// How many coefficients of the superblock there are up to the end of the transform.
    end: usize,
}

struct Palette {
    colors: [u16; 8],
    map: Box<[u8; 64 * 64]>,
}

/// Reads symbols and takes notes.
pub(crate) struct Recorder<'a> {
    pub symbols: SymbolDecoder<'a>,
    notes: Superblock,
}

impl<'a> Recorder<'a> {
    pub fn new(symbols: SymbolDecoder<'a>) -> Self {
        Recorder { symbols, notes: Superblock::default() }
    }
}

impl Symbols for Recorder<'_> {
    #[inline(always)]
    fn code<const N: usize>(&mut self, cdf: &mut [u16; N], known: usize) -> usize {
        self.symbols.code(cdf, known)
    }

    #[inline(always)]
    fn code_bit(&mut self, known: bool) -> bool {
        self.symbols.code_bit(known)
    }
}

impl Coder for Recorder<'_> {
    const HAS_SAMPLES: bool = false;

    #[inline(always)]
    fn keep_coefficient(&mut self, position: usize, value: i32) {
        self.notes.coefficients.push((position as u16, value));
    }

    #[inline(always)]
    fn keep_transform(&mut self, coefficients: &Coefficients, rotation: usize) {
        self.notes.transforms.push(NotedTransform {
            kind: coefficients.kind,
            secondary: coefficients.secondary,
            count: coefficients.count,
            rotation,
            end: self.notes.coefficients.len(),
        });
    }

    fn keep_block(tile: &mut Tile<Self>, block: &Block) {
        let notes = &mut tile.symbols.notes;
        let has_luma = block.tree != Tree::Chroma;
        let parts = if has_luma { &tile.parts[..] } else { &[] };
        notes.parts.extend_from_slice(parts);
        if has_luma && block.info.palette_size > 0 {
            notes.palettes.push(Palette { colors: tile.palette, map: tile.color_map.clone() });
        }
        let quantizer_index = tile.quantizer_index;
        notes.blocks.push(NotedBlock { block: *block, quantizer_index, parts: parts.len() });
    }
}

impl Tile<'_, Recorder<'_>> {
    /// Reads a superblock without drawing it.
    pub fn read_superblock(
        &mut self,
        row: usize,
        column: usize,
        has_changes: bool,
    ) -> Result<Superblock> {
        self.decode_superblock(row, column, has_changes)?;
        Ok(std::mem::take(&mut self.symbols.notes))
    }
}

/// Draws blocks from notes, without any symbols.
#[derive(Default)]
pub(crate) struct Replay {
    notes: Superblock,
    /// The next transform, and the next coefficient.
    transform: usize,
    coefficient: usize,
}

impl Symbols for Replay {
    fn code<const N: usize>(&mut self, _: &mut [u16; N], _: usize) -> usize {
        unreachable!("the symbols were read before")
    }

    fn code_bit(&mut self, _: bool) -> bool {
        unreachable!("the symbols were read before")
    }
}

impl Coder for Replay {
    fn take_coefficients(tile: &mut Tile<Self>, block: &Block, plane: usize, size: TxSize) -> bool {
        let replay = &mut tile.symbols;
        let coefficients = &mut tile.coefficients[plane];
        if block.info.skip {
            coefficients.count = 0;
            tile.chroma_rotation = 0;
            return true;
        }
        let transform = &replay.notes.transforms[replay.transform];
        replay.transform += 1;
        coefficients.kind = transform.kind;
        coefficients.secondary = transform.secondary;
        coefficients.count = transform.count;
        tile.chroma_rotation = transform.rotation;
        if transform.count > 0 {
            let coded = size.coded();
            let values = &mut coefficients.values[..coded.width() * coded.height()];
            values.fill(0);
            for &(position, value) in &replay.notes.coefficients[replay.coefficient..transform.end]
            {
                values[usize::from(position)] = value;
            }
            replay.coefficient = transform.end;
        }
        true
    }
}

impl Tile<'_, Replay> {
    /// Goes to other rows of the frame. The first one can be above the next superblock.
    pub fn move_to(&mut self, row: usize) {
        self.output.move_to(self.layout, row);
        if self.header.block_copy.is_some() {
            // Damaged videos can have copies of blocks that are not there yet.
            for plane in &mut self.output.planes {
                plane.values_mut().for_each(|sample| *sample = 0);
            }
        }
    }

    /// What was drawn since the last `move_to`.
    pub fn drawn(&self) -> &Decoded {
        self.output
    }

    /// Draws a superblock from the notes about it. Those on the left and above have to be there.
    pub fn draw_superblock(&mut self, row: usize, column: usize, mut notes: Superblock) {
        self.forget_units(row, column);
        self.output.motions.truncate(1);
        let blocks = std::mem::take(&mut notes.blocks);
        let mut palettes = std::mem::take(&mut notes.palettes).into_iter();
        let parts = std::mem::take(&mut notes.parts);
        let mut parts = &parts[..];
        self.symbols = Replay { notes, transform: 0, coefficient: 0 };
        for noted in &blocks {
            let (own, others) = parts.split_at(noted.parts);
            parts = others;
            self.parts.clear();
            self.parts.extend_from_slice(own);
            self.quantizer_index = noted.quantizer_index;
            if noted.block.tree != Tree::Chroma && noted.block.info.palette_size > 0 {
                let palette = palettes.next().expect("there is a note about each palette");
                (self.palette, self.color_map) = (palette.colors, palette.map);
            }
            self.draw_block(noted.block);
        }
    }

    fn draw_block(&mut self, mut block: Block) {
        if block.motion.references[0] != reference::NONE {
            block.info.motion = self.output.motions.len() as u32;
            self.output.motions.push(block.motion);
        }
        if block.tree != Tree::Chroma {
            let rows = block.row..block.row + block.size.rows();
            let columns = block.column..block.column + block.size.columns();
            self.output.blocks.fill(rows, columns, block.info);
        }
        self.store_chroma_info(&block, block.info.quantizer);
        self.store_parts(&block);
        self.predict_motion(&block);
        self.decode_samples(&block);
    }
}
