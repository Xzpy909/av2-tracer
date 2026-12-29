//! Finds the best way to predict a luma block, and to split it into transforms.

use super::comparison::Comparison;
use super::costs::LUMA_MODES;
use super::directions::FIRST_DIRECTION;
use super::estimate::cost_of_visible;
use super::{lossless, try_block, Search, TOO_MUCH};
use crate::block::{BlockInfo, TxSize, TxType};
use crate::encode::plan::Modes;
use crate::encode::symbol::bits_of;
use crate::encode::transform::transform;
use crate::tile::{places_of_joint_modes, split_joint_mode, Block, Tile};

/// Finds the best modes for a block and encodes it. Gives its cost.
pub fn search_block(tile: &mut Tile<Search>, block: &Block, limit: f32) -> f32 {
    if tile.header.quantization.all_lossless {
        return lossless::encode_block(tile, block);
    }
    let effort = tile.symbols.effort;
    let mut ranking = [(TOO_MUCH, 0); LUMA_MODES];
    let mut is_candidate = [true; LUMA_MODES];
    if let Some(found) = tile.symbols.draft.find(block.row, block.column, block.size) {
        is_candidate = [false; LUMA_MODES];
        for &mode in &found.modes[..found.count.min(effort.candidates)] {
            is_candidate[usize::from(mode)] = true;
        }
    }
    let (left, above) = tile.joint_modes_around(block);
    is_candidate[left] = true;
    is_candidate[above] = true;
    let bits = ModeBits::new(tile, block);
    let known = rank_modes(tile, block, &bits, &is_candidate, &mut ranking);
    let mut candidates: Vec<(f32, Modes)> = ranking[..known]
        .iter()
        .map(|&(cost, joint_mode)| (cost, Modes { joint_mode, ..Default::default() }))
        .collect();
    let size = block.size.largest_transform();
    let mut add = |tile: &mut Tile<Search>, modes: Modes, bits: f32| {
        let mut block = *block;
        modes.apply(&mut block);
        (block.info.mode, block.info.angle_delta) = split_joint_mode(modes.joint_mode.into());
        candidates.push((bits + estimate_luma(tile, &block, size), modes));
    };
    if tile.sequence.intra.multiple_lines {
        let directional =
            ranking[..known].iter().filter(|(_, mode)| usize::from(*mode) >= FIRST_DIRECTION);
        for &(_, joint_mode) in directional.take(effort.lines) {
            for line in 1..4 {
                for second_line in [false, true] {
                    if second_line && size == TxSize::T4X4 {
                        continue;
                    }
                    let modes = Modes { joint_mode, line, second_line, ..Default::default() };
                    let extra = bits.lines[line] + bits.second_line[usize::from(second_line)];
                    add(tile, modes, bits.of_mode(joint_mode) + extra - bits.lines[0]);
                }
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut comparison = Comparison::new(tile, block.area(), limit);
    let mut best = (TOO_MUCH, Modes::default());
    for &(_, modes) in &candidates[..effort.modes.min(candidates.len())] {
        comparison.start(tile);
        let cost = try_block(tile, block, modes);
        comparison.finish(cost);
        if cost < best.0 {
            best = (cost, modes);
        }
    }
    let partitions = tx_partitions(block, tile.sequence.transform.reduced_partitions);
    for tx_partition in (1..8).filter(|&partition| partitions[partition]) {
        if tx_partition > effort.transforms {
            break;
        }
        comparison.start(tile);
        let modes = Modes { tx_partition, ..best.1 };
        let cost = try_block(tile, block, modes);
        comparison.finish(cost);
    }
    comparison.settle(tile)
}

/// In which ways the transform of a block can be split.
fn tx_partitions(block: &Block, is_reduced: bool) -> [bool; 8] {
    let size = block.size.largest_transform();
    let (width, height) = (size.width(), size.height());
    let mut possible = [true; 8];
    let can_halve = (size.can_halve_width(), size.can_halve_height());
    possible[1] = can_halve == (true, true);
    possible[2] = can_halve.1;
    possible[3] = can_halve.0;
    possible[4] = height >= 16 && !is_reduced;
    possible[5] = width >= 16 && !is_reduced;
    possible[6] = height >= 16 && width >= 8 && !is_reduced;
    possible[7] = width >= 16 && height >= 8 && !is_reduced;
    possible
}

/// What the choices for the prediction of a block cost.
pub struct ModeBits {
    places: [u8; LUMA_MODES],
    modes: [f32; LUMA_MODES],
    pub lines: [f32; 4],
    pub second_line: [f32; 2],
}

impl ModeBits {
    pub fn new(tile: &Tile<Search>, block: &Block) -> Self {
        let around = tile.joint_modes_around(block);
        let cdfs = &tile.cdfs.modes;
        let count =
            |f: fn(&BlockInfo) -> bool| tile.neighbors(block).filter(|info| f(info)).count();
        let line_context = count(|info| info.line_kind > 0);
        let second_context = count(|info| info.line_kind == 2);
        let has_lines = tile.sequence.intra.multiple_lines;
        let has_direction = |mode| usize::from(mode >= FIRST_DIRECTION);
        let context = has_direction(around.0) + has_direction(around.1);
        ModeBits {
            places: places_of_joint_modes(block.size, [around.0, around.1]),
            modes: tile.symbols.costs().1.luma[context],
            lines: std::array::from_fn(|line| match has_lines {
                true => bits_of(&cdfs.mrl_index[line_context], line),
                false => 0.0,
            }),
            second_line: std::array::from_fn(|i| bits_of(&cdfs.mrl_sec_index[second_context], i)),
        }
    }

    /// The bits for a mode without anything special.
    pub fn of_mode(&self, joint_mode: u8) -> f32 {
        let bits = self.modes[usize::from(self.places[usize::from(joint_mode)])];
        let has_direction = usize::from(joint_mode) >= FIRST_DIRECTION;
        bits + if has_direction { self.lines[0] } else { 0.0 }
    }
}

/// Sorts modes by an estimate of their cost. Gives their number.
fn rank_modes(
    tile: &mut Tile<Search>,
    block: &Block,
    bits: &ModeBits,
    is_candidate: &[bool; LUMA_MODES],
    ranking: &mut [(f32, u8); LUMA_MODES],
) -> usize {
    let size = block.size.largest_transform();
    let mut block = *block;
    let mut count = 0;
    for joint_mode in (0..LUMA_MODES).filter(|&mode| is_candidate[mode]) {
        (block.info.mode, block.info.angle_delta) = split_joint_mode(joint_mode);
        let bits = bits.of_mode(joint_mode as u8);
        ranking[count] = (bits + estimate_luma(tile, &block, size), joint_mode as u8);
        count += 1;
    }
    ranking[..count].sort_by(|a, b| a.0.total_cmp(&b.0));
    count
}

/// Predicts a block and estimates what the coefficients cost.
fn estimate_luma(tile: &mut Tile<Search>, block: &Block, size: TxSize) -> f32 {
    let (around, method) = tile.luma_prediction(block, (0, 0), size, false);
    let bit_depth = tile.sequence.info.bit_depth;
    tile.predictor.collect(&tile.output.planes[0], &around, method, bit_depth);
    tile.predictor.predict(&tile.output.planes[0], method, &mut tile.prediction);
    let search = &mut tile.symbols;
    super::draft::subtract(
        &search.source[0],
        (around.x, around.y),
        &tile.prediction,
        size,
        &mut search.whole[..],
    );
    let lost = search.shrink(size, 0);
    let output = &mut search.coefficients[0];
    transform(size, TxType::DctDct, &search.shrunk[..], &mut output[..], &mut search.buffers);
    let area = size.coded().width() * size.coded().height();
    let factor = search.scales[0].log_factor;
    let matrix = search.matrix(0, size, TxType::DctDct);
    lost + cost_of_visible(&search.coefficients[0][..area], matrix, factor)
}
