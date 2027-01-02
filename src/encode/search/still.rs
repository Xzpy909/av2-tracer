//! Superblocks in which nothing new happens.
//!
//! Large parts of many frames look the same as in the frames around them, or move like what is next
//! to them. Superblocks there only need a few bits, and a search would hardly find anything better.

use super::inter::{origins, sources, MotionDraft, Way};
use super::ranking::bits_of_motion;
use super::{choose_segment, try_block, Search, TOO_MUCH};
use crate::block::{reference, Partition};
use crate::encode::plan::{Modes, Motion};
use crate::tile::{Block, Part, Tile, Tree};

/// Takes a whole superblock from other frames without any new vectors, if none of its coefficients
/// would be worth more bits than `Effort::enough`. Gives whether that is so. The plan has the
/// superblock then.
pub fn take_whole(tile: &mut Tile<Search>, root: &Part) -> bool {
    let limit = tile.symbols.effort.enough;
    let can_be_whole = || tile.allowed_partitions(root, Tree::Shared)[Partition::None as usize];
    if limit <= 0.0 || tile.symbols.motion_sources.is_none() || !can_be_whole() {
        return false;
    }
    let block = tile.new_block(root, Tree::Shared);
    let segment = choose_segment(tile, &block);
    tile.symbols.start_block((root.row, root.column), root.size, segment);
    let mut draft = tile.symbols.motion.take().unwrap_or_default();
    let motion = draft.find_known(tile, &block);
    let is_still = motion.is_some_and(|motion| {
        let origins = origins(motion.references, motion.vectors, motion.filter);
        draft.largest_error(tile, &block, origins, limit) <= limit
    });
    tile.symbols.motion = Some(draft);
    if is_still {
        tile.symbols.plan.partitions.push(Partition::None);
        try_block(tile, &block, Modes { motion, skip: true, ..Default::default() });
    }
    is_still
}

impl MotionDraft {
    /// Finds the best motion for a block without coefficients among those that take no new vectors.
    /// The references are those of the blocks around and the first ones.
    fn find_known(&mut self, tile: &mut Tile<Search>, block: &Block) -> Option<Motion> {
        self.start_previews();
        let first = |list: usize| sources(tile).references.get(list).map(|source| source.number);
        let has_pairs = tile.header.inter.as_ref().is_some_and(|inter| inter.pairs);
        let usual = [[first(0), Some(reference::NONE)], [first(0), first(1).filter(|_| has_pairs)]];
        let usual = usual.into_iter().filter_map(|[first, second]| {
            Some(Way { references: [first?, second?], ..Default::default() })
        });
        let usual: Vec<Way> = usual.collect();
        let mut best = (TOO_MUCH, None);
        for mut motion in self.list_motions(tile, block, &usual) {
            if motion.mode.has_new() {
                continue;
            }
            let bits = bits_of_motion(tile, block, &mut motion);
            let origins = origins(motion.references, motion.vectors, motion.filter);
            let cost = bits + self.cost_of_errors(tile, block, origins, best.0 - bits);
            if cost < best.0 {
                best = (cost, Some(motion));
            }
        }
        best.1
    }
}
