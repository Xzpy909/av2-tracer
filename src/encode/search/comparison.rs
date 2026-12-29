//! Compares several ways to encode the same part of a tile.

use super::costs::TOO_MUCH;
use super::Search;
use crate::encode::plan::{Plan, PlanPosition};
use crate::tile::{Area, SavedBlocks, SavedEdges, Tile};

/// What has to be remembered while other ways are tried.
#[derive(Default)]
pub struct Slot {
    before: Box<SavedEdges>,
    best: Box<SavedBlocks>,
    plan: Plan,
}

/// Finds the way with the lowest cost.
pub struct Comparison {
    area: Area,
    start: PlanPosition,
    slot: Slot,
    best: f32,
    attempts: usize,
    /// Whether the last way is the best one so far.
    is_current: bool,
    /// Whether the slot has the best one.
    is_saved: bool,
}

impl Comparison {
    /// Prepares to compare ways that cost less than `limit`.
    pub fn new(tile: &mut Tile<Search>, area: Area, limit: f32) -> Self {
        let mut slot = tile.symbols.slots.pop().unwrap_or_default();
        tile.save_edges(&area, &mut slot.before);
        Comparison {
            area,
            start: tile.symbols.plan.position(),
            slot,
            best: limit,
            attempts: 0,
            is_current: false,
            is_saved: false,
        }
    }

    /// The lowest cost so far, or the limit.
    pub fn best(&self) -> f32 {
        self.best
    }

    /// Goes back to the start, for another way.
    pub fn start(&mut self, tile: &mut Tile<Search>) {
        if self.attempts > 0 {
            if self.is_current {
                tile.save_blocks(&self.area, &mut self.slot.best);
                self.slot.plan.copy_from(&tile.symbols.plan, &self.start);
                self.is_saved = true;
            }
            tile.restore_edges(&self.area, &self.slot.before);
            tile.symbols.plan.truncate(&self.start);
        }
        self.attempts += 1;
        self.is_current = false;
    }

    /// Says what the last way costs.
    pub fn finish(&mut self, cost: f32) {
        self.is_current = cost < self.best;
        if self.is_current {
            self.best = cost;
            self.is_saved = false;
        }
    }

    /// Makes the best way the current one, and gives its cost. This is `TOO_MUCH` if none of them
    /// was below the limit.
    pub fn settle(self, tile: &mut Tile<Search>) -> f32 {
        let has_result = self.is_current || self.is_saved;
        if self.is_saved && !self.is_current {
            tile.restore_blocks(&self.area, &self.slot.best);
            tile.symbols.plan.truncate(&self.start);
            tile.symbols.plan.append(&self.slot.plan);
        }
        tile.symbols.slots.push(self.slot);
        if has_result {
            self.best
        } else {
            TOO_MUCH
        }
    }
}
