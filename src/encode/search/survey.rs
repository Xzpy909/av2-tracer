//! A first look at all blocks of a superblock, which tells which of them are worth a closer one.

use super::blocks::Blocks;
use super::costs::TOO_MUCH;
use crate::block::Partition;

/// How much more than the best way to split a superblock the best one with some block may seem to
/// cost, so that the block gets a closer look: a part of what the block costs, and some bits.
pub type Margin = (f32, f32);

/// What is known about each block of a superblock, by its number.
#[derive(Default)]
pub struct Survey {
    /// The bits for each way to split a block. Those that are not possible cost too much. Blocks
    /// outside of the frame have none.
    pub bits: Vec<Option<[f32; 10]>>,
    /// Which blocks get a closer look.
    pub is_needed: Vec<bool>,
    /// What the blocks cost if they are not split.
    costs: Vec<f32>,
    /// The lowest costs of the blocks, whether they are split or not.
    lowest: Vec<f32>,
    /// The lowest costs of the rest of the superblock if it contains the blocks.
    rest: Vec<f32>,
}

impl Survey {
    /// Starts with another superblock.
    pub fn clear(&mut self) {
        self.bits.clear();
        self.is_needed.clear();
        self.costs.clear();
        self.lowest.clear();
    }

    /// Adds the next block.
    pub fn add(&mut self, bits: Option<[f32; 10]>, is_needed: bool) {
        self.bits.push(bits);
        self.is_needed.push(is_needed);
    }

    /// Takes the cost of the next block. All of its parts come before it. Returns whether this is
    /// lower than the costs of all ways to split it.
    pub fn compare(&mut self, blocks: &Blocks, cost: f32) -> bool {
        let number = self.costs.len();
        let Some(bits) = &self.bits[number] else {
            self.costs.push(0.0);
            self.lowest.push(0.0);
            return false;
        };
        let mut lowest = TOO_MUCH;
        for way in blocks.ways(number) {
            let sum: f32 = way.parts().map(|part| self.lowest[part]).sum();
            lowest = lowest.min(sum + bits[way.partition as usize]);
        }
        let whole = cost + bits[Partition::None as usize];
        self.costs.push(cost);
        self.lowest.push(whole.min(lowest));
        whole < lowest
    }

    /// After all blocks have costs, this finds out which of those that are needed are part of a way
    /// to split the superblock that does not cost much more than the best one. The costs are gone
    /// then.
    pub fn select(&mut self, blocks: &Blocks, (share, more): Margin) {
        let count = self.costs.len();
        self.rest.clear();
        self.rest.resize(count, TOO_MUCH);
        let (Some(rest), Some(&best)) = (self.rest.last_mut(), self.lowest.last()) else { return };
        *rest = 0.0;
        for number in (0..count).rev() {
            let (Some(bits), rest) = (&self.bits[number], self.rest[number]) else { continue };
            for way in blocks.ways(number) {
                let sum: f32 = way.parts().map(|part| self.lowest[part]).sum();
                let all = rest + sum + bits[way.partition as usize];
                for part in way.parts() {
                    self.rest[part] = self.rest[part].min(all - self.lowest[part]);
                }
            }
        }
        // Sums of these numbers are not exact.
        let highest = best * (1.0 + 1e-4) + more;
        for number in 0..count {
            let Some(bits) = &self.bits[number] else { continue };
            let cost = self.costs[number];
            let all = self.rest[number] + bits[Partition::None as usize] + cost;
            self.is_needed[number] &= all <= highest + share * cost;
        }
        self.costs.clear();
        self.lowest.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::super::blocks::Node;
    use super::*;

    /// Looks at a superblock with blocks that have sides of 32 and 64 samples. To split one takes one
    /// bit. Gives the sizes of those that are needed.
    fn needed(margin: Margin) -> Vec<(usize, usize)> {
        let partitions = [Partition::Horizontal, Partition::Vertical];
        let blocks = Blocks::new(&partitions, 2, 32);
        let mut survey = Survey::default();
        let mut bits = [TOO_MUCH; 10];
        bits[Partition::None as usize] = 0.0;
        partitions.iter().for_each(|&partition| bits[partition as usize] = 1.0);
        blocks.nodes.iter().for_each(|_| survey.add(Some(bits), true));
        let side = |node: &Node| (node.size.width(), node.size.height());
        for node in &blocks.nodes {
            let cost = match side(node) {
                (64, 64) => 100.0,
                (64, 32) => 45.0,
                (32, 64) => 60.0,
                _ => 20.0,
            };
            survey.compare(&blocks, cost);
        }
        survey.select(&blocks, margin);
        let all = blocks.nodes.iter().zip(&survey.is_needed);
        let mut sides: Vec<_> = all.filter(|all| *all.1).map(|(node, _)| side(node)).collect();
        sides.dedup();
        sides
    }

    #[test]
    fn only_good_blocks_are_needed() {
        // The best way is to split everything, with 83 bits.
        assert_eq!(needed((0.0, 0.0)), [(32, 32)]);
        // It takes 4 bits more if one half is not split from left to right.
        assert_eq!(needed((0.0, 3.9)), [(32, 32)]);
        assert_eq!(needed((0.0, 4.1)), [(32, 32), (64, 32)]);
        // The whole block takes 17 bits more, and other halves even 19.
        assert_eq!(needed((0.18, 0.0)), [(32, 32), (64, 32), (64, 64)]);
        assert_eq!(needed((0.0, 20.0)).len(), 4);
    }
}
