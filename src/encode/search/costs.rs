//! What the symbols of coefficients and modes cost, for the current probabilities.

use crate::block::TxSize;
use crate::cdf::{CoeffCdfs, ModeCdfs};
use crate::encode::symbol::bits_of;
use crate::tile::count_class;

use super::samples::SampleCosts;

/// The number of joint luma modes.
pub const LUMA_MODES: usize = 61;

/// The costs of all values of a symbol, in bits. If there are more numbers than values, the rest
/// is too expensive to be chosen.
pub fn costs<const N: usize, const M: usize>(cdf: &[u16; N]) -> [f32; M] {
    std::array::from_fn(|value| if value < N - 1 { bits_of(cdf, value) } else { TOO_MUCH })
}

/// More than any block costs.
pub const TOO_MUCH: f32 = 1e30;

/// The costs of the first part of a level together with its sign, by the level and the quantizer.
fn costs_of_levels<const N: usize>(cdfs: [&[u16; N]; 2]) -> [[f32; 2]; 8] {
    let costs: [[f32; 8]; 2] = cdfs.map(costs);
    std::array::from_fn(|level| {
        [0, 1].map(|choice| costs[choice][level] + if level > 0 { 1.0 } else { 0.0 })
    })
}

/// The same for the last coefficient. It is not zero, so its symbols start at 1.
fn costs_of_last<const N: usize>(cdf: &[u16; N]) -> [[f32; 2]; 8] {
    let costs: [f32; 8] = costs(cdf);
    std::array::from_fn(|level| [if level > 0 { costs[level - 1] + 1.0 } else { TOO_MUCH }; 2])
}

/// The number of contexts for the first parts of levels at the lowest frequencies.
pub const HIGH_CONTEXTS: usize = 33;

/// The first parts of levels by context, with their signs. The last index is that of the
/// quantizer.
pub struct LevelTable {
    /// Those for the lowest frequencies are first, where the first parts go up to 5. The others
    /// go up to 3.
    pub levels: [[[f32; 2]; 8]; 64],
    pub last_low: [[[f32; 2]; 8]; 4],
    pub last_high: [[[f32; 2]; 8]; 4],
}

/// How many units a bit has where costs are whole numbers.
pub const UNITS: f32 = 64.0;

/// Turns bits into units, which are an even or an odd number.
pub fn units_of(bits: f32, is_odd: bool) -> i16 {
    let pairs = (bits * (UNITS / 2.0)).min(16383.0);
    match is_odd {
        false => 2 * (pairs + 0.5) as i16,
        true => 2 * pairs as i16 + 1,
    }
}

/// The costs of levels in luma transforms, for places with similar distances from the first
/// coefficient. All of them are units by the context, which starts at zero here. Those of even
/// levels are odd numbers, unless the level is zero.
pub struct LevelGroup {
    /// For each level and quantizer, with the first part of those that need more symbols.
    pub levels: [[[i16; 8]; 2]; 8],
    /// For coefficients with levels that don't need more, by their size in halves of a step: the
    /// costs of the even levels next to it for both quantizers, and those of the odd ones.
    pub small: [[[i16; 8]; 4]; 8],
}

/// The even levels next to a size for both quantizers, and then the odd ones. The size is in halves
/// of a step and has no fraction.
#[inline(always)]
pub fn levels_around(halves: u32) -> [u32; 4] {
    let below = [halves >> 1, (halves + 1) >> 1];
    [(below[0] + 1) & !1, (below[1] + 1) & !1, below[0] | 1, below[1] | 1]
}

impl LevelGroup {
    fn new(contexts: &[[[f32; 2]; 8]]) -> Self {
        let levels: [[[i16; 8]; 2]; 8] = std::array::from_fn(|level| {
            [0, 1].map(|quantizer| {
                std::array::from_fn(|n| {
                    let bits = contexts[n][level][quantizer];
                    units_of(bits, level > 0 && level % 2 == 0)
                })
            })
        });
        let small = std::array::from_fn(|halves| {
            let mut costs = [[i16::MAX; 8]; 4];
            for (n, level) in levels_around(halves as u32).into_iter().enumerate() {
                // Zero is always possible, so it is not in here.
                if level > 0 && level < 6 {
                    costs[n] = levels[level as usize][n % 2];
                }
            }
            costs
        });
        LevelGroup { levels, small }
    }
}

/// The first contexts of the groups.
const GROUPS: [usize; 5] = [9, 16, HIGH_CONTEXTS, HIGH_CONTEXTS + 5, HIGH_CONTEXTS + 10];

/// The costs of the symbols of coefficients, in bits.
pub struct CoefficientCosts {
    /// By size.
    pub luma: [LevelTable; 5],
    /// The same costs in another order, for all places but the first one.
    luma_groups: [[LevelGroup; 5]; 5],
    /// What is added to large levels in units, with more symbols or with none. By whether the place
    /// is one with a high frequency, the number of the symbol and the context.
    pub luma_increases: [[[i16; 8]; 8]; 2],
    pub chroma: LevelTable,
    /// What is added to large levels.
    pub increase_low: [[f32; 4]; 14],
    pub increase_high: [[f32; 4]; 7],
    pub increase_chroma: [[f32; 4]; 4],
    /// By the kind of block, the size and the class of the number.
    counts: [[[f32; 11]; 7]; 3],
    count_extra: [f32; 2],
    /// By the kind of plane, the context and the sign.
    pub dc_signs: [[[f32; 2]; 3]; 2],
    /// For blocks whose differences are written without a transform.
    pub samples: SampleCosts,
}

impl CoefficientCosts {
    pub fn new(cdfs: &CoeffCdfs) -> Self {
        let luma = std::array::from_fn(|size| LevelTable {
            levels: std::array::from_fn(|context| match context.checked_sub(HIGH_CONTEXTS) {
                None => costs_of_levels(cdfs.coeff_base_lf[size][context].each_ref()),
                Some(context) => costs_of_levels(cdfs.coeff_base[size][context.min(19)].each_ref()),
            }),
            last_low: std::array::from_fn(|context| {
                costs_of_last(&cdfs.coeff_base_lf_eob[size][context])
            }),
            last_high: std::array::from_fn(|context| {
                costs_of_last(&cdfs.coeff_base_eob[size][context])
            }),
        });
        let luma_groups = [0, 1, 2, 3, 4].map(|size: usize| {
            let table: &LevelTable = &luma[size];
            GROUPS.map(|first| LevelGroup::new(&table.levels[first..]))
        });
        let increase_low = std::array::from_fn(|context| costs(&cdfs.coeff_br_lf[context]));
        let increase_high = std::array::from_fn(|context| costs(&cdfs.coeff_br[context]));
        let luma_increases = [0, 1].map(|is_high| {
            let contexts: &[[f32; 4]] =
                if is_high > 0 { &increase_high } else { &increase_low[7..] };
            std::array::from_fn(|n: usize| {
                std::array::from_fn(|context| match n {
                    0 | 5.. => 0,
                    _ => units_of(contexts[context.min(6)][n - 1], n % 2 == 0),
                })
            })
        });
        let chroma = LevelTable {
            levels: std::array::from_fn(|context| match context.checked_sub(HIGH_CONTEXTS) {
                None => costs_of_levels([&cdfs.coeff_base_lf_uv[context.min(11)]; 2]),
                Some(context) => costs_of_levels([&cdfs.coeff_base_uv[context.min(11)]; 2]),
            }),
            last_low: std::array::from_fn(|context| {
                costs_of_last(&cdfs.coeff_base_lf_eob_uv[context])
            }),
            last_high: std::array::from_fn(|context| {
                costs_of_last(&cdfs.coeff_base_eob_uv[context])
            }),
        };
        let counts = [0, 1, 2].map(|kind| {
            let mut counts = [
                costs(&cdfs.eob_pt_16[kind]),
                costs(&cdfs.eob_pt_32[kind]),
                costs(&cdfs.eob_pt_64[kind]),
                costs(&cdfs.eob_pt_128[kind]),
                costs(&cdfs.eob_pt_256[kind]),
                costs(&cdfs.eob_pt_512[kind]),
                costs(&cdfs.eob_pt_1024[kind]),
            ];
            for (size, counts) in counts.iter_mut().enumerate() {
                // The last symbol stands for all classes from 7 on, and bits say which one it is.
                let bits = match size {
                    ..=3 => 0.0,
                    4 => 1.0,
                    _ => 2.0,
                };
                let all: f32 = counts[7];
                counts[7..].fill(all + bits);
                // The lower bits of the number. The highest of them has probabilities.
                for (class, cost) in counts.iter_mut().enumerate().skip(3) {
                    *cost += class as f32 - 2.0;
                }
            }
            counts
        });
        CoefficientCosts {
            luma,
            luma_groups,
            chroma,
            increase_low,
            increase_high,
            luma_increases,
            increase_chroma: std::array::from_fn(|context| costs(&cdfs.coeff_br_uv[context])),
            counts,
            count_extra: costs(&cdfs.eob_extra),
            dc_signs: [0, 1].map(|plane| {
                std::array::from_fn(|context| costs(&cdfs.dc_sign[plane][0][context]))
            }),
            samples: SampleCosts::new(cdfs),
        }
    }

    /// The costs of levels at a distance from the first coefficient, which is not zero.
    #[inline(always)]
    pub fn luma_group(&self, size_context: usize, distance: usize) -> &LevelGroup {
        let group = match distance {
            0..=1 => 0,
            2..=3 => 1,
            4..=5 => 2,
            6..=7 => 3,
            _ => 4,
        };
        &self.luma_groups[size_context][group]
    }

    /// The costs of the number of coefficients in a transform. The kind is 0 for luma, 1 for luma in
    /// copied blocks and 2 for chroma.
    pub fn for_counts(&self, kind: usize, coded: TxSize) -> CountCosts {
        let size = coded.width_log2() + coded.height_log2() - 4;
        let extra = self.count_extra;
        CountCosts { classes: self.counts[kind][size], extra, least_extra: extra[0].min(extra[1]) }
    }
}

/// What the number of coefficients costs.
pub struct CountCosts {
    classes: [f32; 11],
    extra: [f32; 2],
    least_extra: f32,
}

impl CountCosts {
    #[inline(always)]
    pub fn get(&self, count: usize) -> f32 {
        let class = count_class(count).min(10);
        if class < 2 {
            return self.classes[class];
        }
        // Whether it is in the upper half of its class.
        let extra = (count - 1) >> (class - 2) & 1;
        self.classes[class] + self.extra[extra]
    }

    /// The least that a number between two others can cost, if they are not more than one class apart.
    #[inline(always)]
    pub fn least(&self, lowest: usize, highest: usize) -> f32 {
        let (first, second) = (count_class(lowest).min(10), count_class(highest).min(10));
        self.classes[first].min(self.classes[second]) + self.least_extra
    }
}

/// How many bits follow for a level that is too large for its symbols, where `average` comes from
/// the levels before.
#[inline]
pub fn bits_of_rest(rest: u32, average: u32) -> f32 {
    length_of_rest(rest, average) as f32
}

/// The same as a whole number.
#[inline]
pub fn length_of_rest(rest: u32, average: u32) -> u32 {
    let bits = average.checked_ilog2().unwrap_or(0).clamp(1, 6);
    let limit = (bits + 4).min(6);
    let prefix = rest >> bits;
    if prefix < limit {
        return prefix + 1 + bits;
    }
    let length = (rest - ((limit - 2) << bits)).ilog2();
    limit + 2 * length - bits
}

/// What the symbols of modes cost.
pub struct ModeCosts {
    /// Luma modes by their place in the list, for each context.
    pub luma: [[f32; LUMA_MODES]; 3],
    /// Chroma modes in the same way.
    pub chroma: [[f32; 13]; 2],
}

impl ModeCosts {
    pub fn new(cdfs: &ModeCdfs) -> Self {
        let sets: [f32; 4] = costs(&cdfs.y_mode_set);
        let luma = std::array::from_fn(|context| {
            let first: [f32; 8] = costs(&cdfs.y_mode_index[context]);
            let second: [f32; 6] = costs(&cdfs.y_mode_offset[context]);
            std::array::from_fn(|index| match index {
                0..=6 => sets[0] + first[index],
                7..=12 => sets[0] + first[7] + second[index - 7],
                _ => sets[(index - 13) / 16 + 1] + 4.0,
            })
        });
        let chroma = std::array::from_fn(|context| {
            let first: [f32; 8] = costs(&cdfs.uv_mode[context]);
            std::array::from_fn(|index| match index {
                0..=6 => first[index],
                _ => first[7] + 3.0,
            })
        });
        ModeCosts { luma, chroma }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf::Cdfs;

    #[test]
    fn rest_of_levels() {
        // One bit for the end of the prefix, and one that follows.
        assert_eq!(bits_of_rest(0, 0), 2.0);
        assert_eq!(bits_of_rest(1, 0), 2.0);
        assert_eq!(bits_of_rest(2, 0), 3.0);
        // The prefix has five zeros, and then the length grows.
        assert_eq!(bits_of_rest(9, 0), 6.0);
        assert_eq!(bits_of_rest(10, 0), 8.0);
        assert_eq!(bits_of_rest(14, 0), 10.0);
    }

    #[test]
    fn all_numbers_together_are_certain() {
        let cdfs = Cdfs::new(100, false);
        let costs = CoefficientCosts::new(&cdfs.coeffs);
        for (width, height) in [(2, 2), (2, 3), (3, 3), (3, 4), (4, 4), (5, 5)] {
            let size = TxSize::new(width, height);
            let counts = costs.for_counts(0, size);
            let sum: f32 =
                (1..=1 << (width + height)).map(|count| (-counts.get(count)).exp2()).sum();
            assert!((sum - 1.0).abs() < 0.02, "{size:?}: {sum}");
        }
    }
}
