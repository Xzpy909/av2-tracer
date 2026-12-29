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

/// The costs of the symbols of coefficients, in bits.
pub struct CoefficientCosts {
    /// By size.
    pub luma: [LevelTable; 5],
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
            chroma,
            increase_low: std::array::from_fn(|context| costs(&cdfs.coeff_br_lf[context])),
            increase_high: std::array::from_fn(|context| costs(&cdfs.coeff_br[context])),
            increase_chroma: std::array::from_fn(|context| costs(&cdfs.coeff_br_uv[context])),
            counts,
            count_extra: costs(&cdfs.eob_extra),
            dc_signs: [0, 1].map(|plane| {
                std::array::from_fn(|context| costs(&cdfs.dc_sign[plane][0][context]))
            }),
            samples: SampleCosts::new(cdfs),
        }
    }

    /// The costs of the number of coefficients in a transform. The kind is 0 for luma, 1 for luma in
    /// copied blocks and 2 for chroma.
    pub fn for_counts(&self, kind: usize, coded: TxSize) -> CountCosts {
        let size = coded.width_log2() + coded.height_log2() - 4;
        CountCosts { classes: self.counts[kind][size], extra: self.count_extra }
    }
}

/// What the number of coefficients costs.
pub struct CountCosts {
    classes: [f32; 11],
    extra: [f32; 2],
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
}

/// How many bits follow for a level that is too large for its symbols, where `average` comes from
/// the levels before.
#[inline]
pub fn bits_of_rest(rest: u32, average: u32) -> f32 {
    let bits = average.checked_ilog2().unwrap_or(0).clamp(1, 6);
    let limit = (bits + 4).min(6);
    let prefix = rest >> bits;
    if prefix < limit {
        return (prefix + 1 + bits) as f32;
    }
    let length = (rest - ((limit - 2) << bits)).ilog2();
    (limit + 2 * length - bits) as f32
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
