//! The settings of film grain: noise that is added to frames when they are shown.

use super::{ChromaLayout, SequenceHeader};
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};
use std::sync::Arc;

/// How to make the grain. Frames refer to it by a number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GrainModel {
    pub layout: ChromaLayout,
    pub planes: [PlaneGrain; 3],
    /// How far a sample of the grain depends on its neighbors.
    pub reach: usize,
    /// The precision of the coefficients for the neighbors, in bits.
    pub coefficient_bits: u32,
    /// By how many bits the grain is weaker than the random numbers.
    pub weakening: u32,
    /// The precision of the strengths, in bits.
    pub strength_bits: u32,
    /// Whether neighboring blocks of grain are blended.
    pub overlaps: bool,
    /// Whether samples stay between the limits for TV, and whether chroma has the limits of luma.
    pub is_limited: bool,
    pub same_limits: bool,
    /// The width of the blocks that the grain is put together from: 16 or 32.
    pub block_size: usize,
}

/// The part of a model for one plane.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PlaneGrain {
    pub is_active: bool,
    /// The strength of the grain at some values, from low to high ones. It changes evenly between
    /// them.
    pub strengths: Vec<(u8, u8)>,
    /// How the grain depends on the samples around it, row after row. In chroma planes, one for
    /// the luma grain can follow.
    pub coefficients: Vec<i32>,
    pub mix: Mix,
}

/// The value that decides about the strength, from the samples of luma and of the plane itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Mix {
    /// In units of 1/64.
    pub luma: i32,
    pub own: i32,
    pub offset: i32,
}

/// The grain of one frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Grain {
    pub model: Arc<GrainModel>,
    pub seed: u16,
}

/// The models that frames can refer to.
pub(crate) type GrainModels = [Option<Arc<GrainModel>>; 8];

/// Reads the models of a film grain OBU. They replace earlier ones with the same number.
pub(crate) fn parse_models(data: &[u8], models: &mut GrainModels) -> Result<()> {
    let r = &mut BitReader::new(data);
    let updates = r.bits(8)?;
    let layout = ChromaLayout::parse(r)?;
    for (i, model) in models.iter_mut().enumerate() {
        if updates >> i & 1 == 1 {
            *model = Some(Arc::new(GrainModel::parse(r, layout)?));
        }
    }
    Ok(())
}

impl Grain {
    /// Reads which grain a shown frame has, if any.
    pub fn parse(
        r: &mut BitReader,
        sequence: &SequenceHeader,
        models: &GrainModels,
    ) -> Result<Option<Self>> {
        if !sequence.info.film_grain || !(sequence.single_picture || r.flag()?) {
            return Ok(None);
        }
        let model = models[r.bits(3)? as usize].as_ref();
        let model = model.filter(|model| model.layout == sequence.info.layout);
        let model = model.ok_or(DecodeError::Invalid("the film grain model is missing"))?;
        Ok(Some(Grain { model: model.clone(), seed: r.bits(16)? as u16 }))
    }
}

impl GrainModel {
    fn parse(r: &mut BitReader, layout: ChromaLayout) -> Result<Self> {
        let has_chroma = layout != ChromaLayout::Monochrome;
        let chroma_like_luma = has_chroma && r.flag()?;
        let mut planes = [(); 3].map(|()| PlaneGrain::default());
        let [luma, chroma @ ..] = &mut planes;
        luma.strengths = parse_strengths(r)?;
        luma.is_active = !luma.strengths.is_empty();
        luma.mix = Mix { luma: 64, own: 0, offset: 0 };
        for plane in chroma.iter_mut().filter(|_| has_chroma) {
            if chroma_like_luma {
                (plane.strengths, plane.mix) = (luma.strengths.clone(), luma.mix);
            } else {
                plane.strengths = parse_strengths(r)?;
            }
            plane.is_active = chroma_like_luma || !plane.strengths.is_empty();
        }
        if layout == ChromaLayout::Yuv420 && chroma[0].is_active != chroma[1].is_active {
            return Err(DecodeError::Invalid("only one chroma plane has film grain"));
        }

        let strength_bits = r.bits(2)? + 8;
        let reach = r.bits(2)? as usize;
        let has_luma = luma.is_active;
        for (i, plane) in planes.iter_mut().enumerate().filter(|(_, plane)| plane.is_active) {
            let count = 2 * reach * (reach + 1) + usize::from(i > 0 && has_luma);
            let bits = r.bits(2)? + 5;
            let coefficient = |_| Ok(r.bits(bits)? as i32 - (1 << (bits - 1)));
            plane.coefficients = (0..count).map(coefficient).collect::<Result<_>>()?;
        }
        let coefficient_bits = r.bits(2)? + 6;
        let weakening = r.bits(2)?;
        for plane in planes[1..].iter_mut().filter(|plane| plane.is_active && !chroma_like_luma) {
            let own = r.bits(8)? as i32 - 128;
            let luma = r.bits(8)? as i32 - 128;
            plane.mix = Mix { luma, own, offset: r.bits(9)? as i32 - 256 };
        }
        let overlaps = r.flag()?;
        let is_limited = r.flag()?;
        let same_limits = is_limited && r.flag()?;
        Ok(GrainModel {
            layout,
            planes,
            reach,
            coefficient_bits,
            weakening,
            strength_bits,
            overlaps,
            is_limited,
            same_limits,
            block_size: if r.flag()? { 32 } else { 16 },
        })
    }
}

fn parse_strengths(r: &mut BitReader) -> Result<Vec<(u8, u8)>> {
    let count = r.bits(4)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    if count > 14 {
        return Err(DecodeError::Invalid("a film grain model has too many points"));
    }
    let step_bits = r.bits(3)? + 1;
    let strength_bits = r.bits(2)? + 5;
    let mut strengths = Vec::new();
    let mut value = 0;
    for i in 0..count {
        let step = r.bits(step_bits)?;
        value += step;
        if i > 0 && step == 0 || value > 255 {
            return Err(DecodeError::Invalid("the points of a film grain model are out of order"));
        }
        strengths.push((value as u8, r.small(strength_bits)?));
    }
    Ok(strengths)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Puts numbers with their count of bits one after the other.
    fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
        let bits =
            fields.iter().flat_map(|&(value, count)| (0..count).rev().map(move |i| value >> i & 1));
        let bits: Vec<u32> = bits.collect();
        let byte = |bits: &[u32]| {
            (0..8).fold(0, |byte, i| byte << 1 | bits.get(i).copied().unwrap_or(0) as u8)
        };
        bits.chunks(8).map(byte).collect()
    }

    #[test]
    fn strengths() {
        let parse = |data: &[u8]| parse_strengths(&mut BitReader::new(data));
        assert_eq!(parse(&[0]).unwrap(), []);
        // Three points with steps of 7 bits, and strengths of 5 bits.
        let start = [(3, 4), (6, 3), (0, 2)];
        let points = |steps: [u32; 3]| {
            let points = steps.map(|step| [(step, 7), (9, 5)]);
            parse(&pack(&[&start[..], &points.concat()].concat()))
        };
        assert_eq!(points([0, 100, 27]).unwrap(), [(0, 9), (100, 9), (127, 9)]);
        assert!(points([5, 0, 27]).is_err());
        assert!(points([100, 100, 56]).is_err());
        assert!(parse(&[0xf0, 0, 0, 0]).is_err());
    }

    #[test]
    fn models_replace_others() {
        // A monochrome model without any grain, for number 1.
        let mut models = GrainModels::default();
        let data = pack(&[(0b10, 8), (0b010, 3), (0, 4), (3, 2), (0, 2), (0, 4), (0b1111, 4)]);
        parse_models(&data, &mut models).unwrap();
        let model = models[1].take().unwrap();
        assert!(models.iter().all(Option::is_none));
        assert_eq!((model.layout, model.strength_bits), (ChromaLayout::Monochrome, 11));
        assert!(model.overlaps && model.is_limited && model.same_limits);
        assert_eq!(model.block_size, 32);
        assert!(parse_models(&data[..2], &mut models).is_err());
    }
}
