//! Quantization matrices that are sent with the video. They replace those of the specification for
//! transforms of up to 8x8 samples.

use crate::bits::BitReader;
use crate::block::TxSize;
use crate::error::{DecodeError, Result};
use crate::header::{Quantization, MATRIX_NONE};
use crate::tile::diagonal_order;
use std::sync::Arc;

const LEVELS: usize = MATRIX_NONE as usize;

/// The matrices of the video by their level.
#[derive(Clone, Default)]
pub(crate) struct OwnMatrices {
    levels: [Option<Arc<Level>>; LEVELS],
    /// The levels that came with the current packet, as bits. A key frame does not reset them.
    new: u32,
}

/// The matrices of one level for each plane: only luma, or all three.
struct Level {
    planes: Vec<PlaneMatrices>,
    /// The version of the video that they came with.
    version: u8,
}

/// The matrices of a plane, row after row.
#[derive(Clone, Default)]
struct PlaneMatrices {
    /// For 8x8 samples, and every second value of every second row for 4x4.
    square: Vec<u8>,
    small_square: Vec<u8>,
    /// For 8x4 samples and for 4x8.
    wide: Vec<u8>,
    high: Vec<u8>,
}

impl OwnMatrices {
    /// Reads the matrices of an OBU. They replace earlier ones of the same level.
    pub fn parse(&mut self, data: &[u8], version: u8) -> Result<()> {
        let r = &mut BitReader::new(data);
        let updates = r.bits(LEVELS as u32)?;
        let planes = if r.flag()? { 3 } else { 1 };
        if updates == 0 {
            *self = OwnMatrices { new: (1 << LEVELS) - 1, ..Default::default() };
        }
        for (i, level) in self.levels.iter_mut().enumerate() {
            if updates >> i & 1 == 1 {
                let is_default = r.flag()?;
                *level = match is_default {
                    true => None,
                    false => Some(Arc::new(Level::parse(r, planes, version)?)),
                };
                self.new |= 1 << i;
            }
        }
        Ok(())
    }

    /// Notes that a new packet starts.
    pub fn start_packet(&mut self) {
        self.new = 0;
    }

    /// Goes back to the matrices of the specification, except for the levels that are new,
    /// and those from versions that do not count.
    pub fn reset(&mut self, counts: impl Fn(u8) -> bool) {
        for (i, level) in self.levels.iter_mut().enumerate() {
            let stays = |level: &Arc<Level>| self.new >> i & 1 == 1 || !counts(level.version);
            *level = level.take().filter(stays);
        }
    }

    /// Checks that the levels that a frame uses have matrices for all of its planes.
    pub fn check(&self, quantization: &Quantization, planes: usize) -> Result<()> {
        let Some(levels) = &quantization.matrix_levels else { return Ok(()) };
        for &level in levels.iter().flatten().chain(&quantization.large_matrix_levels) {
            let own = self.levels.get(usize::from(level)).and_then(Option::as_ref);
            if own.is_some_and(|own| own.planes.len() != planes) {
                return Err(DecodeError::Invalid("quantization matrices are for other planes"));
            }
        }
        Ok(())
    }

    /// The matrix for a transform, if the video has its own one.
    pub fn get(&self, level: u8, plane: usize, size: TxSize) -> Option<&[u8]> {
        let matrices = self.levels[usize::from(level)].as_ref()?.planes.get(plane)?;
        match (size.width(), size.height()) {
            (4, 4) => Some(&matrices.small_square),
            (8, 8) => Some(&matrices.square),
            (8, 4) => Some(&matrices.wide),
            (4, 8) => Some(&matrices.high),
            _ => None,
        }
    }
}

impl Level {
    fn parse(r: &mut BitReader, count: usize, version: u8) -> Result<Self> {
        let mut planes = vec![PlaneMatrices::default(); count];
        for i in 0..count {
            planes[i].square = match i > 0 && r.flag()? {
                true => planes[i - 1].square.clone(),
                false => {
                    let is_symmetric = r.flag()?;
                    parse_matrix(r, TxSize::new(3, 3), is_symmetric)?
                }
            };
            let every_second =
                |i: usize| planes[i].square.chunks(16).flat_map(|rows| rows[..8].iter().step_by(2));
            planes[i].small_square = every_second(i).copied().collect();
        }
        for i in 0..count {
            planes[i].wide = match i > 0 && r.flag()? {
                true => planes[i - 1].wide.clone(),
                false => parse_matrix(r, TxSize::new(3, 2), false)?,
            };
        }
        for i in 0..count {
            planes[i].high = if i > 0 && r.flag()? {
                planes[i - 1].high.clone()
            } else if r.flag()? {
                let wide = &planes[i].wide;
                (0..32).map(|at| wide[at % 4 * 8 + at / 4]).collect()
            } else {
                parse_matrix(r, TxSize::new(2, 3), false)?
            };
        }
        Ok(Level { planes, version })
    }
}

/// Reads the values of a matrix along its diagonals, each as the difference to the last one.
fn parse_matrix(r: &mut BitReader, size: TxSize, is_symmetric: bool) -> Result<Vec<u8>> {
    let width = size.width();
    let mut matrix = vec![0; width * size.height()];
    let mut value = 32u8;
    let mut repeats = false;
    for &position in diagonal_order(size) {
        let position = usize::from(position);
        let (row, column) = (position / width, position % width);
        if is_symmetric && column > row {
            value = matrix[column * width + row];
        } else if !repeats {
            let change = r.signed_variable_length()?;
            let change = i8::try_from(change);
            let change = change.map_err(|_| DecodeError::Invalid("a matrix is damaged"))?;
            match value.wrapping_add_signed(change) {
                // Zero stands for the end. All further values are the same.
                0 => repeats = true,
                next => value = next,
            }
        }
        matrix[position] = value;
    }
    Ok(matrix)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bits as they are in the stream, from a text with zeros and ones.
    fn pack(text: &str) -> Vec<u8> {
        let bits: Vec<u8> = text.bytes().filter(|&byte| byte != b' ').collect();
        let byte =
            |bits: &[u8]| (0..8).fold(0, |all, i| all << 1 | (bits.get(i) == Some(&b'1')) as u8);
        bits.chunks(8).map(byte).collect()
    }

    fn matrix(text: &str, size: TxSize, is_symmetric: bool) -> Result<Vec<u8>> {
        parse_matrix(&mut BitReader::new(&pack(text)), size, is_symmetric)
    }

    #[test]
    fn values_along_diagonals() {
        // Changes of 1, -2 and 3, and then -34 for the end.
        let changes = "010 00101 00110 0000001000101";
        let high = matrix(changes, TxSize::new(2, 3), false).unwrap();
        assert_eq!(high[..5], [33, 34, 34, 34, 31]);
        assert!(high[5..].iter().all(|&value| value == 34));
        // Those above the diagonal are copies of those below.
        let square = matrix(changes, TxSize::new(3, 3), true).unwrap();
        assert_eq!((square[0], square[1], square[2]), (33, 31, 34));
        assert_eq!((square[8], square[9], square[16]), (31, 34, 34));
        assert!(matrix("010 00101", TxSize::new(2, 3), false).is_err());
        // A change of 200.
        assert!(matrix("00000000 110010000", TxSize::new(2, 3), false).is_err());
    }

    #[test]
    fn new_levels_stay() {
        // The levels 1 and 2 for luma. All values are the same: the first change is -32.
        let level = "0 0 0000001000001 0000001000001 1";
        let data = pack(&format!("000000000000110 0 {level} {level}"));
        let mut matrices = OwnMatrices::default();
        matrices.parse(&data, 2).unwrap();
        matrices.reset(|_| true);
        let size = TxSize::new(3, 2);
        assert_eq!(matrices.get(1, 0, size), Some(&[32; 32][..]));
        assert_eq!(matrices.get(1, 0, TxSize::new(4, 3)), None);
        assert_eq!(matrices.get(3, 0, size), None);
        matrices.start_packet();
        matrices.reset(|version| version != 2);
        assert!(matrices.get(1, 0, size).is_some());
        matrices.reset(|version| version == 2);
        assert_eq!(matrices.get(1, 0, size), None);
    }
}
