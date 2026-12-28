//! Prediction with matrices that were trained on videos.

use super::edges::{Edge, Edges};
use super::{Prediction, STRIDE};
use crate::tables::intra::MATRIX_WEIGHTS;

/// Averages the samples of an edge in five groups. The last one is behind the end of the block.
fn features(edge: &Edge, length: usize) -> [i32; 5] {
    let group = length / 4;
    std::array::from_fn(|i| {
        let sum: usize =
            edge.samples()[i * group..][..group].iter().map(|&s| usize::from(s)).sum();
        ((sum + group / 2) / group) as i32
    })
}

pub(super) fn predict(
    edges: &Edges,
    (width, height): (usize, usize),
    number: usize,
    transposed: bool,
    bit_depth: u8,
    buffer: &mut Prediction,
) {
    let mut first = features(&edges.above, width);
    let mut second = features(&edges.left, height);
    if transposed {
        std::mem::swap(&mut first, &mut second);
    }
    let mut inputs = [0; 11];
    inputs[0] = i32::from(edges.above.corner());
    inputs[1..5].copy_from_slice(&first[..4]);
    inputs[5..9].copy_from_slice(&second[..4]);
    inputs[9] = first[4];
    inputs[10] = second[4];

    // The matrix gives 8x8 samples.
    let max = (1 << bit_depth) - 1;
    let mut small = [[0; 8]; 8];
    for (i, weights) in MATRIX_WEIGHTS[number].iter().enumerate() {
        let sum: i32 = weights.iter().zip(inputs).map(|(&w, input)| i32::from(w) * input).sum();
        let value = ((sum + (1 << 9)) >> 10).clamp(0, max) as usize;
        if transposed {
            small[i % 8][i / 8] = value;
        } else {
            small[i / 8][i % 8] = value;
        }
    }

    // Each of them is the last one of a part of the block. The others lie on lines between them
    // and the edges, first within rows and then within columns.
    let (step_x, step_y) = ((width / 8).max(1), (height / 8).max(1));
    let (skip_x, skip_y) = ((8 / width).max(1), (8 / height).max(1));
    let mut above: [usize; STRIDE] = std::array::from_fn(|i| usize::from(edges.above.samples()[i]));
    for i in 0..height.min(8) {
        let mut row = [0; STRIDE];
        let mut before = usize::from(edges.left.samples()[(i + 1) * step_y - 1]);
        for j in 0..width.min(8) {
            let value = small[i * skip_y][j * skip_x];
            for k in 0..step_x {
                row[j * step_x + k] = ((step_x - 1 - k) * before + (k + 1) * value) / step_x;
            }
            before = value;
        }
        for k in 0..step_y {
            let output = &mut buffer[(i * step_y + k) * STRIDE..][..width];
            for ((sample, &above), &below) in output.iter_mut().zip(&above).zip(&row) {
                *sample = (((step_y - 1 - k) * above + (k + 1) * below) / step_y) as u16;
            }
        }
        above = row;
    }
}
