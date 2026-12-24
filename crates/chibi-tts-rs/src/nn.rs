// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! The layers both models share, over row-major [rows, width] arrays.
use crate::math::{exp_negative4, gelu4};
use crate::matrix::four_rows;
use crate::simd::*;

pub struct Norm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Norm {
    pub fn of(&self, x: &[f32]) -> Vec<f32> {
        let mut y = x.to_vec();
        self.apply(&mut y);
        y
    }

    /// Four rows at a time, one in each lane while the means and variances are added. The width is a multiple of 4.
    pub fn apply(&self, x: &mut [f32]) {
        let width = self.weight.len();
        assert!(width.is_multiple_of(4));
        let mut quads = x.chunks_exact_mut(4 * width);
        for rows in &mut quads {
            self.four(rows);
        }
        let rest = quads.into_remainder();
        if !rest.is_empty() {
            let mut rows = rest.to_vec();
            rows.resize(4 * width, 0.0);
            self.four(&mut rows);
            rest.copy_from_slice(&rows[..rest.len()]);
        }
    }

    fn four(&self, rows: &mut [f32]) {
        let width = self.weight.len();
        let at = |rows: &[f32], k: usize| load(rows[k..k + 4].try_into().unwrap());
        // Values i..i + 4 of the four rows, as four vectors of one value of each row.
        let columns = |rows: &[f32], i: usize| turned(std::array::from_fn(|l| at(rows, l * width + i)));
        let n = f32x4_splat(width as f32);
        let mut sum = f32x4_splat(-0.0);
        for i in (0..width).step_by(4) {
            for c in columns(rows, i) {
                sum = f32x4_add(sum, c);
            }
        }
        let mean = f32x4_div(sum, n);
        let mut squares = f32x4_splat(-0.0);
        for i in (0..width).step_by(4) {
            for c in columns(rows, i) {
                let d = f32x4_sub(c, mean);
                squares = f32x4_add(squares, f32x4_mul(d, d));
            }
        }
        let deviation = f32x4_sqrt(f32x4_add(f32x4_div(squares, n), f32x4_splat(1e-5)));
        let (means, scales) = (lanes(mean), lanes(f32x4_div(f32x4_splat(1.0), deviation)));
        for (row, (mean, scale)) in rows.chunks_exact_mut(width).zip(means.into_iter().zip(scales)) {
            for ((v, w), b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *v = (*v - mean) * scale * w + b;
            }
        }
    }
}

/// The erf form, as PyTorch's F.gelu. The length is a multiple of 4.
pub fn gelu(x: &mut [f32]) {
    assert!(x.len().is_multiple_of(4));
    for four in x.chunks_exact_mut(4) {
        let four: &mut [f32; 4] = four.try_into().unwrap();
        *four = lanes(gelu4(load(four)));
    }
}

pub fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

pub fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

const PANEL: usize = 16;
const QUERIES: usize = 32;

/// The keys and values of one attention head, the keys turned sixteen a panel.
pub struct Memory {
    /// [rows / 16 rounded up][width][16]
    keys: Vec<f32>,
    /// [rows][width]
    values: Vec<f32>,
    rows: usize,
    width: usize,
}

impl Memory {
    /// The width is a multiple of 16.
    pub fn new(rows: usize, width: usize) -> Self {
        assert!(rows > 0 && width.is_multiple_of(PANEL));
        Memory {
            keys: vec![0.0; rows.next_multiple_of(PANEL) * width],
            values: vec![0.0; rows * width],
            rows,
            width,
        }
    }

    pub fn set(&mut self, row: usize, key: &[f32], value: &[f32]) {
        let panel = &mut self.keys[row / PANEL * PANEL * self.width..][..PANEL * self.width];
        for (line, k) in panel.chunks_exact_mut(PANEL).zip(key) {
            line[row % PANEL] = *k;
        }
        self.values[row * self.width..(row + 1) * self.width].copy_from_slice(value);
    }

    /// softmax(q · kᵀ / √width) · v, given to `put` a row at a time. `queries` is [rows rounded up to 4][width].
    pub fn attend(&self, queries: &[f32], rows: usize, mut put: impl FnMut(usize, &[f32])) {
        let (n, width) = (self.rows, self.width);
        let padded = n.next_multiple_of(PANEL);
        assert!(queries.len() >= rows.next_multiple_of(4) * width);
        let scale = 1.0 / (width as f32).sqrt();
        let mut scores = vec![0f32; QUERIES * padded];
        let mut out = vec![0f32; QUERIES * width];
        for from in (0..rows).step_by(QUERIES) {
            let count = QUERIES.min(rows - from);
            for (p, keys) in self.keys.chunks_exact(PANEL * width).enumerate() {
                for r in (0..count).step_by(4) {
                    let y = scores[r * padded + p * PANEL..].as_mut_ptr();
                    let x = queries[(from + r) * width..(from + r + 4) * width].as_ptr();
                    unsafe { four_rows(x, width, keys.as_ptr(), PANEL, width, y, padded, false) };
                }
            }
            let mut sums = [0f32; QUERIES];
            for (row, sum) in scores.chunks_exact_mut(padded).zip(&mut sums).take(count) {
                row[n..].fill(f32::NEG_INFINITY);
                *sum = exponentials(&mut row[..n.next_multiple_of(4)], scale);
            }
            for o in (0..width).step_by(PANEL) {
                for r in (0..count).step_by(4) {
                    let y = out[r * width + o..].as_mut_ptr();
                    let x = scores[r * padded..].as_ptr();
                    unsafe { four_rows(x, padded, self.values[o..].as_ptr(), width, n, y, width, false) };
                }
            }
            for (r, row) in out.chunks_exact_mut(width).enumerate().take(count) {
                // The softmax's division, left to here, where there are fewer values.
                let inverse = 1.0 / sums[r];
                row.iter_mut().for_each(|v| *v *= inverse);
                put(from + r, row);
            }
        }
    }
}

/// row = exp((row - its maximum) · scale) -> the sum.
fn exponentials(row: &mut [f32], scale: f32) -> f32 {
    let mut top = f32x4_splat(f32::NEG_INFINITY);
    for v in row.chunks_exact(4) {
        top = f32x4_max(top, load(v.try_into().unwrap()));
    }
    let top = f32x4_splat(lanes(top).into_iter().fold(f32::NEG_INFINITY, f32::max));
    let mut sum = f32x4_splat(0.0);
    for v in row.chunks_exact_mut(4) {
        let v: &mut [f32; 4] = v.try_into().unwrap();
        let e = exp_negative4(f32x4_mul(f32x4_sub(load(v), top), f32x4_splat(scale)));
        *v = lanes(e);
        sum = f32x4_add(sum, e);
    }
    lanes(sum).into_iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_is_the_softmax_of_the_products() {
        let wave = |n: usize, k: f32| (0..n).map(|i| (i as f32 * k).sin()).collect::<Vec<f32>>();
        for (rows, n) in [(1, 1), (3, 5), (37, 18), (64, 33)] {
            let width = 32;
            let (mut q, k, v) = (wave(rows * width, 0.7), wave(n * width, 1.3), wave(n * width, 2.9));
            q.resize(rows.next_multiple_of(4) * width, 0.0);
            let mut memory = Memory::new(n, width);
            for j in 0..n {
                memory.set(j, &k[j * width..(j + 1) * width], &v[j * width..(j + 1) * width]);
            }
            let mut seen = 0;
            memory.attend(&q, rows, |r, got| {
                let score = |j: usize| (0..width).map(|c| q[r * width + c] * k[j * width + c]).sum::<f32>();
                let e: Vec<f32> = (0..n).map(|j| (score(j) / (width as f32).sqrt()).exp()).collect();
                let total: f32 = e.iter().sum();
                for (c, got) in got.iter().enumerate() {
                    let want: f32 = (0..n).map(|j| e[j] / total * v[j * width + c]).sum();
                    assert!((got - want).abs() < 1e-5, "{rows}x{n}: {got} against {want}");
                }
                seen += 1;
            });
            assert_eq!(seen, rows);
        }
    }

    #[test]
    fn norm_gives_each_row_its_own_mean_and_deviation() {
        let norm = Norm { weight: vec![2.0; 8], bias: vec![1.0; 8] };
        let mut x: Vec<f32> = (0..48).map(|i| ((i * i) % 17) as f32 * (1 + i / 8) as f32).collect();
        let before = x.clone();
        norm.apply(&mut x);
        for (row, x) in before.chunks_exact(8).zip(x.chunks_exact(8)) {
            let mean = row.iter().sum::<f32>() / 8.0;
            let deviation = (row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 8.0 + 1e-5).sqrt();
            for (b, a) in row.iter().zip(x) {
                assert!((a - ((b - mean) / deviation * 2.0 + 1.0)).abs() < 1e-5);
            }
        }
    }
}
