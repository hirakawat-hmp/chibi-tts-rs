//! 2次元の畳み込み(CPU)。入力を列に並べ直してから行列積にする。重みは固定で、逆伝播は入力側だけを求める。

use crate::mm::mm;

/// PyTorch の `Conv2d` と同じ定義。重みは `[co, ci, kh, kw]` の並び。
pub struct Conv {
    pub co: usize,
    pub ci: usize,
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub pad: (usize, usize),
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Conv {
    /// 列に並べたときの行数(入力チャンネル × カーネル)。
    pub fn rows(&self) -> usize {
        self.ci * self.kernel.0 * self.kernel.1
    }

    /// 高さ `h`、幅 `w` の入力に対する出力の高さと幅。
    pub fn out(&self, (h, w): (usize, usize)) -> (usize, usize) {
        (
            (h + 2 * self.pad.0 - self.kernel.0) / self.stride.0 + 1,
            (w + 2 * self.pad.1 - self.kernel.1) / self.stride.1 + 1,
        )
    }

    /// 出力の横位置 `ox` のうち、カーネルの列 `kx` が入力の中に収まる範囲。
    fn span(&self, kx: usize, w: usize, ow: usize) -> (usize, usize) {
        let (s, p) = (self.stride.1, self.pad.1);
        let first = if kx >= p { 0 } else { (p - kx).div_ceil(s) };
        let last = if w + p > kx { ((w + p - kx - 1) / s + 1).min(ow) } else { 0 };
        (first.min(last), last)
    }

    fn im2col(&self, x: &[f32], (h, w): (usize, usize), col: &mut [f32]) {
        let (oh, ow) = self.out((h, w));
        let m = oh * ow;
        let mut row = 0;
        for c in 0..self.ci {
            let plane = &x[c * h * w..(c + 1) * h * w];
            for ky in 0..self.kernel.0 {
                for kx in 0..self.kernel.1 {
                    let out = &mut col[row * m..(row + 1) * m];
                    let (first, last) = self.span(kx, w, ow);
                    for oy in 0..oh {
                        let line = &mut out[oy * ow..(oy + 1) * ow];
                        let iy = oy * self.stride.0 + ky;
                        if iy < self.pad.0 || iy >= h + self.pad.0 {
                            line.fill(0.0);
                            continue;
                        }
                        let source = &plane[(iy - self.pad.0) * w..(iy - self.pad.0 + 1) * w];
                        line[..first].fill(0.0);
                        line[last..].fill(0.0);
                        if self.stride.1 == 1 {
                            let start = first + kx - self.pad.1;
                            line[first..last].copy_from_slice(&source[start..start + last - first]);
                        } else {
                            for ox in first..last {
                                line[ox] = source[ox * self.stride.1 + kx - self.pad.1];
                            }
                        }
                    }
                    row += 1;
                }
            }
        }
    }

    fn col2im(&self, col: &[f32], (h, w): (usize, usize), dx: &mut [f32]) {
        let (oh, ow) = self.out((h, w));
        let m = oh * ow;
        dx.fill(0.0);
        let mut row = 0;
        for c in 0..self.ci {
            let plane = &mut dx[c * h * w..(c + 1) * h * w];
            for ky in 0..self.kernel.0 {
                for kx in 0..self.kernel.1 {
                    let source = &col[row * m..(row + 1) * m];
                    let (first, last) = self.span(kx, w, ow);
                    for oy in 0..oh {
                        let iy = oy * self.stride.0 + ky;
                        if iy < self.pad.0 || iy >= h + self.pad.0 {
                            continue;
                        }
                        let target = &mut plane[(iy - self.pad.0) * w..(iy - self.pad.0 + 1) * w];
                        let line = &source[oy * ow..(oy + 1) * ow];
                        for ox in first..last {
                            target[ox * self.stride.1 + kx - self.pad.1] += line[ox];
                        }
                    }
                    row += 1;
                }
            }
        }
    }

    /// `x` は `[ci, h, w]`、`y` は `[co, oh, ow]`。`col` は作業用で、足りなければ伸ばす。
    pub fn forward(&self, x: &[f32], hw: (usize, usize), y: &mut Vec<f32>, col: &mut Vec<f32>) {
        let (oh, ow) = self.out(hw);
        let m = oh * ow;
        col.resize(self.rows() * m, 0.0);
        self.im2col(x, hw, col);
        y.resize(self.co * m, 0.0);
        for (line, bias) in y.chunks_exact_mut(m).zip(&self.b) {
            line.fill(*bias);
        }
        mm(1.0, &self.w, (self.co, self.rows()), false, col, (self.rows(), m), false, 1.0, y);
    }

    /// 出力側の勾配 `dy` から、入力側の勾配 `dx` を求める。
    pub fn backward(&self, dy: &[f32], hw: (usize, usize), dx: &mut Vec<f32>, col: &mut Vec<f32>) {
        let (oh, ow) = self.out(hw);
        let m = oh * ow;
        col.resize(self.rows() * m, 0.0);
        mm(1.0, &self.w, (self.co, self.rows()), true, dy, (self.co, m), false, 0.0, col);
        dx.resize(self.ci * hw.0 * hw.1, 0.0);
        self.col2im(col, hw, dx);
    }
}
