//! 変換ブロックの計算部品(CPU): 行列積、softmax、GELU、層の正規化、深さ方向の畳み込み。
//!
//! 行列の行は、列の数を [`COLUMNS`] の倍数に切り上げて持つと、端数の処理が要らない。

use crate::simd::{Buf, Job, Lane, Simd};

/// 列の数は、これの倍数にそろえる。
pub const COLUMNS: usize = 16;

/// 行列積の右側 `[n][列]` の持ち方。`step` は `n` の方向に1つ進むときの間隔、`panel` は列が1つ進むときの間隔
/// (`Simd::lanes` 列ごとのかたまりの先頭どうしで数える)。
#[derive(Clone, Copy)]
pub struct Right<'a> {
    pub w: &'a [f32],
    pub step: usize,
    pub panel: usize,
}

/// `[n][cols]` を、`lanes` 列ずつのかたまり `[cols / lanes][n][lanes]` に並べ替えたもの。余りの列は 0。
#[derive(Default)]
pub struct Packed {
    w: Buf,
    n: usize,
    lanes: usize,
}

impl Packed {
    /// 要素 `(k, c)` を `at(k, c)` の位置から取る。
    pub fn fill(
        &mut self,
        w: &[f32],
        (n, cols): (usize, usize),
        lanes: usize,
        at: impl Fn(usize, usize) -> usize,
    ) {
        self.w.reshape(cols.next_multiple_of(lanes) * n);
        (self.n, self.lanes) = (n, lanes);
        for (p, panel) in self.w.chunks_exact_mut(n * lanes).enumerate() {
            let used = lanes.min(cols - p * lanes);
            for (k, row) in panel.chunks_exact_mut(lanes).enumerate() {
                for (l, v) in row[..used].iter_mut().enumerate() {
                    *v = w[at(k, p * lanes + l)];
                }
                row[used..].fill(0.0);
            }
        }
    }

    pub fn right(&self) -> Right<'_> {
        Right { w: &self.w, step: self.lanes, panel: self.n }
    }
}

/// 行列積の左側 `[行][n]`。`row` は行が1つ進むときの間隔、`step` は `n` の方向の間隔(入れ替えると転置)。
#[derive(Clone, Copy)]
pub struct Left<'a> {
    pub x: &'a [f32],
    pub row: usize,
    pub step: usize,
}

/// 積に足すもの。
#[derive(Clone, Copy)]
pub enum Plus<'a> {
    Nothing,
    /// 列ごとの値。
    Row(&'a [f32]),
    /// `y` に入っている値(積を足し込む)。
    Old,
}

struct Mul<'a> {
    x: Left<'a>,
    w: Right<'a>,
    plus: Plus<'a>,
    y: &'a mut [f32],
    /// (行、足し合わせる数、列)。`y` の行の間隔は列の数と同じ。
    size: (usize, usize, usize),
}

/// `y = x w + plus`。`cols` は [`COLUMNS`] の倍数。
pub fn mul(simd: Simd, x: Left, w: Right, plus: Plus, y: &mut [f32], size: (usize, usize, usize)) {
    simd.run(Mul { x, w, plus, y, size });
}

/// `P` 行 × `N` 本ぶんの列。
///
/// # Safety
/// `V` の命令のある CPU で呼ぶこと。`x`、`w`、`y` は、間隔どおりに `P` 行、`n` 個、`N` 本ぶん触れること。
#[inline(always)]
unsafe fn tile<V: Lane, const P: usize, const N: usize>(
    n: usize,
    (mut x, row, step): (*const f32, usize, usize),
    (mut w, down): (*const f32, usize),
    plus: Option<(*const f32, usize)>,
    (y, out): (*mut f32, usize),
) {
    // SAFETY: 範囲は呼び出し側の約束どおり。
    unsafe {
        let mut acc = [[V::splat(0.0); N]; P];
        for _ in 0..n {
            let wk: [V; N] = std::array::from_fn(|r| V::load(w.add(r * V::WIDTH)));
            for (p, a) in acc.iter_mut().enumerate() {
                let v = V::splat(*x.add(p * row));
                for r in 0..N {
                    a[r] = a[r].add_mul(wk[r], v);
                }
            }
            x = x.wrapping_add(step);
            w = w.wrapping_add(down);
        }
        for (p, a) in acc.iter().enumerate() {
            for (r, v) in a.iter().enumerate() {
                let v = match plus {
                    Some((b, row)) => v.add(V::load(b.add(p * row + r * V::WIDTH))),
                    None => *v,
                };
                v.store(y.add(p * out + r * V::WIDTH));
            }
        }
    }
}

impl Mul<'_> {
    /// 列のかたまり1つぶん。
    ///
    /// # Safety
    /// `V` の命令のある CPU で呼ぶこと。
    #[inline(always)]
    unsafe fn panel<V: Lane, const N: usize>(&mut self, c: usize) {
        let (rows, n, cols) = self.size;
        let lanes = N * V::WIDTH;
        let (x, w) = (self.x, self.w);
        let w_at = c * w.panel;
        assert!((rows - 1) * x.row + (n - 1) * x.step < x.x.len());
        assert!(
            w_at + (n - 1) * w.step + lanes <= w.w.len() && c + lanes <= cols && rows * cols <= self.y.len()
        );
        let bias = if let Plus::Row(b) = self.plus { Some(b[c..][..lanes].as_ptr()) } else { None };
        let parts = rows.div_ceil(if V::WIDTH == 16 { 14 } else { 6 });
        let mut at = 0;
        for part in 0..parts {
            // 端数が残らないように、ほぼ同じ大きさに分ける。
            let size = (rows - at).div_ceil(parts - part);
            // SAFETY: 最後に触る位置が範囲の中にあることを、上で確かめた。
            unsafe {
                let x = (x.x.as_ptr().add(at * x.row), x.row, x.step);
                let w = (w.w.as_ptr().add(w_at), w.step);
                let y = (self.y.as_mut_ptr().add(at * cols + c), cols);
                let plus = match self.plus {
                    Plus::Nothing => None,
                    Plus::Row(_) => bias.map(|b| (b, 0)),
                    Plus::Old => Some((y.0.cast_const(), cols)),
                };
                macro_rules! tiles {
                    ($($p:literal)*) => {
                        match size {
                            $($p => tile::<V, $p, N>(n, x, w, plus, y),)*
                            _ => unreachable!(),
                        }
                    };
                }
                if V::WIDTH == 16 {
                    tiles!(1 2 3 4 5 6 7 8 9 10 11 12 13 14);
                } else {
                    tiles!(1 2 3 4 5 6);
                }
            }
            at += size;
        }
    }
}

impl Job for Mul<'_> {
    #[inline(always)]
    unsafe fn run<V: Lane, const N: usize>(mut self) {
        let (rows, n, cols) = self.size;
        assert!(rows > 0 && n > 0 && cols.is_multiple_of(COLUMNS));
        let mut c = 0;
        // SAFETY: 呼び出し側の約束どおり。
        unsafe {
            while c + N * V::WIDTH <= cols {
                self.panel::<V, N>(c);
                c += N * V::WIDTH;
            }
            if c < cols {
                // 残りは16列で、レジスタの幅が16のときだけ起きる。
                self.panel::<V, 1>(c);
            }
        }
    }
}

/// 行ごとの softmax。行の間隔は `row`、そのうち使うのは前から `t` 個で、残りの値は決まっていない。
pub fn softmax(simd: Simd, p: &mut [f32], row: usize, t: usize) {
    struct Softmax<'a>(&'a mut [f32], usize, usize);
    impl Job for Softmax<'_> {
        #[inline(always)]
        unsafe fn run<V: Lane, const N: usize>(self) {
            let Softmax(p, row, t) = self;
            assert!(row.is_multiple_of(V::WIDTH) && t <= row);
            for p in p.chunks_exact_mut(row) {
                p[t..].fill(-1e30); // exp が 0 とみなせる大きさになり、和に影響しない
                let at = p.as_mut_ptr();
                // SAFETY: `row` は `V::WIDTH` の倍数なので、行の中に収まる。
                unsafe {
                    let mut top = V::splat(f32::NEG_INFINITY);
                    for i in (0..row).step_by(V::WIDTH) {
                        top = top.max(V::load(at.add(i)));
                    }
                    let top = V::splat(top.largest());
                    let mut sum = V::splat(0.0);
                    for i in (0..row).step_by(V::WIDTH) {
                        let v = V::load(at.add(i)).sub(top).exp();
                        sum = sum.add(v);
                        v.store(at.add(i));
                    }
                    let scale = V::splat(1.0 / sum.sum());
                    // ごく小さい値はちょうど 0 にする。非正規化数が混じると、掛け算が10倍ほど遅くなる。
                    let tiny = V::splat(1e-20);
                    for i in (0..row).step_by(V::WIDTH) {
                        V::load(at.add(i)).mul(scale).sub(tiny).max(V::splat(0.0)).store(at.add(i));
                    }
                }
            }
        }
    }
    simd.run(Softmax(p, row, t));
}

/// softmax の逆伝播: 行ごとに `d = p ⊙ (d − dot)`。`dot` は `Σ d ⊙ p`。
pub fn softmax_back(simd: Simd, d: &mut [f32], p: &[f32], row: usize, dot: &[f32]) {
    struct Back<'a>(&'a mut [f32], &'a [f32], usize, &'a [f32]);
    impl Job for Back<'_> {
        #[inline(always)]
        unsafe fn run<V: Lane, const N: usize>(self) {
            let Back(d, p, row, dot) = self;
            assert!(row.is_multiple_of(V::WIDTH));
            for ((d, p), dot) in d.chunks_exact_mut(row).zip(p.chunks_exact(row)).zip(dot) {
                // SAFETY: `row` は `V::WIDTH` の倍数なので、行の中に収まる。
                unsafe {
                    let dot = V::splat(*dot);
                    for i in (0..row).step_by(V::WIDTH) {
                        let v = V::load(d.as_ptr().add(i)).sub(dot).mul(V::load(p.as_ptr().add(i)));
                        v.store(d.as_mut_ptr().add(i));
                    }
                }
            }
        }
    }
    simd.run(Back(d, p, row, dot));
}

/// GELU(erf を使う正確な定義)の値を `y` に、傾きを `x` に上書きする。
pub fn gelu(simd: Simd, x: &mut [f32], y: &mut [f32]) {
    struct Gelu<'a>(&'a mut [f32], &'a mut [f32]);
    impl Job for Gelu<'_> {
        #[inline(always)]
        unsafe fn run<V: Lane, const N: usize>(self) {
            let Gelu(x, y) = self;
            assert!(x.len() == y.len() && x.len().is_multiple_of(V::WIDTH));
            // SAFETY: 長さは `V::WIDTH` の倍数で、どちらも同じ。
            unsafe {
                let (zero, half, one) = (V::splat(0.0), V::splat(0.5), V::splat(1.0));
                for i in (0..x.len()).step_by(V::WIDTH) {
                    let v = V::load(x.as_ptr().add(i));
                    let size = v.max(zero.sub(v));
                    let bell = v.mul(v).mul(V::splat(-0.5)).exp();
                    // 正規分布の片側の確率 q = exp(-v²/2) × (t の多項式)、t = 1 / (1 + 0.2316 |v|)。相対誤差 3e-7。
                    let t = one.div(one.add_mul(size, V::splat(0.231_641_9)));
                    let mut q = V::splat(-0.070_323_79);
                    for c in [
                        0.247_255_63,
                        -0.200_890_21,
                        0.224_513_12,
                        0.013_964_171,
                        0.102_517_56,
                        0.090_442_96,
                        0.092_520_62,
                    ] {
                        q = V::splat(c).add_mul(q, t);
                    }
                    let q = q.mul(t).mul(bell);
                    v.max(zero).sub(size.mul(q)).store(y.as_mut_ptr().add(i));
                    let below = half.add(half.sub(q).max(zero).with_sign(v));
                    below.add_mul(v.mul(bell), V::splat(0.398_942_3)).store(x.as_mut_ptr().add(i));
                }
            }
        }
    }
    simd.run(Gelu(x, y));
}

/// 層の正規化。`y = unit * gain + shift`、`unit = (x − 平均) * inverse`。1行は `gain.len()` 個。
pub fn norm(
    simd: Simd,
    x: &[f32],
    (gain, shift): (&[f32], &[f32]),
    eps: f32,
    y: &mut [f32],
    unit: &mut [f32],
    inverse: &mut Vec<f32>,
) {
    struct Norm<'a> {
        x: &'a [f32],
        gain: &'a [f32],
        shift: &'a [f32],
        eps: f32,
        y: &'a mut [f32],
        unit: &'a mut [f32],
        inverse: &'a mut Vec<f32>,
    }
    impl Job for Norm<'_> {
        #[inline(always)]
        unsafe fn run<V: Lane, const N: usize>(self) {
            let c = self.gain.len();
            assert!(c.is_multiple_of(V::WIDTH) && self.shift.len() == c);
            self.inverse.clear();
            let rows =
                self.x.chunks_exact(c).zip(self.y.chunks_exact_mut(c)).zip(self.unit.chunks_exact_mut(c));
            for ((x, y), unit) in rows {
                // SAFETY: どの行も `c` 個で、`V::WIDTH` の倍数。
                unsafe {
                    let mut sum = V::splat(0.0);
                    for i in (0..c).step_by(V::WIDTH) {
                        sum = sum.add(V::load(x.as_ptr().add(i)));
                    }
                    let mean = V::splat(sum.sum() / c as f32);
                    let mut sum = V::splat(0.0);
                    for i in (0..c).step_by(V::WIDTH) {
                        let v = V::load(x.as_ptr().add(i)).sub(mean);
                        sum = sum.add_mul(v, v);
                    }
                    let inverse = 1.0 / (sum.sum() / c as f32 + self.eps).sqrt();
                    self.inverse.push(inverse);
                    let inverse = V::splat(inverse);
                    for i in (0..c).step_by(V::WIDTH) {
                        let u = V::load(x.as_ptr().add(i)).sub(mean).mul(inverse);
                        u.store(unit.as_mut_ptr().add(i));
                        let (gain, shift) =
                            (V::load(self.gain.as_ptr().add(i)), V::load(self.shift.as_ptr().add(i)));
                        shift.add_mul(u, gain).store(y.as_mut_ptr().add(i));
                    }
                }
            }
        }
    }
    simd.run(Norm { x, gain, shift, eps, y, unit, inverse });
}

/// 層の正規化の逆伝播。`d` を入力側の勾配で上書きし、倍率と加算の差分の勾配を `d_gain` と `d_shift` に足す。
pub fn norm_back(
    simd: Simd,
    d: &mut [f32],
    gain: &[f32],
    unit: &[f32],
    inverse: &[f32],
    (d_gain, d_shift): (&mut [f32], &mut [f32]),
) {
    struct Back<'a> {
        d: &'a mut [f32],
        gain: &'a [f32],
        unit: &'a [f32],
        inverse: &'a [f32],
        d_gain: &'a mut [f32],
        d_shift: &'a mut [f32],
    }
    impl Job for Back<'_> {
        #[inline(always)]
        unsafe fn run<V: Lane, const N: usize>(self) {
            let c = self.gain.len();
            assert!(c.is_multiple_of(V::WIDTH) && self.d_gain.len() == c && self.d_shift.len() == c);
            let (d_gain, d_shift) = (self.d_gain.as_mut_ptr(), self.d_shift.as_mut_ptr());
            for ((d, unit), inverse) in
                self.d.chunks_exact_mut(c).zip(self.unit.chunks_exact(c)).zip(self.inverse)
            {
                // SAFETY: どの行も `c` 個で、`V::WIDTH` の倍数。
                unsafe {
                    let (mut sum, mut along) = (V::splat(0.0), V::splat(0.0));
                    for i in (0..c).step_by(V::WIDTH) {
                        let (v, u) = (V::load(d.as_ptr().add(i)), V::load(unit.as_ptr().add(i)));
                        V::load(d_gain.add(i)).add_mul(v, u).store(d_gain.add(i));
                        V::load(d_shift.add(i)).add(v).store(d_shift.add(i));
                        let v = v.mul(V::load(self.gain.as_ptr().add(i)));
                        v.store(d.as_mut_ptr().add(i));
                        sum = sum.add(v);
                        along = along.add_mul(v, u);
                    }
                    let (mean, along) = (V::splat(sum.sum() / c as f32), V::splat(-along.sum() / c as f32));
                    let inverse = V::splat(*inverse);
                    for i in (0..c).step_by(V::WIDTH) {
                        let v = V::load(d.as_ptr().add(i)).sub(mean);
                        let v = v.add_mul(V::load(unit.as_ptr().add(i)), along);
                        v.mul(inverse).store(d.as_mut_ptr().add(i));
                    }
                }
            }
        }
    }
    simd.run(Back { d, gain, unit, inverse, d_gain, d_shift });
}

/// 深さ方向の畳み込み。`x` は前後に `kernel / 2` 行の 0 を付けたもの、`w` は `[kernel][c]`、`c` は `bias` の長さ。
pub fn depthwise(simd: Simd, x: &[f32], w: &[f32], bias: &[f32], y: &mut [f32]) {
    struct Depthwise<'a>(&'a [f32], &'a [f32], &'a [f32], &'a mut [f32]);
    impl Job for Depthwise<'_> {
        #[inline(always)]
        unsafe fn run<V: Lane, const N: usize>(self) {
            let Depthwise(x, w, bias, y) = self;
            let c = bias.len();
            let kernel = w.len() / c;
            assert!(c.is_multiple_of(V::WIDTH) && x.len() + c >= y.len() + kernel * c);
            for (r, y) in y.chunks_exact_mut(c).enumerate() {
                for i in (0..c).step_by(V::WIDTH) {
                    // SAFETY: 行は `c` 個で `V::WIDTH` の倍数、`x` は `y` より `kernel − 1` 行多い。
                    unsafe {
                        let mut acc = V::load(bias.as_ptr().add(i));
                        for k in 0..kernel {
                            let x = V::load(x.as_ptr().add((r + k) * c + i));
                            acc = acc.add_mul(x, V::load(w.as_ptr().add(k * c + i)));
                        }
                        acc.store(y.as_mut_ptr().add(i));
                    }
                }
            }
        }
    }
    simd.run(Depthwise(x, w, bias, y));
}
