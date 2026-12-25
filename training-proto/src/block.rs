//! 変換ブロック1個(注意機構、深さ方向の畳み込み、全結合2層)と LoRA の、順伝播と逆伝播。CPU 版。
//!
//! 土台の重みは固定で、勾配を求めるのは差分だけ: 全結合4つの `W + BA` の `A` と `B`、bias と正規化の加算の差分。
//! 発話は1本ずつ自分の長さで計算するので、長さをそろえるための詰め物が要らない。定義は chibi-tts の `model.py`、
//! 差分の入れ方は LoRA の試作の `common.py`。dropout は入れていない。

use anyhow::Result;
use rayon::prelude::*;

use crate::Rng;
use crate::fixture::Fixture;
use crate::mm::mm;

const EPS: f32 = 1e-5;

/// 全結合の層と差分。出力は `x Wᵀ + (x Aᵀ) Bᵀ + bias + d`。
pub struct Linear {
    pub out: usize,
    pub inp: usize,
    pub rank: usize,
    pub w: Vec<f32>,
    pub bias: Vec<f32>,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub d: Vec<f32>,
}

/// 層の正規化と差分。倍率は `w + dw`、加算は `bias + d`。
pub struct Norm {
    pub w: Vec<f32>,
    pub bias: Vec<f32>,
    pub dw: Vec<f32>,
    pub d: Vec<f32>,
}

pub struct Block {
    pub channels: usize,
    pub heads: usize,
    pub kernel: usize,
    pub norm1: Norm,
    pub qkv: Linear,
    pub out: Linear,
    pub norm2: Norm,
    /// 深さ方向の畳み込みの重み。`[kernel][channels]` に並べ替えてある。
    pub depthwise: Vec<f32>,
    pub depthwise_bias: Vec<f32>,
    pub depthwise_d: Vec<f32>,
    pub expand: Linear,
    pub project: Linear,
}

#[derive(Default)]
pub struct LinearGrad {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub d: Vec<f32>,
}

#[derive(Default)]
pub struct NormGrad {
    pub dw: Vec<f32>,
    pub d: Vec<f32>,
}

/// 差分の勾配。
#[derive(Default)]
pub struct Grads {
    pub norm1: NormGrad,
    pub qkv: LinearGrad,
    pub out: LinearGrad,
    pub norm2: NormGrad,
    pub depthwise_d: Vec<f32>,
    pub expand: LinearGrad,
    pub project: LinearGrad,
}

impl Grads {
    fn parts(&mut self) -> [&mut Vec<f32>; 17] {
        let Grads { norm1, qkv, out, norm2, depthwise_d, expand, project } = self;
        [
            &mut norm1.dw,
            &mut norm1.d,
            &mut norm2.dw,
            &mut norm2.d,
            depthwise_d,
            &mut qkv.a,
            &mut qkv.b,
            &mut qkv.d,
            &mut out.a,
            &mut out.b,
            &mut out.d,
            &mut expand.a,
            &mut expand.b,
            &mut expand.d,
            &mut project.a,
            &mut project.b,
            &mut project.d,
        ]
    }

    /// 発話ごとの勾配を足し合わせる。
    pub fn merge(mut self, mut other: Grads) -> Grads {
        for (into, from) in self.parts().into_iter().zip(other.parts()) {
            if into.is_empty() {
                std::mem::swap(into, from);
            } else {
                into.iter_mut().zip(from.iter()).for_each(|(a, b)| *a += b);
            }
        }
        self
    }
}

fn column_sums(x: &[f32], width: usize) -> Vec<f32> {
    let mut sums = vec![0.0; width];
    for row in x.chunks_exact(width) {
        sums.iter_mut().zip(row).for_each(|(s, v)| *s += v);
    }
    sums
}

impl Linear {
    /// 出力 `[t, out]` と、逆伝播で使い回す `x Aᵀ`(`[t, rank]`)。
    fn forward(&self, x: &[f32], t: usize) -> (Vec<f32>, Vec<f32>) {
        let mut y = vec![0.0; t * self.out];
        for row in y.chunks_exact_mut(self.out) {
            row.iter_mut().zip(&self.bias).zip(&self.d).for_each(|((y, b), d)| *y = b + d);
        }
        mm(1.0, x, (t, self.inp), false, &self.w, (self.out, self.inp), true, 1.0, &mut y);
        let mut low = vec![0.0; t * self.rank];
        mm(1.0, x, (t, self.inp), false, &self.a, (self.rank, self.inp), true, 0.0, &mut low);
        mm(1.0, &low, (t, self.rank), false, &self.b, (self.out, self.rank), true, 1.0, &mut y);
        (y, low)
    }

    /// 入力側の勾配と、差分の勾配。土台の行列 `W` の勾配は作らない。
    fn backward(&self, dy: &[f32], x: &[f32], low: &[f32], t: usize) -> (Vec<f32>, LinearGrad) {
        let mut through = vec![0.0; t * self.rank]; // dy B
        mm(1.0, dy, (t, self.out), false, &self.b, (self.out, self.rank), false, 0.0, &mut through);
        let mut dx = vec![0.0; t * self.inp];
        mm(1.0, dy, (t, self.out), false, &self.w, (self.out, self.inp), false, 0.0, &mut dx);
        mm(1.0, &through, (t, self.rank), false, &self.a, (self.rank, self.inp), false, 1.0, &mut dx);
        let mut grad = LinearGrad {
            a: vec![0.0; self.rank * self.inp],
            b: vec![0.0; self.out * self.rank],
            d: column_sums(dy, self.out),
        };
        mm(1.0, &through, (t, self.rank), true, x, (t, self.inp), false, 0.0, &mut grad.a);
        mm(1.0, dy, (t, self.out), true, low, (t, self.rank), false, 0.0, &mut grad.b);
        (dx, grad)
    }
}

impl Norm {
    /// 出力と、正規化した値、行ごとの `1 / sqrt(分散 + eps)`。
    fn forward(&self, x: &[f32], c: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (mut y, mut unit, mut inverse) =
            (vec![0.0; x.len()], vec![0.0; x.len()], Vec::with_capacity(x.len() / c));
        for ((row, y), unit) in x.chunks_exact(c).zip(y.chunks_exact_mut(c)).zip(unit.chunks_exact_mut(c)) {
            let mean = row.iter().sum::<f32>() / c as f32;
            let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / c as f32;
            let inv = 1.0 / (variance + EPS).sqrt();
            for i in 0..c {
                unit[i] = (row[i] - mean) * inv;
                y[i] = unit[i] * (self.w[i] + self.dw[i]) + self.bias[i] + self.d[i];
            }
            inverse.push(inv);
        }
        (y, unit, inverse)
    }

    fn backward(&self, dy: &[f32], unit: &[f32], inverse: &[f32], c: usize) -> (Vec<f32>, NormGrad) {
        let mut dx = vec![0.0; dy.len()];
        let mut grad = NormGrad { dw: vec![0.0; c], d: vec![0.0; c] };
        let mut scaled = vec![0.0; c];
        for (((dy, unit), inv), dx) in
            dy.chunks_exact(c).zip(unit.chunks_exact(c)).zip(inverse).zip(dx.chunks_exact_mut(c))
        {
            let (mut mean, mut along) = (0.0, 0.0);
            for i in 0..c {
                grad.dw[i] += dy[i] * unit[i];
                grad.d[i] += dy[i];
                scaled[i] = dy[i] * (self.w[i] + self.dw[i]);
                mean += scaled[i];
                along += scaled[i] * unit[i];
            }
            let (mean, along) = (mean / c as f32, along / c as f32);
            for i in 0..c {
                dx[i] = inv * (scaled[i] - mean - unit[i] * along);
            }
        }
        (dx, grad)
    }
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn gelu_slope(x: f32) -> f32 {
    0.5 * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2)) + x * (-0.5 * x * x).exp() * 0.398_942_3
}

/// 回転の位置符号の表。`[t][width / 2]` の cos と sin。
fn rotary(t: usize, width: usize) -> (Vec<f32>, Vec<f32>) {
    let half = width / 2;
    let (mut cos, mut sin) = (Vec::with_capacity(t * half), Vec::with_capacity(t * half));
    for position in 0..t {
        for i in 0..half {
            let angle = position as f32 / 10000f32.powf(2.0 * i as f32 / width as f32);
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    (cos, sin)
}

impl Block {
    /// `x` は `[t, channels]`。出力と、出力側の勾配 `dy` に対する入力側の勾配、差分の勾配を返す。
    pub fn forward_backward(&self, x: &[f32], dy: &[f32]) -> (Vec<f32>, Vec<f32>, Grads) {
        let (c, heads) = (self.channels, self.heads);
        let (t, width) = (x.len() / c, c / heads);
        let scale = 1.0 / (width as f32).sqrt();

        // ---- 順伝播: 注意機構
        let (n1, unit1, inverse1) = self.norm1.forward(x, c);
        let (qkv, qkv_low) = self.qkv.forward(&n1, t);
        let (cos, sin) = rotary(t, width);
        // 頭ごとに [t, width] へ取り出す。q と k は回転させる。
        let take = |part: usize, head: usize, rotate: bool| {
            let mut m = vec![0.0; t * width];
            for (row, (source, (cos, sin))) in m.chunks_exact_mut(width).zip(
                qkv.chunks_exact(3 * c).zip(cos.chunks_exact(width / 2).zip(sin.chunks_exact(width / 2))),
            ) {
                let source = &source[part * c + head * width..][..width];
                if rotate {
                    for i in 0..width / 2 {
                        let (a, b) = (source[2 * i], source[2 * i + 1]);
                        row[2 * i] = a * cos[i] - b * sin[i];
                        row[2 * i + 1] = a * sin[i] + b * cos[i];
                    }
                } else {
                    row.copy_from_slice(source);
                }
            }
            m
        };
        let mut mixed = vec![0.0; t * c];
        let mut kept = Vec::with_capacity(heads);
        for head in 0..heads {
            let (q, k, v) = (take(0, head, true), take(1, head, true), take(2, head, false));
            let mut p = vec![0.0; t * t];
            mm(scale, &q, (t, width), false, &k, (t, width), true, 0.0, &mut p);
            for row in p.chunks_exact_mut(t) {
                let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for v in row.iter_mut() {
                    *v = (*v - top).exp();
                    sum += *v;
                }
                row.iter_mut().for_each(|v| *v /= sum);
            }
            let mut o = vec![0.0; t * width];
            mm(1.0, &p, (t, t), false, &v, (t, width), false, 0.0, &mut o);
            for (row, o) in mixed.chunks_exact_mut(c).zip(o.chunks_exact(width)) {
                row[head * width..][..width].copy_from_slice(o);
            }
            kept.push((q, k, v, p));
        }
        let (attended, out_low) = self.out.forward(&mixed, t);
        let x1: Vec<f32> = x.iter().zip(&attended).map(|(a, b)| a + b).collect();

        // ---- 順伝播: 畳み込みと全結合
        let (n2, unit2, inverse2) = self.norm2.forward(&x1, c);
        let pad = self.kernel / 2;
        let mut local = vec![0.0; t * c];
        for row in local.chunks_exact_mut(c) {
            row.iter_mut()
                .zip(&self.depthwise_bias)
                .zip(&self.depthwise_d)
                .for_each(|((y, b), d)| *y = b + d);
        }
        for (k, weight) in self.depthwise.chunks_exact(c).enumerate() {
            for i in (pad.saturating_sub(k))..t.min(t + pad - k) {
                let source = &n2[(i + k - pad) * c..][..c];
                local[i * c..][..c].iter_mut().zip(source).zip(weight).for_each(|((y, x), w)| *y += x * w);
            }
        }
        let (expanded, expand_low) = self.expand.forward(&local, t);
        let active: Vec<f32> = expanded.iter().map(|v| gelu(*v)).collect();
        let (projected, project_low) = self.project.forward(&active, t);
        let y: Vec<f32> = x1.iter().zip(&projected).map(|(a, b)| a + b).collect();

        // ---- 逆伝播: 全結合と畳み込み
        let mut grads = Grads::default();
        let (mut d, grad) = self.project.backward(dy, &active, &project_low, t);
        grads.project = grad;
        d.iter_mut().zip(&expanded).for_each(|(d, e)| *d *= gelu_slope(*e));
        let (d_local, grad) = self.expand.backward(&d, &local, &expand_low, t);
        grads.expand = grad;
        grads.depthwise_d = column_sums(&d_local, c);
        let mut d_n2 = vec![0.0; t * c];
        for (k, weight) in self.depthwise.chunks_exact(c).enumerate() {
            for i in (pad.saturating_sub(k))..t.min(t + pad - k) {
                let source = &d_local[i * c..][..c];
                d_n2[(i + k - pad) * c..][..c]
                    .iter_mut()
                    .zip(source)
                    .zip(weight)
                    .for_each(|((y, x), w)| *y += x * w);
            }
        }
        let (d_x1, grad) = self.norm2.backward(&d_n2, &unit2, &inverse2, c);
        grads.norm2 = grad;
        let d_x1: Vec<f32> = d_x1.iter().zip(dy).map(|(a, b)| a + b).collect();

        // ---- 逆伝播: 注意機構
        let (d_mixed, grad) = self.out.backward(&d_x1, &mixed, &out_low, t);
        grads.out = grad;
        let mut d_qkv = vec![0.0; t * 3 * c];
        let put = |d_qkv: &mut [f32], part: usize, head: usize, m: &[f32], rotate: bool| {
            for (row, (target, (cos, sin))) in m.chunks_exact(width).zip(
                d_qkv
                    .chunks_exact_mut(3 * c)
                    .zip(cos.chunks_exact(width / 2).zip(sin.chunks_exact(width / 2))),
            ) {
                let target = &mut target[part * c + head * width..][..width];
                if rotate {
                    for i in 0..width / 2 {
                        let (a, b) = (row[2 * i], row[2 * i + 1]);
                        target[2 * i] = a * cos[i] + b * sin[i];
                        target[2 * i + 1] = b * cos[i] - a * sin[i];
                    }
                } else {
                    target.copy_from_slice(row);
                }
            }
        };
        for (head, (q, k, v, p)) in kept.iter().enumerate() {
            let mut d_o = vec![0.0; t * width];
            for (row, d) in d_mixed.chunks_exact(c).zip(d_o.chunks_exact_mut(width)) {
                d.copy_from_slice(&row[head * width..][..width]);
            }
            let mut d_v = vec![0.0; t * width];
            mm(1.0, p, (t, t), true, &d_o, (t, width), false, 0.0, &mut d_v);
            let mut d_p = vec![0.0; t * t];
            mm(1.0, &d_o, (t, width), false, v, (t, width), true, 0.0, &mut d_p);
            // softmax を戻す: p ⊙ (dp − Σ dp ⊙ p)。
            for (d, p) in d_p.chunks_exact_mut(t).zip(p.chunks_exact(t)) {
                let dot: f32 = d.iter().zip(p).map(|(a, b)| a * b).sum();
                d.iter_mut().zip(p).for_each(|(d, p)| *d = p * (*d - dot));
            }
            let (mut d_q, mut d_k) = (vec![0.0; t * width], vec![0.0; t * width]);
            mm(scale, &d_p, (t, t), false, k, (t, width), false, 0.0, &mut d_q);
            mm(scale, &d_p, (t, t), true, q, (t, width), false, 0.0, &mut d_k);
            put(&mut d_qkv, 0, head, &d_q, true);
            put(&mut d_qkv, 1, head, &d_k, true);
            put(&mut d_qkv, 2, head, &d_v, false);
        }
        let (d_n1, grad) = self.qkv.backward(&d_qkv, &n1, &qkv_low, t);
        grads.qkv = grad;
        let (d_x, grad) = self.norm1.backward(&d_n1, &unit1, &inverse1, c);
        grads.norm1 = grad;
        let d_x = d_x.iter().zip(&d_x1).map(|(a, b)| a + b).collect();
        (y, d_x, grads)
    }

    /// 発話の束(`(入力, 出力側の勾配)` の組)を並列に計算し、差分の勾配を足し合わせる。
    pub fn step(&self, batch: &[(Vec<f32>, Vec<f32>)]) -> (Vec<Vec<f32>>, Grads) {
        let results: Vec<_> = batch.par_iter().map(|(x, dy)| self.forward_backward(x, dy)).collect();
        let mut inputs = Vec::with_capacity(results.len());
        let mut total = Grads::default();
        for (_, d_x, grads) in results {
            inputs.push(d_x);
            total = total.merge(grads);
        }
        (inputs, total)
    }

    fn build(
        c: usize,
        heads: usize,
        feedforward: usize,
        kernel: usize,
        rank: usize,
        mut get: impl FnMut(&str, usize) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        let mut linear = |name: &str, out: usize, inp: usize| -> Result<Linear> {
            Ok(Linear {
                out,
                inp,
                rank,
                w: get(&format!("{name}.w"), out * inp)?,
                bias: get(&format!("{name}.bias"), out)?,
                a: get(&format!("{name}.a"), rank * inp)?,
                b: get(&format!("{name}.b"), out * rank)?,
                d: get(&format!("{name}.d"), out)?,
            })
        };
        let (qkv, out, expand, project) = (
            linear("qkv", 3 * c, c)?,
            linear("out", c, c)?,
            linear("expand", feedforward, c)?,
            linear("project", c, feedforward)?,
        );
        let mut norm = |name: &str| -> Result<Norm> {
            Ok(Norm {
                w: get(&format!("{name}.w"), c)?,
                bias: get(&format!("{name}.bias"), c)?,
                dw: get(&format!("{name}.dw"), c)?,
                d: get(&format!("{name}.d"), c)?,
            })
        };
        let (norm1, norm2) = (norm("norm1")?, norm("norm2")?);
        let by_channel = get("depthwise.w", c * kernel)?; // [channels][kernel]
        let depthwise = (0..kernel * c).map(|i| by_channel[(i % c) * kernel + i / c]).collect();
        Ok(Self {
            channels: c,
            heads,
            kernel,
            norm1,
            qkv,
            out,
            norm2,
            depthwise,
            depthwise_bias: get("depthwise.bias", c)?,
            depthwise_d: get("depthwise.d", c)?,
            expand,
            project,
        })
    }

    /// `py/ref.py block-fixture` の重み(chibi-tts の大きさ: 192チャンネル、頭4つ、全結合640、カーネル7)。
    pub fn from_fixture(f: &Fixture) -> Result<Self> {
        let rank = f.get("qkv.a")?.shape[0];
        Self::build(192, 4, 640, 7, rank, |name, _| f.data(name))
    }

    /// 計測用の乱数の重み。
    pub fn random(seed: u64, rank: usize) -> Self {
        let mut rng = Rng(seed | 1);
        Self::build(192, 4, 640, 7, rank, |name, len| {
            Ok(match name {
                "norm1.w" | "norm2.w" => vec![1.0; len],
                _ => rng.vec(len, 0.05),
            })
        })
        .expect("乱数の重みは失敗しない")
    }
}
