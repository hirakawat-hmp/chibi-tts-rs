//! 変換ブロック1個(注意機構、深さ方向の畳み込み、全結合2層)と LoRA の、順伝播と逆伝播。CPU 版。
//!
//! 土台の重みは固定で、勾配を求めるのは差分だけ: 全結合4つの `W + BA` の `A` と `B`、bias と正規化の加算の差分。
//! 発話は1本ずつ自分の長さで計算するので、長さをそろえるための詰め物が要らない。定義は chibi-tts の `model.py`、
//! 差分の入れ方は LoRA の試作の `common.py`。dropout は入れていない。

use std::sync::Mutex;

use anyhow::Result;
use rayon::prelude::*;

use crate::Rng;
use crate::dense::{
    COLUMNS, Left, Packed, Plus, Right, depthwise, gelu, mul, norm, norm_back, softmax, softmax_back,
};
use crate::fixture::Fixture;
use crate::mm::mm;
use crate::simd::{Buf, Simd};

const EPS: f32 = 1e-5;

/// まとめて最後の段階まで計算する行の数。途中の結果がキャッシュに残っているうちに次の段階へ渡す。
/// 行列積がまとめて計算する行の数(14 と 6)の倍数にすると、端数が出ない。
const BAND: usize = 84;

/// 帯ごとに足し込む行列積で、最初の帯は前の値を捨て、次からは足す。
fn onto(at: usize) -> Plus<'static> {
    if at == 0 { Plus::Nothing } else { Plus::Old }
}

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
    /// 使う命令。
    pub simd: Simd,
    /// 使い終わった作業用の場所。次の発話で使い回す。
    spare: Mutex<Vec<Work>>,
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

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// 全結合の層の、1ステップのあいだ変わらないもの。差分を足し終えた重みを、行列積が読む順に並べておく。
///
/// 土台は固定でも `A` と `B` は毎ステップ変わるので、ステップごとに作り直す。フレームごとに `B A` を別に掛けるより安い。
struct Ready {
    /// `W + BA`。順伝播用 `[inp][out]` と、逆伝播用 `[out][inp]`。
    forward: Packed,
    backward: Packed,
    /// `A` と `B`。`[inp][rank]` と `[out][rank]`。
    a: Packed,
    b: Packed,
    /// `bias + d`。
    shift: Vec<f32>,
}

impl Linear {
    fn prepare(&self, simd: Simd) -> Ready {
        let (out, inp, rank) = (self.out, self.inp, self.rank);
        assert!(rank < COLUMNS, "rank は {} までです", COLUMNS - 1);
        let mut w = self.w.clone();
        mm(1.0, &self.b, (out, rank), false, &self.a, (rank, inp), false, 1.0, &mut w);
        let mut ready = Ready {
            forward: Packed::default(),
            backward: Packed::default(),
            a: Packed::default(),
            b: Packed::default(),
            shift: add(&self.bias, &self.d),
        };
        ready.forward.fill(&w, (inp, out), simd.lanes(), |i, o| o * inp + i);
        ready.backward.fill(&w, (out, inp), simd.lanes(), |o, i| o * inp + i);
        ready.a.fill(&self.a, (inp, rank), COLUMNS, |i, r| r * inp + i);
        ready.b.fill(&self.b, (out, rank), COLUMNS, |o, r| o * rank + r);
        ready
    }

    /// `t` 行ぶんの出力 `[t, out]` を求める。
    fn forward(&self, simd: Simd, ready: &Ready, x: &[f32], t: usize, y: &mut [f32]) {
        let size = (t, self.inp, self.out);
        mul(simd, rows(x, self.inp), ready.forward.right(), Plus::Row(&ready.shift), y, size);
    }

    /// `t` 行ぶんの、入力側の勾配を `dx` に書き、差分の勾配を `sums` に足し込む(`plus` が `Nothing` なら上書き)。
    /// 土台の行列 `W` の勾配は作らない。
    #[allow(clippy::too_many_arguments)]
    fn backward(
        &self,
        simd: Simd,
        ready: &Ready,
        dy: &[f32],
        x: &[f32],
        t: usize,
        dx: &mut [f32],
        sums: &mut Sums,
        plus: Plus,
    ) {
        let (out, inp, rank) = (self.out, self.inp, self.rank);
        let Sums { low, through, a, b } = sums;
        mul(simd, rows(dy, out), ready.backward.right(), Plus::Nothing, dx, (t, out, inp));
        low.reshape(t * COLUMNS);
        through.reshape(t * COLUMNS);
        a.reshape(rank * inp);
        b.reshape((rank + 1) * out);
        mul(simd, rows(x, inp), ready.a.right(), Plus::Nothing, low, (t, inp, COLUMNS));
        mul(simd, rows(dy, out), ready.b.right(), Plus::Nothing, through, (t, out, COLUMNS));
        // `dy` の列ごとの和(`d` の勾配)も、1 だけの列を足して一緒に求める。
        low.iter_mut().skip(rank).step_by(COLUMNS).for_each(|v| *v = 1.0);
        mul(simd, columns(through, COLUMNS), plain(x, inp), plus, a, (rank, t, inp));
        mul(simd, columns(low, COLUMNS), plain(dy, out), plus, b, (rank + 1, t, out));
    }

    /// 全部の行を足し終えた `sums` から、差分の勾配を取り出す。
    fn grad(&self, sums: &Sums) -> LinearGrad {
        let (out, rank) = (self.out, self.rank);
        let b = (0..out * rank).map(|i| sums.b[(i % rank) * out + i / rank]).collect();
        LinearGrad { a: sums.a.to_vec(), b, d: sums.b[rank * out..].to_vec() }
    }
}

/// 全結合の層の差分の勾配を、行の帯ごとに足し込む場所。
#[derive(Default)]
struct Sums {
    low: Buf,
    through: Buf,
    /// `A` の勾配 `[rank][inp]`。
    a: Buf,
    /// `B` の勾配を転置した `[rank][out]` と、最後の1行に `d` の勾配。
    b: Buf,
}

/// `[行][width]` をそのまま左側に使う。
fn rows(x: &[f32], width: usize) -> Left<'_> {
    Left { x, row: width, step: 1 }
}

/// `[行][width]` を転置して左側に使う。
fn columns(x: &[f32], width: usize) -> Left<'_> {
    Left { x, row: 1, step: width }
}

/// `[行][width]` をそのまま右側に使う。
fn plain(w: &[f32], width: usize) -> Right<'_> {
    Right { w, step: width, panel: 1 }
}

/// 1ステップのあいだ変わらないもの。
struct Prepared {
    qkv: Ready,
    out: Ready,
    expand: Ready,
    project: Ready,
    /// 正規化の (倍率、加算)。
    norm1: (Vec<f32>, Vec<f32>),
    norm2: (Vec<f32>, Vec<f32>),
    depthwise_shift: Vec<f32>,
    /// 逆伝播用に、前後を逆にした重み。
    depthwise_back: Vec<f32>,
    /// 回転の位置符号の表。`[t][width / 2]` の cos と sin。
    cos: Vec<f32>,
    sin: Vec<f32>,
}

/// 注意機構の頭1つぶん。どれも `[t][width]` で、`p` だけ `[t][t を切り上げた数]`。
#[derive(Default)]
struct Head {
    q: Buf,
    k: Buf,
    v: Buf,
    p: Buf,
    o: Buf,
}

/// 発話1本を計算するときの、作業用の場所。
#[derive(Default)]
struct Work {
    heads: Vec<Head>,
    packed: Packed,
    n1: Buf,
    unit1: Buf,
    inverse1: Vec<f32>,
    qkv: Buf,
    mixed: Buf,
    attended: Buf,
    /// 前後に `kernel / 2` 行の 0 が付く。
    n2: Buf,
    unit2: Buf,
    inverse2: Vec<f32>,
    local: Buf,
    /// 順伝播のあとは GELU の傾きが入る。
    expanded: Buf,
    active: Buf,
    projected: Buf,
    d_expanded: Buf,
    /// 前後に `kernel / 2` 行の 0 が付く。
    d_local: Buf,
    d: Buf,
    d_qkv: Buf,
    d_o: Buf,
    d_p: Buf,
    d_q: Buf,
    d_k: Buf,
    d_v: Buf,
    sums: [Sums; 2],
}

/// 隣り合う2つずつを回転させ、`scale` を掛ける。
fn rotate(from: &[f32], to: &mut [f32], (cos, sin): (&[f32], &[f32]), sign: f32, scale: f32) {
    for (((from, to), cos), sin) in from.chunks_exact(2).zip(to.chunks_exact_mut(2)).zip(cos).zip(sin) {
        let sin = sign * sin;
        to[0] = scale * (from[0] * cos - from[1] * sin);
        to[1] = scale * (from[0] * sin + from[1] * cos);
    }
}

impl Block {
    fn prepare(&self, t: usize) -> Prepared {
        let half = self.channels / self.heads / 2;
        let speeds: Vec<f32> = (0..half).map(|i| 10000f32.powf(i as f32 / half as f32)).collect();
        let angles = (0..t).flat_map(|p| speeds.iter().map(move |s| p as f32 / s));
        let (sin, cos) = angles.map(f32::sin_cos).unzip();
        // 層どうしは独立で、並べ替えの量は行列の大きさで決まる。
        let layer = |l: &Linear| l.prepare(self.simd);
        let ((qkv, out), (expand, project)) = rayon::join(
            || rayon::join(|| layer(&self.qkv), || layer(&self.out)),
            || rayon::join(|| layer(&self.expand), || layer(&self.project)),
        );
        let sums = |n: &Norm| (add(&n.w, &n.dw), add(&n.bias, &n.d));
        Prepared {
            qkv,
            out,
            expand,
            project,
            norm1: sums(&self.norm1),
            norm2: sums(&self.norm2),
            depthwise_shift: add(&self.depthwise_bias, &self.depthwise_d),
            depthwise_back: self.depthwise.rchunks_exact(self.channels).flatten().copied().collect(),
            cos,
            sin,
        }
    }

    /// `x` は `[t, channels]`。出力と、出力側の勾配 `dy` に対する入力側の勾配、差分の勾配を返す。
    pub fn forward_backward(&self, x: &[f32], dy: &[f32]) -> (Vec<f32>, Vec<f32>, Grads) {
        self.pass(&self.prepare(x.len() / self.channels), x, dy)
    }

    fn pass(&self, ready: &Prepared, x: &[f32], dy: &[f32]) -> (Vec<f32>, Vec<f32>, Grads) {
        let mut work = self.spare.lock().unwrap().pop().unwrap_or_default();
        let w = &mut work;
        let (simd, c) = (self.simd, self.channels);
        let t = x.len() / c;
        let pad = self.kernel / 2 * c;

        // ---- 順伝播: 注意機構
        w.n1.reshape(t * c);
        w.unit1.reshape(t * c);
        let (gain1, shift1) = &ready.norm1;
        norm(simd, x, (gain1, shift1), EPS, &mut w.n1, &mut w.unit1, &mut w.inverse1);
        w.qkv.reshape(3 * t * c);
        self.qkv.forward(simd, &ready.qkv, &w.n1, t, &mut w.qkv);
        self.attention(ready, w, t);
        w.attended.reshape(t * c);
        self.out.forward(simd, &ready.out, &w.mixed, t, &mut w.attended);
        let x1 = add(x, &w.attended);

        // ---- 順伝播: 畳み込みと全結合
        w.n2.reshape(t * c + 2 * pad);
        w.unit2.reshape(t * c);
        w.n2[..pad].fill(0.0);
        w.n2[pad + t * c..].fill(0.0);
        let (gain2, shift2) = &ready.norm2;
        norm(simd, &x1, (gain2, shift2), EPS, &mut w.n2[pad..][..t * c], &mut w.unit2, &mut w.inverse2);
        w.local.reshape(t * c);
        depthwise(simd, &w.n2, &self.depthwise, &ready.depthwise_shift, &mut w.local);
        let wide = self.expand.out;
        for m in [&mut w.expanded, &mut w.active] {
            m.reshape(t * wide);
        }
        w.projected.reshape(t * c);
        for at in (0..t).step_by(BAND) {
            let n = BAND.min(t - at);
            let slope = &mut w.expanded[at * wide..][..n * wide];
            let active = &mut w.active[at * wide..][..n * wide];
            self.expand.forward(simd, &ready.expand, &w.local[at * c..], n, slope);
            gelu(simd, slope, active);
            self.project.forward(simd, &ready.project, active, n, &mut w.projected[at * c..]);
        }
        let y = add(&x1, &w.projected);

        // ---- 逆伝播: 全結合と畳み込み
        let mut grads = Grads::default();
        w.d.reshape(t * c);
        w.d_expanded.reshape(BAND.min(t) * wide);
        let [first, second] = &mut w.sums;
        for at in (0..t).step_by(BAND) {
            let n = BAND.min(t - at);
            let (d, active) = (&mut w.d_expanded[..n * wide], &w.active[at * wide..]);
            self.project.backward(simd, &ready.project, &dy[at * c..], active, n, d, first, onto(at));
            d.iter_mut().zip(&w.expanded[at * wide..]).for_each(|(d, slope)| *d *= slope);
            let (x, dx) = (&w.local[at * c..], &mut w.d[at * c..]);
            self.expand.backward(simd, &ready.expand, d, x, n, dx, second, onto(at));
        }
        grads.project = self.project.grad(first);
        grads.expand = self.expand.grad(second);
        w.d_local.reshape(t * c + 2 * pad);
        w.d_local[..pad].fill(0.0);
        w.d_local[pad + t * c..].fill(0.0);
        w.d_local[pad..][..t * c].copy_from_slice(&w.d);
        grads.depthwise_d = vec![0.0; c];
        for row in w.d.chunks_exact(c) {
            grads.depthwise_d.iter_mut().zip(row).for_each(|(s, v)| *s += v);
        }
        depthwise(simd, &w.d_local, &ready.depthwise_back, &vec![0.0; c], &mut w.d);
        grads.norm2 = NormGrad { dw: vec![0.0; c], d: vec![0.0; c] };
        let into = (&mut grads.norm2.dw[..], &mut grads.norm2.d[..]);
        norm_back(simd, &mut w.d, gain2, &w.unit2, &w.inverse2, into);
        let d_x1 = add(&w.d, dy);

        // ---- 逆伝播: 注意機構
        for at in (0..t).step_by(BAND) {
            let (n, dx) = (BAND.min(t - at), &mut w.d[at * c..]);
            let (d, x) = (&d_x1[at * c..], &w.mixed[at * c..]);
            self.out.backward(simd, &ready.out, d, x, n, dx, &mut w.sums[0], onto(at));
        }
        grads.out = self.out.grad(&w.sums[0]);
        self.attention_back(ready, w, t);
        for at in (0..t).step_by(BAND) {
            let (n, dx) = (BAND.min(t - at), &mut w.d[at * c..]);
            let (d, x) = (&w.d_qkv[at * 3 * c..], &w.n1[at * c..]);
            self.qkv.backward(simd, &ready.qkv, d, x, n, dx, &mut w.sums[0], onto(at));
        }
        grads.qkv = self.qkv.grad(&w.sums[0]);
        grads.norm1 = NormGrad { dw: vec![0.0; c], d: vec![0.0; c] };
        let into = (&mut grads.norm1.dw[..], &mut grads.norm1.d[..]);
        norm_back(simd, &mut w.d, gain1, &w.unit1, &w.inverse1, into);
        let d_x = add(&w.d, &d_x1);
        self.spare.lock().unwrap().push(work);
        (y, d_x, grads)
    }

    /// `w.qkv` から `w.mixed` を求める。頭ごとの値は、逆伝播のために `w.heads` に残す。
    fn attention(&self, ready: &Prepared, w: &mut Work, t: usize) {
        let (simd, c) = (self.simd, self.channels);
        let width = c / self.heads;
        let wide = t.next_multiple_of(simd.lanes());
        let scale = 1.0 / (width as f32).sqrt();
        w.mixed.reshape(t * c);
        w.heads.resize_with(self.heads, Head::default);
        for (h, head) in w.heads.iter_mut().enumerate() {
            for m in [&mut head.q, &mut head.k, &mut head.v, &mut head.o] {
                m.reshape(t * width);
            }
            head.p.reshape(t * wide);
            for (r, row) in w.qkv.chunks_exact(3 * c).enumerate() {
                let to = r * width..(r + 1) * width;
                let half = r * width / 2..(r + 1) * width / 2;
                let table = (&ready.cos[half.clone()], &ready.sin[half]);
                let part = |i: usize| &row[i * c + h * width..][..width];
                rotate(part(0), &mut head.q[to.clone()], table, 1.0, scale);
                rotate(part(1), &mut head.k[to.clone()], table, 1.0, 1.0);
                head.v[to].copy_from_slice(part(2));
            }
            w.packed.fill(&head.k, (width, t), simd.lanes(), |i, r| r * width + i);
            for at in (0..t).step_by(BAND) {
                let n = BAND.min(t - at);
                let (q, o) = (rows(&head.q[at * width..], width), &mut head.o[at * width..]);
                let p = &mut head.p[at * wide..][..n * wide];
                mul(simd, q, w.packed.right(), Plus::Nothing, p, (n, width, wide));
                softmax(simd, p, wide, t);
                mul(simd, rows(p, wide), plain(&head.v, width), Plus::Nothing, o, (n, t, width));
            }
            for (row, o) in w.mixed.chunks_exact_mut(c).zip(head.o.chunks_exact(width)) {
                row[h * width..][..width].copy_from_slice(o);
            }
        }
    }

    /// `w.d`(`mixed` の勾配)から `w.d_qkv` を求める。
    fn attention_back(&self, ready: &Prepared, w: &mut Work, t: usize) {
        let (simd, c) = (self.simd, self.channels);
        let width = c / self.heads;
        let wide = t.next_multiple_of(simd.lanes());
        let scale = 1.0 / (width as f32).sqrt();
        w.d_qkv.reshape(t * 3 * c);
        for m in [&mut w.d_o, &mut w.d_q, &mut w.d_k, &mut w.d_v] {
            m.reshape(t * width);
        }
        w.d_p.reshape(BAND.min(t) * wide);
        for (h, head) in w.heads.iter().enumerate() {
            for (row, d) in w.d.chunks_exact(c).zip(w.d_o.chunks_exact_mut(width)) {
                d.copy_from_slice(&row[h * width..][..width]);
            }
            // Σ dp ⊙ p は、o = p v なので、行ごとの d_o と o の内積に等しい。
            let dot = |(d, o): (&[f32], &[f32])| d.iter().zip(o).map(|(d, o)| d * o).sum::<f32>();
            let dots: Vec<f32> = w.d_o.chunks_exact(width).zip(head.o.chunks_exact(width)).map(dot).collect();
            w.packed.fill(&head.v, (width, t), simd.lanes(), |i, r| r * width + i);
            for at in (0..t).step_by(BAND) {
                let n = BAND.min(t - at);
                // q には、順伝播で scale を掛けてある。
                let (p, q) = (&head.p[at * wide..][..n * wide], &head.q[at * width..]);
                let (d_o, d_q) = (&w.d_o[at * width..], &mut w.d_q[at * width..]);
                let d_p = &mut w.d_p[..n * wide];
                mul(simd, rows(d_o, width), w.packed.right(), Plus::Nothing, d_p, (n, width, wide));
                softmax_back(simd, d_p, p, wide, &dots[at..at + n]);
                mul(simd, rows(d_p, wide), plain(&head.k, width), Plus::Nothing, d_q, (n, t, width));
                mul(simd, columns(p, wide), plain(d_o, width), onto(at), &mut w.d_v, (t, n, width));
                mul(simd, columns(d_p, wide), plain(q, width), onto(at), &mut w.d_k, (t, n, width));
            }
            for (r, row) in w.d_qkv.chunks_exact_mut(3 * c).enumerate() {
                let from = r * width..(r + 1) * width;
                let half = r * width / 2..(r + 1) * width / 2;
                let table = (&ready.cos[half.clone()], &ready.sin[half]);
                let at = |i: usize| i * c + h * width..i * c + (h + 1) * width;
                rotate(&w.d_q[from.clone()], &mut row[at(0)], table, -1.0, scale);
                rotate(&w.d_k[from.clone()], &mut row[at(1)], table, -1.0, 1.0);
                row[at(2)].copy_from_slice(&w.d_v[from]);
            }
        }
    }

    /// 発話の束(`(入力, 出力側の勾配)` の組)を並列に計算し、差分の勾配を足し合わせる。
    pub fn step(&self, batch: &[(Vec<f32>, Vec<f32>)]) -> (Vec<Vec<f32>>, Grads) {
        let ready = self.prepare(batch.iter().map(|(x, _)| x.len() / self.channels).max().unwrap_or(0));
        let results: Vec<_> = batch.par_iter().map(|(x, dy)| self.pass(&ready, x, dy)).collect();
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
            simd: Simd::best(),
            spare: Mutex::default(),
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
