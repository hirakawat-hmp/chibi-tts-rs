//! 2次元の畳み込み(CPU)、並べ直しなし。
//!
//! データはチャンネルを最後に置き、左右に `PAD` 画素の 0 を付けて持つ([`Plane`])。順伝播と、入力への逆伝播は、
//! どちらも「出力の1画素 = 入力の画素 × タップごとの重み、の和」の形に書ける(逆伝播は、出力側と入力側の役を
//! 入れ替え、歩幅の余りごとにタップを分ける)。そこで1つの [`Op`] で両方を計算する。途中結果は、全タップぶんを
//! 足し終わるまでレジスタに置いたままにできる。
//!
//! AVX-512、AVX2、NEON で同じコードを使い、違うのはレジスタの幅と、まとめる画素とチャンネルの数だけ。

use crate::conv::Conv;

/// 左右に付ける 0 の画素の数。
pub const PAD: usize = 4;

/// 高さ `h`、幅 `w` の画面の、余白つきの並び `[h][PAD + w + PAD][c]`。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

impl Plane {
    /// 1行の長さ(f32 の数)。
    pub fn row(&self) -> usize {
        (self.w + 2 * PAD) * self.c
    }

    pub fn len(&self) -> usize {
        self.h * self.row()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 行 `y` の、余白を除いた範囲。
    pub fn inner(&self, y: usize) -> std::ops::Range<usize> {
        let at = y * self.row() + PAD * self.c;
        at..at + self.w * self.c
    }
}

/// 使う命令。[`Simd::best`] で、この CPU で一番速いものを選ぶ。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Simd {
    Avx512,
    Avx2,
    Neon,
    Scalar,
}

impl Simd {
    pub fn best() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                return Self::Avx512;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return Self::Avx2;
            }
        }
        if cfg!(target_arch = "aarch64") { Self::Neon } else { Self::Scalar }
    }

    /// この CPU で使えるか。
    pub fn available(self) -> bool {
        match Self::best() {
            Self::Avx512 => self != Self::Neon,
            best => self == best || self == Self::Scalar,
        }
    }

    /// まとめて計算するチャンネルの数。
    fn lanes(self) -> usize {
        if self == Self::Avx512 { 32 } else { 16 }
    }
}

/// SIMD のレジスタ1本ぶんの f32。
trait Lane: Copy {
    /// # Safety
    /// `p` から1本ぶんが読めること。この命令のある CPU で呼ぶこと。
    unsafe fn load(p: *const f32) -> Self;
    /// # Safety
    /// `p` に1本ぶんが書けること。この命令のある CPU で呼ぶこと。
    unsafe fn store(self, p: *mut f32);
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    unsafe fn splat(v: f32) -> Self;
    /// `self + a * b`。
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    unsafe fn add_mul(self, a: Self, b: Self) -> Self;
    /// 全部の要素の和。
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    unsafe fn sum(self) -> f32;
    /// 1本に入る数。
    const WIDTH: usize;
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    impl super::Lane for __m512 {
        const WIDTH: usize = 16;
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { _mm512_loadu_ps(p) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            unsafe { _mm512_storeu_ps(p, self) }
        }
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            unsafe { _mm512_set1_ps(v) }
        }
        #[inline(always)]
        unsafe fn add_mul(self, a: Self, b: Self) -> Self {
            unsafe { _mm512_fmadd_ps(a, b, self) }
        }
        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            unsafe { _mm512_reduce_add_ps(self) }
        }
    }

    impl super::Lane for __m256 {
        const WIDTH: usize = 8;
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { _mm256_loadu_ps(p) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            unsafe { _mm256_storeu_ps(p, self) }
        }
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            unsafe { _mm256_set1_ps(v) }
        }
        #[inline(always)]
        unsafe fn add_mul(self, a: Self, b: Self) -> Self {
            unsafe { _mm256_fmadd_ps(a, b, self) }
        }
        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            let v: [f32; 8] = unsafe { std::mem::transmute(self) };
            v.iter().sum()
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    impl super::Lane for float32x4_t {
        const WIDTH: usize = 4;
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            unsafe { vld1q_f32(p) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            unsafe { vst1q_f32(p, self) }
        }
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            unsafe { vdupq_n_f32(v) }
        }
        #[inline(always)]
        unsafe fn add_mul(self, a: Self, b: Self) -> Self {
            unsafe { vfmaq_f32(self, a, b) }
        }
        #[inline(always)]
        unsafe fn sum(self) -> f32 {
            unsafe { vaddvq_f32(self) }
        }
    }
}

/// SIMD のない CPU 用。
impl Lane for f32 {
    const WIDTH: usize = 1;
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        unsafe { *p }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { *p = self }
    }
    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        v
    }
    #[inline(always)]
    unsafe fn add_mul(self, a: Self, b: Self) -> Self {
        self + a * b
    }
    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        self
    }
}

/// 入力側のタップ1つ。重みの番号と、最初の画素が読む位置。
type Tap = (usize, usize);

/// `P` 画素 × `N` 本ぶんのチャンネルを、全タップにわたって足し込む。
///
/// # Safety
/// `V` の命令のある CPU で呼ぶこと。`w` から `タップの番号 × n × lanes` の先に `n × lanes` 個、`x` から
/// `読む位置 + p × step` の先に `n` 個、`y` から `p × jump` の先に `lanes` 個があること(`lanes = N × V::WIDTH`)。
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tile<V: Lane, const P: usize, const N: usize>(
    w: *const f32,
    n: usize,
    taps: &[Tap],
    x: *const f32,
    step: usize,
    bias: &[V; N],
    y: *mut f32,
    jump: usize,
) {
    let lanes = N * V::WIDTH;
    let mut acc = [*bias; P];
    // SAFETY: 範囲は呼び出し側の約束どおり。
    unsafe {
        for &(tap, from) in taps {
            let mut w = w.add(tap * n * lanes);
            let mut x = x.add(from);
            for _ in 0..n {
                let wk: [V; N] = std::array::from_fn(|r| V::load(w.add(r * V::WIDTH)));
                for (p, a) in acc.iter_mut().enumerate() {
                    let v = V::splat(*x.add(p * step));
                    for r in 0..N {
                        a[r] = a[r].add_mul(wk[r], v);
                    }
                }
                w = w.add(lanes);
                x = x.add(1);
            }
        }
        for (p, a) in acc.iter().enumerate() {
            for (r, v) in a.iter().enumerate() {
                v.store(y.add(p * jump + r * V::WIDTH));
            }
        }
    }
}

/// 出力が1チャンネルのとき。`P` 画素ぶんの内積。
///
/// # Safety
/// [`tile`] と同じ(`lanes` は 1、`n` は `V::WIDTH` の倍数)。
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dots<V: Lane, const P: usize>(
    w: *const f32,
    n: usize,
    taps: &[Tap],
    x: *const f32,
    step: usize,
    bias: f32,
    y: *mut f32,
    jump: usize,
) {
    // SAFETY: 範囲は呼び出し側の約束どおり。
    unsafe {
        let mut acc = [V::splat(0.0); P];
        for &(tap, from) in taps {
            for k in (0..n).step_by(V::WIDTH) {
                let wk = V::load(w.add(tap * n + k));
                for (p, a) in acc.iter_mut().enumerate() {
                    *a = a.add_mul(wk, V::load(x.add(from + p * step + k)));
                }
            }
        }
        for (p, a) in acc.iter().enumerate() {
            *y.add(p * jump) = bias + a.sum();
        }
    }
}

/// 出力の画素の並び。歩幅のある逆伝播では、歩幅の余りごとに1つ。
struct Phase {
    /// 最初の画素。
    first: usize,
    /// 横のタップの番号と、最初の画素が読む入力の画素(余白を含めて数える)。
    taps: Vec<Tap>,
}

/// 順伝播か逆伝播の、片方。
struct Op {
    /// 入力と出力のチャンネル。
    ni: usize,
    no: usize,
    /// 縦と横のタップの数。
    kernel: (usize, usize),
    /// まとめて求める出力のチャンネルの数。出力が1チャンネルなら 1。
    lanes: usize,
    /// `[no / lanes][縦のタップ][横のタップ][ni][lanes]`。
    w: Vec<f32>,
    /// 出力に足す値。`[no]`。
    bias: Vec<f32>,
    phases: Vec<Phase>,
    /// 同じ `Phase` の中で次の画素へ進むとき、入力と出力が進む画素の数。
    step: usize,
    jump: usize,
}

impl Op {
    /// 出力の行 `oy` の、`block` 番目のチャンネルのかたまりを求める。`rows` は、縦のタップの番号と入力の行。
    ///
    /// # Safety
    /// `V` の命令のある CPU で呼ぶこと。
    #[inline(always)]
    unsafe fn row<V: Lane, const N: usize>(
        &self,
        block: usize,
        rows: &[Tap],
        (x, xs): (&[f32], Plane),
        (y, ys): (&mut [f32], Plane),
        oy: usize,
        taps: &mut Vec<Tap>,
    ) {
        let (ni, no, lanes) = (self.ni, self.no, self.lanes);
        assert!(x.len() == xs.len() && y.len() == ys.len() && xs.c == ni && ys.c == no && oy < ys.h);
        assert!(rows.iter().all(|&(ky, iy)| ky < self.kernel.0 && iy < xs.h));
        let size = self.kernel.0 * self.kernel.1 * ni * lanes;
        let w = self.w[block * size..][..size].as_ptr();
        for phase in self.phases.iter().filter(|p| p.first < ys.w) {
            let count = (ys.w - phase.first).div_ceil(self.jump);
            taps.clear();
            for &(ky, iy) in rows {
                for &(kx, ix) in &phase.taps {
                    assert!(ix + (count - 1) * self.step < xs.w + 2 * PAD, "余白が足りません");
                    taps.push((ky * self.kernel.1 + kx, iy * xs.row() + ix * ni));
                }
            }
            let (step, jump) = (self.step * ni, self.jump * no);
            // SAFETY: 重みの番号はタップの数未満、読む画素は行の余白の中、書く画素は行の余白を除いた範囲に
            // あることを、上で確かめた。
            unsafe {
                let (x, y) = (x.as_ptr(), y.as_mut_ptr());
                let y = y.add(ys.inner(oy).start + phase.first * no + block * lanes);
                let mut at = 0;
                if no == 1 {
                    while at + 8 <= count {
                        dots::<V, 8>(
                            w,
                            ni,
                            taps,
                            x.add(at * step),
                            step,
                            self.bias[0],
                            y.add(at * jump),
                            jump,
                        );
                        at += 8;
                    }
                    while at < count {
                        dots::<V, 1>(
                            w,
                            ni,
                            taps,
                            x.add(at * step),
                            step,
                            self.bias[0],
                            y.add(at * jump),
                            jump,
                        );
                        at += 1;
                    }
                    continue;
                }
                let bias = self.bias[block * lanes..][..lanes].as_ptr();
                let bias: [V; N] = std::array::from_fn(|r| V::load(bias.add(r * V::WIDTH)));
                // 端数が残らないように、ほぼ同じ大きさに分ける。
                let parts = count.div_ceil(if V::WIDTH == 16 { 14 } else { 6 });
                for part in 0..parts {
                    let size = (count - at).div_ceil(parts - part);
                    let (x, y) = (x.add(at * step), y.add(at * jump));
                    macro_rules! tiles {
                        ($($p:literal)*) => {
                            match size {
                                $($p => tile::<V, $p, N>(w, ni, taps, x, step, &bias, y, jump),)*
                                _ => unreachable!(),
                            }
                        };
                    }
                    if V::WIDTH == 16 {
                        tiles!(1 2 3 4 5 6 7 8 9 10 11 12 13 14);
                    } else {
                        tiles!(1 2 3 4 5 6);
                    }
                    at += size;
                }
            }
        }
    }

    /// 全体を求める。`rows(oy, ky)` は、出力の行 `oy` に縦のタップ `ky` が効くなら、その入力の行。
    ///
    /// # Safety
    /// `V` の命令のある CPU で呼ぶこと。
    #[inline(always)]
    unsafe fn run<V: Lane, const N: usize>(
        &self,
        rows: impl Fn(usize, usize) -> Option<usize>,
        x: (&[f32], Plane),
        (y, ys): (&mut [f32], Plane),
    ) {
        assert!(self.lanes == if self.no == 1 { 1 } else { N * V::WIDTH });
        let (mut list, mut taps) = (Vec::new(), Vec::new());
        for block in 0..self.no / self.lanes {
            for oy in 0..ys.h {
                list.clear();
                list.extend((0..self.kernel.0).filter_map(|ky| Some((ky, rows(oy, ky)?))));
                // SAFETY: 呼び出し側の約束どおり。
                unsafe { self.row::<V, N>(block, &list, x, (y, ys), oy, &mut taps) };
            }
        }
    }
}

/// 畳み込み1層。
pub struct Direct {
    pub ci: usize,
    pub co: usize,
    /// 縦と横を入れ替えて持っているか。データも `[w][h][c]` の順で渡す。
    pub swapped: bool,
    kernel: (usize, usize),
    stride: (usize, usize),
    pad: (usize, usize),
    simd: Simd,
    fwd: Op,
    bwd: Op,
}

/// `Op::run` を、その CPU の命令を使ってよい関数の中で呼ぶ。
macro_rules! with_simd {
    ($simd:expr, $op:expr, $rows:expr, $x:expr, $y:expr) => {{
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx512f")]
            unsafe fn avx512(
                op: &Op,
                f: impl Fn(usize, usize) -> Option<usize>,
                x: (&[f32], Plane),
                y: (&mut [f32], Plane),
            ) {
                unsafe { op.run::<std::arch::x86_64::__m512, 2>(f, x, y) }
            }
            #[target_feature(enable = "avx2,fma")]
            unsafe fn avx2(
                op: &Op,
                f: impl Fn(usize, usize) -> Option<usize>,
                x: (&[f32], Plane),
                y: (&mut [f32], Plane),
            ) {
                unsafe { op.run::<std::arch::x86_64::__m256, 2>(f, x, y) }
            }
            // SAFETY: `Direct::new` で、この CPU にある命令だけを選んでいる。
            match $simd {
                Simd::Avx512 => return unsafe { avx512($op, $rows, $x, $y) },
                Simd::Avx2 => return unsafe { avx2($op, $rows, $x, $y) },
                _ => {}
            }
        }
        #[cfg(target_arch = "aarch64")]
        if $simd == Simd::Neon {
            // SAFETY: NEON は aarch64 に必ずある。
            return unsafe { $op.run::<std::arch::aarch64::float32x4_t, 4>($rows, $x, $y) };
        }
        // SAFETY: 特別な命令は使わない。
        unsafe { $op.run::<f32, 16>($rows, $x, $y) }
    }};
}

impl Direct {
    /// PyTorch の並び(`[co, ci, kh, kw]`)の重みから作る。`swapped` なら縦と横を入れ替える
    /// (周期の識別器は幅が数サンプルしかないので、長い方向を横にする)。
    pub fn new(conv: &Conv, swapped: bool, simd: Simd) -> Self {
        assert!(simd.available(), "この CPU では {simd:?} を使えません");
        let flip = |(a, b): (usize, usize)| if swapped { (b, a) } else { (a, b) };
        let (ci, co) = (conv.ci, conv.co);
        let (kernel, stride, pad) = (flip(conv.kernel), flip(conv.stride), flip(conv.pad));
        let lanes = |no: usize| if no == 1 { 1 } else { simd.lanes() };
        assert!([ci, co].iter().all(|c| c % lanes(*c) == 0), "チャンネルは 1 か {} の倍数", simd.lanes());
        let weight = |o: usize, i: usize, ky: usize, kx: usize| {
            let (y, x) = flip((ky, kx));
            conv.w[((o * ci + i) * conv.kernel.0 + y) * conv.kernel.1 + x]
        };
        // 並びは `[no / lanes][ky][kx][ni][lanes]`。
        let pack = |no: usize, ni: usize, weight: &dyn Fn(usize, usize, usize, usize) -> f32| {
            let lanes = lanes(no);
            let mut w = Vec::with_capacity(no * ni * kernel.0 * kernel.1);
            for block in 0..no / lanes {
                for ky in 0..kernel.0 {
                    for kx in 0..kernel.1 {
                        for i in 0..ni {
                            w.extend((0..lanes).map(|l| weight(block * lanes + l, i, ky, kx)));
                        }
                    }
                }
            }
            w
        };
        assert!(pad.1 <= PAD, "横の詰め物は {PAD} 画素までです");
        let fwd = Op {
            ni: ci,
            no: co,
            kernel,
            lanes: lanes(co),
            w: pack(co, ci, &weight),
            bias: conv.b.clone(),
            phases: vec![Phase { first: 0, taps: (0..kernel.1).map(|kx| (kx, PAD - pad.1 + kx)).collect() }],
            step: stride.1,
            jump: 1,
        };
        // 入力の画素 `ix` には、`ox * stride + kx - pad = ix` になる出力の画素 `ox` とタップ `kx` が効く。
        let phase = |first: usize| Phase {
            first,
            taps: (0..kernel.1)
                .filter(|kx| (first + pad.1 + kernel.1 * stride.1 - kx).is_multiple_of(stride.1))
                .map(|kx| (kx, PAD + (first + pad.1 + kernel.1 * stride.1 - kx) / stride.1 - kernel.1))
                .collect(),
        };
        let bwd = Op {
            ni: co,
            no: ci,
            kernel,
            lanes: lanes(ci),
            w: pack(ci, co, &|o, i, ky, kx| weight(i, o, ky, kx)),
            bias: vec![0.0; ci],
            phases: (0..stride.1).map(phase).collect(),
            step: 1,
            jump: stride.1,
        };
        Self { ci, co, swapped, kernel, stride, pad, simd, fwd, bwd }
    }

    /// 高さ `h`、幅 `w`(入れ替え後)の入力に対する出力の高さと幅。
    pub fn out(&self, (h, w): (usize, usize)) -> (usize, usize) {
        (
            (h + 2 * self.pad.0 - self.kernel.0) / self.stride.0 + 1,
            (w + 2 * self.pad.1 - self.kernel.1) / self.stride.1 + 1,
        )
    }

    /// 高さ `h`、幅 `w`(入れ替え後)の入力の並びと、出力の並び。
    pub fn planes(&self, hw: (usize, usize)) -> (Plane, Plane) {
        let (oh, ow) = self.out(hw);
        (Plane { h: hw.0, w: hw.1, c: self.ci }, Plane { h: oh, w: ow, c: self.co })
    }

    /// `x` から `y` を求める。`x` の余白は 0 にしておくこと。`y` の余白には触らない。
    pub fn forward(&self, x: &[f32], hw: (usize, usize), y: &mut [f32]) {
        let (xs, ys) = self.planes(hw);
        let (h, pad, stride) = (xs.h, self.pad.0, self.stride.0);
        let rows = move |oy: usize, ky: usize| (oy * stride + ky).checked_sub(pad).filter(|iy| *iy < h);
        with_simd!(self.simd, &self.fwd, rows, (x, xs), (y, ys))
    }

    /// 出力側の勾配 `dy` から、入力側の勾配 `dx` を求める。`dy` の余白は 0 にしておくこと。`dx` の余白には触らない。
    pub fn backward(&self, dy: &[f32], hw: (usize, usize), dx: &mut [f32]) {
        let (xs, ys) = self.planes(hw);
        let (h, pad, stride) = (ys.h, self.pad.0, self.stride.0);
        let rows = move |iy: usize, ky: usize| {
            let at = (iy + pad).checked_sub(ky)?;
            (at.is_multiple_of(stride) && at / stride < h).then_some(at / stride)
        };
        with_simd!(self.simd, &self.bwd, rows, (dy, ys), (dx, xs))
    }
}
