//! 2次元の畳み込み(CPU)、並べ直しなし。
//!
//! データはチャンネルを最後に置き、左右に `PAD` 画素の 0 を付けて持つ([`Plane`])。順伝播と、入力への逆伝播は、
//! どちらも「出力の1画素 = 入力の画素 × タップごとの重み、の和」の形に書ける(逆伝播は、出力側と入力側の役を
//! 入れ替え、歩幅の余りごとにタップを分ける)。そこで1つの [`Op`] で両方を計算する。途中結果は、全タップぶんを
//! 足し終わるまでレジスタに置いたままにできる。
//!
//! AVX-512、AVX2、NEON で同じコードを使い、違うのはレジスタの幅と、まとめる画素とチャンネルの数だけ。

use crate::conv::Conv;

/// 64バイトの境界から始まる f32 の並び。レジスタ1本ぶんの読み書きが、キャッシュの行をまたがないようにする。
#[derive(Clone, Default)]
pub struct Buf {
    lines: Vec<Line>,
    len: usize,
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f32; 16]);

// SAFETY: f32 が16個並ぶだけで、すき間はない(64バイト)。
unsafe impl bytemuck::Zeroable for Line {}
// SAFETY: 同上。
unsafe impl bytemuck::Pod for Line {}

impl Buf {
    pub fn zeros(len: usize) -> Self {
        Self { lines: vec![Line([0.0; 16]); len.div_ceil(16)], len }
    }

    /// 長さを変える。中身は決まっていないが、長さが前と同じなら前のまま。
    pub fn reshape(&mut self, len: usize) {
        if self.lines.len() < len.div_ceil(16) {
            *self = Self::zeros(len);
        }
        self.len = len;
    }

    /// 足りなければ 0 で伸ばす。
    fn grow(&mut self, len: usize) {
        if self.len < len {
            *self = Self::zeros(len);
        }
    }
}

impl From<&[f32]> for Buf {
    fn from(x: &[f32]) -> Self {
        let mut buf = Self::zeros(x.len());
        buf.copy_from_slice(x);
        buf
    }
}

impl std::ops::Deref for Buf {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &bytemuck::cast_slice(&self.lines)[..self.len]
    }
}

impl std::ops::DerefMut for Buf {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut bytemuck::cast_slice_mut(&mut self.lines)[..self.len]
    }
}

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

    /// 左右の余白を 0 にする。
    pub fn clear_sides(&self, x: &mut [f32]) {
        for row in x.chunks_exact_mut(self.row()) {
            row[..PAD * self.c].fill(0.0);
            row[(PAD + self.w) * self.c..].fill(0.0);
        }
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
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    unsafe fn add(self, a: Self) -> Self;
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    unsafe fn sub(self, a: Self) -> Self;
    /// 大きいほう。
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    unsafe fn max(self, a: Self) -> Self;
    /// `v > 0 ? v : slope * v`(`slope` は 0 以上 1 以下)。
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    #[inline(always)]
    unsafe fn leaky(self, slope: Self) -> Self {
        // SAFETY: 呼び出し側の約束どおり。
        unsafe { self.max(Self::splat(0.0).add_mul(self, slope)) }
    }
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
        unsafe fn add(self, a: Self) -> Self {
            unsafe { _mm512_add_ps(self, a) }
        }
        #[inline(always)]
        unsafe fn sub(self, a: Self) -> Self {
            unsafe { _mm512_sub_ps(self, a) }
        }
        #[inline(always)]
        unsafe fn max(self, a: Self) -> Self {
            unsafe { _mm512_max_ps(self, a) }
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
        unsafe fn add(self, a: Self) -> Self {
            unsafe { _mm256_add_ps(self, a) }
        }
        #[inline(always)]
        unsafe fn sub(self, a: Self) -> Self {
            unsafe { _mm256_sub_ps(self, a) }
        }
        #[inline(always)]
        unsafe fn max(self, a: Self) -> Self {
            unsafe { _mm256_max_ps(self, a) }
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
        unsafe fn add(self, a: Self) -> Self {
            unsafe { vaddq_f32(self, a) }
        }
        #[inline(always)]
        unsafe fn sub(self, a: Self) -> Self {
            unsafe { vsubq_f32(self, a) }
        }
        #[inline(always)]
        unsafe fn max(self, a: Self) -> Self {
            unsafe { vmaxq_f32(self, a) }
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
    unsafe fn add(self, a: Self) -> Self {
        self + a
    }
    #[inline(always)]
    unsafe fn sub(self, a: Self) -> Self {
        self - a
    }
    #[inline(always)]
    unsafe fn max(self, a: Self) -> Self {
        f32::max(self, a)
    }
    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        self
    }
}

/// タップ1つの、重みの位置と、最初の画素が読む入力の位置。または、縦のタップの番号と、その入力の行の始まり。
type Tap = (usize, usize);

/// `P` 画素 × `N` 本ぶんのチャンネルを、全タップにわたって足し込む。
///
/// # Safety
/// `V` の命令のある CPU で呼ぶこと。`w` から `重みの位置` の先に `n × lanes` 個、`x` から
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
    slope: f32,
    y: *mut f32,
    jump: usize,
) {
    let lanes = N * V::WIDTH;
    let mut acc = [*bias; P];
    // SAFETY: 範囲は呼び出し側の約束どおり。
    unsafe {
        for &(tap, from) in taps {
            let mut w = w.add(tap);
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
                v.leaky(V::splat(slope)).store(y.add(p * jump + r * V::WIDTH));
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
                let wk = V::load(w.add(tap + k));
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

/// Winograd F(4, 3) の重み。縦3タップの畳み込み4行ぶんを、行ごとの畳み込み12回ではなく6回で求める。
const POINTS: [[f64; 3]; 6] = [
    [1.0 / 4.0, 0.0, 0.0],
    [-1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0],
    [-1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0],
    [1.0 / 24.0, 1.0 / 12.0, 1.0 / 6.0],
    [1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0],
    [0.0, 0.0, 1.0],
];

/// Winograd の前半。入力の6行 `x` から、変換した6行を `out` に続けて書く。
///
/// # Safety
/// `V` の命令のある CPU で呼ぶこと。各 `x` から `len` 個が読め、`len` が `V::WIDTH` の倍数であること。
#[inline(always)]
unsafe fn spread<V: Lane>(x: [*const f32; 6], len: usize, out: &mut [f32]) {
    assert!(out.len() >= 6 * len && len.is_multiple_of(V::WIDTH));
    let out = out.as_mut_ptr();
    // SAFETY: 読む範囲は呼び出し側の約束どおりで、書く範囲は上で確かめた。
    unsafe {
        let (two, four) = (V::splat(2.0), V::splat(4.0));
        let (minus_four, minus_five) = (V::splat(-4.0), V::splat(-5.0));
        for k in (0..len).step_by(V::WIDTH) {
            let [x0, x1, x2, x3, x4, x5] = x.map(|x| V::load(x.add(k)));
            let (a, b) = (x4.add_mul(x2, minus_four), x3.add_mul(x1, minus_four));
            let (c, d) = (x4.sub(x2), x3.sub(x1));
            x4.add_mul(x2, minus_five).add_mul(x0, four).store(out.add(k));
            a.add(b).store(out.add(len + k));
            a.sub(b).store(out.add(2 * len + k));
            c.add_mul(d, two).store(out.add(3 * len + k));
            c.add_mul(d, V::splat(-2.0)).store(out.add(4 * len + k));
            x5.add_mul(x3, minus_five).add_mul(x1, four).store(out.add(5 * len + k));
        }
    }
}

/// Winograd の後半。`m` に続けて並ぶ6行(1行 `len` 個)から、出力の4行を求める。
///
/// # Safety
/// `V` の命令のある CPU で呼ぶこと。各 `y` に `len` 個が書け、`bias` の長さが `V::WIDTH` の倍数であること。
#[inline(always)]
unsafe fn collect<V: Lane>(m: &[f32], len: usize, (bias, slope): (&[f32], f32), y: [*mut f32; 4]) {
    let c = bias.len();
    assert!(m.len() >= 6 * len && len.is_multiple_of(c) && c.is_multiple_of(V::WIDTH));
    // SAFETY: 書く範囲は呼び出し側の約束どおりで、読む範囲は上で確かめた。
    unsafe {
        let (two, four, eight) = (V::splat(2.0), V::splat(4.0), V::splat(8.0));
        let slope = V::splat(slope);
        for p in (0..len).step_by(c) {
            for l in (0..c).step_by(V::WIDTH) {
                let k = p + l;
                let b = V::load(bias.as_ptr().add(l));
                let m: [V; 6] = std::array::from_fn(|t| V::load(m.as_ptr().add(t * len + k)));
                let (s, d) = (m[1].add(m[2]).add(b), m[1].sub(m[2]).add(b));
                let (s2, d2) = (m[3].add(m[4]), m[3].sub(m[4]));
                m[0].add(s).add(s2).leaky(slope).store(y[0].add(k));
                d.add_mul(d2, two).leaky(slope).store(y[1].add(k));
                s.add_mul(s2, four).leaky(slope).store(y[2].add(k));
                m[5].add(d).add_mul(d2, eight).leaky(slope).store(y[3].add(k));
            }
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
    /// `[縦のタップ][no / lanes][横のタップ][ni][lanes]`。
    w: Buf,
    /// 縦のタップを Winograd の6点に変換した重み(並びは `w` と同じ)。使わない層では空。
    wino: Buf,
    /// 出力に足す値。`[no]`。
    bias: Vec<f32>,
    /// 出力の活性化(負の側の傾き)。1 なら何もしない。
    slope: f32,
    phases: Vec<Phase>,
    /// 同じ `Phase` の中で次の画素へ進むとき、入力と出力が進む画素の数。
    step: usize,
    jump: usize,
}

/// 使い回す作業用の場所。
#[derive(Default)]
struct Scratch {
    taps: Vec<Tap>,
    x: Buf,
    y: Buf,
    zero: Buf,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::default();
}

impl Op {
    /// 1行ぶんの重みの長さ。
    fn row_weights(&self) -> usize {
        self.no * self.kernel.1 * self.ni
    }

    /// 出力の1行のうち `width` 画素ぶんの、`block` 番目のチャンネルのかたまりを求める。`x` は入力の行の始まりごとに
    /// (縦のタップの番号, 位置)で渡し、出力の最初の画素は `y[to..]` に置く。
    ///
    /// # Safety
    /// `V` の命令のある CPU で呼ぶこと。
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn strip<V: Lane, const N: usize>(
        &self,
        block: usize,
        w: &[f32],
        (bias, slope): (&[f32], f32),
        rows: &[Tap],
        x: &[f32],
        (y, to, width): (&mut [f32], usize, usize),
        taps: &mut Vec<Tap>,
    ) {
        let (ni, no, lanes, kw) = (self.ni, self.no, self.lanes, self.kernel.1);
        let part = kw * ni * lanes;
        for phase in self.phases.iter().filter(|p| p.first < width) {
            let count = (width - phase.first).div_ceil(self.jump);
            let (step, jump) = (self.step * ni, self.jump * no);
            taps.clear();
            for &(ky, at) in rows {
                for &(kx, ix) in &phase.taps {
                    let tap = (ky * self.row_weights() + block * part + kx * ni * lanes, at + ix * ni);
                    assert!(tap.0 + ni * lanes <= w.len() && tap.1 + (count - 1) * step + ni <= x.len());
                    taps.push(tap);
                }
            }
            let to = to + phase.first * no + block * lanes;
            assert!(to + (count - 1) * jump + lanes <= y.len());
            // SAFETY: 重み、入力、出力のどれも、最後に触る位置が範囲の中にあることを上で確かめた。
            unsafe {
                let (w, x, y) = (w.as_ptr(), x.as_ptr(), y.as_mut_ptr().add(to));
                let mut at = 0;
                if no == 1 {
                    assert!(slope == 1.0, "出力が1チャンネルの層の活性化には対応していない");
                    while at + 8 <= count {
                        dots::<V, 8>(w, ni, taps, x.add(at * step), step, bias[0], y.add(at * jump), jump);
                        at += 8;
                    }
                    while at < count {
                        dots::<V, 1>(w, ni, taps, x.add(at * step), step, bias[0], y.add(at * jump), jump);
                        at += 1;
                    }
                    continue;
                }
                let bias = bias[block * lanes..][..lanes].as_ptr();
                let bias: [V; N] = std::array::from_fn(|r| V::load(bias.add(r * V::WIDTH)));
                // 端数が残らないように、ほぼ同じ大きさに分ける。
                let parts = count.div_ceil(if V::WIDTH == 16 { 14 } else { 6 });
                for part in 0..parts {
                    let size = (count - at).div_ceil(parts - part);
                    let (x, y) = (x.add(at * step), y.add(at * jump));
                    macro_rules! tiles {
                        ($($p:literal)*) => {
                            match size {
                                $($p => tile::<V, $p, N>(w, ni, taps, x, step, &bias, slope, y, jump),)*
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

    /// 出力の4行 `oy..oy + 4` を Winograd で求める。
    ///
    /// # Safety
    /// `V` の命令のある CPU で呼ぶこと。
    #[inline(always)]
    unsafe fn four_rows<V: Lane, const N: usize>(
        &self,
        (x, xs): (&[f32], Plane),
        (y, ys): (&mut [f32], Plane),
        oy: usize,
        s: &mut Scratch,
    ) {
        assert!(x.len() == xs.len() && y.len() == ys.len() && oy + 4 <= ys.h);
        let no = self.no;
        s.zero.grow(xs.row().max(no));
        let (len, out) = (xs.row(), ys.w * no);
        s.x.grow(6 * len);
        s.y.grow(6 * out);
        let rows: [*const f32; 6] = std::array::from_fn(|r| match (oy + r).checked_sub(1) {
            Some(iy) if iy < xs.h => x[iy * len..][..len].as_ptr(),
            _ => s.zero[..len].as_ptr(),
        });
        // SAFETY: `rows` は `len` 個ぶん切り出している。書く先の4行も `out` 個ぶん切り出す。
        unsafe {
            spread::<V>(rows, len, &mut s.x);
            for t in 0..6 {
                for block in 0..no / self.lanes {
                    let to = (&mut s.y[..], t * out, ys.w);
                    self.strip::<V, N>(
                        block,
                        &self.wino,
                        (&s.zero, 1.0),
                        &[(t, t * len)],
                        &s.x,
                        to,
                        &mut s.taps,
                    );
                }
            }
            let rows = std::array::from_fn(|r| y[ys.inner(oy + r)].as_mut_ptr());
            collect::<V>(&s.y, out, (&self.bias, self.slope), rows);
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
        (x, xs): (&[f32], Plane),
        (y, ys): (&mut [f32], Plane),
    ) {
        assert!(x.len() == xs.len() && y.len() == ys.len() && xs.c == self.ni && ys.c == self.no);
        assert!(self.lanes == if self.no == 1 { 1 } else { N * V::WIDTH });
        // クロージャの中で計算すると、AVX の命令を使う関数に組み込まれず、桁違いに遅くなる。取り出して使い、後で戻す。
        let mut scratch = SCRATCH.take();
        let s = &mut scratch;
        let mut done = 0;
        while !self.wino.is_empty() && done + 4 <= ys.h {
            // SAFETY: 呼び出し側の約束どおり。
            unsafe { self.four_rows::<V, N>((x, xs), (y, ys), done, s) };
            done += 4;
        }
        let mut list = Vec::new();
        for block in 0..self.no / self.lanes {
            for oy in done..ys.h {
                list.clear();
                list.extend((0..self.kernel.0).filter_map(|ky| Some((ky, rows(oy, ky)? * xs.row()))));
                let to = (&mut *y, ys.inner(oy).start, ys.w);
                // SAFETY: 呼び出し側の約束どおり。
                unsafe {
                    self.strip::<V, N>(block, &self.w, (&self.bias, self.slope), &list, x, to, &mut s.taps)
                };
            }
        }
        SCRATCH.set(scratch);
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
    /// `slope` は、順伝播の出力に掛ける leaky ReLU の負の側の傾き(1 なら何もしない)。
    pub fn new(conv: &Conv, swapped: bool, slope: f32, simd: Simd) -> Self {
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
        // 並びは `[縦][no / lanes][kx][ni][lanes]`。`weight` は (o, i, 縦, kx) を受け取る。
        let pack = |no: usize, ni: usize, rows: usize, weight: &dyn Fn(usize, usize, usize, usize) -> f32| {
            let lanes = lanes(no);
            let mut w = Vec::with_capacity(no * ni * rows * kernel.1);
            for ky in 0..rows {
                for block in 0..no / lanes {
                    for kx in 0..kernel.1 {
                        for i in 0..ni {
                            w.extend((0..lanes).map(|l| weight(block * lanes + l, i, ky, kx)));
                        }
                    }
                }
            }
            Buf::from(&w[..])
        };
        let wino = |no: usize, ni: usize, weight: &dyn Fn(usize, usize, usize, usize) -> f32| {
            if (kernel.0, stride.0, pad.0) != (3, 1, 1) || no == 1 || ni == 1 {
                return Buf::default();
            }
            pack(no, ni, 6, &|o, i, t, kx| {
                (0..3).map(|ky| POINTS[t][ky] * weight(o, i, ky, kx) as f64).sum::<f64>() as f32
            })
        };
        assert!(pad.1 <= PAD, "横の詰め物は {PAD} 画素までです");
        let fwd = Op {
            ni: ci,
            no: co,
            kernel,
            lanes: lanes(co),
            w: pack(co, ci, kernel.0, &weight),
            wino: wino(co, ci, &weight),
            bias: conv.b.clone(),
            slope,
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
            w: pack(ci, co, kernel.0, &|o, i, ky, kx| weight(i, o, ky, kx)),
            // 逆伝播は、縦のタップを逆順にした畳み込みと同じ。
            wino: wino(ci, co, &|o, i, ky, kx| weight(i, o, 2 - ky, kx)),
            bias: vec![0.0; ci],
            slope: 1.0,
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
