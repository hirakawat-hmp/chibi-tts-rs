//! 2次元の畳み込み(CPU)、並べ直しなし。データはチャンネルを最後に置き(`[h][w][c]`)、入力は横に詰め物をしてから渡す。
//!
//! 内側の計算は順伝播も逆伝播も同じ形で、「16チャンネルぶんの重み × 画素ごとの値」を `P` 画素ぶんまとめて足し込む。
//! 重みは、その順に読めるように並べ替えておく。AVX-512、AVX2、NEON で同じコードを使い、違うのはレジスタの幅と
//! まとめる画素の数だけ。

use crate::conv::Conv;

const LANES: usize = 16;

/// SIMD のレジスタ1本ぶんの f32。`N` 本で 16 個になる。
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
}

/// `P` 画素 × 16チャンネルの途中結果。`N` は 16 チャンネルに要るレジスタの本数。
type Acc<V, const P: usize, const N: usize> = [[V; N]; P];

/// `acc[p] += w[k] * s[p][k]` を `k = 0..n` で。`w` は `[n][16]`、`s[p]` は `n` 個。
///
/// # Safety
/// `w` から `n * 16` 個、各 `s[p]` から `n` 個が読めること。`V` の命令のある CPU で呼ぶこと。
#[inline(always)]
unsafe fn block<V: Lane, const P: usize, const N: usize>(
    w: *const f32,
    n: usize,
    s: [*const f32; P],
    mut acc: Acc<V, P, N>,
) -> Acc<V, P, N> {
    for k in 0..n {
        // SAFETY: 呼び出し側の約束どおり、範囲の中。
        unsafe {
            let wk: [V; N] = std::array::from_fn(|r| V::load(w.add(k * LANES + r * V::WIDTH)));
            for p in 0..P {
                let v = V::splat(*s[p].add(k));
                for r in 0..N {
                    acc[p][r] = acc[p][r].add_mul(wk[r], v);
                }
            }
        }
    }
    acc
}

/// 16チャンネルぶんを読む。
///
/// # Safety
/// `p` から 16 個が読めること。`V` の命令のある CPU で呼ぶこと。
#[inline(always)]
unsafe fn load16<V: Lane, const N: usize>(p: *const f32) -> [V; N] {
    std::array::from_fn(|r| unsafe { V::load(p.add(r * V::WIDTH)) })
}

/// 16チャンネルぶんを書く。
///
/// # Safety
/// `p` に 16 個が書けること。`V` の命令のある CPU で呼ぶこと。
#[inline(always)]
unsafe fn store16<V: Lane, const N: usize>(a: [V; N], p: *mut f32) {
    for (r, v) in a.into_iter().enumerate() {
        unsafe { v.store(p.add(r * V::WIDTH)) }
    }
}

/// 内積。
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; LANES];
    let (ca, cb) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let mut rest: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for l in 0..LANES {
            acc[l] += x[l] * y[l];
        }
    }
    for v in acc {
        rest += v;
    }
    rest
}

pub struct Direct {
    pub ci: usize,
    pub co: usize,
    pub kernel: (usize, usize),
    pub stride: (usize, usize),
    pub pad: (usize, usize),
    /// 縦と横を入れ替えて持っているか。データも `[w][h][c]` の順で渡す。
    pub swapped: bool,
    /// 順伝播用 `[co / 16][タップ][ci][16]`。出力が1チャンネルの層は `[タップ][ci]`。
    wf: Vec<f32>,
    /// 逆伝播用 `[ci / 16][タップ][co][16]`。入力が1チャンネルの層は `[タップ][co]`。
    wb: Vec<f32>,
    b: Vec<f32>,
}

impl Direct {
    /// PyTorch の並び(`[co, ci, kh, kw]`)の重みから作る。`swapped` なら縦と横を入れ替える
    /// (周期の識別器は幅が数サンプルしかないので、長い方向を横にする)。
    pub fn new(conv: &Conv, swapped: bool) -> Self {
        let (ci, co, (kh, kw)) = (conv.ci, conv.co, conv.kernel);
        assert!(co == 1 || co % LANES == 0, "出力のチャンネルは 1 か 16 の倍数");
        assert!(ci == 1 || ci % LANES == 0, "入力のチャンネルは 1 か 16 の倍数");
        let taps = kh * kw;
        let mut wf = vec![0.0; taps * ci * co];
        let mut wb = vec![0.0; taps * ci * co];
        for o in 0..co {
            for i in 0..ci {
                for ky in 0..kh {
                    for kx in 0..kw {
                        let v = conv.w[((o * ci + i) * kh + ky) * kw + kx];
                        let t = if swapped { kx * kh + ky } else { ky * kw + kx };
                        if co == 1 {
                            wf[t * ci + i] = v;
                        } else {
                            wf[(((o / LANES) * taps + t) * ci + i) * LANES + o % LANES] = v;
                        }
                        if ci == 1 {
                            wb[t * co + o] = v;
                        } else {
                            wb[(((i / LANES) * taps + t) * co + o) * LANES + i % LANES] = v;
                        }
                    }
                }
            }
        }
        let flip = |(a, b): (usize, usize)| if swapped { (b, a) } else { (a, b) };
        Self {
            ci,
            co,
            kernel: flip(conv.kernel),
            stride: flip(conv.stride),
            pad: flip(conv.pad),
            swapped,
            wf,
            wb,
            b: conv.b.clone(),
        }
    }

    /// 高さ `h`、幅 `w`(入れ替え後)の入力に対する出力の高さと幅。
    pub fn out(&self, (h, w): (usize, usize)) -> (usize, usize) {
        (
            (h + 2 * self.pad.0 - self.kernel.0) / self.stride.0 + 1,
            (w + 2 * self.pad.1 - self.kernel.1) / self.stride.1 + 1,
        )
    }

    /// 横に詰め物をした入力の長さ。
    pub fn padded(&self, (h, w): (usize, usize)) -> usize {
        h * (w + 2 * self.pad.1) * self.ci
    }

    /// 出力の行 `oy` で、入力の中に収まるカーネルの行の範囲。
    fn rows(&self, oy: usize, h: usize) -> (usize, usize) {
        let (top, p, k) = (oy * self.stride.0, self.pad.0, self.kernel.0);
        (p.saturating_sub(top), if top + k <= h + p { k } else { h + p - top })
    }

    /// 詰め物のない `x`(`[h][w][ci]`)を、横に詰め物をした `xp` に写す。`xp` の詰め物の部分は 0 のままにしておくこと。
    pub fn pad_into(&self, x: &[f32], (h, w): (usize, usize), xp: &mut [f32]) {
        let (row, wide) = (w * self.ci, (w + 2 * self.pad.1) * self.ci);
        for iy in 0..h {
            xp[iy * wide + self.pad.1 * self.ci..][..row].copy_from_slice(&x[iy * row..][..row]);
        }
    }

    /// 詰め物つきの `dxp` から、詰め物を除いた `dx` を取り出す。
    pub fn crop_from(&self, dxp: &[f32], (h, w): (usize, usize), dx: &mut [f32]) {
        let (row, wide) = (w * self.ci, (w + 2 * self.pad.1) * self.ci);
        for iy in 0..h {
            dx[iy * row..][..row].copy_from_slice(&dxp[iy * wide + self.pad.1 * self.ci..][..row]);
        }
    }

    /// `xp` は詰め物つきの入力、`y` は `[oh][ow][co]`。
    pub fn forward(&self, xp: &[f32], hw: (usize, usize), y: &mut [f32]) {
        let (oh, ow) = self.out(hw);
        assert!(xp.len() == self.padded(hw) && y.len() == oh * ow * self.co, "配列の長さが合いません");
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                // SAFETY: この CPU に AVX-512 があることを上で確かめた。
                return unsafe { self.forward_avx512(xp, hw, y) };
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: この CPU に AVX2 と FMA があることを上で確かめた。
                return unsafe { self.forward_avx2(xp, hw, y) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        return self.forward_with::<std::arch::aarch64::float32x4_t, 6, 4>(xp, hw, y);
        #[cfg(not(target_arch = "aarch64"))]
        self.forward_with::<f32, 1, 16>(xp, hw, y)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn forward_avx512(&self, xp: &[f32], hw: (usize, usize), y: &mut [f32]) {
        self.forward_with::<std::arch::x86_64::__m512, 12, 1>(xp, hw, y)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn forward_avx2(&self, xp: &[f32], hw: (usize, usize), y: &mut [f32]) {
        self.forward_with::<std::arch::x86_64::__m256, 6, 2>(xp, hw, y)
    }

    #[inline(always)]
    fn forward_with<V: Lane, const P: usize, const N: usize>(
        &self,
        xp: &[f32],
        hw: (usize, usize),
        y: &mut [f32],
    ) {
        let (oh, ow) = self.out(hw);
        let (ci, co, (kh, kw), (sh, sw)) = (self.ci, self.co, self.kernel, self.stride);
        let wide = hw.1 + 2 * self.pad.1;
        if co == 1 {
            for oy in 0..oh {
                let (ky0, ky1) = self.rows(oy, hw.0);
                for ox in 0..ow {
                    let mut acc = self.b[0];
                    for ky in ky0..ky1 {
                        let iy = oy * sh + ky - self.pad.0;
                        for kx in 0..kw {
                            let xb = (iy * wide + ox * sw + kx) * ci;
                            acc += dot(&xp[xb..xb + ci], &self.wf[(ky * kw + kx) * ci..][..ci]);
                        }
                    }
                    y[oy * ow + ox] = acc;
                }
            }
            return;
        }
        let taps = kh * kw;
        for oy in 0..oh {
            let (ky0, ky1) = self.rows(oy, hw.0);
            let mut ox = 0;
            while ox < ow {
                // 行の最後は、手前と重ねて `P` 画素ぶん計算し直す(同じ値を書くだけ)。
                let at = if ox + P <= ow { ox } else { ow.saturating_sub(P) };
                let count = P.min(ow - at);
                for jb in 0..co / LANES {
                    // SAFETY: かたよりは `co` 個あり、`jb * 16 + 16 <= co`。
                    let bias: [V; N] = unsafe { load16(self.b[jb * LANES..][..LANES].as_ptr()) };
                    let mut acc = [bias; P];
                    for ky in ky0..ky1 {
                        let iy = oy * sh + ky - self.pad.0;
                        for kx in 0..kw {
                            let xb = (iy * wide + at * sw + kx) * ci;
                            // 画素が `P` に満たない行では、足りないぶんも最後の画素を読む(結果は捨てる)。
                            let s: [*const f32; P] =
                                std::array::from_fn(|p| xp[xb + p.min(count - 1) * sw * ci..][..ci].as_ptr());
                            let w =
                                self.wf[((jb * taps + ky * kw + kx) * ci) * LANES..][..ci * LANES].as_ptr();
                            // SAFETY: `w` は `ci * 16` 個、`s[p]` は `ci` 個の範囲を上で切り出している。
                            acc = unsafe { block(w, ci, s, acc) };
                        }
                    }
                    for (p, a) in acc.into_iter().enumerate().take(count) {
                        // SAFETY: 書く先は 16 個ぶん切り出している。
                        unsafe {
                            store16(a, y[((oy * ow + at + p) * co) + jb * LANES..][..LANES].as_mut_ptr())
                        };
                    }
                }
                ox = at + count;
            }
        }
    }

    /// `dy` は `[oh][ow][co]`。詰め物つきの `dxp` に足し込む(呼ぶ前に 0 にしておく)。
    pub fn backward(&self, dy: &[f32], hw: (usize, usize), dxp: &mut [f32]) {
        let (oh, ow) = self.out(hw);
        assert!(dxp.len() == self.padded(hw) && dy.len() == oh * ow * self.co, "配列の長さが合いません");
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                // SAFETY: この CPU に AVX-512 があることを上で確かめた。
                return unsafe { self.backward_avx512(dy, hw, dxp) };
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: この CPU に AVX2 と FMA があることを上で確かめた。
                return unsafe { self.backward_avx2(dy, hw, dxp) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        return self.backward_with::<std::arch::aarch64::float32x4_t, 6, 4>(dy, hw, dxp);
        #[cfg(not(target_arch = "aarch64"))]
        self.backward_with::<f32, 1, 16>(dy, hw, dxp)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn backward_avx512(&self, dy: &[f32], hw: (usize, usize), dxp: &mut [f32]) {
        self.backward_with::<std::arch::x86_64::__m512, 12, 1>(dy, hw, dxp)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn backward_avx2(&self, dy: &[f32], hw: (usize, usize), dxp: &mut [f32]) {
        self.backward_with::<std::arch::x86_64::__m256, 6, 2>(dy, hw, dxp)
    }

    #[inline(always)]
    fn backward_with<V: Lane, const P: usize, const N: usize>(
        &self,
        dy: &[f32],
        hw: (usize, usize),
        dxp: &mut [f32],
    ) {
        let (oh, ow) = self.out(hw);
        let (ci, co, (kh, kw), (sh, sw)) = (self.ci, self.co, self.kernel, self.stride);
        let wide = hw.1 + 2 * self.pad.1;
        if ci == 1 {
            for oy in 0..oh {
                let (ky0, ky1) = self.rows(oy, hw.0);
                for ox in 0..ow {
                    let d = &dy[(oy * ow + ox) * co..][..co];
                    for ky in ky0..ky1 {
                        let iy = oy * sh + ky - self.pad.0;
                        for kx in 0..kw {
                            dxp[iy * wide + ox * sw + kx] += dot(d, &self.wb[(ky * kw + kx) * co..][..co]);
                        }
                    }
                }
            }
            return;
        }
        let taps = kh * kw;
        for oy in 0..oh {
            let (ky0, ky1) = self.rows(oy, hw.0);
            let mut ox = 0;
            while ox < ow {
                // 足し込みなので、行の最後を手前と重ねることはできない。端数の画素は、余った枠で最後の画素を
                // 計算し直すが、その結果は書き戻さない。
                let count = P.min(ow - ox);
                let s: [*const f32; P] =
                    std::array::from_fn(|p| dy[(oy * ow + ox + p.min(count - 1)) * co..][..co].as_ptr());
                for ky in ky0..ky1 {
                    let iy = oy * sh + ky - self.pad.0;
                    for kx in 0..kw {
                        let xb = (iy * wide + ox * sw + kx) * ci;
                        for ib in 0..ci / LANES {
                            let w =
                                self.wb[((ib * taps + ky * kw + kx) * co) * LANES..][..co * LANES].as_ptr();
                            // SAFETY: 読む先は 16 個ぶん切り出している。余った枠は最後の画素を読む。
                            let mut acc: Acc<V, P, N> = std::array::from_fn(|p| unsafe {
                                load16(dxp[xb + p.min(count - 1) * sw * ci + ib * LANES..][..LANES].as_ptr())
                            });
                            // SAFETY: `w` は `co * 16` 個、`s[p]` は `co` 個の範囲を上で切り出している。
                            acc = unsafe { block(w, co, s, acc) };
                            for (p, a) in acc.into_iter().enumerate().take(count) {
                                // SAFETY: 書く先は 16 個ぶん切り出している。
                                unsafe {
                                    store16(a, dxp[xb + p * sw * ci + ib * LANES..][..LANES].as_mut_ptr())
                                };
                            }
                        }
                    }
                }
                ox += count;
            }
        }
    }
}
