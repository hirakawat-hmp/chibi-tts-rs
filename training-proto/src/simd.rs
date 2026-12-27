//! CPU の SIMD 命令の違いを吸収する層と、キャッシュの行にそろえた配列。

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
    pub fn grow(&mut self, len: usize) {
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
    pub fn lanes(self) -> usize {
        if self == Self::Avx512 { 32 } else { 16 }
    }
}

/// SIMD のレジスタ1本ぶんの f32。
pub trait Lane: Copy {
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
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    unsafe fn div(self, a: Self) -> Self;
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    unsafe fn mul(self, a: Self) -> Self;
    /// 一番大きい要素。
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    unsafe fn largest(self) -> f32;
    /// 大きさは `self`(0 以上)、符号は `sign`。
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    unsafe fn with_sign(self, sign: Self) -> Self;
    /// ビット列を整数と見て、下の8ビットを `n + 127` の指数部に移し、`2^n` を作る。[`Lane::exp`] の部品。
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    unsafe fn low_bits_to_power(self) -> Self;
    /// `e^self`(相対誤差は 2e-7 ほど)。-87 より小さい値は -87 として計算する。
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    #[inline(always)]
    unsafe fn exp(self) -> Self {
        // SAFETY: 呼び出し側の約束どおり。
        unsafe {
            const ROUND: f32 = 12_582_912.0; // 1.5 × 2^23。足すと、整数の部分が下のビットに来る。
            let x = self.max(Self::splat(-87.0));
            let n = Self::splat(ROUND).add_mul(x, Self::splat(std::f32::consts::LOG2_E));
            let whole = n.sub(Self::splat(ROUND));
            let r = x.add_mul(whole, Self::splat(-0.693_359_4)).add_mul(whole, Self::splat(2.121_944_4e-4));
            let mut y = Self::splat(1.987_569_1e-4);
            for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5, 1.0, 1.0] {
                y = Self::splat(c).add_mul(y, r);
            }
            y.mul(n.low_bits_to_power())
        }
    }
    /// `v > 0 ? v : slope * v`(`slope` は 0 以上 1 以下)。
    /// # Safety
    /// この命令のある CPU で呼ぶこと。
    #[inline(always)]
    unsafe fn leaky(self, slope: Self) -> Self {
        // SAFETY: 呼び出し側の約束どおり。
        unsafe { self.max(self.mul(slope)) }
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
        unsafe fn div(self, a: Self) -> Self {
            unsafe { _mm512_div_ps(self, a) }
        }
        #[inline(always)]
        unsafe fn mul(self, a: Self) -> Self {
            unsafe { _mm512_mul_ps(self, a) }
        }
        #[inline(always)]
        unsafe fn largest(self) -> f32 {
            unsafe { _mm512_reduce_max_ps(self) }
        }
        #[inline(always)]
        unsafe fn with_sign(self, sign: Self) -> Self {
            unsafe {
                _mm512_castsi512_ps(_mm512_or_si512(
                    _mm512_castps_si512(self),
                    _mm512_and_si512(_mm512_castps_si512(sign), _mm512_set1_epi32(i32::MIN)),
                ))
            }
        }
        #[inline(always)]
        unsafe fn low_bits_to_power(self) -> Self {
            unsafe {
                _mm512_castsi512_ps(_mm512_add_epi32(
                    _mm512_slli_epi32::<23>(_mm512_castps_si512(self)),
                    _mm512_set1_epi32(127 << 23),
                ))
            }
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
        unsafe fn div(self, a: Self) -> Self {
            unsafe { _mm256_div_ps(self, a) }
        }
        #[inline(always)]
        unsafe fn mul(self, a: Self) -> Self {
            unsafe { _mm256_mul_ps(self, a) }
        }
        #[inline(always)]
        unsafe fn largest(self) -> f32 {
            unsafe {
                std::mem::transmute::<Self, [f32; 8]>(self).into_iter().fold(f32::NEG_INFINITY, f32::max)
            }
        }
        #[inline(always)]
        unsafe fn with_sign(self, sign: Self) -> Self {
            unsafe { _mm256_or_ps(self, _mm256_and_ps(sign, _mm256_set1_ps(-0.0))) }
        }
        #[inline(always)]
        unsafe fn low_bits_to_power(self) -> Self {
            unsafe {
                _mm256_castsi256_ps(_mm256_add_epi32(
                    _mm256_slli_epi32::<23>(_mm256_castps_si256(self)),
                    _mm256_set1_epi32(127 << 23),
                ))
            }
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
        unsafe fn div(self, a: Self) -> Self {
            unsafe { vdivq_f32(self, a) }
        }
        #[inline(always)]
        unsafe fn mul(self, a: Self) -> Self {
            unsafe { vmulq_f32(self, a) }
        }
        #[inline(always)]
        unsafe fn largest(self) -> f32 {
            unsafe { vmaxvq_f32(self) }
        }
        #[inline(always)]
        unsafe fn with_sign(self, sign: Self) -> Self {
            unsafe { vbslq_f32(vdupq_n_u32(1 << 31), sign, self) }
        }
        #[inline(always)]
        unsafe fn low_bits_to_power(self) -> Self {
            unsafe {
                vreinterpretq_f32_s32(vaddq_s32(
                    vshlq_n_s32::<23>(vreinterpretq_s32_f32(self)),
                    vdupq_n_s32(127 << 23),
                ))
            }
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
    unsafe fn div(self, a: Self) -> Self {
        self / a
    }
    #[inline(always)]
    unsafe fn mul(self, a: Self) -> Self {
        self * a
    }
    #[inline(always)]
    unsafe fn largest(self) -> f32 {
        self
    }
    #[inline(always)]
    unsafe fn with_sign(self, sign: Self) -> Self {
        self.copysign(sign)
    }
    #[inline(always)]
    unsafe fn low_bits_to_power(self) -> Self {
        f32::from_bits((self.to_bits() << 23).wrapping_add(127 << 23))
    }
    #[inline(always)]
    unsafe fn sum(self) -> f32 {
        self
    }
}

/// どの命令でも同じコードで動く計算。`N` は、[`Simd::lanes`] 個の f32 に要るレジスタの本数。
pub trait Job {
    /// # Safety
    /// `V` の命令のある CPU で呼ぶこと。
    unsafe fn run<V: Lane, const N: usize>(self);
}

impl Simd {
    /// 選んだ命令で計算する。
    ///
    /// `Job::run` には `#[inline(always)]` を付け、時間のかかる計算をクロージャの中に書かないこと。命令を使ってよい
    /// 関数に組み込まれないと、桁違いに遅くなる。
    pub fn run(self, job: impl Job) {
        assert!(self.available(), "この CPU では {self:?} を使えません");
        #[cfg(target_arch = "x86_64")]
        {
            #[target_feature(enable = "avx512f")]
            unsafe fn avx512(job: impl Job) {
                unsafe { job.run::<std::arch::x86_64::__m512, 2>() }
            }
            #[target_feature(enable = "avx2,fma")]
            unsafe fn avx2(job: impl Job) {
                unsafe { job.run::<std::arch::x86_64::__m256, 2>() }
            }
            // SAFETY: この CPU にある命令だけを選んでいることを、上で確かめた。
            match self {
                Simd::Avx512 => return unsafe { avx512(job) },
                Simd::Avx2 => return unsafe { avx2(job) },
                _ => {}
            }
        }
        #[cfg(target_arch = "aarch64")]
        if self == Simd::Neon {
            // SAFETY: NEON は aarch64 に必ずある。
            return unsafe { job.run::<std::arch::aarch64::float32x4_t, 4>() };
        }
        // SAFETY: 特別な命令は使わない。
        unsafe { job.run::<f32, 16>() }
    }
}
