//! 声の学習専用エンジンの試作。PyTorch より速くできるかを測るための、2つの切り出し。
//!
//! - [`critics`]: 固定した識別器8個の、生成側の損失と、波形への勾配(試作1)。CPU 版と、`gpu` の wgpu 版。
//! - [`block`]: 変換ブロック1個と LoRA の順伝播と逆伝播(試作2)。CPU 版。
//!
//! どちらも、計算の定義は chibi-tts の `losses.py` と `model.py` で、値と勾配は `py/ref.py` の出力と照合する。

pub mod block;
pub mod conv;
pub mod critics;
pub mod dense;
pub mod direct;
pub mod fixture;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod mm;
pub mod simd;
pub mod stft;

/// 計測用の重みと入力を作る、小さな乱数(xorshift)。値は時間に影響しない。
pub struct Rng(pub u64);

impl Rng {
    /// おおよそ標準正規分布の値。
    pub fn normal(&mut self) -> f32 {
        let mut sum = 0.0;
        for _ in 0..4 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            sum += (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        }
        sum * 1.732
    }

    pub fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| scale * self.normal()).collect()
    }
}
