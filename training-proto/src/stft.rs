//! 短時間フーリエ変換の振幅と、その逆伝播。`torch.stft(center=True, pad_mode="constant")` と同じ枠取り。

use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

pub struct Stft {
    pub fft: usize,
    pub hop: usize,
    window: Vec<f32>,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
}

/// 1本の波形のスペクトル。`[枠, 周波数]` の並び。
pub struct Spectrum {
    pub frames: usize,
    pub bins: usize,
    pub complex: Vec<Complex<f32>>,
    pub magnitude: Vec<f32>,
}

impl Stft {
    pub fn new(fft: usize, hop: usize) -> Self {
        let mut planner = RealFftPlanner::new();
        let window =
            (0..fft).map(|n| 0.5 - 0.5 * (std::f32::consts::TAU * n as f32 / fft as f32).cos()).collect();
        Self {
            fft,
            hop,
            window,
            forward: planner.plan_fft_forward(fft),
            inverse: planner.plan_fft_inverse(fft),
        }
    }

    pub fn frames(&self, samples: usize) -> usize {
        samples / self.hop + 1
    }

    pub fn bins(&self) -> usize {
        self.fft / 2 + 1
    }

    /// `sqrt(re² + im² + 1e-9)`。無音でも勾配が有限になる。
    pub fn magnitude(&self, wave: &[f32]) -> Spectrum {
        let (frames, bins, half) = (self.frames(wave.len()), self.bins(), self.fft / 2);
        let mut complex = vec![Complex::default(); frames * bins];
        let mut frame = vec![0.0; self.fft];
        for (f, out) in complex.chunks_exact_mut(bins).enumerate() {
            for (n, value) in frame.iter_mut().enumerate() {
                let t = f * self.hop + n;
                *value =
                    if t >= half && t - half < wave.len() { wave[t - half] * self.window[n] } else { 0.0 };
            }
            self.forward.process(&mut frame, out).expect("枠の長さは計画どおり");
        }
        let magnitude = complex.iter().map(|z| (z.norm_sqr() + 1e-9).sqrt()).collect();
        Spectrum { frames, bins, complex, magnitude }
    }

    /// 振幅側の勾配 `d` を波形側へ戻し、`dwave` に足す。
    pub fn backward(&self, spectrum: &Spectrum, d: &[f32], dwave: &mut [f32]) {
        let (bins, half) = (spectrum.bins, self.fft / 2);
        let mut bin = vec![Complex::default(); bins];
        let mut frame = vec![0.0; self.fft];
        for f in 0..spectrum.frames {
            let at = f * bins;
            for k in 0..bins {
                // 逆変換は共役対称な残り半分も足すので、両端以外は半分にしておく。
                let scale =
                    d[at + k] / spectrum.magnitude[at + k] * if k == 0 || k == bins - 1 { 1.0 } else { 0.5 };
                bin[k] = spectrum.complex[at + k] * scale;
            }
            bin[0].im = 0.0;
            bin[bins - 1].im = 0.0;
            self.inverse.process(&mut bin, &mut frame).expect("枠の長さは計画どおり");
            for (n, value) in frame.iter().enumerate() {
                let t = f * self.hop + n;
                if t >= half && t - half < dwave.len() {
                    dwave[t - half] += value * self.window[n];
                }
            }
        }
    }
}
