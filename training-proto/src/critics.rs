//! 識別器8個(周期5、スペクトログラム3)の、生成側の計算。
//!
//! 識別器は固定で、本物の音声の側の特徴は先に求めておく。1回の計算は、生成した波形の切り出しを8個に通し、
//! 敵対的損失と特徴の一致の損失を求め、波形への勾配を返すところまで。定義は chibi-tts の `losses.py`。

use anyhow::Result;
use rayon::prelude::*;

use crate::Rng;
use crate::conv::Conv;
use crate::fixture::Fixture;
use crate::stft::{Spectrum, Stft};

pub const SLOPE: f32 = 0.1;
pub const PERIODS: [usize; 5] = [2, 3, 5, 7, 11];
pub const RESOLUTIONS: [(usize, usize); 3] = [(512, 128), (1024, 256), (2048, 512)];

pub enum Kind {
    Period(usize),
    Spectrogram(Stft),
}

/// 識別器1個。`convs` の最後が出力の層で、それ以外の層の出力が「特徴」になる。
pub struct Net {
    pub kind: Kind,
    pub convs: Vec<Conv>,
}

pub struct Critics {
    pub nets: Vec<Net>,
}

/// 波形1本を識別器1個に通した結果。`acts[l]` は層 `l` の出力(活性化のあと)。
pub struct Trace {
    pub input: Vec<f32>,
    pub dims: Vec<(usize, usize)>,
    pub acts: Vec<Vec<f32>>,
    pub out: Vec<f32>,
    spectrum: Option<Spectrum>,
}

/// 本物の音声の側の特徴。`[切り出し][識別器][層]`。
pub type Features = Vec<Vec<Vec<Vec<f32>>>>;

pub struct Pass {
    pub adversarial: f32,
    pub matching: f32,
    /// `adversarial + weight * matching` の、波形への勾配。`[切り出し × 長さ]`。
    pub grad: Vec<f32>,
}

/// 層の定義: 入力と出力のチャンネル、カーネル、歩幅、詰め物。
type Shape = (usize, usize, (usize, usize), (usize, usize), (usize, usize));

fn shapes(kind: &Kind) -> Vec<Shape> {
    match kind {
        Kind::Period(_) => {
            let mut layers: Vec<_> = [(1, 32), (32, 96), (96, 192), (192, 384)]
                .iter()
                .map(|&(a, b)| (a, b, (5, 1), (3, 1), (2, 0)))
                .collect();
            layers.push((384, 1, (3, 1), (1, 1), (1, 0)));
            layers
        }
        Kind::Spectrogram(_) => vec![
            (1, 32, (3, 9), (1, 1), (1, 4)),
            (32, 32, (3, 9), (1, 2), (1, 4)),
            (32, 32, (3, 9), (1, 2), (1, 4)),
            (32, 32, (3, 9), (1, 2), (1, 4)),
            (32, 32, (3, 3), (1, 1), (1, 1)),
            (32, 1, (3, 3), (1, 1), (1, 1)),
        ],
    }
}

impl Critics {
    fn build(mut weights: impl FnMut(&str, usize, usize) -> Result<(Vec<f32>, Vec<f32>)>) -> Result<Self> {
        let kinds = PERIODS.iter().map(|&p| (format!("p{p}"), Kind::Period(p)));
        let kinds = kinds.chain(
            RESOLUTIONS.iter().map(|&(fft, hop)| (format!("s{fft}"), Kind::Spectrogram(Stft::new(fft, hop)))),
        );
        let mut nets = Vec::new();
        for (tag, kind) in kinds {
            let mut convs = Vec::new();
            for (i, (ci, co, kernel, stride, pad)) in shapes(&kind).into_iter().enumerate() {
                let (w, b) = weights(&format!("{tag}.{i}"), co * ci * kernel.0 * kernel.1, co)?;
                convs.push(Conv { co, ci, kernel, stride, pad, w, b });
            }
            nets.push(Net { kind, convs });
        }
        Ok(Self { nets })
    }

    /// `py/ref.py critics-fixture` の重み。
    pub fn from_fixture(f: &Fixture) -> Result<Self> {
        Self::build(|name, _, _| Ok((f.data(&format!("{name}.w"))?, f.data(&format!("{name}.b"))?)))
    }

    /// 計測用の乱数の重み。
    pub fn random(seed: u64) -> Self {
        let mut rng = Rng(seed | 1);
        Self::build(|_, w, b| Ok((rng.vec(w, (b as f32 / w as f32).sqrt().min(0.3)), rng.vec(b, 0.1))))
            .expect("乱数の重みは失敗しない")
    }

    /// 特徴の層の総数(損失の平均に使う)。
    pub fn feature_layers(&self) -> usize {
        self.nets.iter().map(|n| n.convs.len() - 1).sum()
    }
}

impl Net {
    /// 波形を、この識別器の入力(高さ × 幅の1チャンネル)にする。
    pub fn input(&self, wave: &[f32]) -> (Vec<f32>, (usize, usize), Option<Spectrum>) {
        match &self.kind {
            Kind::Period(p) => {
                let h = wave.len().div_ceil(*p);
                let mut x = wave.to_vec();
                x.resize(h * p, 0.0);
                (x, (h, *p), None)
            }
            Kind::Spectrogram(stft) => {
                let s = stft.magnitude(wave);
                (s.magnitude.clone(), (s.frames, s.bins), Some(s))
            }
        }
    }

    pub fn forward(&self, wave: &[f32], col: &mut Vec<f32>) -> Trace {
        let (input, hw, spectrum) = self.input(wave);
        let (mut dims, mut acts, mut out) = (vec![hw], Vec::new(), Vec::new());
        for (i, conv) in self.convs.iter().enumerate() {
            let x = if i == 0 { &input } else { &acts[i - 1] };
            let mut y = Vec::new();
            conv.forward(x, dims[i], &mut y, col);
            dims.push(conv.out(dims[i]));
            if i + 1 == self.convs.len() {
                out = y;
            } else {
                for v in &mut y {
                    *v = if *v > 0.0 { *v } else { SLOPE * *v };
                }
                acts.push(y);
            }
        }
        Trace { input, dims, acts, out, spectrum }
    }

    /// 入力側の勾配を波形側へ戻して `dwave` に足す。
    fn input_backward(&self, trace: &Trace, d: &[f32], dwave: &mut [f32]) {
        match &self.kind {
            Kind::Period(_) => dwave.iter_mut().zip(d).for_each(|(a, b)| *a += b),
            Kind::Spectrogram(stft) => {
                stft.backward(trace.spectrum.as_ref().expect("スペクトログラムの識別器"), d, dwave)
            }
        }
    }
}

impl Critics {
    /// 本物の音声の切り出し `[crops × size]` の特徴。固定した識別器では、声ごとに1回求めれば済む。
    pub fn features(&self, real: &[f32], size: usize) -> Features {
        real.par_chunks_exact(size)
            .map_init(Vec::new, |col, wave| self.nets.iter().map(|net| net.forward(wave, col).acts).collect())
            .collect()
    }

    /// 生成した切り出し `fake`(`[crops × size]`)の損失と、波形への勾配。
    pub fn generator_pass(&self, fake: &[f32], size: usize, real: &Features, weight: f32) -> Pass {
        let crops = fake.len() / size;
        let (nets, layers) = (self.nets.len() as f32, self.feature_layers() as f32);
        let mut grad = vec![0.0; fake.len()];
        let sums: Vec<(f32, f32)> = fake
            .par_chunks_exact(size)
            .zip(grad.par_chunks_exact_mut(size))
            .zip(real)
            .map_init(
                || (Vec::new(), Vec::new(), Vec::new()),
                |(col, d, next), ((wave, dwave), real)| {
                    let (mut adversarial, mut matching) = (0.0, 0.0);
                    for (net, real) in self.nets.iter().zip(real) {
                        let trace = net.forward(wave, col);
                        // 出力の層: mean((f - 1)²) を識別器の数で割る。
                        let scale = 1.0 / (crops * trace.out.len()) as f32 / nets;
                        d.clear();
                        d.extend(trace.out.iter().map(|f| 2.0 * (f - 1.0) * scale));
                        adversarial += trace.out.iter().map(|f| (f - 1.0) * (f - 1.0)).sum::<f32>() * scale;
                        for l in (0..net.convs.len()).rev() {
                            net.convs[l].backward(d, trace.dims[l], next, col);
                            std::mem::swap(d, next);
                            if l == 0 {
                                break;
                            }
                            // 層 l-1 の出力: 特徴の一致の勾配を足し、活性化を通して戻す。
                            let (act, real) = (&trace.acts[l - 1], &real[l - 1]);
                            let scale = 1.0 / (crops * act.len()) as f32 / layers;
                            let mut sum = 0.0;
                            for ((g, a), r) in d.iter_mut().zip(act).zip(real) {
                                let diff = a - r;
                                sum += diff.abs();
                                let sign = if diff > 0.0 {
                                    1.0
                                } else if diff < 0.0 {
                                    -1.0
                                } else {
                                    0.0
                                };
                                *g = (*g + weight * scale * sign) * if *a > 0.0 { 1.0 } else { SLOPE };
                            }
                            matching += sum * scale;
                        }
                        net.input_backward(&trace, d, dwave);
                    }
                    (adversarial, matching)
                },
            )
            .collect();
        Pass { adversarial: sums.iter().map(|s| s.0).sum(), matching: sums.iter().map(|s| s.1).sum(), grad }
    }
}
