//! 識別器8個(周期5、スペクトログラム3)の、生成側の計算。
//!
//! 識別器は固定で、本物の音声の側の特徴は先に求めておく。1回の計算は、生成した波形の切り出しを8個に通し、
//! 敵対的損失と特徴の一致の損失を求め、波形への勾配を返すところまで。定義は chibi-tts の `losses.py`。

use std::sync::Mutex;

use anyhow::Result;
use rayon::prelude::*;

use crate::Rng;
use crate::conv::Conv;
use crate::direct::{Direct, Plane};
use crate::fixture::Fixture;
use crate::simd::{Buf, Simd};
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
    /// PyTorch の並びの重み。GPU 版が使う。
    pub convs: Vec<Conv>,
    /// CPU 版が使う形にした、同じ層。
    layers: Vec<Direct>,
    /// 使い終わった作業用の場所。次の切り出しで使い回す。
    spare: Mutex<Vec<Work>>,
}

pub struct Critics {
    pub nets: Vec<Net>,
}

/// 識別器1個に波形1本を通すときの、作業用の場所。
#[derive(Default)]
struct Work {
    input: Buf,
    /// 層ごとの出力(活性化のあと)。最後は出力の層で、活性化はない。
    acts: Vec<Buf>,
    /// 層の出力側と入力側の勾配。
    d: Buf,
    next: Buf,
}

/// 本物の音声の側の特徴。`[切り出し][識別器][層]`。
pub type Features = Vec<Vec<Vec<Buf>>>;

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
            // 周期の識別器は幅が周期(2〜11)しかないので、縦と横を入れ替えて、長いほうを横にする。
            let swapped = matches!(kind, Kind::Period(_));
            let slope = |i: usize| if i + 1 == convs.len() { 1.0 } else { SLOPE };
            let layers = convs
                .iter()
                .enumerate()
                .map(|(i, conv)| Direct::new(conv, swapped, slope(i), Simd::best()))
                .collect();
            nets.push(Net { kind, convs, layers, spare: Mutex::default() });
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

    /// 波形を、余白つきの並びの入力にする。周期の識別器では `[周期][時刻]`。
    fn padded_input(&self, wave: &[f32], x: &mut Buf) -> (Plane, Option<Spectrum>) {
        match &self.kind {
            Kind::Period(p) => {
                let plane = Plane { h: *p, w: wave.len().div_ceil(*p), c: 1 };
                x.reshape(plane.len());
                for r in 0..*p {
                    let row = &mut x[plane.inner(r)];
                    row.fill(0.0);
                    row.iter_mut().zip(wave[r..].iter().step_by(*p)).for_each(|(x, v)| *x = *v);
                }
                (plane, None)
            }
            Kind::Spectrogram(stft) => {
                let s = stft.magnitude(wave);
                let plane = Plane { h: s.frames, w: s.bins, c: 1 };
                x.reshape(plane.len());
                for (r, row) in s.magnitude.chunks_exact(s.bins).enumerate() {
                    x[plane.inner(r)].copy_from_slice(row);
                }
                (plane, Some(s))
            }
        }
    }

    /// 全層を通す。`planes[l]` は層 `l` の入力の並びで、最後は出力の並び。
    fn forward(&self, wave: &[f32], work: &mut Work) -> (Vec<Plane>, Option<Spectrum>) {
        let (plane, spectrum) = self.padded_input(wave, &mut work.input);
        let mut planes = vec![plane];
        work.acts.resize_with(self.layers.len(), Buf::default);
        for (l, layer) in self.layers.iter().enumerate() {
            let hw = (planes[l].h, planes[l].w);
            let to = layer.planes(hw).1;
            let (before, after) = work.acts.split_at_mut(l);
            after[0].reshape(to.len());
            layer.forward(before.last().unwrap_or(&work.input), hw, &mut after[0]);
            planes.push(to);
        }
        (planes, spectrum)
    }

    /// 入力側の勾配を波形側へ戻して `dwave` に足す。
    fn input_backward(&self, plane: Plane, spectrum: Option<&Spectrum>, d: &[f32], dwave: &mut [f32]) {
        match &self.kind {
            Kind::Period(p) => {
                for r in 0..*p {
                    let row = &d[plane.inner(r)];
                    dwave[r..].iter_mut().step_by(*p).zip(row).for_each(|(a, b)| *a += b);
                }
            }
            Kind::Spectrogram(stft) => {
                let flat: Vec<f32> = (0..plane.h).flat_map(|r| &d[plane.inner(r)]).copied().collect();
                stft.backward(spectrum.expect("スペクトログラムの識別器"), &flat, dwave)
            }
        }
    }

    /// 切り出し1つの損失と、波形への勾配。`total` は (切り出しの数、識別器の数、特徴の層の総数)。
    fn generator_pass(
        &self,
        wave: &[f32],
        real: &[Buf],
        weight: f32,
        (crops, nets, layers): (usize, usize, usize),
    ) -> (f32, f32, Vec<f32>) {
        let mut work = self.spare.lock().unwrap().pop().unwrap_or_default();
        let (planes, spectrum) = self.forward(wave, &mut work);
        let last = self.layers.len();
        // 出力の層: mean((f - 1)²) を識別器の数で割る。
        let (plane, out) = (planes[last], &work.acts[last - 1]);
        let scale = 1.0 / (crops * plane.h * plane.w) as f32 / nets as f32;
        work.d.reshape(plane.len());
        let mut adversarial = 0.0;
        for r in 0..plane.h {
            for (d, f) in work.d[plane.inner(r)].iter_mut().zip(&out[plane.inner(r)]) {
                *d = 2.0 * (f - 1.0) * scale;
                adversarial += (f - 1.0) * (f - 1.0) * scale;
            }
        }
        plane.clear_sides(&mut work.d);
        let mut matching = 0.0;
        for l in (0..last).rev() {
            let plane = planes[l];
            work.next.reshape(plane.len());
            self.layers[l].backward(&work.d, (plane.h, plane.w), &mut work.next);
            std::mem::swap(&mut work.d, &mut work.next);
            if l == 0 {
                break;
            }
            plane.clear_sides(&mut work.d);
            // 層 l-1 の出力: 特徴の一致の勾配を足し、活性化を通して戻す。余白はどれも 0 なので、まとめて計算してよい。
            let scale = 1.0 / (crops * plane.h * plane.w * plane.c) as f32 / layers as f32;
            matching += scale * match_features(&mut work.d, &work.acts[l - 1], &real[l - 1], weight * scale);
        }
        let mut dwave = vec![0.0; wave.len()];
        self.input_backward(planes[0], spectrum.as_ref(), &work.d, &mut dwave);
        self.spare.lock().unwrap().push(work);
        (adversarial, matching, dwave)
    }
}

/// `d = (d + step * sign(act - real)) * 活性化の傾き`。返すのは `|act - real|` の和。
fn match_features(d: &mut [f32], act: &[f32], real: &[f32], step: f32) -> f32 {
    let mut sums = [0.0f32; 16];
    for ((d, a), r) in d.chunks_exact_mut(16).zip(act.chunks_exact(16)).zip(real.chunks_exact(16)) {
        for k in 0..16 {
            let diff = a[k] - r[k];
            sums[k] += diff.abs();
            let sign = if diff == 0.0 { 0.0 } else { step.copysign(diff) };
            d[k] = (d[k] + sign) * if a[k] > 0.0 { 1.0 } else { SLOPE };
        }
    }
    sums.iter().sum()
}

impl Critics {
    /// 本物の音声の切り出し `[crops × size]` の特徴。固定した識別器では、声ごとに1回求めれば済む。
    pub fn features(&self, real: &[f32], size: usize) -> Features {
        let one = |net: &Net, wave: &[f32]| {
            let mut work = Work::default();
            net.forward(wave, &mut work);
            work.acts.pop();
            work.acts
        };
        real.par_chunks_exact(size)
            .map(|wave| self.nets.par_iter().map(|net| one(net, wave)).collect())
            .collect()
    }

    /// 生成した切り出し `fake`(`[crops × size]`)の損失と、波形への勾配。
    pub fn generator_pass(&self, fake: &[f32], size: usize, real: &Features, weight: f32) -> Pass {
        let total = (fake.len() / size, self.nets.len(), self.feature_layers());
        let mut grad = vec![0.0; fake.len()];
        // 切り出しと識別器の組ごとに分ける。コアの速さがそろっていなくても、手の空いたコアが次を取る。
        let sums: Vec<(f32, f32)> = fake
            .par_chunks_exact(size)
            .zip(grad.par_chunks_exact_mut(size))
            .zip(real)
            .map(|((wave, dwave), real)| {
                let parts: Vec<_> = self
                    .nets
                    .par_iter()
                    .zip(real)
                    .map(|(net, real)| net.generator_pass(wave, real, weight, total))
                    .collect();
                let mut sum = (0.0, 0.0);
                for (adversarial, matching, d) in parts {
                    sum = (sum.0 + adversarial, sum.1 + matching);
                    dwave.iter_mut().zip(d).for_each(|(a, b)| *a += b);
                }
                sum
            })
            .collect();
        Pass { adversarial: sums.iter().map(|s| s.0).sum(), matching: sums.iter().map(|s| s.1).sum(), grad }
    }
}
