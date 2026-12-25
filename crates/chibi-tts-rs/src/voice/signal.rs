// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! The source-filter head's signal processing: the pulse train, the per-frame filters (STFT, response
//! from a cepstrum, inverse STFT), the edge gain and the noise.
use std::f64::consts::PI;

use super::config::Config;
use super::fft::Fft;
use crate::math::{exp, ln, sin_cos};
use crate::simd::*;

const PHASE_STEPS: i64 = 1 << 24;

/// `source` filtered frame by frame: frame f (centred on sample f * hop) is multiplied in the STFT by
/// exp(FFT(cepstrum)), with `cepstrum(f, buffer)` filling the coefficients and `phase(f, k)` an extra
/// rotation per bin; then overlap-added with the window and normalized by its squared sum.
///
/// The frames go in pairs, each signal of one frame in the real part and of the other in the imaginary part of one FFT:
/// the windowed sources, the cepstra, and the filtered spectra transformed back, which are both real. So a pair takes
/// three transforms where a frame took three.
pub fn filter(
    source: &[f32],
    fft: &Fft,
    hop: usize,
    frames: usize,
    cepstrum: impl FnMut(usize, &mut [f32]),
    phase: Option<PhaseRows>,
) -> Vec<f32> {
    widest(Filter { source, fft, hop, frames, cepstrum, phase })
}

struct Filter<'a, F> {
    source: &'a [f32],
    fft: &'a Fft,
    hop: usize,
    frames: usize,
    cepstrum: F,
    phase: Option<PhaseRows>,
}

impl<F: FnMut(usize, &mut [f32])> Work for Filter<'_, F> {
    type Out = Vec<f32>;
    #[inline(always)]
    fn with<L: Lanes>(self) -> Vec<f32> {
        let Filter { source, fft, hop, frames, mut cepstrum, mut phase } = self;
        let size = fft.size;
        let half = size / 2;
        // The real and the imaginary parts before a transform and after it.
        let (mut re, mut im, mut fr, mut fi) =
            (vec![0f32; size], vec![0f32; size], vec![0f32; size], vec![0f32; size]);
        let mut spectra: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0f32; half + 1]);
        let mut cepstra: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0f32; half + 1]);
        let mut sum = vec![0f32; frames.next_multiple_of(2) * hop + size];
        for f in (0..frames).step_by(2) {
            let pair = f + 1 < frames;
            take(source, fft, (f * hop) as isize - half as isize, &mut re);
            if pair {
                take(source, fft, ((f + 1) * hop) as isize - half as isize, &mut im);
            } else {
                im.fill(0.0);
            }
            // The two frames' bins 0..=half, from bins k and size - k of the transforms of both.
            fft.run::<L>([&re, &im], [&mut fr, &mut fi]);
            unpair(&fr, &fi, &mut spectra);
            re.fill(0.0);
            im.fill(0.0);
            cepstrum(f, &mut re);
            if pair {
                cepstrum(f + 1, &mut im);
            }
            fft.run::<L>([&re, &im], [&mut fr, &mut fi]);
            unpair(&fr, &fi, &mut cepstra);
            if let Some(p) = phase.as_mut() {
                p.fill(f);
                if pair {
                    p.fill(f + 1);
                }
            }
            for j in 0..2 {
                if (j == 0 || pair)
                    && let Some(p) = &phase
                {
                    for (a, p) in cepstra[2 * j + 1].iter_mut().zip(&p.rows[(f + j) % 2]) {
                        *a += p;
                    }
                }
                let (x, y) = spectra.split_at_mut(2 * j + 1);
                turn(
                    &mut x[2 * j][..=half],
                    &mut y[0][..=half],
                    &cepstra[2 * j][..=half],
                    &cepstra[2 * j + 1][..=half],
                );
                y[0][0] = 0.0;
                y[0][half] = 0.0;
            }
            // The conjugate of out[0] + i out[1], and of its mirror at size - k, so that the forward transform gives the
            // inverse one's conjugate.
            let [p, q, r, s] = &spectra;
            for k in 0..=half {
                re[k] = p[k] - s[k];
                im[k] = -q[k] - r[k];
            }
            for k in 1..half {
                re[size - k] = p[k] + s[k];
                im[size - k] = q[k] - r[k];
            }
            fft.run::<L>([&re, &im], [&mut fr, &mut fi]);
            let scale = 1.0 / size as f32;
            for ((o, v), w) in sum[f * hop..f * hop + size].iter_mut().zip(&fr).zip(&fft.window) {
                *o += v * scale * w;
            }
            for ((o, v), w) in sum[(f + 1) * hop..(f + 1) * hop + size].iter_mut().zip(&fi).zip(&fft.window) {
                *o -= v * scale * w;
            }
        }
        // The squared windows over sample i, added from the first frame that reaches it.
        let weight = |i: usize| {
            let reaching = (i + 1).saturating_sub(size).div_ceil(hop)..(i / hop + 1).min(frames);
            reaching.fold(0f32, |w, f| w + fft.window[i - f * hop] * fft.window[i - f * hop])
        };
        // The same every hop, but for the ends.
        let inside = size.next_multiple_of(hop)..frames * hop;
        let steady: Vec<f32> = (inside.start..inside.start + hop).map(weight).collect();
        let mut n = 0;
        while n < source.len() {
            let i = n + half;
            if inside.contains(&i)
                && inside.contains(&(i + hop - 1))
                && n + hop <= source.len()
                && i % hop == 0
            {
                sum.copy_within(i..i + hop, n);
                sum[n..n + hop].iter_mut().zip(&steady).for_each(|(v, w)| *v /= w);
                n += hop;
            } else {
                sum[n] = sum[i] / weight(i);
                n += 1;
            }
        }
        sum.truncate(source.len());
        sum
    }
}

/// The windowed samples from `start`, zero outside `source`.
#[inline(always)]
fn take(source: &[f32], fft: &Fft, start: isize, out: &mut [f32]) {
    let first = (-start).clamp(0, out.len() as isize) as usize;
    let last = (source.len() as isize - start).clamp(first as isize, out.len() as isize) as usize;
    out[..first].fill(0.0);
    out[last..].fill(0.0);
    let from = (start + first as isize) as usize;
    for ((o, x), w) in
        out[first..last].iter_mut().zip(&source[from.min(source.len())..]).zip(&fft.window[first..last])
    {
        *o = x * w;
    }
}

#[inline(always)]
fn unpair(re: &[f32], im: &[f32], out: &mut [Vec<f32>; 4]) {
    let size = re.len();
    let half = size / 2;
    let [a, b, c, d] = out;
    let (a, b, c, d) = (&mut a[..=half], &mut b[..=half], &mut c[..=half], &mut d[..=half]);
    (a[0], b[0], c[0], d[0]) = (re[0], 0.0, im[0], 0.0);
    let (rf, rb, jf, jb) = (&re[1..=half], &re[half..size], &im[1..=half], &im[half..size]);
    for k in 0..half {
        let (r, rm, i, im) = (rf[k], rb[half - 1 - k], jf[k], jb[half - 1 - k]);
        a[k + 1] = (r + rm) * 0.5;
        b[k + 1] = (i - im) * 0.5;
        c[k + 1] = (i + im) * 0.5;
        d[k + 1] = (rm - r) * 0.5;
    }
}

/// (x + iy) · exp(gain + i angle)
#[inline(always)]
fn turn(x: &mut [f32], y: &mut [f32], gain: &[f32], angle: &[f32]) {
    for (((x, y), g), t) in x.iter_mut().zip(y).zip(gain).zip(angle) {
        let gain = exp(g.clamp(-14.0, 6.0));
        let (s, c) = sin_cos(*t);
        let (c, s) = (gain * c, gain * s);
        let (a, b) = (*x, *y);
        *x = a * c - b * s;
        *y = a * s + b * c;
    }
}

/// model.pulse_train: a band-limited pulse train with unit power, the frequency interpolated between
/// frames in the log domain, the phase carried across frames in 24-bit fractions of a cycle.
pub fn pulse_train(f0: &[f32], sample_rate: f32, hop: usize, limit: f32) -> Vec<f32> {
    widest(Loops(|| pulses(f0, sample_rate, hop, limit)))
}

#[inline(always)]
fn pulses(f0: &[f32], sample_rate: f32, hop: usize, limit: f32) -> Vec<f32> {
    let frames = f0.len();
    let knots: Vec<f32> = (0..=frames).map(|i| f0[i.min(frames - 1)].max(1.0).ln()).collect();
    let two_pi = (2.0 * PI) as f32;
    let top = limit * sample_rate;
    let mut out = vec![0f32; frames * hop];
    let (mut frequency, mut within) = (vec![0f32; hop], vec![0f32; hop]);
    let mut carried: i64 = 0;
    for t in 0..frames {
        let start = carried.rem_euclid(PHASE_STEPS) as f32 / PHASE_STEPS as f32;
        for (j, f) in frequency.iter_mut().enumerate() {
            let ramp = j as f32 / hop as f32;
            *f = exp(knots[t] * (1.0 - ramp) + knots[t + 1] * ramp);
        }
        // The cycles within the frame are added in f64 and each sum rounded to f32, as PyTorch's cumsum does on the CPU.
        // Added in f32, a steady F0 put each frame's end 20 to 84 of 2^24 steps off PyTorch's, the same way every frame,
        // and the audio of a monotone fell from 56 to 35 dB SNR between its first and last quarter (2026-11-24).
        let mut sum = 0f64;
        for (w, f) in within.iter_mut().zip(&frequency) {
            sum += f64::from(f / sample_rate);
            *w = sum as f32;
        }
        // Apart from the sum, so that this loop becomes SIMD.
        for ((o, &w), &f) in out[t * hop..(t + 1) * hop].iter_mut().zip(&within).zip(&frequency) {
            let cycles = w + start;
            let theta = two_pi * (cycles - cycles.floor());
            let harmonics = (top / f).max(1.0);
            let whole = harmonics.floor();
            let below = 2.0 * sin_cos(theta / 2.0).0;
            let peak = sin_cos((whole + 0.5) * theta).0 / below - 0.5;
            let core = if below.abs() < 1e-6 { whole } else { peak };
            *o = (core + (harmonics - whole) * sin_cos((whole + 1.0) * theta).1) * (2.0 / harmonics).sqrt();
        }
        let within = within[hop - 1];
        carried += ((within - within.floor()) * PHASE_STEPS as f32).round_ties_even() as i64;
    }
    out
}

/// model.edge_gain for one utterance: silence in the first quarter of the leading edge token's frames
/// and a raised-cosine rise in its second, the mirror image at the end.
pub fn edge_gain(audio: &mut [f32], lead: usize, trail: usize, hop: usize) {
    let quarter_lead = (lead * hop) as f32 / 4.0;
    let quarter_trail = (trail * hop) as f32 / 4.0;
    let end = audio.len() as f32;
    let rise = |x: f32| 0.5 - 0.5 * (std::f32::consts::PI * x.clamp(0.0, 1.0)).cos();
    for (n, v) in audio.iter_mut().enumerate() {
        let position = n as f32;
        let up = if quarter_lead > 0.0 { (position - quarter_lead) / quarter_lead.max(1.0) } else { 1.0 };
        let down = if quarter_trail > 0.0 {
            (end - quarter_trail - position) / quarter_trail.max(1.0)
        } else {
            end - position
        };
        // rise(1) is exactly 1 in float32, so the samples away from both edges stay as they are.
        if up >= 1.0 && down >= 1.0 {
            continue;
        }
        *v *= rise(up) * rise(down);
    }
}

/// Values `first..first + count` of standard normal noise from a small counter-based generator (not PyTorch's): value 2k and 2k + 1 from Box and Muller's
/// transform of uniform values 2k and 2k + 1, in float32.
pub fn gaussian(first: usize, count: usize, seed: u32) -> Vec<f32> {
    widest(Loops(|| normal(first, count, seed)))
}

#[inline(always)]
fn normal(first: usize, count: usize, seed: u32) -> Vec<f32> {
    let skip = first % 2;
    let base = first / 2;
    let count = count + skip;
    // Uniform value k, in [0, 1) with 24 bits, so that 1 - u is never 0.
    let uniform = |k: u32| {
        let state = seed.wrapping_add(0x9E37_79B9).wrapping_add(0x6D2B_79F5u32.wrapping_mul(k + 1));
        let mut z = (state ^ (state >> 15)).wrapping_mul(state | 1);
        z ^= z.wrapping_add((z ^ (z >> 7)).wrapping_mul(z | 61));
        ((z ^ (z >> 14)) >> 8) as i32 as f32 * (1.0 / 16_777_216.0)
    };
    let two_pi = (2.0 * PI) as f32;
    let mut out = vec![0f32; count.next_multiple_of(2)];
    for (k, pair) in out.chunks_exact_mut(2).enumerate() {
        let k = k + base;
        let radius = (-2.0 * ln(1.0 - uniform(2 * k as u32))).sqrt();
        let (sin, cos) = sin_cos(two_pi * uniform(2 * k as u32 + 1));
        pair[0] = radius * cos;
        pair[1] = radius * sin;
    }
    out.truncate(count);
    if skip == 1 {
        out.remove(0);
    }
    out
}

/// model.phase_field: white noise [steps, bins] smoothed over time with a unit-norm Hann kernel, scaled by the voice's
/// depth and ramped in over the frequencies. It is made a step at a time, keeping only the rows under the kernel.
pub struct PhaseRows {
    seed: u32,
    bins: usize,
    depth: f32,
    kernel: Vec<f32>,
    ramp: Vec<f32>,
    /// Row r of the white noise is at r % kernel.len().
    ring: Vec<Vec<f32>>,
    made: usize,
    rows: [Vec<f32>; 2],
}

impl PhaseRows {
    pub fn new(c: &Config, depth: f32, seed: u32) -> Self {
        let (bins, width) = (c.synth_fft / 2 + 1, 2 * c.phase_smooth + 1);
        let hz = c.sample_rate / c.synth_fft as f32;
        let kernel: Vec<f64> =
            (1..=width).map(|n| 0.5 - 0.5 * (2.0 * PI * n as f64 / (width + 2) as f64).cos()).collect();
        let norm = kernel.iter().map(|k| k * k).sum::<f64>().sqrt();
        let kernel: Vec<f32> = kernel.iter().map(|k| (k / norm) as f32).collect();
        let ramp = (0..bins)
            .map(|k| ((k as f32 * hz - c.phase_start) / (c.phase_full - c.phase_start)).clamp(0.0, 1.0))
            .collect();
        PhaseRows {
            seed,
            bins,
            depth,
            kernel,
            ramp,
            ring: vec![Vec::new(); width],
            made: 0,
            rows: [vec![0.0; bins], vec![0.0; bins]],
        }
    }

    /// Step `s` into rows[s % 2]; the steps come in order.
    fn fill(&mut self, s: usize) {
        let (width, bins) = (self.kernel.len(), self.bins);
        while self.made < s + width {
            self.ring[self.made % width] = gaussian(self.made * bins, bins, self.seed);
            self.made += 1;
        }
        let out = &mut self.rows[s % 2];
        out.fill(0.0);
        for (j, weight) in self.kernel.iter().enumerate() {
            for (o, w) in out.iter_mut().zip(&self.ring[(s + j) % width]) {
                *o += weight * w;
            }
        }
        for (o, r) in out.iter_mut().zip(&self.ramp) {
            *o *= self.depth * r;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_has_zero_mean_and_unit_variance() {
        let noise = gaussian(0, 1_000_001, 7);
        assert_eq!(noise.len(), 1_000_001);
        let n = noise.len() as f64;
        let mean = noise.iter().map(|&v| v as f64).sum::<f64>() / n;
        let variance = noise.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
        let tails = noise.iter().filter(|v| v.abs() > 3.0).count() as f64 / n;
        assert!(mean.abs() < 0.005 && (variance - 1.0).abs() < 0.01, "mean {mean}, variance {variance}");
        // P(|z| > 3) of a standard normal is 0.0027.
        assert!((tails - 0.0027).abs() < 0.0005, "{tails} beyond 3");
    }
}
