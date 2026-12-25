// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! chibi-tts: ChibiTTS.synthesize for one utterance.
//!
//! 1. The encoder, a Transformer, gives each symbol a vector, and the duration predictor its frames.
//! 2. Two more over the frames give F0, voicing and energy, then the features of the source-filter head.
//! 3. The head filters a pulse train and noise frame by frame.
pub mod config;
mod fft;
mod signal;

use self::config::Config;
use self::fft::Fft;
use self::signal::{PhaseRows, edge_gain, filter, gaussian, pulse_train};
use crate::gguf::Gguf;
use crate::load::Loader;
use crate::matrix::{Linear, Precision, accumulate, by_inputs};
use crate::nn::{Memory, Norm, add, gelu};
use crate::simd::{Lanes, Work, widest};
use crate::weights::Weights;
use crate::{Error, Utterance};

/// Taps of the duration predictor's convolutions.
const TAPS: usize = 3;

/// Rows the wide layer works on at once.
const CHUNK: usize = 192;

struct Block {
    norm1: Norm,
    qkv: Linear,
    out: Linear,
    norm2: Norm,
    /// [taps, channels], and the bias
    depthwise: (Vec<f32>, Vec<f32>),
    expand: Linear,
    project: Linear,
}

struct Stack {
    blocks: Vec<Block>,
    norm: Norm,
}

/// A convolution along rows.
struct Conv {
    /// [taps, inputs, outputs]
    w: Vec<f32>,
    bias: Vec<f32>,
    inputs: usize,
}

pub struct Model {
    pub config: Config,
    tokens: Weights,
    stress: Weights,
    voices: Weights,
    frame_voices: Weights,
    encoder: Stack,
    duration: (Conv, Norm, Conv, Norm, Linear),
    frame_position: Linear,
    prosody_stack: Stack,
    prosody_head: Linear,
    prosody_projection: Linear,
    acoustic_stack: Stack,
    harmonic: Linear,
    noise: Linear,
    synth_fft: Fft,
    noise_fft: Fft,
}

fn conv(l: &Loader, name: &str, inputs: usize, outputs: usize) -> Result<Conv, String> {
    let w = l.file.tensor(&format!("{name}.weight"), &[outputs, TAPS * inputs])?;
    let bias = l.floats(&format!("{name}.bias"), &[outputs])?;
    Ok(Conv { w: by_inputs(w, TAPS * inputs, outputs), bias, inputs })
}

fn stack(l: &Loader, name: &str, layers: usize, c: &Config) -> Result<Stack, String> {
    let (d, ff) = (c.channels, c.feedforward);
    let block = |k: usize| {
        let at = format!("{name}.blocks.{k}");
        let kernel = l.file.tensor(&format!("{at}.depthwise.weight"), &[d, c.kernel])?;
        Ok(Block {
            norm1: l.norm(&format!("{at}.norm1"), d)?,
            qkv: l.linear(&format!("{at}.attention.qkv"), d, 3 * d)?,
            out: l.linear(&format!("{at}.attention.out"), d, d)?,
            norm2: l.norm(&format!("{at}.norm2"), d)?,
            depthwise: (by_inputs(kernel, c.kernel, d), l.floats(&format!("{at}.depthwise.bias"), &[d])?),
            expand: l.linear(&format!("{at}.expand"), d, ff)?,
            project: l.linear(&format!("{at}.project"), ff, d)?,
        })
    };
    let blocks = (0..layers).map(block).collect::<Result<_, String>>()?;
    Ok(Stack { blocks, norm: l.norm(&format!("{name}.norm"), d)? })
}

impl Model {
    pub fn new(file: &Gguf, precision: Precision) -> Result<Self, String> {
        let c = Config::read(file)?;
        let l = Loader { file, precision };
        let (d, predictor, voices) = (c.channels, c.predictor, c.voices.len());
        Ok(Model {
            tokens: l.table("tokens.weight", c.symbols.len(), d)?,
            stress: l.table("stress.weight", c.pitch_values, d)?,
            voices: l.table("voices.weight", voices, d)?,
            frame_voices: l.table("frame_voices.weight", voices, d)?,
            encoder: stack(&l, "encoder", c.encoder_layers, &c)?,
            duration: (
                conv(&l, "duration.conv1", d, predictor)?,
                l.norm("duration.norm1", predictor)?,
                conv(&l, "duration.conv2", predictor, predictor)?,
                l.norm("duration.norm2", predictor)?,
                l.linear("duration.out", predictor, 2)?,
            ),
            frame_position: l.linear("frame_position", 3, d)?,
            prosody_stack: stack(&l, "prosody_stack", c.prosody_layers, &c)?,
            prosody_head: l.linear("prosody_head", d, 3)?,
            prosody_projection: l.linear("prosody_projection", 3, d)?,
            acoustic_stack: stack(&l, "acoustic_stack", c.acoustic_layers, &c)?,
            harmonic: l.linear("vocoder.harmonic", d, c.cep_causal + c.cep_anti + c.hop / c.synth_hop)?,
            noise: l.linear("vocoder.noise", d, c.noise_cep + c.hop / c.noise_hop)?,
            synth_fft: Fft::new(c.synth_fft),
            noise_fft: Fft::new(c.noise_fft),
            config: c,
        })
    }

    fn attention(&self, x: Vec<f32>, rows: usize, block: &Block, table: &[(f32, f32)]) -> Vec<f32> {
        let d = self.config.channels;
        let width = d / self.config.heads;
        let qkv = block.qkv.apply(&x, rows);
        drop(x);
        let mut mixed = vec![0f32; rows * d];
        let mut q = vec![0f32; rows.next_multiple_of(4) * width];
        let mut key = vec![0f32; width];
        let mut memory = Memory::new(rows, width);
        for h in (0..d).step_by(width) {
            for (t, line) in qkv.chunks_exact(3 * d).enumerate() {
                let angles = &table[t * width / 2..(t + 1) * width / 2];
                rotate(&line[h..h + width], angles, &mut q[t * width..(t + 1) * width]);
                rotate(&line[d + h..d + h + width], angles, &mut key);
                memory.set(t, &key, &line[2 * d + h..2 * d + h + width]);
            }
            memory.attend(&q, rows, |t, row| mixed[t * d + h..t * d + h + width].copy_from_slice(row));
        }
        drop(qkv);
        block.out.apply(&mixed, rows)
    }

    fn stack(&self, stack: &Stack, mut x: Vec<f32>, rows: usize) -> Vec<f32> {
        let d = self.config.channels;
        let width = d / self.config.heads;
        // model.rotary_table, in float32 as PyTorch computes it: the cosine and sine of each angle.
        let inverse: Vec<f32> =
            (0..width / 2).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / width as f32)).collect();
        let angles = |of: fn(f32) -> f32| {
            let of_row = |t: usize| inverse.iter().map(move |inv| of(t as f32 * inv));
            (0..rows).flat_map(of_row).collect::<Vec<f32>>()
        };
        // One after the other: taken together, the two can differ in the last bit from build to build.
        let table: Vec<(f32, f32)> = angles(f32::cos).into_iter().zip(angles(f32::sin)).collect();
        for block in &stack.blocks {
            let y = self.attention(block.norm1.of(&x), rows, block, &table);
            add(&mut x, &y);
            let near = depthwise(&block.norm2.of(&x), &block.depthwise.0, &block.depthwise.1);
            for (x, near) in x.chunks_mut(CHUNK * d).zip(near.chunks(CHUNK * d)) {
                let rows = x.len() / d;
                let mut wide = block.expand.apply(near, rows);
                gelu(&mut wide);
                add(x, &block.project.apply(&wide, rows));
            }
        }
        stack.norm.apply(&mut x);
        x
    }

    /// Speech for one utterance, edge tokens included, and the frames of each token.
    pub fn synthesize(
        &self,
        u: &Utterance,
        voice: usize,
        speed: f32,
    ) -> Result<(Vec<f32>, Vec<usize>), Error> {
        let c = &self.config;
        let (ids, n, d) = (&u.ids, u.ids.len(), c.channels);
        if n > c.max_tokens {
            return Err(Error::TooLong);
        }
        if n == 0 || u.pitch.len() != n || voice >= c.voices.len() {
            return Err(Error::Other("expected ids, as many pitch marks, and a known voice".into()));
        }
        if ids.iter().any(|&i| i >= c.symbols.len()) || u.pitch.iter().any(|&p| p >= c.pitch_values) {
            return Err(Error::Other("an id or a pitch mark is out of range".into()));
        }
        if !(0.25..=4.0).contains(&speed) {
            return Err(Error::Other("the speed must be between 0.25 and 4".into()));
        }
        let mut x = vec![0f32; n * d];
        for (t, line) in x.chunks_exact_mut(d).enumerate() {
            self.tokens.row(ids[t], line);
            self.stress.add(u.pitch[t], line);
            self.voices.add(voice, line);
        }
        let hidden = self.stack(&self.encoder, x, n);
        let durations = self.durations(&hidden, ids, speed);
        let frames: usize = durations.iter().sum();
        if frames > c.max_frames {
            return Err(Error::TooLong);
        }
        let mut place = Vec::with_capacity(frames * 3);
        let mut owner = Vec::with_capacity(frames);
        for (t, &count) in durations.iter().enumerate() {
            for k in 0..count {
                owner.push(t);
                let relative = (k as f32 + 0.5) / count as f32;
                place.extend_from_slice(&[relative, 1.0 - relative, (count as f32).ln_1p() / 4.0]);
            }
        }
        let mut x = self.frame_position.apply(&place, frames);
        let mut frame_voice = vec![0f32; d];
        self.frame_voices.row(voice, &mut frame_voice);
        for (line, &t) in x.chunks_exact_mut(d).zip(&owner) {
            for ((x, h), v) in line.iter_mut().zip(&hidden[t * d..]).zip(&frame_voice) {
                *x += h + v;
            }
        }
        let melody = self.stack(&self.prosody_stack, x, frames);
        // Each frame's log(F0 / reference), voicing and energy.
        let mut prosody = self.prosody_head.apply(&melody, frames);
        let mut f0 = Vec::with_capacity(frames);
        for (p, &t) in prosody.chunks_exact_mut(3).zip(&owner) {
            f0.push((c.pitch_reference * p[0].exp()).clamp(c.f0_min, c.f0_max));
            p[0] = p[0].clamp(-2.0, 1.8);
            p[1] = if c.vowels[ids[t]] || p[1] > 0.0 { 1.0 } else { 0.0 };
            p[2] = p[2].clamp(-4.5, 3.0);
        }
        let mut x = self.prosody_projection.apply(&prosody, frames);
        add(&mut x, &melody);
        drop((melody, hidden));
        let acoustic = self.stack(&self.acoustic_stack, x, frames);
        let mut audio = self.vocode(acoustic, &f0, voice);
        let lead = if c.edges[ids[0]] { durations[0] } else { 0 };
        let trail = if c.edges[ids[n - 1]] { durations[n - 1] } else { 0 };
        edge_gain(&mut audio, lead, trail, c.hop);
        Ok((audio, durations))
    }

    /// The frames of each token. A token that is neither a phone nor an edge is dropped unless the model keeps it.
    fn durations(&self, hidden: &[f32], ids: &[usize], speed: f32) -> Vec<usize> {
        let c = &self.config;
        let (conv1, norm1, conv2, norm2, out) = &self.duration;
        let mut x = convolve(hidden, conv1);
        gelu(&mut x);
        norm1.apply(&mut x);
        let mut x = convolve(&x, conv2);
        gelu(&mut x);
        norm2.apply(&mut x);
        // log(1 + frames) and the logit of a pause's presence
        let predicted = out.apply(&x, ids.len());
        let frames = |d: &[f32], id: usize| {
            let frames = (d[0].clamp(0.0, 400f32.ln_1p()).exp_m1() / speed).round_ties_even().max(1.0);
            if c.phones[id] || c.edges[id] || d[1] > 0.0 { frames as usize } else { 0 }
        };
        predicted.chunks_exact(2).zip(ids).map(|(d, &id)| frames(d, id)).collect()
    }

    /// The source-filter head: a pulse train through each frame's harmonic filter, plus noise through its noise filter.
    fn vocode(&self, acoustic: Vec<f32>, f0: &[f32], voice: usize) -> Vec<f32> {
        const SEED: u32 = 0;
        let c = &self.config;
        let frames = f0.len();
        let lifter = |i: usize| if i == 0 { 2.0 } else { 1.0 / (1.0 + i as f32 / 4.0) };
        let h = self.harmonic.apply(&acoustic, frames);
        let g = self.noise.apply(&acoustic, frames);
        drop(acoustic);
        let (width, steps, split) = (self.harmonic.outputs, c.hop / c.synth_hop, c.cep_causal + c.cep_anti);
        let depth = c.phase_noise[voice];
        let phase = (depth > 0.0).then(|| PhaseRows::new(c, depth, SEED.wrapping_add(104_729)));
        let pulses = pulse_train(f0, c.sample_rate, c.hop, c.harmonic_limit);
        let harmonic = |f: usize, cepstrum: &mut [f32]| {
            let step = f.min(steps * frames - 1);
            let here = &h[step / steps * width..][..width];
            let next = &h[((step + 1) / steps).min(frames - 1) * width..][..width];
            for i in 0..c.cep_causal {
                cepstrum[i] = 0.5 * (here[i] + next[i]) * lifter(i);
            }
            for i in 0..c.cep_anti {
                let at = c.cep_causal + i;
                cepstrum[c.synth_fft - 1 - i] = 0.5 * (here[at] + next[at]) * lifter(i + 1);
            }
            cepstrum[0] += here[split + step % steps];
        };
        let mut audio = filter(&pulses, &self.synth_fft, c.synth_hop, steps * frames + 3, harmonic, phase);
        drop((h, pulses));
        let (width, steps) = (self.noise.outputs, c.hop / c.noise_hop);
        let breath = |f: usize, cepstrum: &mut [f32]| {
            let step = f.min(steps * frames - 1);
            let here = &g[step / steps * width..][..width];
            for i in 0..c.noise_cep {
                cepstrum[i] = here[i] * lifter(i);
            }
            cepstrum[0] += here[c.noise_cep + step % steps];
        };
        let white = gaussian(0, frames * c.hop, SEED);
        add(&mut audio, &filter(&white, &self.noise_fft, c.noise_hop, steps * frames + 3, breath, None));
        audio
    }
}

/// Each pair of x turned by its angle, given as cosine and sine.
fn rotate(x: &[f32], angles: &[(f32, f32)], out: &mut [f32]) {
    for ((out, x), (cos, sin)) in out.chunks_exact_mut(2).zip(x.chunks_exact(2)).zip(angles) {
        out[0] = x[0] * cos - x[1] * sin;
        out[1] = x[0] * sin + x[1] * cos;
    }
}

/// Depthwise convolution along rows with w[taps, channels], zero padded to keep the length.
fn depthwise(x: &[f32], w: &[f32], bias: &[f32]) -> Vec<f32> {
    widest(Depthwise { x, w, bias })
}

struct Depthwise<'a> {
    x: &'a [f32],
    w: &'a [f32],
    bias: &'a [f32],
}

impl Work for Depthwise<'_> {
    type Out = Vec<f32>;
    #[inline(always)]
    fn with<L: Lanes>(self) -> Vec<f32> {
        let Depthwise { x, w, bias } = self;
        let d = bias.len();
        let (rows, taps) = (x.len() / d, w.len() / d);
        let reach = taps / 2;
        assert!(d.is_multiple_of(L::N));
        let mut y = vec![0f32; rows * d];
        for (t, y) in y.chunks_exact_mut(d).enumerate() {
            // Tap k reads row t + k - reach.
            let within = reach.saturating_sub(t)..taps.min(rows + reach - t);
            for i in (0..d).step_by(L::N) {
                let at = |of: &[f32], row: usize| unsafe { L::read(of[row * d + i..][..L::N].as_ptr()) };
                let mut sum = at(bias, 0);
                for k in within.clone() {
                    sum = sum.add(at(x, t + k - reach).mul(at(w, k)));
                }
                unsafe { sum.write(y[i..i + L::N].as_mut_ptr()) };
            }
        }
        y
    }
}

/// Convolution along rows, zero padded to keep the length, as one product a tap.
fn convolve(x: &[f32], conv: &Conv) -> Vec<f32> {
    let (inputs, outputs) = (conv.inputs, conv.bias.len());
    let (rows, reach) = (x.len() / inputs, TAPS / 2);
    let mut y = conv.bias.repeat(rows);
    for (k, w) in conv.w.chunks_exact(inputs * outputs).enumerate() {
        // Output row t reads input row t + k - reach.
        let (to, from) = (reach.saturating_sub(k), k.saturating_sub(reach));
        let count = rows.saturating_sub(to.max(from));
        if count > 0 {
            accumulate(&x[from * inputs..], w, count, inputs, outputs, &mut y[to * outputs..]);
        }
    }
    y
}
