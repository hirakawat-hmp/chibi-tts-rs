// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! chibi-yomi: the reading and pitch accent of a Japanese sentence, as infer.py's Reader reads it:
//!
//! 1. A character Transformer (norm_first, ReLU) gives each character a vector.
//! 2. The reading head spreads each character over K slots, runs a slot Transformer and an output layer, and reads the
//!    kana greedily as CTC does.
//! 3. The kana are split into morae (text.py's split_moras), and the accent head, a Transformer decoder over the morae
//!    that attends to the characters, gives each mora whether the pitch falls after it, the boundary after it and whether
//!    it is long.
//! 4. The readings are put together as text.py's assemble does: no mark for a flat phrase, a final ' for a fall after
//!    the phrase's last mora.
pub mod layer1;
pub mod words;

use std::collections::{HashMap, HashSet};

use crate::Error;
use crate::gguf::Gguf;
use crate::load::Loader;
use crate::matrix::{Linear, Precision};
use crate::nn::{Memory, Norm, add, argmax};
use crate::weights::Weights;

const ARCH: &str = "chibi-yomi";
const MARKS: [char; 4] = ['\'', '/', '_', '？'];
const SMALL: &str = "ァィゥェォャュョヮ";

pub struct Output {
    /// The readings with their marks: ' after a mora the pitch falls after, / and _ between phrases.
    pub tokens: String,
    /// Whether each mora is long.
    pub long: Vec<bool>,
}

/// nn.MultiheadAttention over the sequence itself.
struct SelfAttention {
    /// The queries, keys and values of a row, one after another.
    qkv: Linear,
    out: Linear,
    heads: usize,
}

/// The same from one sequence to another.
struct CrossAttention {
    q: Linear,
    kv: Linear,
    out: Linear,
    heads: usize,
}

/// `queries` is [n, stride], the keys and then the values in [m, kv_stride]; each starts its row with the d values it is of.
fn attend(q: &[f32], q_stride: usize, kv: &[f32], kv_stride: usize, d: usize, heads: usize) -> Vec<f32> {
    let (n, m, width) = (q.len().div_ceil(q_stride), kv.len().div_ceil(kv_stride), d / heads);
    let mut out = vec![0f32; n * d];
    let mut queries = vec![0f32; n.next_multiple_of(4) * width];
    let mut memory = Memory::new(m, width);
    for h in (0..d).step_by(width) {
        for (line, q) in queries.chunks_exact_mut(width).zip(q.chunks(q_stride)) {
            line.copy_from_slice(&q[h..h + width]);
        }
        for (j, kv) in kv.chunks(kv_stride).enumerate() {
            memory.set(j, &kv[h..h + width], &kv[d + h..d + h + width]);
        }
        memory.attend(&queries, n, |i, row| out[i * d + h..i * d + h + width].copy_from_slice(row));
    }
    out
}

impl SelfAttention {
    fn apply(&self, x: &[f32], n: usize) -> Vec<f32> {
        let d = self.out.outputs;
        let qkv = self.qkv.apply(x, n);
        self.out.apply(&attend(&qkv, 3 * d, &qkv[d..], 3 * d, d, self.heads), n)
    }
}

impl CrossAttention {
    fn apply(&self, x: &[f32], n: usize, memory: &[f32], m: usize) -> Vec<f32> {
        let d = self.out.outputs;
        self.out.apply(&attend(&self.q.apply(x, n), d, &self.kv.apply(memory, m), 2 * d, d, self.heads), n)
    }
}

/// TransformerEncoderLayer or, with `cross`, TransformerDecoderLayer, both with norm_first and ReLU.
struct Layer {
    norm1: Norm,
    self_attn: SelfAttention,
    /// The decoder's norm2 and its attention to the characters.
    cross: Option<(Norm, CrossAttention)>,
    /// norm2 of an encoder layer, norm3 of a decoder layer.
    ff_norm: Norm,
    linear1: Linear,
    linear2: Linear,
}

impl Layer {
    fn apply(&self, x: &mut [f32], n: usize, memory: &[f32], m: usize) {
        add(x, &self.self_attn.apply(&self.norm1.of(x), n));
        if let Some((norm, attention)) = &self.cross {
            add(x, &attention.apply(&norm.of(x), n, memory, m));
        }
        let mut wide = self.linear1.apply(&self.ff_norm.of(x), n);
        wide.iter_mut().for_each(|v| *v = v.max(0.0));
        add(x, &self.linear2.apply(&wide, n));
    }

    fn load(
        l: &Loader,
        name: &str,
        d: usize,
        heads: usize,
        ff: usize,
        decoder: bool,
    ) -> Result<Layer, String> {
        let attention = |part: &str| {
            let at = format!("{name}.{part}");
            let w = l.file.tensor(&format!("{at}.in_proj_weight"), &[3 * d, d])?;
            let bias = l.floats(&format!("{at}.in_proj_bias"), &[3 * d])?;
            Ok::<_, String>((w, bias, l.linear(&format!("{at}.out_proj"), d, d)?))
        };
        let (w, bias, out) = attention("self_attn")?;
        let self_attn = SelfAttention { qkv: l.of(w, Some(bias), d, 3 * d), out, heads };
        let mut cross = None;
        if decoder {
            let (w, mut bias, out) = attention("multihead_attn")?;
            let rest = bias.split_off(d);
            let q = l.of(w.part(0, d * d), Some(bias), d, d);
            let kv = l.of(w.part(d * d, 2 * d * d), Some(rest), d, 2 * d);
            cross = Some((l.norm(&format!("{name}.norm2"), d)?, CrossAttention { q, kv, out, heads }));
        }
        Ok(Layer {
            norm1: l.norm(&format!("{name}.norm1"), d)?,
            self_attn,
            cross,
            ff_norm: l.norm(&format!("{name}.{}", if decoder { "norm3" } else { "norm2" }), d)?,
            linear1: l.linear(&format!("{name}.linear1"), d, ff)?,
            linear2: l.linear(&format!("{name}.linear2"), ff, d)?,
        })
    }
}

/// The character of a string of one.
fn single(text: &str) -> Option<char> {
    let mut chars = text.chars();
    chars.next().filter(|_| chars.next().is_none())
}

fn index(list: &[String], name: &str, what: &str) -> Result<usize, String> {
    list.iter().position(|s| s == name).ok_or_else(|| format!("the {what} have no {name}"))
}

pub struct Model {
    d: usize,
    k: usize,
    max_chars: usize,
    max_moras: usize,
    embed: Weights,
    /// From the embedding's width to d.
    widen: Linear,
    pos: Weights,
    encoder: Vec<Layer>,
    expand: Linear,
    slot: Weights,
    slot_encoder: Vec<Layer>,
    norm: Norm,
    out: Linear,
    accent_embed: Weights,
    accent_pos: Weights,
    decoder: Vec<Layer>,
    accent_norm: Norm,
    fall: Linear,
    boundary: Linear,
    long: Linear,
    chars: HashMap<char, usize>,
    unknown_char: usize,
    tokens: Vec<String>,
    moras: HashMap<String, usize>,
    unknown_mora: usize,
    /// The morae of two kana.
    two: HashSet<String>,
    boundaries: Vec<String>,
}

fn key(name: &str) -> String {
    format!("{ARCH}.{name}")
}

impl Model {
    pub fn new(file: &Gguf, precision: Precision) -> Result<Model, String> {
        file.require_layout(ARCH, 2)?;
        for (name, want) in [("activation", "relu"), ("layout", "ja-l1-1")] {
            let got = file.str(&key(name))?;
            if got != want {
                return Err(format!("{} is {got}; this engine computes with {want}", key(name)));
            }
        }
        let int = |name: &str| file.usize(&key(name));
        let strings = |name: &str| file.strings(&key(name));
        let (d, emb, heads, k) = (int("d")?, int("emb")?, int("heads")?, int("k")?);
        let (max_chars, max_moras) = (int("max_chars")?, int("accent_max_moras")?);
        let (chars, tokens) = (strings("chars")?, strings("tokens")?);
        let (moras, boundaries) = (strings("moras")?, strings("boundaries")?);
        let l = Loader { file, precision };
        let stack = |name: &str, count: usize, ff: usize, decoder: bool| {
            (0..count)
                .map(|i| Layer::load(&l, &format!("{name}.layers.{i}"), d, heads, ff, decoder))
                .collect::<Result<Vec<_>, String>>()
        };
        let (ff, accent_ff) = (int("ff")?, int("accent_ff")?);
        Ok(Model {
            embed: l.table("embed.0.weight", chars.len(), emb)?,
            widen: l.matrix("embed.1.weight", None, emb, d)?,
            pos: l.table("pos.weight", max_chars, d)?,
            encoder: stack("encoder", int("layers")?, ff, false)?,
            expand: l.linear("expand", d, k * d)?,
            slot: l.table("slot.weight", k, d)?,
            slot_encoder: stack("slot_encoder", int("slot_layers")?, ff, false)?,
            norm: l.norm("norm", d)?,
            out: l.linear("out", d, tokens.len())?,
            accent_embed: l.table("accent.embed.weight", moras.len(), d)?,
            accent_pos: l.table("accent.pos.weight", max_moras, d)?,
            decoder: stack("accent.decoder", int("accent_layers")?, accent_ff, true)?,
            accent_norm: l.norm("accent.norm", d)?,
            fall: l.linear("accent.fall", d, 2)?,
            boundary: l.linear("accent.boundary", d, boundaries.len())?,
            long: l.linear("accent.long", d, 2)?,
            unknown_char: index(&chars, "<unk>", "characters")?,
            chars: chars.iter().enumerate().filter_map(|(i, c)| Some((single(c)?, i))).collect(),
            tokens,
            unknown_mora: index(&moras, "<unk>", "morae")?,
            two: moras.iter().filter(|m| m.chars().count() == 2).cloned().collect(),
            moras: moras.into_iter().enumerate().map(|(i, m)| (m, i)).collect(),
            boundaries,
            d,
            k,
            max_chars,
            max_moras,
        })
    }

    fn split_moras(&self, kana: &str) -> Vec<String> {
        let chars: Vec<char> = kana.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            if i + 1 < chars.len() && SMALL.contains(chars[i + 1]) {
                let pair: String = chars[i..i + 2].iter().collect();
                if self.two.contains(&pair) {
                    out.push(pair);
                    i += 2;
                    continue;
                }
            }
            out.push(chars[i].to_string());
            i += 1;
        }
        out
    }

    /// The readings of a sentence in NFKC; TooLong for a sentence or reading longer than the model's positions.
    pub fn read(&self, text: &str) -> Result<Output, Error> {
        let d = self.d;
        let chars: Vec<usize> =
            text.chars().map(|c| *self.chars.get(&c).unwrap_or(&self.unknown_char)).collect();
        let t = chars.len();
        if t > self.max_chars {
            return Err(Error::TooLong);
        }
        let mut output = Output { tokens: String::new(), long: Vec::new() };
        if t == 0 {
            return Ok(output);
        }
        let mut rows = vec![0f32; t * self.widen.inputs];
        for (line, &c) in rows.chunks_exact_mut(self.widen.inputs).zip(&chars) {
            self.embed.row(c, line);
        }
        let mut x = self.widen.apply(&rows, t);
        for (i, line) in x.chunks_exact_mut(d).enumerate() {
            self.pos.add(i, line);
        }
        for layer in &self.encoder {
            layer.apply(&mut x, t, &[], 0);
        }
        let moras = self.split_moras(&self.ctc(&self.kana_logits(&x, t)));
        let u = moras.len();
        if u > self.max_moras {
            return Err(Error::TooLong);
        }
        if u == 0 {
            return Ok(output);
        }
        let mut z = vec![0f32; u * d];
        for (j, (line, mora)) in z.chunks_exact_mut(d).zip(&moras).enumerate() {
            self.accent_embed.row(*self.moras.get(mora).unwrap_or(&self.unknown_mora), line);
            self.accent_pos.add(j, line);
        }
        for layer in &self.decoder {
            layer.apply(&mut z, u, &x, t);
        }
        self.accent_norm.apply(&mut z);
        let choose =
            |head: &Linear| head.apply(&z, u).chunks_exact(head.outputs).map(argmax).collect::<Vec<usize>>();
        let (falls, boundaries) = (choose(&self.fall), choose(&self.boundary));
        output.long = choose(&self.long).into_iter().map(|long| long == 1).collect();
        for (j, mora) in moras.iter().enumerate() {
            output.tokens.push_str(mora);
            if falls[j] == 1 {
                output.tokens.push('\'');
            }
            if j + 1 < u {
                output.tokens.push_str(&self.boundaries[boundaries[j]]);
            }
        }
        Ok(output)
    }

    /// The reading head's logits [t·k, tokens] for the characters' vectors x [t, d].
    fn kana_logits(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = self.expand.apply(x, t);
        for (r, line) in y.chunks_exact_mut(self.d).enumerate() {
            self.slot.add(r % self.k, line);
        }
        for layer in &self.slot_encoder {
            layer.apply(&mut y, t * self.k, &[], 0);
        }
        self.norm.apply(&mut y);
        self.out.apply(&y, t * self.k)
    }

    /// The kana of the likeliest token of each slot, without repeats, blanks and marks.
    fn ctc(&self, logits: &[f32]) -> String {
        let mut reading = String::new();
        let mut previous = 0;
        for slot in logits.chunks_exact(self.tokens.len()) {
            let best = argmax(slot);
            if best != previous && best != 0 {
                reading.push_str(&self.tokens[best]);
            }
            previous = best;
        }
        reading.retain(|c| !MARKS.contains(&c));
        reading
    }
}
