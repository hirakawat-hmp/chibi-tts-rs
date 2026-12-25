// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! Matrix products over row-major arrays: x[rows, inputs] · wᵀ + bias.
//!
//! The quantized matrices of a file are repacked when a model loads: 8-bit weights with one scale an output, sixteen
//! outputs a panel, and each row of inputs rounded to 8 bits with one scale and offset. A product is then integers alone
//! until its last step, which is where most of this engine's speed comes from. Small float32 matrices stay float32.
use crate::simd::*;
use crate::weights::{Kind, Weights, eighths, half};

/// The largest rounded input. sdot takes signed bytes; relaxed SIMD promises the same answer everywhere only for the
/// 7 bits 0..127.
const STEPS: f32 = if cfg!(target_arch = "wasm32") { 127.0 } else { 255.0 };
const FIRST: f32 = if cfg!(target_arch = "wasm32") { 0.0 } else { -128.0 };

/// How a model's quantized matrices are kept.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Precision {
    /// As the file's 3-bit and 4-bit integers, made 8-bit ones a panel at a time where they are used.
    #[default]
    Compact,
    /// As those 8-bit integers: the same audio, a little sooner, in twice the memory.
    Fast,
    /// Expanded to float32, for comparing: slower, in eight times the memory of the file.
    Exact,
}

pub struct Linear {
    w: Matrix,
    bias: Vec<f32>,
    pub inputs: usize,
    pub outputs: usize,
}

enum Matrix {
    Packed(Packed),
    /// [inputs, outputs]
    Float(Vec<f32>),
}

impl Linear {
    /// `w` is [outputs, inputs].
    pub fn new(
        w: Weights,
        bias: Option<Vec<f32>>,
        inputs: usize,
        outputs: usize,
        precision: Precision,
    ) -> Self {
        let quantized = !matches!(w.kind, Kind::F32 | Kind::F16) && inputs.is_multiple_of(PANEL);
        let w = if quantized && precision != Precision::Exact {
            Matrix::Packed(Packed::new(w, inputs, outputs, precision == Precision::Compact))
        } else {
            Matrix::Float(by_inputs(w, inputs, outputs))
        };
        Linear { w, bias: bias.unwrap_or_else(|| vec![0.0; outputs]), inputs, outputs }
    }

    pub fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        assert!(x.len() == rows * self.inputs);
        match &self.w {
            Matrix::Packed(w) => w.apply(x, &self.bias, rows),
            Matrix::Float(w) => {
                let mut y = self.bias.repeat(rows);
                accumulate(x, w, rows, self.inputs, self.outputs, &mut y);
                y
            }
        }
    }
}

/// A matrix stored as [outputs, inputs], as [inputs, outputs] in float32.
pub fn by_inputs(w: Weights, inputs: usize, outputs: usize) -> Vec<f32> {
    let mut out = vec![0f32; inputs * outputs];
    let mut line = vec![0f32; inputs];
    for o in 0..outputs {
        w.values(o * inputs, &mut line);
        for (i, v) in line.iter().enumerate() {
            out[i * outputs + o] = *v;
        }
    }
    out
}

enum Bytes {
    /// [panel][inputs / 4][16 outputs][4 inputs]
    Panels(Vec<i8>),
    /// The file's blocks of 3 or 4 bits, [outputs][inputs / the values of a block].
    Blocks(Weights),
}

struct Packed {
    w: Bytes,
    scale: Vec<f32>,
    /// Each output's sum of weights, which the inputs' offset multiplies.
    sum: Vec<f32>,
    /// The same of the bytes alone, 128 times: what a product with bytes 128 higher has too much.
    excess: Vec<i32>,
    inputs: usize,
    outputs: usize,
}

impl Packed {
    fn new(w: Weights, inputs: usize, outputs: usize, compact: bool) -> Self {
        assert!(inputs.is_multiple_of(PANEL));
        let padded = outputs.next_multiple_of(PANEL);
        let compact = compact
            && matches!(w.kind, Kind::Q4 | Kind::Q4Wide | Kind::Q3Wide)
            && inputs.is_multiple_of(w.kind.block().0);
        let mut panels = vec![0; if compact { 0 } else { padded * inputs }];
        let mut p = Packed {
            w: Bytes::Panels(Vec::new()),
            scale: vec![0.0; padded],
            sum: vec![0.0; padded],
            excess: vec![0; padded],
            inputs,
            outputs,
        };
        let (mut line, mut bytes) = (vec![0f32; inputs], vec![0i8; inputs]);
        for o in 0..outputs {
            w.values(o * inputs, &mut line);
            let most = line.iter().fold(0f32, |m, v| if v.abs() > m { v.abs() } else { m });
            let scale = if most > 0.0 { most / 127.0 } else { 1.0 };
            for (q, v) in bytes.iter_mut().zip(&line) {
                *q = (v / scale).round_ties_even() as i32 as i8;
            }
            if !compact {
                let panel = &mut panels[o / PANEL * PANEL * inputs..][..PANEL * inputs];
                for (group, four) in panel.chunks_exact_mut(4 * PANEL).zip(bytes.chunks_exact(4)) {
                    group[o % PANEL * 4..][..4].copy_from_slice(four);
                }
            }
            p.scale[o] = scale;
            let sum: i32 = bytes.iter().map(|&q| i32::from(q)).sum();
            p.sum[o] = sum as f32 * scale;
            p.excess[o] = 128 * sum;
        }
        p.w = if compact { Bytes::Blocks(w) } else { Bytes::Panels(panels) };
        p
    }

    /// Panel `p` as `Bytes::Panels` has it, from the file's blocks.
    #[inline(always)]
    fn unpack<L: Lanes>(&self, w: &Weights, p: usize, out: &mut [i8]) {
        match w.kind {
            Kind::Q3Wide => self.unpack_with::<L, 28, 4>(w.raw(), p, out, three_bits),
            Kind::Q4Wide => self.unpack_with::<L, 36, 4>(w.raw(), p, out, four_bits),
            _ => self.unpack_with::<L, 20, 2>(w.raw(), p, out, four_bits),
        }
    }

    /// The same from blocks of `BYTES`, whose values `runs` gives 16 at a time.
    #[inline(always)]
    fn unpack_with<L: Lanes, const BYTES: usize, const RUNS: usize>(
        &self,
        blocks: &[u8],
        p: usize,
        out: &mut [i8],
        runs: impl Fn(&[u8; BYTES]) -> [v128; RUNS],
    ) {
        let count = self.inputs / (16 * RUNS);
        let per_row = count * BYTES;
        assert!(out.len() == PANEL * count * 16 * RUNS);
        for o in (0..PANEL).step_by(4) {
            let rows: [&[u8]; 4] =
                std::array::from_fn(|k| blocks.get((p * PANEL + o + k) * per_row..).unwrap_or(&[]));
            // The table of a row's last block, which all the blocks share in a matrix of -a, 0 and a.
            let mut tables = [([0u8; 4], i32x4_splat(0)); 4];
            for b in 0..count {
                let mut values = [[i32x4_splat(0); 4]; RUNS];
                for k in 0..4 {
                    // Outputs past the last stay 0.
                    let Some(block) = rows[k].get(BYTES * b..BYTES * (b + 1)) else { continue };
                    let block: &[u8; BYTES] = block.try_into().unwrap();
                    let head = [block[0], block[1], block[2], block[3]];
                    if b == 0 || tables[k].0 != head {
                        tables[k] = (head, bytes_of::<L>(head, self.scale[p * PANEL + o + k]));
                    }
                    for (values, run) in values.iter_mut().zip(runs(block)) {
                        values[k] = i8x16_swizzle(tables[k].1, run);
                    }
                }
                for (run, four) in values.into_iter().enumerate() {
                    for (g, v) in turned(four).into_iter().enumerate() {
                        // SAFETY: the length is checked above.
                        unsafe {
                            let to = out.as_mut_ptr().add(((b * RUNS + run) * 4 + g) * 4 * PANEL + 4 * o);
                            v128_store(to.cast(), v);
                        }
                    }
                }
            }
        }
    }

    fn apply(&self, x: &[f32], bias: &[f32], rows: usize) -> Vec<f32> {
        widest(Product { w: self, x, bias, rows })
    }
}

struct Product<'a> {
    w: &'a Packed,
    x: &'a [f32],
    bias: &'a [f32],
    rows: usize,
}

impl Work for Product<'_> {
    type Out = Vec<f32>;
    #[inline(always)]
    fn with<L: Lanes>(self) -> Vec<f32> {
        let Product { w: p, x, bias, rows } = self;
        let (inputs, outputs) = (p.inputs, p.outputs);
        let (most_rows, most_panels) = L::block();
        // With rows enough after the last for a block that starts at it.
        let mut rounded = vec![0u8; (rows + most_rows - 1) * inputs];
        let ranges: Vec<(f32, f32)> = x
            .chunks_exact(inputs)
            .zip(rounded.chunks_exact_mut(inputs))
            .map(|(x, out)| round::<L>(x, out))
            .collect();
        if L::unsigned() {
            rounded.iter_mut().for_each(|b| *b ^= 128);
        }
        let mut y = vec![0f32; rows * outputs];
        // Panels outside, so that they stay in the first-level cache over all the rows.
        let mut unpacked =
            vec![0i8; if matches!(p.w, Bytes::Blocks(_)) { most_panels * PANEL * inputs } else { 0 }];
        let count = outputs.div_ceil(PANEL);
        let mut shifts = bias.to_vec();
        shifts.resize(count * PANEL, 0.0);
        let mut products = [[0; PANEL]; 16];
        let mut first = 0;
        while first < count {
            let panels = if count - first < most_panels { 1 } else { most_panels };
            let w = match &p.w {
                Bytes::Panels(w) => &w[first * PANEL * inputs..][..panels * PANEL * inputs],
                Bytes::Blocks(w) => {
                    for (k, out) in unpacked.chunks_exact_mut(PANEL * inputs).enumerate().take(panels) {
                        p.unpack::<L>(w, first + k, out);
                    }
                    &unpacked[..panels * PANEL * inputs]
                }
            };
            let excess = &p.excess[first * PANEL..][..panels * PANEL];
            let mut r = 0;
            while r < rows {
                let size = if rows - r <= 4 { 4 } else { most_rows };
                L::products(
                    w,
                    &rounded[r * inputs..][..size * inputs],
                    inputs,
                    (size, panels),
                    excess,
                    &mut products,
                );
                for (l, products) in products.chunks_exact(panels).enumerate().take(size.min(rows - r)) {
                    let line = &mut y[(r + l) * outputs..][..outputs];
                    for (k, products) in products.iter().enumerate() {
                        let at = (first + k) * PANEL;
                        p.finish::<L>(products, ranges[r + l], at, &shifts, &mut line[at..]);
                    }
                }
                r += size;
            }
            first += panels;
        }
        y
    }
}

impl Packed {
    /// The outputs from `at` of one row, of their integer products and the row's scale and offset.
    #[inline(always)]
    fn finish<L: Lanes>(
        &self,
        products: &[i32; PANEL],
        (scale, low): (f32, f32),
        at: usize,
        shifts: &[f32],
        y: &mut [f32],
    ) {
        let [scales, sums, shifts] = [&self.scale, &self.sum, shifts].map(|of| of[at..at + PANEL].as_ptr());
        let of = |v: usize| {
            // SAFETY: each of the arrays has PANEL values.
            unsafe {
                let s =
                    L::read_ints(products.as_ptr().add(v)).mul(L::splat(scale)).mul(L::read(scales.add(v)));
                s.add(L::splat(low).mul(L::read(sums.add(v)))).add(L::read(shifts.add(v)))
            }
        };
        let mut part = [0f32; PANEL];
        let whole = y.len() >= PANEL;
        let to = if whole { y.as_mut_ptr() } else { part.as_mut_ptr() };
        for v in (0..PANEL).step_by(L::N) {
            unsafe { of(v).write(to.add(v)) };
        }
        if !whole {
            let width = y.len();
            y.copy_from_slice(&part[..width]);
        }
    }
}

/// A block's values of 4 bits, a byte each, in vectors of 16.
#[inline(always)]
fn four_bits<const BYTES: usize, const RUNS: usize>(block: &[u8; BYTES]) -> [v128; RUNS] {
    std::array::from_fn(|k| {
        let packed: &[u8; 16] = block[4 + k / 2 * 16..][..16].try_into().unwrap();
        let packed = unsafe { v128_load(packed.as_ptr().cast()) };
        if k % 2 == 0 { v128_and(packed, i8x16_splat(15)) } else { u8x16_shr(packed, 4) }
    })
}

/// The same for 3 bits.
#[inline(always)]
fn three_bits(block: &[u8; 28]) -> [v128; 4] {
    let lines = eighths(block[4..].try_into().unwrap());
    let bytes: &[u8; 64] = lines.as_flattened().try_into().unwrap();
    std::array::from_fn(|k| unsafe { v128_load(bytes.as_ptr().add(16 * k).cast()) })
}

/// The 16 values that the bits of a block with this head stand for, as `Packed::new` rounds them for an output of this scale.
#[inline(always)]
fn bytes_of<L: Lanes>(head: [u8; 4], scale: f32) -> v128 {
    const COUNT: [f32; 16] = [0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15.];
    let (step, low) = (half([head[0], head[1]]), half([head[2], head[3]]));
    L::bytes(|k| {
        let n = unsafe { L::read(COUNT[k..k + L::N].as_ptr()) };
        n.mul(L::splat(step)).add(L::splat(low)).div(L::splat(scale)).nearest()
    })
}

/// x as FIRST + (x - least) / scale in bytes -> (scale, the value of byte 0). The length is a multiple of 16.
#[inline(always)]
fn round<L: Lanes>(x: &[f32], out: &mut [u8]) -> (f32, f32) {
    assert!(x.len() == out.len() && x.len().is_multiple_of(PANEL));
    let at = |k: usize| unsafe { L::read(x.as_ptr().add(k)) };
    // Two at a time, because each least and most waits for itself.
    let (mut low, mut high) = ([at(0); 2], [at(0); 2]);
    for k in (0..x.len()).step_by(L::N) {
        let turn = k / L::N % 2;
        low[turn] = low[turn].min(at(k));
        high[turn] = high[turn].max(at(k));
    }
    let (low, high) = (low[0].min(low[1]), high[0].max(high[1]));
    let (mut lows, mut highs) = ([f32::INFINITY; PANEL], [f32::NEG_INFINITY; PANEL]);
    unsafe {
        low.write(lows.as_mut_ptr());
        high.write(highs.as_mut_ptr());
    }
    let least = lows.into_iter().fold(f32::INFINITY, f32::min);
    let most = highs.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let scale = if most > least { (most - least) / STEPS } else { 1.0 };
    let (inverse, shift, first) = (L::splat(1.0 / scale), L::splat(least), L::splat(FIRST));
    for (from, out) in out.chunks_exact_mut(16).enumerate() {
        let bytes = L::bytes(|k| at(16 * from + k).sub(shift).mul(inverse).nearest().add(first));
        unsafe { v128_store(out.as_mut_ptr().cast(), bytes) };
    }
    (scale, least - FIRST * scale)
}

/// y[rows, outputs] += x[rows, inputs] · w[inputs, outputs] in float32.
pub fn accumulate(x: &[f32], w: &[f32], rows: usize, inputs: usize, outputs: usize, y: &mut [f32]) {
    assert!(x.len() >= rows * inputs && w.len() >= inputs * outputs && y.len() >= rows * outputs);
    widest(Accumulate { x, w, rows, inputs, outputs, y });
}

struct Accumulate<'a> {
    x: &'a [f32],
    w: &'a [f32],
    rows: usize,
    inputs: usize,
    outputs: usize,
    y: &'a mut [f32],
}

impl Work for Accumulate<'_> {
    type Out = ();
    #[inline(always)]
    fn with<L: Lanes>(self) {
        let Accumulate { x, w, rows, inputs, outputs, y } = self;
        for o in (0..outputs).step_by(PANEL) {
            let width = (outputs - o).min(PANEL);
            for r in (0..rows).step_by(4) {
                if width == PANEL && rows - r >= 4 {
                    let (x, w) = (x[r * inputs..].as_ptr(), w[o..].as_ptr());
                    let y = y[r * outputs + o..].as_mut_ptr();
                    let m = Dense { x, xs: inputs, w, ws: outputs, ps: PANEL, y, ys: outputs, n: inputs };
                    // SAFETY: the lengths are checked above.
                    unsafe { L::four_rows(m) };
                    continue;
                }
                for r in r..rows.min(r + 4) {
                    let y = &mut y[r * outputs + o..r * outputs + o + width];
                    for (i, x) in x[r * inputs..(r + 1) * inputs].iter().enumerate() {
                        for (y, w) in y.iter_mut().zip(&w[i * outputs + o..]) {
                            *y += x * w;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn unpacked_blocks_are_the_panels() {
        let kinds = [(3, 32, 20), (1003, 64, 28), (1004, 64, 36)];
        for ((inputs, outputs), (kind, values, bytes)) in
            [(64, 3), (192, 35), (640, 96)].into_iter().flat_map(|size| kinds.map(|kind| (size, kind)))
        {
            let size = inputs * outputs / values * bytes;
            let mut file: Vec<u8> = (0..size).map(|i| (i * 7919 / 13) as u8).collect();
            for (b, block) in file.chunks_exact_mut(bytes).enumerate() {
                let (step, low) = (0x2c00 + (b * 37 % 1024) as u16, 0xb800 + (b * 91 % 1024) as u16);
                block[..2].copy_from_slice(&step.to_le_bytes());
                block[2..4].copy_from_slice(&low.to_le_bytes());
            }
            let w = Weights::at(&Arc::new(file), 0, kind, inputs * outputs).unwrap();
            let wide = Packed::new(w.clone(), inputs, outputs, false);
            let compact = Packed::new(w.clone(), inputs, outputs, true);
            let Bytes::Panels(panels) = &wide.w else { unreachable!() };
            let mut out = vec![1i8; PANEL * inputs];
            for (p, panel) in panels.chunks_exact(PANEL * inputs).enumerate() {
                compact.unpack::<v128>(&w, p, &mut out);
                assert!(out == panel, "type {kind}, {inputs}x{outputs}, panel {p}");
            }
            let x: Vec<f32> = (0..5 * inputs).map(|i| (i as f32 * 0.7).sin()).collect();
            let bias = vec![0.5; outputs];
            assert!(wide.apply(&x, &bias, 5) == compact.apply(&x, &bias, 5));
        }
    }

    fn raw(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn case(rows: usize, inputs: usize, outputs: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        (
            (0..rows * inputs).map(|i| ((i * 104_729 % 3001) as f32 - 900.0) / 700.0).collect(),
            (0..inputs * outputs).map(|i| ((i * 7919 % 2001) as f32 - 1000.0) / 500.0).collect(),
            (0..outputs).map(|o| o as f32).collect(),
        )
    }

    /// The kernel's sums are those of the same integers added one at a time, and a partial panel or a partial four of
    /// rows keeps its values.
    #[test]
    fn packed_products_are_those_of_the_rounded_integers() {
        for (rows, inputs, outputs) in [(1, 32, 3), (5, 64, 16), (7, 192, 35), (4, 640, 98)] {
            let (x, w, bias) = case(rows, inputs, outputs);
            let w = Arc::new(raw(&w));
            let p = Packed::new(Weights::at(&w, 0, 0, inputs * outputs).unwrap(), inputs, outputs, false);
            let y = p.apply(&x, &bias, rows);
            let Bytes::Panels(panels) = &p.w else { unreachable!() };
            for r in 0..rows {
                let mut q = vec![0u8; inputs];
                let (scale, low) = round::<v128>(&x[r * inputs..(r + 1) * inputs], &mut q);
                for o in 0..outputs {
                    let at = |i: usize| (o / PANEL * inputs + i / 4 * 4) * PANEL + o % PANEL * 4 + i % 4;
                    let s: i32 = (0..inputs).map(|i| i32::from(panels[at(i)]) * i32::from(q[i] as i8)).sum();
                    let want = s as f32 * scale * p.scale[o] + low * p.sum[o] + bias[o];
                    let got = y[r * outputs + o];
                    assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "{got} against {want}");
                }
            }
        }
    }

    #[test]
    fn both_precisions_are_near_the_plain_product() {
        for (rows, inputs, outputs) in [(1, 64, 16), (5, 192, 35), (9, 640, 98), (3, 3, 192)] {
            let (x, w, bias) = case(rows, inputs, outputs);
            let stored = Weights::at(&Arc::new(raw(&w)), 0, 0, inputs * outputs).unwrap();
            let exact = Linear::new(stored.clone(), Some(bias.clone()), inputs, outputs, Precision::Exact)
                .apply(&x, rows);
            let fast = inputs
                .is_multiple_of(PANEL)
                .then(|| Packed::new(stored, inputs, outputs, false).apply(&x, &bias, rows));
            for r in 0..rows {
                for o in 0..outputs {
                    let want: f32 =
                        (0..inputs).map(|i| w[o * inputs + i] * x[r * inputs + i]).sum::<f32>() + bias[o];
                    let k = r * outputs + o;
                    assert!((exact[k] - want).abs() < 1e-3, "{} against {want}", exact[k]);
                    // Half a step of rounding on each side, added up as a random walk with room to spare.
                    let room = 0.05 * (inputs as f32).sqrt();
                    assert!(
                        fast.as_ref().is_none_or(|y| (y[k] - want).abs() < room),
                        "{rows}x{inputs}x{outputs}"
                    );
                }
            }
        }
    }
}
