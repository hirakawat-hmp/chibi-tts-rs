// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! Matrix products over row-major arrays: x[rows, inputs] · wᵀ + bias.
//!
//! The quantized matrices of a file are repacked when a model loads: 8-bit weights with one scale an output, sixteen
//! outputs a panel, and each row of inputs rounded to 8 bits with one scale and offset. A product is then integers alone
//! until its last step, which is where most of this engine's speed comes from. Small float32 matrices stay float32.
// The other targets have theirs below.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", not(portable)))]
pub use crate::simd::four_rows;
use crate::simd::*;
use crate::weights::{Kind, Weights, eighths, half};

const PANEL: usize = 16;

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
            p.sum[o] = bytes.iter().map(|&q| i32::from(q)).sum::<i32>() as f32 * scale;
        }
        p.w = if compact { Bytes::Blocks(w) } else { Bytes::Panels(panels) };
        p
    }

    /// Panel `p` as `Bytes::Panels` has it, from the file's blocks.
    fn unpack(&self, w: &Weights, p: usize, out: &mut [i8]) {
        match w.kind {
            Kind::Q3Wide => self.unpack_with::<28, 4>(w.raw(), p, out, three_bits),
            Kind::Q4Wide => self.unpack_with::<36, 4>(w.raw(), p, out, four_bits),
            _ => self.unpack_with::<20, 2>(w.raw(), p, out, four_bits),
        }
    }

    /// The same from blocks of `BYTES`, whose values `runs` gives 16 at a time.
    #[inline(always)]
    fn unpack_with<const BYTES: usize, const RUNS: usize>(
        &self,
        blocks: &[u8],
        p: usize,
        out: &mut [i8],
        runs: impl Fn(&[u8; BYTES]) -> [v128; RUNS],
    ) {
        let count = self.inputs / (16 * RUNS);
        let per_row = count * BYTES;
        for o in (0..PANEL).step_by(4) {
            let rows: [&[u8]; 4] =
                std::array::from_fn(|k| blocks.get((p * PANEL + o + k) * per_row..).unwrap_or(&[]));
            for b in 0..count {
                let mut values = [[i32x4_splat(0); 4]; RUNS];
                for k in 0..4 {
                    // Outputs past the last stay 0.
                    let Some(block) = rows[k].get(BYTES * b..BYTES * (b + 1)) else { continue };
                    let table = bytes_of(block, self.scale[p * PANEL + o + k]);
                    for (values, run) in values.iter_mut().zip(runs(block.try_into().unwrap())) {
                        values[k] = i8x16_swizzle(table, run);
                    }
                }
                for (run, four) in values.into_iter().enumerate() {
                    for (g, v) in turned(four).into_iter().enumerate() {
                        let to = &mut out[((b * RUNS + run) * 4 + g) * 4 * PANEL + 4 * o..][..16];
                        unsafe { v128_store(to.as_mut_ptr().cast(), v) };
                    }
                }
            }
        }
    }

    fn apply(&self, x: &[f32], bias: &[f32], rows: usize) -> Vec<f32> {
        let (inputs, outputs) = (self.inputs, self.outputs);
        let mut rounded = vec![0u8; rows.next_multiple_of(4) * inputs];
        let ranges: Vec<(f32, f32)> = x
            .chunks_exact(inputs)
            .zip(rounded.chunks_exact_mut(inputs))
            .map(|(x, out)| round(x, out))
            .collect();
        let mut y = vec![0f32; rows * outputs];
        // Panels outside, so that a panel stays in the first-level cache over all the rows.
        let mut unpacked = vec![0i8; if matches!(self.w, Bytes::Blocks(_)) { PANEL * inputs } else { 0 }];
        for p in 0..outputs.div_ceil(PANEL) {
            let w = match &self.w {
                Bytes::Panels(w) => &w[p * PANEL * inputs..][..PANEL * inputs],
                Bytes::Blocks(w) => {
                    self.unpack(w, p, &mut unpacked);
                    &unpacked
                }
            };
            let at = p * PANEL;
            let width = (outputs - at).min(PANEL);
            let mut shift = [0f32; PANEL];
            shift[..width].copy_from_slice(&bias[at..at + width]);
            let part = |of: &[f32], v: usize| load(of[4 * v..4 * v + 4].try_into().unwrap());
            let scales: [v128; 4] = std::array::from_fn(|v| part(&self.scale[at..], v));
            let sums: [v128; 4] = std::array::from_fn(|v| part(&self.sum[at..], v));
            let shifts: [v128; 4] = std::array::from_fn(|v| part(&shift, v));
            for r in (0..rows).step_by(4) {
                let products = kernel(w, &rounded[r * inputs..(r + 4) * inputs], inputs);
                for (l, products) in products.iter().enumerate().take(rows - r) {
                    let (scale, low) = ranges[r + l];
                    let mut line = [0f32; PANEL];
                    for v in 0..4 {
                        let s = f32x4_mul(f32x4_convert_i32x4(products[v]), f32x4_splat(scale));
                        let s = f32x4_mul(s, scales[v]);
                        let s = f32x4_add(s, f32x4_mul(f32x4_splat(low), sums[v]));
                        line[4 * v..4 * v + 4].copy_from_slice(&lanes(f32x4_add(s, shifts[v])));
                    }
                    let to = (r + l) * outputs + at;
                    if width == PANEL {
                        y[to..to + PANEL].copy_from_slice(&line);
                    } else {
                        y[to..to + width].copy_from_slice(&line[..width]);
                    }
                }
            }
        }
        y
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

/// The 16 values a block's bits stand for, as `Packed::new` rounds them for an output of this scale.
#[inline(always)]
fn bytes_of(block: &[u8], scale: f32) -> v128 {
    let (step, low) = (half([block[0], block[1]]), half([block[2], block[3]]));
    let q: [v128; 4] = std::array::from_fn(|k| {
        let n = load(&std::array::from_fn(|i| (4 * k + i) as f32));
        let v = f32x4_add(f32x4_mul(n, f32x4_splat(step)), f32x4_splat(low));
        i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_div(v, f32x4_splat(scale))))
    });
    i8x16_narrow_i16x8(i16x8_narrow_i32x4(q[0], q[1]), i16x8_narrow_i32x4(q[2], q[3]))
}

/// x as FIRST + (x - least) / scale in bytes -> (scale, the value of byte 0).
fn round(x: &[f32], out: &mut [u8]) -> (f32, f32) {
    let four = |of: &[f32]| load(of.try_into().unwrap());
    let (mut low, mut high) = (four(&x[..4]), four(&x[..4]));
    for v in x.chunks_exact(4) {
        low = f32x4_min(low, four(v));
        high = f32x4_max(high, four(v));
    }
    let least = lanes(low).into_iter().fold(f32::INFINITY, f32::min);
    let most = lanes(high).into_iter().fold(f32::NEG_INFINITY, f32::max);
    let scale = if most > least { (most - least) / STEPS } else { 1.0 };
    let (inverse, shift, first) = (f32x4_splat(1.0 / scale), f32x4_splat(least), f32x4_splat(FIRST));
    for (x, out) in x.chunks_exact(16).zip(out.chunks_exact_mut(16)) {
        let q: [v128; 4] = std::array::from_fn(|k| {
            let steps = f32x4_nearest(f32x4_mul(f32x4_sub(four(&x[4 * k..4 * k + 4]), shift), inverse));
            i32x4_trunc_sat_f32x4(f32x4_add(steps, first))
        });
        let bytes = i8x16_narrow_i16x8(i16x8_narrow_i32x4(q[0], q[1]), i16x8_narrow_i32x4(q[2], q[3]));
        unsafe { v128_store(out.as_mut_ptr().cast(), bytes) };
    }
    (scale, least - FIRST * scale)
}

/// The integer products of four rows and a panel's sixteen outputs.
#[cfg(all(
    any(not(target_arch = "wasm32"), target_feature = "relaxed-simd"),
    not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", not(portable)))
))]
#[inline(always)]
fn kernel(w: &[i8], x: &[u8], inputs: usize) -> [[v128; 4]; 4] {
    assert!(w.len() == PANEL * inputs && x.len() == 4 * inputs);
    let mut acc = [[i32x4_splat(0); 4]; 4];
    for g in 0..inputs / 4 {
        unsafe {
            let ws: [v128; 4] = std::array::from_fn(|v| v128_load(w.as_ptr().add(64 * g + 16 * v).cast()));
            for (l, acc) in acc.iter_mut().enumerate() {
                let xs = v128_load32_splat(x.as_ptr().add(l * inputs + 4 * g).cast());
                for v in 0..4 {
                    acc[v] = i32x4_dot_add(ws[v], xs, acc[v]);
                }
            }
        }
    }
    acc
}

/// The same without relaxed SIMD: 16-bit products, added in pairs.
#[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
#[inline(always)]
fn kernel(w: &[i8], x: &[u8], inputs: usize) -> [[v128; 4]; 4] {
    use core::arch::wasm32::{i16x8_extmul_high_i8x16, i16x8_extmul_low_i8x16, i32x4_extadd_pairwise_i16x8};
    assert!(w.len() == PANEL * inputs && x.len() == 4 * inputs);
    let mut out = [[i32x4_splat(0); 4]; 4];
    for half in 0..2 {
        let mut acc = [[[i32x4_splat(0); 2]; 2]; 4];
        for g in 0..inputs / 4 {
            unsafe {
                let ws: [v128; 2] =
                    std::array::from_fn(|v| v128_load(w.as_ptr().add(64 * g + 32 * half + 16 * v).cast()));
                for (l, acc) in acc.iter_mut().enumerate() {
                    let xs = v128_load32_splat(x.as_ptr().add(l * inputs + 4 * g).cast());
                    for v in 0..2 {
                        let (low, high) =
                            (i16x8_extmul_low_i8x16(ws[v], xs), i16x8_extmul_high_i8x16(ws[v], xs));
                        acc[v][0] = i32x4_add(acc[v][0], i32x4_extadd_pairwise_i16x8(low));
                        acc[v][1] = i32x4_add(acc[v][1], i32x4_extadd_pairwise_i16x8(high));
                    }
                }
            }
        }
        for l in 0..4 {
            for v in 0..2 {
                let [a, b] = acc[l][v];
                let (even, odd) = (i32x4_shuffle::<0, 2, 4, 6>(a, b), i32x4_shuffle::<1, 3, 5, 7>(a, b));
                out[l][2 * half + v] = i32x4_add(even, odd);
            }
        }
    }
    out
}

/// y[rows, outputs] += x[rows, inputs] · w[inputs, outputs] in float32.
pub fn accumulate(x: &[f32], w: &[f32], rows: usize, inputs: usize, outputs: usize, y: &mut [f32]) {
    assert!(x.len() >= rows * inputs && w.len() >= inputs * outputs && y.len() >= rows * outputs);
    for o in (0..outputs).step_by(PANEL) {
        let width = (outputs - o).min(PANEL);
        for r in (0..rows).step_by(4) {
            if width == PANEL && rows - r >= 4 {
                unsafe {
                    let (x, w) = (x.as_ptr().add(r * inputs), w.as_ptr().add(o));
                    four_rows(
                        x,
                        inputs,
                        w,
                        outputs,
                        inputs,
                        y.as_mut_ptr().add(r * outputs + o),
                        outputs,
                        true,
                    );
                }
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

/// y[4 rows][16] = x[4 rows][n] · w[n][16], plus what y held when `add`; the rows of x, w and y are xs, ws and ys apart.
///
/// # Safety
/// The three arrays hold those rows.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", not(portable))))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn four_rows(
    x: *const f32,
    xs: usize,
    w: *const f32,
    ws: usize,
    n: usize,
    y: *mut f32,
    ys: usize,
    add: bool,
) {
    unsafe {
        let mut acc = [[f32x4_splat(0.0); 4]; 4];
        if add {
            acc = std::array::from_fn(|r| std::array::from_fn(|v| v128_load(y.add(r * ys + 4 * v).cast())));
        }
        for i in 0..n {
            let line: [v128; 4] = std::array::from_fn(|v| v128_load(w.add(i * ws + 4 * v).cast()));
            for (r, acc) in acc.iter_mut().enumerate() {
                let a = f32x4_splat(*x.add(r * xs + i));
                for v in 0..4 {
                    acc[v] = madd(a, line[v], acc[v]);
                }
            }
        }
        for (r, acc) in acc.iter().enumerate() {
            for (v, lane) in acc.iter().enumerate() {
                v128_store(y.add(r * ys + 4 * v).cast(), *lane);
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
                compact.unpack(&w, p, &mut out);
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
                let (scale, low) = round(&x[r * inputs..(r + 1) * inputs], &mut q);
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
