//! AVX2 and FMA, which the build counts on (.cargo/config.toml), and AVX-512 and AVX-VNNI where the CPU has them.
#![allow(non_camel_case_types)]
use core::arch::x86_64::*;
use core::mem::transmute;

use super::{Lanes, PANEL, Products, Work, product};

pub type v128 = __m128;

#[inline(always)]
fn i(a: v128) -> __m128i {
    unsafe { _mm_castps_si128(a) }
}

#[inline(always)]
fn f(a: __m128i) -> v128 {
    unsafe { _mm_castsi128_ps(a) }
}

macro_rules! ops {
    ($($name:ident($($a:ident),+) = $value:expr;)*) => {
        $(#[inline(always)] pub fn $name($($a: v128),+) -> v128 { unsafe { $value } })*
    };
}
ops! {
    f32x4_add(a, b) = _mm_add_ps(a, b);
    f32x4_sub(a, b) = _mm_sub_ps(a, b);
    f32x4_mul(a, b) = _mm_mul_ps(a, b);
    f32x4_div(a, b) = _mm_div_ps(a, b);
    f32x4_min(a, b) = _mm_min_ps(a, b);
    f32x4_max(a, b) = _mm_max_ps(a, b);
    f32x4_abs(a) = _mm_andnot_ps(_mm_set1_ps(-0.0), a);
    f32x4_sqrt(a) = _mm_sqrt_ps(a);
    f32x4_nearest(a) = _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(a);
    f32x4_convert_i32x4(a) = _mm_cvtepi32_ps(i(a));
    i32x4_add(a, b) = f(_mm_add_epi32(i(a), i(b)));
    i16x8_narrow_i32x4(a, b) = f(_mm_packs_epi32(i(a), i(b)));
    i8x16_narrow_i16x8(a, b) = f(_mm_packs_epi16(i(a), i(b)));
    v128_and(a, b) = _mm_and_ps(a, b);
    // a · b + c in one rounding.
    madd(a, b, c) = _mm_fmadd_ps(a, b, c);
    // For values that fit in an i32, which are all that this crate gives it.
    i32x4_trunc_sat_f32x4(a) = f(_mm_cvttps_epi32(a));
    // The bytes of a at the places in b, 0 for a place past 15, of places below 128.
    i8x16_swizzle(a, b) = f(_mm_shuffle_epi8(i(a), _mm_adds_epu8(i(b), _mm_set1_epi8(0x70))));
}

#[inline(always)]
pub fn f32x4_splat(a: f32) -> v128 {
    unsafe { _mm_set1_ps(a) }
}

#[inline(always)]
pub fn i32x4_splat(a: i32) -> v128 {
    unsafe { f(_mm_set1_epi32(a)) }
}

#[inline(always)]
pub fn i8x16_splat(a: i8) -> v128 {
    unsafe { f(_mm_set1_epi8(a)) }
}

#[inline(always)]
pub fn i32x4_shl(a: v128, bits: u32) -> v128 {
    unsafe { f(_mm_sll_epi32(i(a), _mm_cvtsi32_si128(bits as i32))) }
}

#[inline(always)]
pub fn u8x16_shr(a: v128, bits: u32) -> v128 {
    unsafe {
        let shifted = _mm_srl_epi16(i(a), _mm_cvtsi32_si128(bits as i32));
        f(_mm_and_si128(shifted, _mm_set1_epi8((0xffu8 >> bits) as i8)))
    }
}

#[inline(always)]
pub fn i32x4_shuffle<const A: usize, const B: usize, const C: usize, const D: usize>(
    a: v128,
    b: v128,
) -> v128 {
    let x: [f32; 8] = unsafe { transmute([a, b]) };
    unsafe { transmute([x[A], x[B], x[C], x[D]]) }
}

/// # Safety
/// `p` points at 16 readable bytes.
#[inline(always)]
pub unsafe fn v128_load(p: *const v128) -> v128 {
    unsafe { _mm_loadu_ps(p.cast()) }
}

/// # Safety
/// `p` points at 16 writable bytes.
#[inline(always)]
pub unsafe fn v128_store(p: *mut v128, a: v128) {
    unsafe { _mm_storeu_ps(p.cast(), a) }
}

/// # Safety
/// `p` points at 4 readable bytes.
#[inline(always)]
pub unsafe fn v128_load32_splat(p: *const u32) -> v128 {
    unsafe { f(_mm_set1_epi32(p.cast::<i32>().read_unaligned())) }
}

/// Each lane of c plus the four products of a's and b's signed bytes there, as `eight_signed` has them.
#[inline(always)]
pub fn i32x4_dot_add(a: v128, b: v128, c: v128) -> v128 {
    unsafe {
        let pairs = _mm_maddubs_epi16(_mm_abs_epi8(i(b)), _mm_sign_epi8(i(a), i(b)));
        f(_mm_add_epi32(i(c), _mm_madd_epi16(pairs, _mm_set1_epi16(1))))
    }
}

/// Whether the CPU has AVX-512 with its instructions for bytes and for short vectors.
#[inline(always)]
fn wide() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vl")
}

pub fn widest<W: Work>(work: W) -> W::Out {
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
    fn sixteen<W: Work>(work: W) -> W::Out {
        work.with::<__m512>()
    }
    // SAFETY: the CPU has the features.
    if wide() { unsafe { sixteen(work) } } else { work.with::<__m256>() }
}

macro_rules! lanes {
    ($($name:ident($($a:ident),*) = $value:expr;)*) => {
        $(#[inline(always)] fn $name(self, $($a: Self),*) -> Self { let a = self; unsafe { $value(a, $($a),*) } })*
    };
}

impl Lanes for __m256 {
    const N: usize = 8;
    lanes! {
        add(b) = _mm256_add_ps;
        sub(b) = _mm256_sub_ps;
        mul(b) = _mm256_mul_ps;
        div(b) = _mm256_div_ps;
        min(b) = _mm256_min_ps;
        max(b) = _mm256_max_ps;
        madd(b, c) = _mm256_fmadd_ps;
        abs() = |a| _mm256_andnot_ps(_mm256_set1_ps(-0.0), a);
        nearest() = |a| _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(a);
        power() = |a| {
            let n = _mm256_add_epi32(_mm256_cvttps_epi32(a), _mm256_set1_epi32(127));
            _mm256_castsi256_ps(_mm256_slli_epi32::<23>(n))
        };
    }
    #[inline(always)]
    unsafe fn read(from: *const f32) -> Self {
        unsafe { _mm256_loadu_ps(from) }
    }
    #[inline(always)]
    unsafe fn write(self, to: *mut f32) {
        unsafe { _mm256_storeu_ps(to, self) }
    }
    #[inline(always)]
    fn splat(a: f32) -> Self {
        unsafe { _mm256_set1_ps(a) }
    }
    #[inline(always)]
    unsafe fn read_ints(from: *const i32) -> Self {
        unsafe { _mm256_cvtepi32_ps(_mm256_loadu_si256(from.cast())) }
    }
    #[inline(always)]
    fn added_to(self, sum: v128) -> v128 {
        unsafe { _mm_add_ps(_mm_add_ps(sum, _mm256_castps256_ps128(self)), _mm256_extractf128_ps::<1>(self)) }
    }
    #[inline(always)]
    fn bytes(part: impl Fn(usize) -> Self) -> v128 {
        unsafe {
            let (a, b) = (_mm256_cvttps_epi32(part(0)), _mm256_cvttps_epi32(part(8)));
            let words = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(a, b));
            f(_mm_packs_epi16(_mm256_castsi256_si128(words), _mm256_extracti128_si256::<1>(words)))
        }
    }
    #[inline(always)]
    fn block() -> (usize, usize) {
        if Self::unsigned() { (6, 1) } else { (4, 1) }
    }
    #[inline(always)]
    fn unsigned() -> bool {
        is_x86_feature_detected!("avxvnni")
    }
    #[inline(always)]
    fn products(
        w: &[i8],
        x: &[u8],
        inputs: usize,
        (rows, panels): (usize, usize),
        excess: &[i32],
        out: &mut Products,
    ) {
        let sizes = w.len() == PANEL * inputs && x.len() == rows * inputs && excess.len() == PANEL;
        assert!(sizes && panels == 1 && inputs.is_multiple_of(4));
        // SAFETY: the lengths are checked above, and the features here.
        unsafe {
            match (Self::unsigned(), rows) {
                (true, 6) => eight_unsigned::<6>(w, x, inputs, excess, out),
                (true, 4) => eight_unsigned::<4>(w, x, inputs, excess, out),
                (false, 4) => eight_signed(w, x, inputs, out),
                _ => unreachable!(),
            }
        }
    }
    #[inline(always)]
    unsafe fn four_rows(
        x: *const f32,
        xs: usize,
        w: *const f32,
        ws: usize,
        n: usize,
        y: *mut f32,
        ys: usize,
    ) {
        unsafe { product::<Self, 4, 2>(x, xs, w, ws, n, y, ys, true) }
    }
    #[inline(always)]
    unsafe fn scores(x: *const f32, xs: usize, w: *const f32, n: usize, y: *mut f32, ys: usize, rows: usize) {
        for r in (0..rows).step_by(4) {
            unsafe { product::<Self, 4, 2>(x.add(r * xs), xs, w, PANEL, n, y.add(r * ys), ys, false) };
        }
    }
    #[inline(always)]
    unsafe fn values(
        x: *const f32,
        xs: usize,
        w: *const f32,
        n: usize,
        y: *mut f32,
        width: usize,
        rows: usize,
    ) {
        for o in (0..width).step_by(PANEL) {
            for r in (0..rows).step_by(4) {
                let y = unsafe { y.add(r * width + o) };
                unsafe { product::<Self, 4, 2>(x.add(r * xs), xs, w.add(o), width, n, y, width, false) };
            }
        }
    }
}

/// The shapes of the products keep ten or more sums going at once: a sum takes four or five cycles, and the CPU starts two
/// of these a cycle.
impl Lanes for __m512 {
    const N: usize = 16;
    lanes! {
        add(b) = _mm512_add_ps;
        sub(b) = _mm512_sub_ps;
        mul(b) = _mm512_mul_ps;
        div(b) = _mm512_div_ps;
        min(b) = _mm512_min_ps;
        max(b) = _mm512_max_ps;
        madd(b, c) = _mm512_fmadd_ps;
        abs() = _mm512_abs_ps;
        nearest() = |a| _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(a);
        power() = |a| {
            let n = _mm512_add_epi32(_mm512_cvttps_epi32(a), _mm512_set1_epi32(127));
            _mm512_castsi512_ps(_mm512_slli_epi32::<23>(n))
        };
    }
    #[inline(always)]
    unsafe fn read(from: *const f32) -> Self {
        unsafe { _mm512_loadu_ps(from) }
    }
    #[inline(always)]
    unsafe fn write(self, to: *mut f32) {
        unsafe { _mm512_storeu_ps(to, self) }
    }
    #[inline(always)]
    fn splat(a: f32) -> Self {
        unsafe { _mm512_set1_ps(a) }
    }
    #[inline(always)]
    unsafe fn read_ints(from: *const i32) -> Self {
        unsafe { _mm512_cvtepi32_ps(_mm512_loadu_si512(from.cast())) }
    }
    #[inline(always)]
    fn added_to(self, sum: v128) -> v128 {
        unsafe {
            let sum = _mm_add_ps(sum, _mm512_castps512_ps128(self));
            let sum = _mm_add_ps(sum, _mm512_extractf32x4_ps::<1>(self));
            let sum = _mm_add_ps(sum, _mm512_extractf32x4_ps::<2>(self));
            _mm_add_ps(sum, _mm512_extractf32x4_ps::<3>(self))
        }
    }
    #[inline(always)]
    fn bytes(part: impl Fn(usize) -> Self) -> v128 {
        unsafe { f(_mm512_cvtsepi32_epi8(_mm512_cvttps_epi32(part(0)))) }
    }
    #[inline(always)]
    fn block() -> (usize, usize) {
        if Self::unsigned() { (8, 2) } else { (4, 1) }
    }
    #[inline(always)]
    fn unsigned() -> bool {
        is_x86_feature_detected!("avx512vnni")
    }
    #[inline(always)]
    fn products(
        w: &[i8],
        x: &[u8],
        inputs: usize,
        (rows, panels): (usize, usize),
        excess: &[i32],
        out: &mut Products,
    ) {
        let outputs = panels * PANEL;
        let sizes = w.len() == outputs * inputs && x.len() == rows * inputs && excess.len() == outputs;
        assert!(sizes && inputs.is_multiple_of(4));
        // SAFETY: the lengths are checked above, and the features here.
        unsafe {
            match (Self::unsigned(), rows, panels) {
                (true, 8, 2) => sixteen_unsigned::<8, 2>(w, x, inputs, excess, out),
                (true, 4, 2) => sixteen_unsigned::<4, 2>(w, x, inputs, excess, out),
                (true, 8, 1) => sixteen_unsigned::<8, 1>(w, x, inputs, excess, out),
                (true, 4, 1) => sixteen_unsigned::<4, 1>(w, x, inputs, excess, out),
                (false, 4, 1) => eight_signed(w, x, inputs, out),
                _ => unreachable!(),
            }
        }
    }
    #[inline(always)]
    unsafe fn four_rows(
        x: *const f32,
        xs: usize,
        w: *const f32,
        ws: usize,
        n: usize,
        y: *mut f32,
        ys: usize,
    ) {
        unsafe { product::<Self, 4, 1>(x, xs, w, ws, n, y, ys, true) }
    }
    #[inline(always)]
    unsafe fn scores(x: *const f32, xs: usize, w: *const f32, n: usize, y: *mut f32, ys: usize, rows: usize) {
        let mut r = 0;
        while r < rows {
            unsafe {
                let (x, y) = (x.add(r * xs), y.add(r * ys));
                r += match rows - r {
                    13.. => {
                        product::<Self, 16, 1>(x, xs, w, PANEL, n, y, ys, false);
                        16
                    }
                    5.. => {
                        product::<Self, 8, 1>(x, xs, w, PANEL, n, y, ys, false);
                        8
                    }
                    _ => {
                        product::<Self, 4, 1>(x, xs, w, PANEL, n, y, ys, false);
                        4
                    }
                };
            }
        }
    }
    #[inline(always)]
    unsafe fn values(
        x: *const f32,
        xs: usize,
        w: *const f32,
        n: usize,
        y: *mut f32,
        width: usize,
        rows: usize,
    ) {
        let mut o = 0;
        while o < width {
            let panels = match (width - o) / PANEL {
                1 => 1,
                3 => 3,
                _ => 2,
            };
            for r in (0..rows).step_by(8) {
                unsafe {
                    let (x, w, y) = (x.add(r * xs), w.add(o), y.add(r * width + o));
                    match (rows - r > 4, panels) {
                        (true, 3) => product::<Self, 8, 3>(x, xs, w, width, n, y, width, false),
                        (true, 2) => product::<Self, 8, 2>(x, xs, w, width, n, y, width, false),
                        (true, _) => product::<Self, 8, 1>(x, xs, w, width, n, y, width, false),
                        (false, 3) => product::<Self, 4, 3>(x, xs, w, width, n, y, width, false),
                        (false, 2) => product::<Self, 4, 2>(x, xs, w, width, n, y, width, false),
                        (false, _) => product::<Self, 4, 1>(x, xs, w, width, n, y, width, false),
                    }
                }
            }
            o += panels * PANEL;
        }
    }
}

#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn sixteen_unsigned<const R: usize, const P: usize>(
    w: &[i8],
    x: &[u8],
    inputs: usize,
    excess: &[i32],
    out: &mut Products,
) {
    unsafe {
        let mut acc = [[_mm512_setzero_si512(); P]; R];
        for g in 0..inputs / 4 {
            let ws: [__m512i; P] = std::array::from_fn(|p| {
                _mm512_loadu_si512(w.as_ptr().add(p * PANEL * inputs + 64 * g).cast())
            });
            for (l, acc) in acc.iter_mut().enumerate() {
                let four = x.as_ptr().add(l * inputs + 4 * g).cast::<i32>().read_unaligned();
                for p in 0..P {
                    acc[p] = _mm512_dpbusd_epi32(acc[p], _mm512_set1_epi32(four), ws[p]);
                }
            }
        }
        for (acc, out) in acc.iter().zip(out.chunks_exact_mut(P)) {
            for (p, out) in out.iter_mut().enumerate() {
                let excess = _mm512_loadu_si512(excess.as_ptr().add(p * PANEL).cast());
                _mm512_storeu_si512(out.as_mut_ptr().cast(), _mm512_sub_epi32(acc[p], excess));
            }
        }
    }
}

#[target_feature(enable = "avxvnni")]
unsafe fn eight_unsigned<const R: usize>(
    w: &[i8],
    x: &[u8],
    inputs: usize,
    excess: &[i32],
    out: &mut Products,
) {
    unsafe {
        let mut acc = [[_mm256_setzero_si256(); 2]; R];
        for g in 0..inputs / 4 {
            let ws: [__m256i; 2] =
                std::array::from_fn(|v| _mm256_loadu_si256(w.as_ptr().add(64 * g + 32 * v).cast()));
            for (l, acc) in acc.iter_mut().enumerate() {
                let four = x.as_ptr().add(l * inputs + 4 * g).cast::<i32>().read_unaligned();
                for v in 0..2 {
                    acc[v] = _mm256_dpbusd_avx_epi32(acc[v], _mm256_set1_epi32(four), ws[v]);
                }
            }
        }
        for (acc, out) in acc.iter().zip(out) {
            for v in 0..2 {
                let excess = _mm256_loadu_si256(excess.as_ptr().add(8 * v).cast());
                let to = out.as_mut_ptr().add(8 * v);
                _mm256_storeu_si256(to.cast(), _mm256_sub_epi32(acc[v], excess));
            }
        }
    }
}

/// vpmaddubsw takes one side unsigned: the rows' sign goes to the weights, which are never -128, so that a pair is at
/// most 2 · 128 · 127 and fits in 16 bits.
#[inline(always)]
unsafe fn eight_signed(w: &[i8], x: &[u8], inputs: usize, out: &mut Products) {
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut acc = [[_mm256_setzero_si256(); 2]; 4];
        for g in 0..inputs / 4 {
            let ws: [__m256i; 2] =
                std::array::from_fn(|v| _mm256_loadu_si256(w.as_ptr().add(64 * g + 32 * v).cast()));
            for (l, acc) in acc.iter_mut().enumerate() {
                let xs = _mm256_set1_epi32(x.as_ptr().add(l * inputs + 4 * g).cast::<i32>().read_unaligned());
                let size = _mm256_abs_epi8(xs);
                for v in 0..2 {
                    let pairs = _mm256_maddubs_epi16(size, _mm256_sign_epi8(ws[v], xs));
                    acc[v] = _mm256_add_epi32(acc[v], _mm256_madd_epi16(pairs, ones));
                }
            }
        }
        for (acc, out) in acc.iter().zip(out) {
            for v in 0..2 {
                _mm256_storeu_si256(out.as_mut_ptr().add(8 * v).cast(), acc[v]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All that the CPU has, at the ends of the range too.
    #[test]
    fn the_products_are_those_added_one_at_a_time() {
        let (rows, inputs) = (8, 64);
        let mut w: Vec<i8> = (0..32 * inputs).map(|k| (k * 7919 % 255) as i8).map(|v| v.max(-127)).collect();
        let mut x: Vec<u8> = (0..rows * inputs).map(|k| (k * 104_729 % 256) as u8).collect();
        w[..64].fill(-127);
        x[..4].fill(-128i8 as u8);
        let high: Vec<u8> = x.iter().map(|v| v ^ 128).collect();
        let weight =
            |i: usize, o: usize| i32::from(w[o / 16 * 16 * inputs + i / 4 * 64 + o % 16 * 4 + i % 4]);
        let want = |r: usize, o: usize| -> i32 {
            (0..inputs).map(|i| weight(i, o) * i32::from(x[r * inputs + i] as i8)).sum()
        };
        let excess: Vec<i32> =
            (0..32).map(|o| 128 * (0..inputs).map(|i| weight(i, o)).sum::<i32>()).collect();
        let check = |rows: usize, panels: usize, run: &dyn Fn(&[i8], &[u8], &[u8], &[i32], &mut Products)| {
            let mut out = [[0; 16]; 16];
            let n = rows * inputs;
            run(&w[..panels * 16 * inputs], &x[..n], &high[..n], &excess[..panels * 16], &mut out);
            for r in 0..rows {
                for o in 0..16 * panels {
                    assert_eq!(out[r * panels + o / 16][o % 16], want(r, o), "{rows}x{panels}, row {r}, {o}");
                }
            }
        };
        check(4, 1, &|w, x, _, _, out| unsafe { eight_signed(w, x, inputs, out) });
        if is_x86_feature_detected!("avxvnni") {
            check(4, 1, &|w, _, x, e, out| unsafe { eight_unsigned::<4>(w, x, inputs, e, out) });
            check(6, 1, &|w, _, x, e, out| unsafe { eight_unsigned::<6>(w, x, inputs, e, out) });
        }
        if wide() && is_x86_feature_detected!("avx512vnni") {
            for size in [(4, 1), (8, 1), (4, 2), (8, 2)] {
                check(size.0, size.1, &|w, _, x, e, out| __m512::products(w, x, inputs, size, e, out));
            }
        }
    }
}
