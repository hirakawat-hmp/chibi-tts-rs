//! AVX2 and FMA, which the build counts on (.cargo/config.toml), and AVX-512 for the two products where the CPU has it.
#![allow(non_camel_case_types)]
use core::arch::x86_64::*;
use core::mem::transmute;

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

/// The integer products of a panel's sixteen outputs, [inputs / 4][16][4], with four rows of signed bytes.
#[inline(always)]
pub fn kernel(w: &[i8], x: &[u8], inputs: usize) -> [[v128; 4]; 4] {
    assert!(w.len() == 16 * inputs && x.len() == 4 * inputs && inputs.is_multiple_of(4));
    // SAFETY: the lengths are checked above, and the features here.
    unsafe {
        if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512f") {
            kernel_vnni(w, x, inputs)
        } else {
            kernel_avx2(w, x, inputs)
        }
    }
}

/// vpdpbusd takes the rows' bytes unsigned, so they go in 128 higher and 128 times the weights comes off the sums.
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn kernel_vnni(w: &[i8], x: &[u8], inputs: usize) -> [[v128; 4]; 4] {
    unsafe {
        let high = _mm512_set1_epi8(-128);
        let mut acc = [_mm512_setzero_si512(); 4];
        let mut excess = _mm512_setzero_si512();
        for g in 0..inputs / 4 {
            let ws = _mm512_loadu_si512(w.as_ptr().add(64 * g).cast());
            excess = _mm512_dpbusd_epi32(excess, high, ws);
            for (l, acc) in acc.iter_mut().enumerate() {
                let four = x.as_ptr().add(l * inputs + 4 * g).cast::<i32>().read_unaligned();
                *acc = _mm512_dpbusd_epi32(*acc, _mm512_xor_si512(_mm512_set1_epi32(four), high), ws);
            }
        }
        transmute(acc.map(|a| _mm512_sub_epi32(a, excess)))
    }
}

/// vpmaddubsw takes one side unsigned: the rows' sign goes to the weights, which are never -128, so that a pair is at
/// most 2 · 128 · 127 and fits in 16 bits.
#[inline(always)]
unsafe fn kernel_avx2(w: &[i8], x: &[u8], inputs: usize) -> [[v128; 4]; 4] {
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
        transmute(acc)
    }
}

/// `matrix::four_rows`.
///
/// # Safety
/// As there.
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
        if is_x86_feature_detected!("avx512f") {
            four_rows_avx512(x, xs, w, ws, n, y, ys, add)
        } else {
            four_rows_avx2(x, xs, w, ws, n, y, ys, add)
        }
    }
}

#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn four_rows_avx512(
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
        let mut acc = [_mm512_setzero_ps(); 4];
        if add {
            for (r, acc) in acc.iter_mut().enumerate() {
                *acc = _mm512_loadu_ps(y.add(r * ys));
            }
        }
        for i in 0..n {
            let line = _mm512_loadu_ps(w.add(i * ws));
            for (r, acc) in acc.iter_mut().enumerate() {
                *acc = _mm512_fmadd_ps(_mm512_set1_ps(*x.add(r * xs + i)), line, *acc);
            }
        }
        for (r, acc) in acc.iter().enumerate() {
            _mm512_storeu_ps(y.add(r * ys), *acc);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn four_rows_avx2(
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
        let mut acc = [[_mm256_setzero_ps(); 2]; 4];
        if add {
            for (r, acc) in acc.iter_mut().enumerate() {
                *acc = std::array::from_fn(|v| _mm256_loadu_ps(y.add(r * ys + 8 * v)));
            }
        }
        for i in 0..n {
            let line: [__m256; 2] = std::array::from_fn(|v| _mm256_loadu_ps(w.add(i * ws + 8 * v)));
            for (r, acc) in acc.iter_mut().enumerate() {
                let a = _mm256_set1_ps(*x.add(r * xs + i));
                for v in 0..2 {
                    acc[v] = _mm256_fmadd_ps(a, line[v], acc[v]);
                }
            }
        }
        for (r, acc) in acc.iter().enumerate() {
            for (v, lanes) in acc.iter().enumerate() {
                _mm256_storeu_ps(y.add(r * ys + 8 * v), *lanes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both of them, whichever the CPU would take, at the ends of the range too.
    #[test]
    fn the_products_are_those_added_one_at_a_time() {
        let inputs = 64;
        let mut w: Vec<i8> = (0..16 * inputs).map(|k| (k * 7919 % 255) as i8).map(|v| v.max(-127)).collect();
        let mut x: Vec<u8> = (0..4 * inputs).map(|k| (k * 104_729 % 256) as u8).collect();
        w[..64].fill(-127);
        x[..4].fill(-128i8 as u8);
        let want: Vec<i32> = (0..64)
            .map(|k| {
                let (row, output) = (k / 16, k % 16);
                let product = |i: usize| {
                    i32::from(w[i / 4 * 64 + 4 * output + i % 4]) * i32::from(x[row * inputs + i] as i8)
                };
                (0..inputs).map(product).sum()
            })
            .collect();
        let flat = |sums: [[v128; 4]; 4]| -> [i32; 64] { unsafe { transmute(sums) } };
        assert_eq!(flat(unsafe { kernel_avx2(&w, &x, inputs) })[..], want);
        assert_eq!(flat(kernel(&w, &x, inputs))[..], want);
    }
}
