#![allow(non_camel_case_types)]
use core::arch::aarch64::*;
use core::mem::transmute;

pub type v128 = float32x4_t;

#[inline(always)]
fn i(a: v128) -> int32x4_t {
    unsafe { vreinterpretq_s32_f32(a) }
}

#[inline(always)]
fn f(a: int32x4_t) -> v128 {
    unsafe { vreinterpretq_f32_s32(a) }
}

macro_rules! ops {
    ($($name:ident($($a:ident),+) = $neon:ident;)*) => {
        $(#[inline(always)] pub fn $name($($a: v128),+) -> v128 { unsafe { $neon($($a),+) } })*
    };
}
ops! {
    f32x4_add(a, b) = vaddq_f32;
    f32x4_sub(a, b) = vsubq_f32;
    f32x4_mul(a, b) = vmulq_f32;
    f32x4_div(a, b) = vdivq_f32;
    f32x4_min(a, b) = vminq_f32;
    f32x4_max(a, b) = vmaxq_f32;
    f32x4_abs(a) = vabsq_f32;
    f32x4_sqrt(a) = vsqrtq_f32;
    f32x4_nearest(a) = vrndnq_f32;
}

/// a · b + c in one rounding.
#[inline(always)]
pub fn madd(a: v128, b: v128, c: v128) -> v128 {
    unsafe { vfmaq_f32(c, a, b) }
}

#[inline(always)]
pub fn f32x4_splat(a: f32) -> v128 {
    unsafe { vdupq_n_f32(a) }
}

#[inline(always)]
pub fn i32x4_splat(a: i32) -> v128 {
    unsafe { f(vdupq_n_s32(a)) }
}

#[inline(always)]
pub fn i32x4_add(a: v128, b: v128) -> v128 {
    unsafe { f(vaddq_s32(i(a), i(b))) }
}

#[inline(always)]
pub fn i32x4_shl(a: v128, bits: u32) -> v128 {
    unsafe { f(vshlq_s32(i(a), vdupq_n_s32(bits as i32))) }
}

#[inline(always)]
pub fn i32x4_trunc_sat_f32x4(a: v128) -> v128 {
    unsafe { f(vcvtq_s32_f32(a)) }
}

#[inline(always)]
pub fn f32x4_convert_i32x4(a: v128) -> v128 {
    unsafe { vcvtq_f32_s32(i(a)) }
}

#[inline(always)]
pub fn i16x8_narrow_i32x4(a: v128, b: v128) -> v128 {
    unsafe { vreinterpretq_f32_s16(vcombine_s16(vqmovn_s32(i(a)), vqmovn_s32(i(b)))) }
}

#[inline(always)]
pub fn i8x16_narrow_i16x8(a: v128, b: v128) -> v128 {
    unsafe {
        let (a, b) = (vreinterpretq_s16_f32(a), vreinterpretq_s16_f32(b));
        vreinterpretq_f32_s8(vcombine_s8(vqmovn_s16(a), vqmovn_s16(b)))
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

/// Each lane of c plus the four products of a's and b's signed bytes there.
#[cfg(target_feature = "dotprod")]
#[inline(always)]
pub fn i32x4_dot_add(a: v128, b: v128, c: v128) -> v128 {
    let mut sum = c;
    // vdotq_s32 is not stable yet.
    unsafe {
        core::arch::asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) sum, in(vreg) a, in(vreg) b,
                         options(pure, nomem, nostack, preserves_flags));
    }
    sum
}

/// The same where the build does not count on ARMv8.2's sdot. No product here is of -128 and -128, so that two fit in
/// 16 bits.
#[cfg(not(target_feature = "dotprod"))]
#[inline(always)]
pub fn i32x4_dot_add(a: v128, b: v128, c: v128) -> v128 {
    unsafe {
        let (a, b) = (vreinterpretq_s8_f32(a), vreinterpretq_s8_f32(b));
        let (low, high) = (vmull_s8(vget_low_s8(a), vget_low_s8(b)), vmull_high_s8(a, b));
        f(vpadalq_s16(i(c), vpaddq_s16(low, high)))
    }
}

/// # Safety
/// `p` points at 16 readable bytes.
#[inline(always)]
pub unsafe fn v128_load(p: *const v128) -> v128 {
    unsafe { vld1q_f32(p.cast()) }
}

/// # Safety
/// `p` points at 16 writable bytes.
#[inline(always)]
pub unsafe fn v128_store(p: *mut v128, a: v128) {
    unsafe { vst1q_f32(p.cast(), a) }
}

/// # Safety
/// `p` points at 4 readable bytes.
#[inline(always)]
pub unsafe fn v128_load32_splat(p: *const u32) -> v128 {
    unsafe { vreinterpretq_f32_u32(vdupq_n_u32(p.read_unaligned())) }
}

#[inline(always)]
pub fn i8x16_splat(a: i8) -> v128 {
    unsafe { vreinterpretq_f32_s8(vdupq_n_s8(a)) }
}

#[inline(always)]
pub fn v128_and(a: v128, b: v128) -> v128 {
    unsafe { f(vandq_s32(i(a), i(b))) }
}

#[inline(always)]
pub fn u8x16_shr(a: v128, bits: u32) -> v128 {
    unsafe { vreinterpretq_f32_u8(vshlq_u8(vreinterpretq_u8_f32(a), vdupq_n_s8(-(bits as i8)))) }
}

/// The bytes of a at the places in b, 0 for a place past 15.
#[inline(always)]
pub fn i8x16_swizzle(a: v128, b: v128) -> v128 {
    unsafe { vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(a), vreinterpretq_u8_f32(b))) }
}
