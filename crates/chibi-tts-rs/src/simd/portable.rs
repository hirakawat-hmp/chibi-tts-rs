#![allow(non_camel_case_types)]
use core::array::from_fn;

#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct v128([u32; 4]);

#[inline(always)]
fn f(a: v128) -> [f32; 4] {
    a.0.map(f32::from_bits)
}

#[inline(always)]
fn of(a: [f32; 4]) -> v128 {
    v128(a.map(f32::to_bits))
}

#[inline(always)]
fn bytes(a: v128) -> [i8; 16] {
    from_fn(|k| (a.0[k / 4] >> (8 * (k % 4))) as i8)
}

macro_rules! ops {
    ($($name:ident = |$($a:ident),+| $value:expr;)*) => {
        $(#[inline(always)] pub fn $name($($a: v128),+) -> v128 {
            $(let $a = f($a);)+
            of(from_fn(|k| { $(let $a = $a[k];)+ $value }))
        })*
    };
}
ops! {
    f32x4_add = |a, b| a + b;
    f32x4_sub = |a, b| a - b;
    f32x4_mul = |a, b| a * b;
    f32x4_div = |a, b| a / b;
    f32x4_min = |a, b| if a < b { a } else { b };
    f32x4_max = |a, b| if a > b { a } else { b };
    f32x4_abs = |a| a.abs();
    f32x4_sqrt = |a| a.sqrt();
    f32x4_nearest = |a| a.round_ties_even();
    madd = |a, b, c| a * b + c;
}

#[inline(always)]
pub fn f32x4_splat(a: f32) -> v128 {
    of([a; 4])
}

#[inline(always)]
pub fn i32x4_splat(a: i32) -> v128 {
    v128([a as u32; 4])
}

#[inline(always)]
pub fn i32x4_add(a: v128, b: v128) -> v128 {
    v128(from_fn(|k| a.0[k].wrapping_add(b.0[k])))
}

#[inline(always)]
pub fn i32x4_shl(a: v128, bits: u32) -> v128 {
    v128(a.0.map(|v| v << bits))
}

#[inline(always)]
pub fn i32x4_trunc_sat_f32x4(a: v128) -> v128 {
    v128(f(a).map(|v| v as i32 as u32))
}

#[inline(always)]
pub fn f32x4_convert_i32x4(a: v128) -> v128 {
    of(a.0.map(|v| v as i32 as f32))
}

#[inline(always)]
pub fn i16x8_narrow_i32x4(a: v128, b: v128) -> v128 {
    let x: [u32; 8] = from_fn(|k| {
        let v = if k < 4 { a.0[k] } else { b.0[k - 4] };
        (v as i32).clamp(-32768, 32767) as u32 & 0xffff
    });
    v128(from_fn(|k| x[2 * k] | x[2 * k + 1] << 16))
}

#[inline(always)]
pub fn i8x16_narrow_i16x8(a: v128, b: v128) -> v128 {
    let x: [u32; 16] = from_fn(|k| {
        let v = if k < 8 { a.0[k / 2] } else { b.0[k / 2 - 4] };
        ((v >> (16 * (k % 2))) as i16).clamp(-128, 127) as u32 & 0xff
    });
    v128(from_fn(|k| x[4 * k] | x[4 * k + 1] << 8 | x[4 * k + 2] << 16 | x[4 * k + 3] << 24))
}

#[inline(always)]
pub fn i32x4_shuffle<const A: usize, const B: usize, const C: usize, const D: usize>(
    a: v128,
    b: v128,
) -> v128 {
    let of = |k: usize| if k < 4 { a.0[k] } else { b.0[k - 4] };
    v128([of(A), of(B), of(C), of(D)])
}

/// Each lane of c plus the four products of a's and b's signed bytes there.
#[inline(always)]
pub fn i32x4_dot_add(a: v128, b: v128, c: v128) -> v128 {
    let (a, b) = (bytes(a), bytes(b));
    let p: [i32; 16] = from_fn(|k| i32::from(a[k]) * i32::from(b[k]));
    let sum = |k: usize| p[4 * k] + p[4 * k + 1] + p[4 * k + 2] + p[4 * k + 3];
    v128(from_fn(|k| c.0[k].wrapping_add(sum(k) as u32)))
}

/// # Safety
/// `p` points at 16 readable bytes.
#[inline(always)]
pub unsafe fn v128_load(p: *const v128) -> v128 {
    unsafe { p.read_unaligned() }
}

/// # Safety
/// `p` points at 16 writable bytes.
#[inline(always)]
pub unsafe fn v128_store(p: *mut v128, a: v128) {
    unsafe { p.write_unaligned(a) }
}

/// # Safety
/// `p` points at 4 readable bytes.
#[inline(always)]
pub unsafe fn v128_load32_splat(p: *const u32) -> v128 {
    v128([unsafe { p.read_unaligned() }; 4])
}

#[inline(always)]
fn of_bytes(a: [u8; 16]) -> v128 {
    v128(from_fn(|k| u32::from_le_bytes([a[4 * k], a[4 * k + 1], a[4 * k + 2], a[4 * k + 3]])))
}

#[inline(always)]
pub fn i8x16_splat(a: i8) -> v128 {
    of_bytes([a as u8; 16])
}

#[inline(always)]
pub fn v128_and(a: v128, b: v128) -> v128 {
    v128(from_fn(|k| a.0[k] & b.0[k]))
}

#[inline(always)]
pub fn u8x16_shr(a: v128, bits: u32) -> v128 {
    of_bytes(bytes(a).map(|v| v as u8 >> bits))
}

/// The bytes of a at the places in b, 0 for a place past 15.
#[inline(always)]
pub fn i8x16_swizzle(a: v128, b: v128) -> v128 {
    let (a, b) = (bytes(a), bytes(b));
    of_bytes(from_fn(|k| a.get(b[k] as u8 as usize).map_or(0, |v| *v as u8)))
}
