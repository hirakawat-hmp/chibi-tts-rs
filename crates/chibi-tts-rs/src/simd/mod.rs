//! Four-lane SIMD under WebAssembly's names, so that one source of the kernels serves every target: the wasm build uses
//! the instructions themselves, arm64 uses NEON, x86-64 built for AVX2 uses that and everything else plain Rust.
#[cfg(target_arch = "wasm32")]
mod imp {
    #[cfg(target_feature = "relaxed-simd")]
    pub use core::arch::wasm32::i32x4_relaxed_dot_i8x16_i7x16_add as i32x4_dot_add;
    pub use core::arch::wasm32::{
        f32x4_abs, f32x4_add, f32x4_convert_i32x4, f32x4_div, f32x4_max, f32x4_min, f32x4_mul, f32x4_nearest,
        f32x4_splat, f32x4_sqrt, f32x4_sub, i8x16_narrow_i16x8, i8x16_splat, i8x16_swizzle,
        i16x8_narrow_i32x4, i32x4_add, i32x4_shl, i32x4_shuffle, i32x4_splat, i32x4_trunc_sat_f32x4,
        u8x16_shr, v128, v128_and, v128_load, v128_load32_splat, v128_store,
    };

    /// a · b + c, in one rounding where the build has relaxed SIMD.
    #[inline(always)]
    pub fn madd(a: v128, b: v128, c: v128) -> v128 {
        #[cfg(target_feature = "relaxed-simd")]
        return core::arch::wasm32::f32x4_relaxed_madd(a, b, c);
        #[cfg(not(target_feature = "relaxed-simd"))]
        f32x4_add(c, f32x4_mul(a, b))
    }
}

#[cfg(all(target_arch = "aarch64", not(portable)))]
#[path = "neon.rs"]
mod imp;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", not(portable)))]
#[path = "x86.rs"]
mod imp;

#[cfg(any(
    portable,
    not(any(
        target_arch = "aarch64",
        target_arch = "wasm32",
        all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")
    ))
))]
#[path = "portable.rs"]
mod imp;

mod lanes;

pub use imp::*;
pub use lanes::*;

#[inline(always)]
pub fn lanes(a: v128) -> [f32; 4] {
    let mut out = [0f32; 4];
    unsafe { v128_store(out.as_mut_ptr().cast(), a) };
    out
}

#[inline(always)]
pub fn load(x: &[f32; 4]) -> v128 {
    unsafe { v128_load(x.as_ptr().cast()) }
}

/// Four vectors as the rows of a matrix -> its columns.
#[inline(always)]
pub fn turned(r: [v128; 4]) -> [v128; 4] {
    let (a, b) = (i32x4_shuffle::<0, 4, 1, 5>(r[0], r[1]), i32x4_shuffle::<2, 6, 3, 7>(r[0], r[1]));
    let (c, d) = (i32x4_shuffle::<0, 4, 1, 5>(r[2], r[3]), i32x4_shuffle::<2, 6, 3, 7>(r[2], r[3]));
    [
        i32x4_shuffle::<0, 1, 4, 5>(a, c),
        i32x4_shuffle::<2, 3, 6, 7>(a, c),
        i32x4_shuffle::<0, 1, 4, 5>(b, d),
        i32x4_shuffle::<2, 3, 6, 7>(b, d),
    ]
}
