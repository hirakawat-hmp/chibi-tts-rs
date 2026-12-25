// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! Functions as polynomials without branches or calls, so that the loops over them become SIMD.
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_2_PI, LOG2_E};

use crate::simd::*;

/// A whole number between -2^22 and 2^22 as an integer, in the low 23 bits. `as i32` keeps the loops over this from
/// becoming SIMD on x86-64, because it treats values out of range apart.
#[inline(always)]
fn low_bits(n: f32) -> u32 {
    (n + 12_582_912.0).to_bits()
}

#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * LOG2_E).round_ties_even();
    let r = x - n * 0.693_145_75 - n * 1.428_606_8e-6;
    let p = 1.0
        + r * (1.0
            + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_42 + r * (0.008_333_45 + r * 0.001_391_7)))));
    p * f32::from_bits((low_bits(n).wrapping_add(127)) << 23)
}

/// exp(x) for x <= 0.
#[inline(always)]
pub fn exp_negative<L: Lanes>(x: L) -> L {
    let x = x.max(L::splat(-87.0));
    let n = x.mul(L::splat(LOG2_E)).nearest();
    let r = n.madd(L::splat(-std::f32::consts::LN_2), x);
    let mut p = L::splat(0.008_333_45);
    for c in [0.041_666_42, 0.166_666_67, 0.5, 1.0, 1.0] {
        p = p.madd(r, L::splat(c));
    }
    p.mul(n.power())
}

/// The erf form, as PyTorch's F.gelu: max(x, 0) - |x|/2 · erfc(|x|/√2), with erfc by Abramowitz and Stegun 7.1.26.
#[inline(always)]
pub fn gelu<L: Lanes>(x: L) -> L {
    let a = x.abs();
    let one = L::splat(1.0);
    let t = one.div(L::splat(0.327_591_1 * FRAC_1_SQRT_2).madd(a, one));
    let mut p = L::splat(1.061_405_4);
    for c in [-1.453_152_1, 1.421_413_7, -0.284_496_74, 0.254_829_6] {
        p = p.madd(t, L::splat(c));
    }
    let e = t.mul(p).mul(exp_negative(a.mul(a).mul(L::splat(-0.5))));
    a.mul(L::splat(-0.5)).madd(e, x.max(L::splat(0.0)))
}

/// (sin x, cos x), within a few ulp for |x| below about 10^4: x reduced by multiples of pi/2 in three parts (Cody and
/// Waite), then the Cephes polynomials on [-pi/4, pi/4] and the quadrant chosen by selects.
#[inline(always)]
pub fn sin_cos(x: f32) -> (f32, f32) {
    let q = (x * FRAC_2_PI).round_ties_even();
    let r = x - q * 1.570_312_5 - q * 4.837_513e-4 - q * 7.549_79e-8;
    let r2 = r * r;
    let s = r + r * r2 * (-1.666_665_5e-1 + r2 * (8.332_161e-3 + r2 * -1.951_529_6e-4));
    let c = 1.0 - 0.5 * r2 + r2 * r2 * (4.166_664_6e-2 + r2 * (-1.388_731_6e-3 + r2 * 2.443_315_7e-5));
    let quadrant = low_bits(q);
    let (sin, cos) = if quadrant & 1 != 0 { (c, s) } else { (s, c) };
    let sin = if quadrant & 2 != 0 { -sin } else { sin };
    let cos = if (quadrant + 1) & 2 != 0 { -cos } else { cos };
    (sin, cos)
}

/// ln x for x > 0 and finite: x split into m · 2^e with m in [√½, √2), then the Cephes polynomial in m - 1.
#[inline(always)]
pub fn ln(x: f32) -> f32 {
    let bits = x.to_bits();
    let mut e = ((bits >> 23) & 0xff) as i32 - 126;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f00_0000);
    let small = m < FRAC_1_SQRT_2;
    e -= i32::from(small);
    m = if small { m + m - 1.0 } else { m - 1.0 };
    let z = m * m;
    let mut y = 7.037_683_6e-2;
    for c in [
        -1.151_461e-1,
        1.167_699_9e-1,
        -1.242_014_1e-1,
        1.424_932_3e-1,
        -1.666_805_8e-1,
        2.000_071_4e-1,
        -2.499_999_4e-1,
        3.333_333e-1,
    ] {
        y = y * m + c;
    }
    let e = e as f32;
    y = y * m * z + -2.121_944_4e-4 * e - 0.5 * z;
    m + y + 0.693_359_4 * e
}

#[cfg(test)]
mod tests {
    use super::*;

    fn worst(range: impl Iterator<Item = f32>, off: impl Fn(f32) -> f64) -> f64 {
        range.map(off).fold(0.0, f64::max)
    }

    #[test]
    fn stay_close_to_the_exact_values() {
        let near = |scale: f32| (-200_000..200_000).map(move |i| i as f32 * scale);
        assert!(worst(near(4e-4), |x| (exp(x) as f64 / (x as f64).exp() - 1.0).abs()) < 4e-7);
        assert!(worst(near(0.035), |x| (sin_cos(x).0 as f64 - (x as f64).sin()).abs()) < 2e-6);
        assert!(worst(near(0.035), |x| (sin_cos(x).1 as f64 - (x as f64).cos()).abs()) < 2e-6);
        let positive = (1..2_000_000).map(|i| i as f32 * 5e-7);
        assert!(worst(positive, |x| (ln(x) as f64 - (x as f64).ln()).abs()) < 1e-6);
        let four = |f: fn(v128) -> v128, x: f32| lanes(f(f32x4_splat(x)))[2] as f64;
        let below = (0..200_000).map(|i| i as f32 * -4e-4);
        assert!(worst(below, |x| (four(exp_negative, x) / (x as f64).exp() - 1.0).abs()) < 1e-5);
        assert!(worst(near(4e-5), |x| (four(gelu, x) - gelu64(x as f64)).abs()) < 2e-6);
    }

    fn gelu64(x: f64) -> f64 {
        let z = x / std::f64::consts::SQRT_2;
        let (mut term, mut sum, mut n) = (z, z, 1.0);
        while term.abs() > 1e-17 * sum.abs() {
            term *= 2.0 * z * z / (2.0 * n + 1.0);
            sum += term;
            n += 1.0;
        }
        0.5 * x * (1.0 + 2.0 / std::f64::consts::PI.sqrt() * (-z * z).exp() * sum)
    }
}
