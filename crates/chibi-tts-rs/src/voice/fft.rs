// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! The radix-2 FFT of the source-filter head.
use std::f64::consts::PI;

use crate::simd::*;

pub struct Fft {
    pub size: usize,
    /// The twiddles of each stage (span 2, 4, ..., size), contiguous so the butterflies become SIMD.
    stages: Vec<(Vec<f32>, Vec<f32>)>,
    reversed: Vec<u32>,
    pub window: Vec<f32>,
}

impl Fft {
    pub fn new(size: usize) -> Self {
        assert!(size.is_power_of_two() && size >= 8, "an FFT of {size} points");
        let bits = size.trailing_zeros();
        let stages = (1..=bits)
            .map(|stage| {
                let span = 1usize << stage;
                let angle = |k: usize| -2.0 * PI * k as f64 / span as f64;
                (
                    (0..span / 2).map(|k| angle(k).cos() as f32).collect(),
                    (0..span / 2).map(|k| angle(k).sin() as f32).collect(),
                )
            })
            .collect();
        Fft {
            size,
            stages,
            reversed: (0..size as u32).map(|i| i.reverse_bits() >> (32 - bits)).collect(),
            // torch.hann_window (periodic)
            window: (0..size)
                .map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / size as f64).cos()) as f32)
                .collect(),
        }
    }

    /// In-place forward transform.
    pub fn run(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.size;
        let (re, im) = (&mut re[..n], &mut im[..n]);
        for i in 0..n {
            let j = self.reversed[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        unsafe { stages(re, im, &self.stages) };
    }
}

/// (a + x, a - x) with x = b · (c + i s), as four complex numbers a = (ra, ia), b = (rb, ib).
#[inline(always)]
fn butterfly(ra: v128, ia: v128, rb: v128, ib: v128, c: v128, s: v128) -> [v128; 4] {
    let x = f32x4_sub(f32x4_mul(rb, c), f32x4_mul(ib, s));
    let y = f32x4_add(f32x4_mul(rb, s), f32x4_mul(ib, c));
    [f32x4_add(ra, x), f32x4_add(ia, y), f32x4_sub(ra, x), f32x4_sub(ia, y)]
}

/// The stages after the bit reversal. The first two, whose butterflies span fewer than four values, take eight values at a
/// time and gather each butterfly's halves with shuffles.
unsafe fn stages(re: &mut [f32], im: &mut [f32], stages: &[(Vec<f32>, Vec<f32>)]) {
    let n = re.len();
    let (rp, ip) = (re.as_mut_ptr(), im.as_mut_ptr());
    unsafe {
        let (c, s) = (f32x4_splat(stages[0].0[0]), f32x4_splat(stages[0].1[0]));
        for at in (0..n).step_by(8) {
            let (r0, r1) = (v128_load(rp.add(at).cast()), v128_load(rp.add(at + 4).cast()));
            let (i0, i1) = (v128_load(ip.add(at).cast()), v128_load(ip.add(at + 4).cast()));
            let [ra, ia, rb, ib] = butterfly(
                i32x4_shuffle::<0, 2, 4, 6>(r0, r1),
                i32x4_shuffle::<0, 2, 4, 6>(i0, i1),
                i32x4_shuffle::<1, 3, 5, 7>(r0, r1),
                i32x4_shuffle::<1, 3, 5, 7>(i0, i1),
                c,
                s,
            );
            v128_store(rp.add(at).cast(), i32x4_shuffle::<0, 4, 1, 5>(ra, rb));
            v128_store(rp.add(at + 4).cast(), i32x4_shuffle::<2, 6, 3, 7>(ra, rb));
            v128_store(ip.add(at).cast(), i32x4_shuffle::<0, 4, 1, 5>(ia, ib));
            v128_store(ip.add(at + 4).cast(), i32x4_shuffle::<2, 6, 3, 7>(ia, ib));
        }
        let (cos, sin) = (&stages[1].0, &stages[1].1);
        let (c, s) = (load(&[cos[0], cos[1], cos[0], cos[1]]), load(&[sin[0], sin[1], sin[0], sin[1]]));
        for at in (0..n).step_by(8) {
            let (r0, r1) = (v128_load(rp.add(at).cast()), v128_load(rp.add(at + 4).cast()));
            let (i0, i1) = (v128_load(ip.add(at).cast()), v128_load(ip.add(at + 4).cast()));
            let [ra, ia, rb, ib] = butterfly(
                i32x4_shuffle::<0, 1, 4, 5>(r0, r1),
                i32x4_shuffle::<0, 1, 4, 5>(i0, i1),
                i32x4_shuffle::<2, 3, 6, 7>(r0, r1),
                i32x4_shuffle::<2, 3, 6, 7>(i0, i1),
                c,
                s,
            );
            v128_store(rp.add(at).cast(), i32x4_shuffle::<0, 1, 4, 5>(ra, rb));
            v128_store(rp.add(at + 4).cast(), i32x4_shuffle::<2, 3, 6, 7>(ra, rb));
            v128_store(ip.add(at).cast(), i32x4_shuffle::<0, 1, 4, 5>(ia, ib));
            v128_store(ip.add(at + 4).cast(), i32x4_shuffle::<2, 3, 6, 7>(ia, ib));
        }
        for (cos, sin) in &stages[2..] {
            let half = cos.len();
            for first in (0..n).step_by(2 * half) {
                for k in (0..half).step_by(4) {
                    let (a, b) = (first + k, first + half + k);
                    let [ra, ia, rb, ib] = butterfly(
                        v128_load(rp.add(a).cast()),
                        v128_load(ip.add(a).cast()),
                        v128_load(rp.add(b).cast()),
                        v128_load(ip.add(b).cast()),
                        v128_load(cos.as_ptr().add(k).cast()),
                        v128_load(sin.as_ptr().add(k).cast()),
                    );
                    v128_store(rp.add(a).cast(), ra);
                    v128_store(ip.add(a).cast(), ia);
                    v128_store(rp.add(b).cast(), rb);
                    v128_store(ip.add(b).cast(), ib);
                }
            }
        }
    }
}
