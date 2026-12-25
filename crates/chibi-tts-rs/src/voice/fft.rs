// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! The FFT of the source-filter head: radix 2, two stages in each pass over the values, which halves the loads and stores.
use std::f64::consts::PI;

use crate::simd::*;

pub struct Fft {
    pub size: usize,
    /// The twiddles of the stage whose butterflies span 2h values, at h..2h.
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// Where the first pass puts the four values that it makes of those at k, k + size / 4, ...
    places: Vec<u32>,
    pub window: Vec<f32>,
}

impl Fft {
    pub fn new(size: usize) -> Self {
        assert!(size.is_power_of_two() && size >= 16, "an FFT of {size} points");
        let bits = size.trailing_zeros();
        let twiddles = |of: fn(f64) -> f64| {
            let stage = |h: usize| (0..h).map(move |k| of(-PI * k as f64 / h as f64) as f32);
            let mut out = vec![0f32];
            out.extend((0..bits).flat_map(|b| stage(1 << b)));
            out
        };
        Fft {
            size,
            cos: twiddles(f64::cos),
            sin: twiddles(f64::sin),
            places: (0..size as u32 / 4).map(|k| k.reverse_bits() >> (32 - bits)).collect(),
            // torch.hann_window (periodic)
            window: (0..size)
                .map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / size as f64).cos()) as f32)
                .collect(),
        }
    }

    /// The forward transform of `from`, real and imaginary parts, into `to`.
    // Inlined for the instructions of the caller, which on the other targets are the same everywhere.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub fn run<L: Lanes>(&self, from: [&[f32]; 2], to: [&mut [f32]; 2]) {
        let n = self.size;
        let [re, im] = to;
        assert!(from.iter().all(|x| x.len() == n) && re.len() == n && im.len() == n);
        // SAFETY: the arrays have n values, and the twiddles too.
        unsafe {
            self.first(from[0].as_ptr(), from[1].as_ptr(), re.as_mut_ptr(), im.as_mut_ptr());
            let to = (re.as_mut_ptr(), im.as_mut_ptr());
            self.pass::<v128>(to, 4);
            let mut half = 16;
            while 2 * half < n {
                self.pass::<L>(to, half);
                half *= 4;
            }
            if half < n {
                self.last::<L>(to, half);
            }
        }
    }

    /// The bit reversal and the first two stages, whose twiddles are 1 and -i.
    #[inline(always)]
    unsafe fn first(&self, xr: *const f32, xi: *const f32, re: *mut f32, im: *mut f32) {
        let quarter = self.size / 4;
        for (k, places) in self.places.chunks_exact(4).enumerate() {
            // The values of a butterfly are a quarter apart, so that four butterflies lie side by side.
            let at = |x: *const f32, q: usize| unsafe { v128_load(x.add(4 * k + q * quarter).cast()) };
            let (ra, rb, rc, rd) = (at(xr, 0), at(xr, 2), at(xr, 1), at(xr, 3));
            let (ia, ib, ic, id) = (at(xi, 0), at(xi, 2), at(xi, 1), at(xi, 3));
            let (r0, r1, r2, r3) =
                (f32x4_add(ra, rb), f32x4_sub(ra, rb), f32x4_add(rc, rd), f32x4_sub(rc, rd));
            let (i0, i1, i2, i3) =
                (f32x4_add(ia, ib), f32x4_sub(ia, ib), f32x4_add(ic, id), f32x4_sub(ic, id));
            let r = turned([f32x4_add(r0, r2), f32x4_add(r1, i3), f32x4_sub(r0, r2), f32x4_sub(r1, i3)]);
            let i = turned([f32x4_add(i0, i2), f32x4_sub(i1, r3), f32x4_sub(i0, i2), f32x4_add(i1, r3)]);
            for (l, &place) in places.iter().enumerate() {
                unsafe {
                    v128_store(re.add(place as usize).cast(), r[l]);
                    v128_store(im.add(place as usize).cast(), i[l]);
                }
            }
        }
    }

    /// The stages whose butterflies span 2 `half` and 4 `half` values.
    #[inline(always)]
    unsafe fn pass<L: Lanes>(&self, (re, im): (*mut f32, *mut f32), half: usize) {
        for first in (0..self.size).step_by(4 * half) {
            for k in (0..half).step_by(L::N) {
                unsafe {
                    let twiddle = |at: usize| {
                        (L::read(self.cos.as_ptr().add(at + k)), L::read(self.sin.as_ptr().add(at + k)))
                    };
                    let [a, b, c, d] = [0, 1, 2, 3].map(|q| first + q * half + k);
                    let [xa, xb, xc, xd] = [a, b, c, d].map(|at| (L::read(re.add(at)), L::read(im.add(at))));
                    let w = twiddle(half);
                    let ((xa, xb), (xc, xd)) = (butterfly(xa, xb, w), butterfly(xc, xd, w));
                    let (ya, yc) = butterfly(xa, xc, twiddle(2 * half));
                    let (yb, yd) = butterfly(xb, xd, twiddle(3 * half));
                    for (at, y) in [(a, ya), (b, yb), (c, yc), (d, yd)] {
                        y.0.write(re.add(at));
                        y.1.write(im.add(at));
                    }
                }
            }
        }
    }

    /// The last stage alone.
    #[inline(always)]
    unsafe fn last<L: Lanes>(&self, (re, im): (*mut f32, *mut f32), half: usize) {
        for a in (0..half).step_by(L::N) {
            let b = a + half;
            unsafe {
                let w = (L::read(self.cos.as_ptr().add(b)), L::read(self.sin.as_ptr().add(b)));
                let (xa, xb) =
                    ((L::read(re.add(a)), L::read(im.add(a))), (L::read(re.add(b)), L::read(im.add(b))));
                let (ya, yb) = butterfly(xa, xb, w);
                ya.0.write(re.add(a));
                ya.1.write(im.add(a));
                yb.0.write(re.add(b));
                yb.1.write(im.add(b));
            }
        }
    }
}

type Complex<L> = (L, L);

/// (a + b · w, a - b · w)
#[inline(always)]
fn butterfly<L: Lanes>(a: Complex<L>, b: Complex<L>, w: Complex<L>) -> (Complex<L>, Complex<L>) {
    let x = b.0.mul(w.0).sub(b.1.mul(w.1));
    let y = b.0.mul(w.1).add(b.1.mul(w.0));
    ((a.0.add(x), a.1.add(y)), (a.0.sub(x), a.1.sub(y)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_the_discrete_fourier_transform() {
        struct Run<'a>(&'a Fft, [&'a [f32]; 2], [&'a mut [f32]; 2]);
        impl Work for Run<'_> {
            type Out = ();
            #[inline(always)]
            fn with<L: Lanes>(self) {
                self.0.run::<L>(self.1, self.2);
            }
        }
        for n in [16, 32, 64, 256, 512] {
            let wave = |k: f32| (0..n).map(|i| (i as f32 * k).sin()).collect::<Vec<f32>>();
            let (xr, xi, mut re, mut im) = (wave(0.7), wave(1.9), vec![0f32; n], vec![0f32; n]);
            widest(Run(&Fft::new(n), [&xr, &xi], [&mut re, &mut im]));
            for k in 0..n {
                let (mut r, mut i) = (0f64, 0f64);
                for t in 0..n {
                    let (sin, cos) = (-2.0 * PI * (k * t % n) as f64 / n as f64).sin_cos();
                    let (a, b) = (f64::from(xr[t]), f64::from(xi[t]));
                    r += a * cos - b * sin;
                    i += a * sin + b * cos;
                }
                let off = (r - f64::from(re[k])).abs().max((i - f64::from(im[k])).abs());
                assert!(off < 1e-4, "{n} points, bin {k}: {off}");
            }
        }
    }
}
