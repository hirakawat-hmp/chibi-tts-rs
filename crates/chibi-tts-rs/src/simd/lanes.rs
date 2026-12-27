//! Loops over float32 written once for vectors of any width: four lanes everywhere, and AVX2's eight and AVX-512's
//! sixteen on x86-64. Every width gives the same bits.
use super::*;

/// The outputs of a panel of weights.
pub const PANEL: usize = 16;

/// A block of integer products: rows, then panels, then the panel's outputs.
pub type Products = [[i32; PANEL]; 16];

/// A vector of `N` float32 values, a divisor of 16, with the shapes of products that suit its registers.
///
/// # Safety
/// The functions that are unsafe need `N` readable or writable values where they are given a pointer.
pub trait Lanes: Copy {
    const N: usize;
    /// The sums that `tiles` keeps going at once, at most three quarters of the registers.
    const SUMS: usize;
    unsafe fn read(from: *const f32) -> Self;
    unsafe fn write(self, to: *mut f32);
    fn splat(a: f32) -> Self;
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    fn div(self, b: Self) -> Self;
    fn min(self, b: Self) -> Self;
    fn max(self, b: Self) -> Self;
    fn abs(self) -> Self;
    fn nearest(self) -> Self;
    /// a · b + c, in one rounding where the CPU can.
    fn madd(self, b: Self, c: Self) -> Self;
    /// Times 2 to the power of whole numbers `n`. The value and the result are positive and not subnormal.
    fn scaled(self, n: Self) -> Self;
    /// The first `N` vectors, as the rows of a matrix, to its columns.
    fn turn(square: &mut [Self; PANEL]);
    /// Integers as float32.
    unsafe fn read_ints(from: *const i32) -> Self;
    /// Sixteen whole numbers, from `part` of the first lane of each vector, as signed bytes that stop at the ends of their range.
    fn bytes(part: impl Fn(usize) -> Self) -> v128;

    /// The rows and panels that `products` takes at once, at most 16 together. It takes fewer rows too, any multiple of
    /// 4, and one panel.
    fn block() -> (usize, usize) {
        (4, 1)
    }

    /// Whether `products` takes the rows' bytes 128 higher, as unsigned ones.
    fn unsigned() -> bool {
        false
    }

    /// The integer products of `rows` rows of bytes, [rows][inputs], and `panels` panels, [panels][inputs / 4][16][4]. With
    /// unsigned bytes, `excess` is what they add to each output.
    fn products(w: &[i8], x: &[u8], inputs: usize, size: (usize, usize), excess: &[i32], out: &mut Products);

    /// y[4 rows][16] += x[4 rows][n] · w[n][16], as `product`.
    ///
    /// # Safety
    /// As there.
    unsafe fn four_rows(m: Dense);
}

/// The matrices of a product, y = x · w. x has the value of row r and column i at r · xs + i · xn; the rows of w and y are
/// ws and ys apart.
#[derive(Clone, Copy)]
pub struct Dense {
    pub x: *const f32,
    pub xs: usize,
    pub xn: usize,
    pub w: *const f32,
    pub ws: usize,
    pub y: *mut f32,
    pub ys: usize,
    /// The columns of x and rows of w.
    pub n: usize,
}

/// y[R rows][V vectors] = x[R rows][n] · w[n][V vectors], plus what y held unless `tops` are given, which
/// are raised to the largest value of each of their columns.
///
/// # Safety
/// The matrices have those rows and vectors.
#[inline(always)]
pub unsafe fn product<L: Lanes, const R: usize, const V: usize>(m: Dense, tops: Option<&mut [L; V]>) {
    unsafe {
        let mut acc = [[L::splat(0.0); V]; R];
        if tops.is_none() {
            acc = std::array::from_fn(|r| std::array::from_fn(|v| L::read(m.y.add(r * m.ys + L::N * v))));
        }
        let (mut x, mut w) = (m.x, m.w);
        for _ in 0..m.n / 2 {
            step(&mut acc, x, m.xs, w);
            step(&mut acc, x.wrapping_add(m.xn), m.xs, w.wrapping_add(m.ws));
            (x, w) = (x.wrapping_add(2 * m.xn), w.wrapping_add(2 * m.ws));
        }
        if m.n % 2 == 1 {
            step(&mut acc, x, m.xs, w);
        }
        for (r, acc) in acc.iter().enumerate() {
            for (v, lanes) in acc.iter().enumerate() {
                lanes.write(m.y.add(r * m.ys + L::N * v));
            }
        }
        if let Some(tops) = tops {
            for acc in &acc {
                for v in 0..V {
                    tops[v] = tops[v].max(acc[v]);
                }
            }
        }
    }
}

/// One column of x times its row of w, added to `acc`.
#[inline(always)]
unsafe fn step<L: Lanes, const R: usize, const V: usize>(
    acc: &mut [[L; V]; R],
    x: *const f32,
    xs: usize,
    w: *const f32,
) {
    unsafe {
        let line: [L; V] = std::array::from_fn(|v| L::read(w.add(L::N * v)));
        for (r, acc) in acc.iter_mut().enumerate() {
            let a = L::splat(*x.add(r * xs));
            for v in 0..V {
                acc[v] = a.madd(line[v], acc[v]);
            }
        }
    }
}

/// `product` of any number of rows, as many at once as the registers hold.
///
/// # Safety
/// As there.
#[inline(always)]
pub unsafe fn tiles<L: Lanes, const V: usize>(m: Dense, rows: usize, mut tops: Option<&mut [L; V]>) {
    let mut r = 0;
    while r < rows {
        unsafe {
            let m = Dense { x: m.x.add(r), xs: 1, y: m.y.add(r * m.ys), ..m };
            macro_rules! first_that_fits {
                ($($R:literal)*) => {
                    match (L::SUMS / V).min(rows - r) {
                        $($R.. => { product::<L, $R, V>(m, tops.as_deref_mut()); $R })*
                        _ => unreachable!(),
                    }
                };
            }
            r += first_that_fits!(24 12 8 6 4 3 2 1);
        }
    }
}

/// Work to do with the widest vectors that the CPU has.
pub trait Work {
    type Out;
    /// Inlined, so that it is compiled for the vectors' instructions.
    fn with<L: Lanes>(self) -> Self::Out;
}

/// Loops over single values, for the compiler to make vectors of.
pub struct Loops<F>(pub F);

impl<R, F: FnOnce() -> R> Work for Loops<F> {
    type Out = R;
    #[inline(always)]
    fn with<L: Lanes>(self) -> R {
        (self.0)()
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma", not(portable))))]
#[inline(always)]
pub fn widest<W: Work>(work: W) -> W::Out {
    work.with::<v128>()
}

impl Lanes for v128 {
    const N: usize = 4;
    // With 24 on arm64, the compiler runs out of registers and copies most of them around at every step.
    const SUMS: usize = if cfg!(target_arch = "aarch64") { 18 } else { 12 };
    #[inline(always)]
    unsafe fn read(from: *const f32) -> Self {
        unsafe { v128_load(from.cast()) }
    }
    #[inline(always)]
    unsafe fn write(self, to: *mut f32) {
        unsafe { v128_store(to.cast(), self) }
    }
    #[inline(always)]
    fn splat(a: f32) -> Self {
        f32x4_splat(a)
    }
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        f32x4_add(self, b)
    }
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        f32x4_sub(self, b)
    }
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        f32x4_mul(self, b)
    }
    #[inline(always)]
    fn div(self, b: Self) -> Self {
        f32x4_div(self, b)
    }
    #[inline(always)]
    fn min(self, b: Self) -> Self {
        f32x4_min(self, b)
    }
    #[inline(always)]
    fn max(self, b: Self) -> Self {
        f32x4_max(self, b)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        f32x4_abs(self)
    }
    #[inline(always)]
    fn nearest(self) -> Self {
        f32x4_nearest(self)
    }
    #[inline(always)]
    fn madd(self, b: Self, c: Self) -> Self {
        madd(self, b, c)
    }
    #[inline(always)]
    fn scaled(self, n: Self) -> Self {
        i32x4_add(self, i32x4_shl(i32x4_trunc_sat_f32x4(n), 23))
    }
    #[inline(always)]
    fn turn(s: &mut [Self; PANEL]) {
        [s[0], s[1], s[2], s[3]] = turned([s[0], s[1], s[2], s[3]]);
    }
    #[inline(always)]
    unsafe fn read_ints(from: *const i32) -> Self {
        unsafe { f32x4_convert_i32x4(v128_load(from.cast())) }
    }
    #[inline(always)]
    fn bytes(part: impl Fn(usize) -> Self) -> v128 {
        let q: [v128; 4] = std::array::from_fn(|k| i32x4_trunc_sat_f32x4(part(4 * k)));
        i8x16_narrow_i16x8(i16x8_narrow_i32x4(q[0], q[1]), i16x8_narrow_i32x4(q[2], q[3]))
    }
    #[inline(always)]
    fn products(w: &[i8], x: &[u8], inputs: usize, size: (usize, usize), _: &[i32], out: &mut Products) {
        assert!(size == (4, 1));
        kernel(w, x, inputs, out);
    }
    #[inline(always)]
    unsafe fn four_rows(m: Dense) {
        unsafe { product::<Self, 4, 4>(m, None) }
    }
}

/// The integer products of four rows and a panel's sixteen outputs.
#[cfg(any(not(target_arch = "wasm32"), target_feature = "relaxed-simd"))]
#[inline(always)]
fn kernel(w: &[i8], x: &[u8], inputs: usize, out: &mut Products) {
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
    for (out, acc) in out.iter_mut().zip(acc) {
        for (v, sums) in acc.into_iter().enumerate() {
            unsafe { v128_store(out[4 * v..4 * v + 4].as_mut_ptr().cast(), sums) };
        }
    }
}

/// The same without relaxed SIMD: 16-bit products, added in pairs.
#[cfg(all(target_arch = "wasm32", not(target_feature = "relaxed-simd")))]
#[inline(always)]
fn kernel(w: &[i8], x: &[u8], inputs: usize, out: &mut Products) {
    use core::arch::wasm32::{i16x8_extmul_high_i8x16, i16x8_extmul_low_i8x16, i32x4_extadd_pairwise_i16x8};
    assert!(w.len() == PANEL * inputs && x.len() == 4 * inputs);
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
        for (out, acc) in out.iter_mut().zip(acc) {
            for (v, [a, b]) in acc.into_iter().enumerate() {
                let (even, odd) = (i32x4_shuffle::<0, 2, 4, 6>(a, b), i32x4_shuffle::<1, 3, 5, 7>(a, b));
                let to = out[8 * half + 4 * v..][..4].as_mut_ptr();
                unsafe { v128_store(to.cast(), i32x4_add(even, odd)) };
            }
        }
    }
}
