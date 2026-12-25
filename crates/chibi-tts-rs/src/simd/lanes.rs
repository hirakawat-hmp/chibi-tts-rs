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
    /// 2 to the power of whole numbers in -126..=127.
    fn power(self) -> Self;
    /// Integers as float32.
    unsafe fn read_ints(from: *const i32) -> Self;
    /// `sum` with these values added to it four at a time.
    fn added_to(self, sum: v128) -> v128;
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
    unsafe fn four_rows(x: *const f32, xs: usize, w: *const f32, ws: usize, n: usize, y: *mut f32, ys: usize);

    /// `product` of 32 rows or fewer, in the shape that suits: y[rows][16] = x[rows][n] · w[n][16]. It may take the rows
    /// up to the next multiple of 4.
    unsafe fn scores(x: *const f32, xs: usize, w: *const f32, n: usize, y: *mut f32, ys: usize, rows: usize);

    /// The same of `width` outputs, a multiple of 16: y[rows][width] = x[rows][n] · w[n][width].
    unsafe fn values(
        x: *const f32,
        xs: usize,
        w: *const f32,
        n: usize,
        y: *mut f32,
        width: usize,
        rows: usize,
    );
}

/// y[R rows][V vectors] = x[R rows][n] · w[n][V vectors], plus what y held when `add`; the rows of x, w and y are xs, ws
/// and ys apart.
///
/// # Safety
/// The three arrays hold those rows.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn product<L: Lanes, const R: usize, const V: usize>(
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
        let mut acc = [[L::splat(0.0); V]; R];
        if add {
            acc = std::array::from_fn(|r| std::array::from_fn(|v| L::read(y.add(r * ys + L::N * v))));
        }
        for i in 0..n {
            let line: [L; V] = std::array::from_fn(|v| L::read(w.add(i * ws + L::N * v)));
            for (r, acc) in acc.iter_mut().enumerate() {
                let a = L::splat(*x.add(r * xs + i));
                for v in 0..V {
                    acc[v] = a.madd(line[v], acc[v]);
                }
            }
        }
        for (r, acc) in acc.iter().enumerate() {
            for (v, lanes) in acc.iter().enumerate() {
                lanes.write(y.add(r * ys + L::N * v));
            }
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
    fn power(self) -> Self {
        i32x4_shl(i32x4_add(i32x4_trunc_sat_f32x4(self), i32x4_splat(127)), 23)
    }
    #[inline(always)]
    unsafe fn read_ints(from: *const i32) -> Self {
        unsafe { f32x4_convert_i32x4(v128_load(from.cast())) }
    }
    #[inline(always)]
    fn added_to(self, sum: v128) -> v128 {
        f32x4_add(sum, self)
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
    unsafe fn four_rows(
        x: *const f32,
        xs: usize,
        w: *const f32,
        ws: usize,
        n: usize,
        y: *mut f32,
        ys: usize,
    ) {
        unsafe { product::<Self, 4, 4>(x, xs, w, ws, n, y, ys, true) }
    }
    #[inline(always)]
    unsafe fn scores(x: *const f32, xs: usize, w: *const f32, n: usize, y: *mut f32, ys: usize, rows: usize) {
        for r in (0..rows).step_by(4) {
            unsafe { product::<Self, 4, 4>(x.add(r * xs), xs, w, PANEL, n, y.add(r * ys), ys, false) };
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
                unsafe { product::<Self, 4, 4>(x.add(r * xs), xs, w.add(o), width, n, y, width, false) };
            }
        }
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
