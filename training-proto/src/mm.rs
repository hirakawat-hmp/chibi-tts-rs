//! 行列積。既定は matrixmultiply、macOS で `accelerate` を付けると Apple の Accelerate。

/// `c = alpha * op(a) * op(b) + beta * c`。`a` は `ar × ac`、`b` は `br × bc` を行優先で持ち、`ta`、`tb` が真なら転置して使う。
#[allow(clippy::too_many_arguments)]
pub fn mm(
    alpha: f32,
    a: &[f32],
    (ar, ac): (usize, usize),
    ta: bool,
    b: &[f32],
    (br, bc): (usize, usize),
    tb: bool,
    beta: f32,
    c: &mut [f32],
) {
    let (m, k) = if ta { (ac, ar) } else { (ar, ac) };
    let (k2, n) = if tb { (bc, br) } else { (br, bc) };
    assert!(k == k2 && a.len() == ar * ac && b.len() == br * bc && c.len() == m * n, "行列の形が合いません");
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    // SAFETY: 上の assert で、3つの配列が渡した行数と列数ぶんあることを確かめている。
    unsafe {
        const ROW_MAJOR: i32 = 101;
        let trans = |t: bool| if t { 112 } else { 111 };
        cblas_sgemm(
            ROW_MAJOR,
            trans(ta),
            trans(tb),
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            ac as i32,
            b.as_ptr(),
            bc as i32,
            beta,
            c.as_mut_ptr(),
            n as i32,
        );
    }
    #[cfg(not(all(target_os = "macos", feature = "accelerate")))]
    // SAFETY: 上の assert で、歩幅どおりに読み書きする範囲が3つの配列に収まることを確かめている。
    unsafe {
        let (rsa, csa) = if ta { (1, ac as isize) } else { (ac as isize, 1) };
        let (rsb, csb) = if tb { (1, bc as isize) } else { (bc as isize, 1) };
        matrixmultiply::sgemm(
            m,
            k,
            n,
            alpha,
            a.as_ptr(),
            rsa,
            csa,
            b.as_ptr(),
            rsb,
            csb,
            beta,
            c.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn cblas_sgemm(
        order: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[cfg(test)]
mod tests {
    use super::mm;

    #[test]
    fn transposes() {
        let a = [1., 2., 3., 4., 5., 6.]; // 2×3
        let b = [1., 0., 2., 1., 0., 1.]; // 3×2
        let mut c = [0.; 4];
        mm(1., &a, (2, 3), false, &b, (3, 2), false, 0., &mut c);
        assert_eq!(c, [5., 5., 14., 11.]);
        let mut d = [0.; 4];
        mm(1., &b, (3, 2), true, &a, (2, 3), true, 0., &mut d); // (a b)^T
        assert_eq!(d, [5., 14., 5., 11.]);
    }
}
