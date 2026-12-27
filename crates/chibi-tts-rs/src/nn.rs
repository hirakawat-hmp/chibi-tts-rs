// Derived from chibi-runtime (Apache-2.0) and changed; see UPSTREAM.md.
//! The layers both models share, over row-major [rows, width] arrays.
use crate::math::{self, exp_negative};
use crate::simd::*;

pub struct Norm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl Norm {
    pub fn of(&self, x: &[f32]) -> Vec<f32> {
        let mut y = x.to_vec();
        self.apply(&mut y);
        y
    }

    /// Four rows at a time, one in each lane while the means and variances are added. The width is a multiple of 4.
    pub fn apply(&self, x: &mut [f32]) {
        widest(Loops(|| self.rows(x)));
    }

    #[inline(always)]
    fn rows(&self, x: &mut [f32]) {
        let width = self.weight.len();
        assert!(width.is_multiple_of(4));
        let mut quads = x.chunks_exact_mut(4 * width);
        for rows in &mut quads {
            self.four(rows);
        }
        let rest = quads.into_remainder();
        if !rest.is_empty() {
            let mut rows = rest.to_vec();
            rows.resize(4 * width, 0.0);
            self.four(&mut rows);
            rest.copy_from_slice(&rows[..rest.len()]);
        }
    }

    #[inline(always)]
    fn four(&self, rows: &mut [f32]) {
        let width = self.weight.len();
        let at = |rows: &[f32], k: usize| load(rows[k..k + 4].try_into().unwrap());
        // Values i..i + 4 of the four rows, as four vectors of one value of each row.
        let columns = |rows: &[f32], i: usize| turned(std::array::from_fn(|l| at(rows, l * width + i)));
        let n = f32x4_splat(width as f32);
        let mut sum = f32x4_splat(-0.0);
        for i in (0..width).step_by(4) {
            for c in columns(rows, i) {
                sum = f32x4_add(sum, c);
            }
        }
        let mean = f32x4_div(sum, n);
        let mut squares = f32x4_splat(-0.0);
        for i in (0..width).step_by(4) {
            for c in columns(rows, i) {
                let d = f32x4_sub(c, mean);
                squares = f32x4_add(squares, f32x4_mul(d, d));
            }
        }
        let deviation = f32x4_sqrt(f32x4_add(f32x4_div(squares, n), f32x4_splat(1e-5)));
        let (means, scales) = (lanes(mean), lanes(f32x4_div(f32x4_splat(1.0), deviation)));
        for (row, (mean, scale)) in rows.chunks_exact_mut(width).zip(means.into_iter().zip(scales)) {
            for ((v, w), b) in row.iter_mut().zip(&self.weight).zip(&self.bias) {
                *v = (*v - mean) * scale * w + b;
            }
        }
    }
}

/// The erf form, as PyTorch's F.gelu. The length is a multiple of 16.
pub fn gelu(x: &mut [f32]) {
    struct Gelu<'a>(&'a mut [f32]);
    impl Work for Gelu<'_> {
        type Out = ();
        #[inline(always)]
        fn with<L: Lanes>(self) {
            for v in self.0.chunks_exact_mut(L::N) {
                unsafe { math::gelu(L::read(v.as_ptr())).write(v.as_mut_ptr()) };
            }
        }
    }
    assert!(x.len().is_multiple_of(16));
    widest(Gelu(x));
}

pub fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

pub fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

/// Rows of `width · heads` values, `stride` apart.
#[derive(Clone, Copy)]
pub struct Rows<'a> {
    pub x: &'a [f32],
    pub stride: usize,
}

impl Rows<'_> {
    fn count(&self) -> usize {
        self.x.len().div_ceil(self.stride)
    }
}

/// The rotary embedding's angles, each [width / 2][rows rounded up to PANEL].
pub struct Turns {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

/// Keys that a pass takes at once, so that a tile's share of them stays in the first-level cache.
const KEYS: usize = 48;

/// The same for the values, a multiple of the four sums of the softmax.
const VALUES: usize = 96;

/// softmax(q · kᵀ / √width) · v for each of `heads` heads of `d` values together -> [queries, d]. `turns` rotates the
/// queries and keys, which then have as many rows. The width of a head is a multiple of 16.
///
/// The queries go in the lanes of vectors, so that the softmax's maximum, exponentials and sum need nothing across lanes.
pub fn attention(q: Rows, k: Rows, v: Rows, turns: Option<&Turns>, d: usize, heads: usize) -> Vec<f32> {
    widest(Attention { q, k, v, turns, d, width: d / heads })
}

struct Attention<'a> {
    q: Rows<'a>,
    k: Rows<'a>,
    v: Rows<'a>,
    turns: Option<&'a Turns>,
    d: usize,
    width: usize,
}

/// What the groups of queries of a head share, and their buffers.
struct Room {
    /// [groups of KEYS][width][KEYS]
    keys: Vec<Line>,
    /// [keys][width]
    values: Vec<Line>,
    /// [width][lanes]
    queries: Vec<Line>,
    /// [keys][lanes]
    scores: Vec<Line>,
    /// [width][lanes]
    out: Vec<Line>,
}

/// Sixteen values where a vector of any width is aligned.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct Line(#[allow(dead_code)] [f32; 16]);

fn lines(values: usize) -> Vec<Line> {
    vec![Line([0.0; 16]); values.div_ceil(16)]
}

fn flat(x: &mut [Line]) -> &mut [f32] {
    // SAFETY: a Line is its 16 values, without padding.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), 16 * x.len()) }
}

impl Work for Attention<'_> {
    type Out = Vec<f32>;
    #[inline(always)]
    fn with<L: Lanes>(self) -> Vec<f32> {
        let (n, m, width) = (self.q.count(), self.k.count(), self.width);
        assert!(width.is_multiple_of(PANEL) && self.d.is_multiple_of(width) && self.v.count() == m);
        let mut out = vec![0f32; n * self.d];
        let most = 3 * L::N;
        let mut room = Room {
            keys: lines(m.next_multiple_of(KEYS) * width),
            values: lines(m * width),
            queries: lines(most * width),
            scores: lines(most * m),
            out: lines(most * width),
        };
        for h in (0..self.d).step_by(width) {
            for (group, keys) in flat(&mut room.keys).chunks_exact_mut(KEYS * width).enumerate() {
                for r in (0..KEYS.min(m - group * KEYS)).step_by(L::N) {
                    self.columns::<L>(self.k, h, group * KEYS + r, &mut keys[r..], KEYS);
                }
            }
            for (to, from) in
                flat(&mut room.values).chunks_exact_mut(width).zip(self.v.x.chunks(self.v.stride))
            {
                to.copy_from_slice(&from[h..h + width]);
            }
            for from in (0..n).step_by(most) {
                match (n - from).div_ceil(L::N) {
                    1 => self.group::<L, 1>(&mut room, h, from, &mut out),
                    2 => self.group::<L, 2>(&mut room, h, from, &mut out),
                    _ => self.group::<L, 3>(&mut room, h, from, &mut out),
                }
            }
        }
        out
    }
}

impl Attention<'_> {
    /// Head h of L::N rows from `first`, turned: value i of them all at to[i · stride]. Past the last row, it is repeated.
    #[inline(always)]
    fn columns<L: Lanes>(&self, of: Rows, h: usize, first: usize, to: &mut [f32], stride: usize) {
        let last = of.count() - 1;
        for i in (0..self.width).step_by(L::N) {
            let mut square = [L::splat(0.0); PANEL];
            for (r, row) in square.iter_mut().enumerate().take(L::N) {
                *row = unsafe { L::read(of.x[(first + r).min(last) * of.stride + h + i..][..L::N].as_ptr()) };
            }
            L::turn(&mut square);
            for (j, column) in square.iter().enumerate().take(L::N) {
                unsafe { column.write(to[(i + j) * stride..][..L::N].as_mut_ptr()) };
            }
        }
        let Some(turns) = self.turns else { return };
        let padded = turns.cos.len() / (self.width / 2);
        for (i, pair) in to.chunks_mut(2 * stride).enumerate().take(self.width / 2) {
            let (a, b) = pair.split_at_mut(stride);
            let (a, b) = (&mut a[..L::N], &mut b[..L::N]);
            let at = |of: &[f32]| unsafe { L::read(of[i * padded + first..][..L::N].as_ptr()) };
            let (cos, sin) = (at(&turns.cos), at(&turns.sin));
            unsafe {
                let (x, y) = (L::read(a.as_ptr()), L::read(b.as_ptr()));
                x.mul(cos).sub(y.mul(sin)).write(a.as_mut_ptr());
                x.mul(sin).add(y.mul(cos)).write(b.as_mut_ptr());
            }
        }
    }

    /// Head h of the queries from `from`, V vectors of them, into the rows of `to`.
    #[inline(always)]
    fn group<L: Lanes, const V: usize>(&self, room: &mut Room, h: usize, from: usize, to: &mut [f32]) {
        let (n, m, width, lanes) = (self.q.count(), self.k.count(), self.width, V * L::N);
        let queries = &mut flat(&mut room.queries)[..lanes * width];
        for v in 0..V {
            self.columns::<L>(self.q, h, from + v * L::N, &mut queries[v * L::N..], lanes);
        }
        let mut tops = [L::splat(f32::NEG_INFINITY); V];
        let scores = &mut flat(&mut room.scores)[..lanes * m];
        for (scores, keys) in
            scores.chunks_mut(KEYS * lanes).zip(flat(&mut room.keys).chunks_exact(KEYS * width))
        {
            let (x, w, y) = (keys.as_ptr(), queries.as_ptr(), scores.as_mut_ptr());
            // SAFETY: the slices have the lengths of these shapes.
            unsafe {
                let of = Dense { x, xs: 1, xn: KEYS, w, ws: lanes, y, ys: lanes, n: width };
                tiles::<L, V>(of, scores.len() / lanes, Some(&mut tops));
            }
        }
        let out = &mut flat(&mut room.out)[..lanes * width];
        out.fill(0.0);
        let scale = L::splat(1.0 / (width as f32).sqrt());
        // Four sums, of every fourth key each.
        let mut sums = [[L::splat(0.0); V]; 4];
        let values = flat(&mut room.values)[..m * width].chunks(VALUES * width);
        for (weights, values) in scores.chunks_mut(VALUES * lanes).zip(values) {
            for (t, line) in weights.chunks_exact_mut(lanes).enumerate() {
                let sums = &mut sums[t % 4];
                for v in 0..V {
                    let at = &mut line[v * L::N..][..L::N];
                    unsafe {
                        let e = exp_negative(L::read(at.as_ptr()).sub(tops[v]).mul(scale));
                        e.write(at.as_mut_ptr());
                        sums[v] = sums[v].add(e);
                    }
                }
            }
            let (x, w, y) = (values.as_ptr(), weights.as_ptr(), out.as_mut_ptr());
            // SAFETY: as above.
            unsafe {
                let of = Dense { x, xs: 1, xn: width, w, ws: lanes, y, ys: lanes, n: weights.len() / lanes };
                tiles::<L, V>(of, width, None);
            }
        }
        for v in 0..V {
            let sum = sums[0][v].add(sums[1][v]).add(sums[2][v]).add(sums[3][v]);
            // The softmax's division, left to here, where there are fewer values.
            let inverse = L::splat(1.0).div(sum);
            let first = from + v * L::N;
            for i in (0..width).step_by(L::N) {
                let mut square = [inverse; PANEL];
                for (j, column) in square.iter_mut().enumerate().take(L::N) {
                    let of = &out[(i + j) * lanes + v * L::N..][..L::N];
                    *column = unsafe { L::read(of.as_ptr()) }.mul(inverse);
                }
                L::turn(&mut square);
                for (r, row) in square.iter().enumerate().take(L::N.min(n.saturating_sub(first))) {
                    unsafe { row.write(to[(first + r) * self.d + h + i..][..L::N].as_mut_ptr()) };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_is_the_softmax_of_the_products() {
        let wave = |n: usize, k: f32| (0..n).map(|i| (i as f32 * k).sin()).collect::<Vec<f32>>();
        for (rows, n) in [(1, 1), (3, 5), (37, 18), (64, 33), (50, 145)] {
            let (width, d) = (32, 64);
            let (q, k, v) = (wave(rows * d, 0.7), wave(n * d, 1.3), wave(n * d, 2.9));
            let of = |x| Rows { x, stride: d };
            let got = attention(of(&q), of(&k), of(&v), None, d, 2);
            assert_eq!(got.len(), rows * d);
            for (at, got) in got.iter().enumerate() {
                let (r, h, c) = (at / d, at % d / width * width, at % width);
                let score = |j: usize| (0..width).map(|c| q[r * d + h + c] * k[j * d + h + c]).sum::<f32>();
                let e: Vec<f32> = (0..n).map(|j| (score(j) / (width as f32).sqrt()).exp()).collect();
                let total: f32 = e.iter().sum();
                let want: f32 = (0..n).map(|j| e[j] / total * v[j * d + h + c]).sum();
                assert!((got - want).abs() < 1e-5, "{rows}x{n}: {got} against {want}");
            }
        }
    }

    #[test]
    fn turns_rotate_the_queries_and_keys() {
        let (rows, d) = (37, 16);
        let x: Vec<f32> = (0..rows * 3 * d).map(|i| (i as f32 * 0.7).sin()).collect();
        let angle = |t: usize, i: usize| t as f32 * 0.1 / (i + 1) as f32;
        let table = |of: fn(f32) -> f32| {
            (0..d / 2).flat_map(|i| (0..48).map(move |t| of(angle(t, i)))).collect::<Vec<f32>>()
        };
        let turns = Turns { cos: table(f32::cos), sin: table(f32::sin) };
        let mut turned = x.clone();
        for (t, row) in turned.chunks_exact_mut(3 * d).enumerate() {
            for (i, pair) in row[..2 * d].chunks_exact_mut(2).enumerate() {
                let (sin, cos) = angle(t, i % (d / 2)).sin_cos();
                (pair[0], pair[1]) = (pair[0] * cos - pair[1] * sin, pair[0] * sin + pair[1] * cos);
            }
        }
        let of = |x: &[f32], turns| {
            let at = |k: usize| Rows { x: &x[k * d..], stride: 3 * d };
            attention(at(0), at(1), at(2), turns, d, 1)
        };
        for (got, want) in of(&x, Some(&turns)).iter().zip(of(&turned, None)) {
            assert!((got - want).abs() < 1e-5, "{got} against {want}");
        }
    }

    #[test]
    fn norm_gives_each_row_its_own_mean_and_deviation() {
        let norm = Norm { weight: vec![2.0; 8], bias: vec![1.0; 8] };
        let mut x: Vec<f32> = (0..48).map(|i| ((i * i) % 17) as f32 * (1 + i / 8) as f32).collect();
        let before = x.clone();
        norm.apply(&mut x);
        for (row, x) in before.chunks_exact(8).zip(x.chunks_exact(8)) {
            let mean = row.iter().sum::<f32>() / 8.0;
            let deviation = (row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 8.0 + 1e-5).sqrt();
            for (b, a) in row.iter().zip(x) {
                assert!((a - ((b - mean) / deviation * 2.0 + 1.0)).abs() < 1e-5);
            }
        }
    }
}
