//! 識別器の畳み込みだけの照合と計測。`py/kernel.py fixture` が書いたファイルを読む。
//!   kernel [fx/kernel.bin] [--reps 15] [--impl avx512|avx2|neon|scalar|im2col] [--layers]
//! 全層の順伝播と、入力への逆伝播を1スレッドで続けて行い、PyTorch の値との相対誤差と、1巡の時間を出す。
//! `im2col` は列に並べ直して行列積にする版(`src/conv.rs`)、ほかは並べ直しなしの版(`src/direct.rs`)で使う命令。
//! 付けなければ、並べ直しなしの版をこの CPU で一番速い命令で動かす。`--layers` は層ごとの内訳も出す。

use std::time::Instant;

use anyhow::{Result, bail, ensure};
use tts_train_proto::conv::Conv;
use tts_train_proto::direct::{Direct, PAD, Plane, Simd};

struct Case {
    conv: Conv,
    hw: (usize, usize),
    x: Vec<f32>,
    y: Vec<f32>,
    dy: Vec<f32>,
    dx: Vec<f32>,
}

fn read(path: &str) -> Result<Vec<Case>> {
    let bytes = std::fs::read(path)?;
    ensure!(bytes.len() >= 8 && &bytes[..4] == b"KRN1", "{path} は kernel.py のファイルではありません");
    let mut at = 4;
    let int = |at: &mut usize| {
        let v = u32::from_le_bytes(bytes[*at..*at + 4].try_into().unwrap()) as usize;
        *at += 4;
        v
    };
    let count = int(&mut at);
    let mut cases = Vec::new();
    for _ in 0..count {
        let v: Vec<usize> = (0..10).map(|_| int(&mut at)).collect();
        let (ci, co, kernel, stride, pad, hw) =
            (v[0], v[1], (v[2], v[3]), (v[4], v[5]), (v[6], v[7]), (v[8], v[9]));
        let mut floats = |n: usize| {
            let out = bytes[at..at + 4 * n]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            at += 4 * n;
            out
        };
        let x: Vec<f32> = floats(ci * hw.0 * hw.1);
        let w = floats(co * ci * kernel.0 * kernel.1);
        let b = floats(co);
        let conv = Conv { co, ci, kernel, stride, pad, w, b };
        let (oh, ow) = conv.out(hw);
        let (y, dy, dx) = (floats(co * oh * ow), floats(co * oh * ow), floats(ci * hw.0 * hw.1));
        cases.push(Case { conv, hw, x, y, dy, dx });
    }
    ensure!(at == bytes.len(), "{path} の長さが合いません");
    Ok(cases)
}

/// `[c][h][w]` を、余白つきの `[h][w][c]` に並べ替える。`swap` なら `[w][h][c]`。
fn last(x: &[f32], c: usize, (h, w): (usize, usize), swap: bool) -> Vec<f32> {
    let plane = if swap { Plane { h: w, w: h, c } } else { Plane { h, w, c } };
    let mut out = vec![0.0; plane.len()];
    for k in 0..c {
        for iy in 0..h {
            for ix in 0..w {
                let (y, x_) = if swap { (ix, iy) } else { (iy, ix) };
                out[y * plane.row() + (PAD + x_) * c + k] = x[(k * h + iy) * w + ix];
            }
        }
    }
    out
}

/// 並べ直しなしの版のために並べ替えた1層ぶん。
struct Prepared {
    conv: Direct,
    hw: (usize, usize),
    x: Vec<f32>,
    y: Vec<f32>,
    dy: Vec<f32>,
    dx: Vec<f32>,
}

fn prepare(case: &Case, simd: Simd) -> Prepared {
    let swap = case.conv.kernel.1 == 1 && case.hw.1 < 16;
    let conv = Direct::new(&case.conv, swap, simd);
    let out = case.conv.out(case.hw);
    Prepared {
        hw: if swap { (case.hw.1, case.hw.0) } else { case.hw },
        x: last(&case.x, conv.ci, case.hw, swap),
        y: last(&case.y, conv.co, out, swap),
        dy: last(&case.dy, conv.co, out, swap),
        dx: last(&case.dx, conv.ci, case.hw, swap),
        conv,
    }
}

/// 差の大きさを、正解の大きさで割った値。
fn error(got: &[f32], want: &[f32]) -> f64 {
    let (mut diff, mut norm) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        diff += ((g - w) as f64).powi(2);
        norm += (*w as f64).powi(2);
    }
    (diff / norm.max(1e-30)).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut path = "fx/kernel.bin".to_string();
    let (mut reps, mut simd, mut per_layer) = (15, Some(Simd::best()), false);
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--reps" => {
                reps = rest.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                ensure!(reps > 0, "--reps には回数を付けます");
            }
            "--impl" => {
                simd = match rest.next().map(String::as_str) {
                    Some("im2col") => None,
                    Some("avx512") => Some(Simd::Avx512),
                    Some("avx2") => Some(Simd::Avx2),
                    Some("neon") => Some(Simd::Neon),
                    Some("scalar") => Some(Simd::Scalar),
                    _ => bail!("--impl は avx512、avx2、neon、scalar、im2col のどれかです"),
                };
                ensure!(simd.is_none_or(Simd::available), "この CPU では使えません");
            }
            "--layers" => per_layer = true,
            other if !other.starts_with("--") => path = other.to_string(),
            other => bail!("知らないオプション: {other}"),
        }
    }
    let cases = read(&path)?;
    let prepared: Vec<Prepared> = simd.map_or(Vec::new(), |s| cases.iter().map(|c| prepare(c, s)).collect());
    let (mut y, mut dx, mut col) = (Vec::new(), Vec::new(), Vec::new());
    let mut worst = 0.0f64;
    let mut times = Vec::new();
    let mut split = vec![(f64::INFINITY, f64::INFINITY); cases.len()];
    for rep in 0..reps + 2 {
        let start = Instant::now();
        for (k, case) in cases.iter().enumerate() {
            let begin = Instant::now();
            let middle;
            if simd.is_some() {
                let p = &prepared[k];
                y.resize(p.y.len(), 0.0);
                dx.resize(p.dx.len(), 0.0);
                if rep == 0 {
                    y.fill(0.0);
                    dx.fill(0.0);
                }
                p.conv.forward(&p.x, p.hw, &mut y);
                middle = Instant::now();
                p.conv.backward(&p.dy, p.hw, &mut dx);
                if rep == 0 {
                    worst = worst.max(error(&y, &p.y)).max(error(&dx, &p.dx));
                }
            } else {
                case.conv.forward(&case.x, case.hw, &mut y, &mut col);
                middle = Instant::now();
                case.conv.backward(&case.dy, case.hw, &mut dx, &mut col);
                if rep == 0 {
                    worst = worst.max(error(&y, &case.y)).max(error(&dx, &case.dx));
                }
            }
            let (f, b) = ((middle - begin).as_secs_f64(), middle.elapsed().as_secs_f64());
            split[k] = (split[k].0.min(f), split[k].1.min(b));
        }
        if rep >= 2 {
            times.push(start.elapsed().as_secs_f64());
        }
    }
    if per_layer {
        for (case, (f, b)) in cases.iter().zip(&split) {
            let (c, (oh, ow)) = (&case.conv, case.conv.out(case.hw));
            let work = (2 * c.ci * c.co * c.kernel.0 * c.kernel.1 * oh * ow) as f64 / 1e9;
            println!(
                "{:3}→{:3} {:?} {:?}: 順 {:6.3} ms {:4.0} GFLOP/s、逆 {:6.3} ms {:4.0} GFLOP/s",
                c.ci,
                c.co,
                c.kernel,
                case.hw,
                f * 1e3,
                work / f,
                b * 1e3,
                work / b
            );
        }
    }
    times.sort_by(f64::total_cmp);
    let name = simd.map_or("im2col".to_string(), |s| format!("direct {s:?}"));
    println!(
        "{{\"what\": \"kernel\", \"impl\": \"rust {name}\", \"threads\": 1, \"layers\": {}, \"error\": {worst:.2e}, \"best_s\": {:.5}, \"median_s\": {:.5}}}",
        cases.len(),
        times[0],
        times[times.len() / 2]
    );
    ensure!(worst < 1e-4, "PyTorch の値と合いません(相対誤差 {worst:.2e})");
    Ok(())
}
