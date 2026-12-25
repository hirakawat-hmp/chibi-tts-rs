//! 識別器の畳み込みだけの照合と計測。`py/kernel.py fixture` が書いたファイルを読む。
//!   kernel [fx/kernel.bin] [--reps 15] [--impl direct|im2col]
//! 全層の順伝播と、入力への逆伝播を1スレッドで続けて行い、PyTorch の値との相対誤差と、1巡の時間を出す。
//! `direct` は並べ直しなしの畳み込み(`src/direct.rs`)、`im2col` は列に並べ直して行列積にする版(`src/conv.rs`)。

use std::time::Instant;

use anyhow::{Result, bail, ensure};
use tts_train_proto::conv::Conv;
use tts_train_proto::direct::Direct;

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

/// `[c][h][w]` を `[h][w][c]` に並べ替える。`swap` なら `[w][h][c]`。
fn last(x: &[f32], c: usize, (h, w): (usize, usize), swap: bool) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for k in 0..c {
        for iy in 0..h {
            for ix in 0..w {
                let to = if swap { ix * h + iy } else { iy * w + ix };
                out[to * c + k] = x[(k * h + iy) * w + ix];
            }
        }
    }
    out
}

/// `direct` 用に並べ替えた1層ぶん。
struct Prepared {
    conv: Direct,
    hw: (usize, usize),
    x: Vec<f32>,
    y: Vec<f32>,
    dy: Vec<f32>,
    dx: Vec<f32>,
}

fn prepare(case: &Case) -> Prepared {
    let swap = case.conv.kernel.1 == 1 && case.hw.1 < 16;
    let conv = Direct::new(&case.conv, swap);
    let out = case.conv.out(case.hw);
    let flip = |(a, b): (usize, usize)| if swap { (b, a) } else { (a, b) };
    Prepared {
        hw: flip(case.hw),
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
    let mut reps = 15;
    let mut direct = true;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--reps" => {
                i += 1;
                reps = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(0);
                ensure!(reps > 0, "--reps には回数を付けます");
            }
            "--impl" => {
                i += 1;
                direct = match args.get(i).map(String::as_str) {
                    Some("direct") => true,
                    Some("im2col") => false,
                    _ => bail!("--impl は direct か im2col です"),
                };
            }
            other if !other.starts_with("--") => path = other.to_string(),
            other => bail!("知らないオプション: {other}"),
        }
        i += 1;
    }
    let cases = read(&path)?;
    let prepared: Vec<Prepared> = if direct { cases.iter().map(prepare).collect() } else { Vec::new() };
    let mut padded: Vec<Vec<f32>> = prepared.iter().map(|p| vec![0.0; p.conv.padded(p.hw)]).collect();
    let (mut y, mut dx, mut col) = (Vec::new(), Vec::new(), Vec::new());
    let mut worst = 0.0f64;
    let mut times = Vec::new();
    for rep in 0..reps + 2 {
        let start = Instant::now();
        for (k, case) in cases.iter().enumerate() {
            if direct {
                let (p, xp) = (&prepared[k], &mut padded[k]);
                y.resize(p.y.len(), 0.0);
                dx.resize(p.dx.len(), 0.0);
                p.conv.pad_into(&p.x, p.hw, xp);
                p.conv.forward(xp, p.hw, &mut y);
                if rep == 0 {
                    worst = worst.max(error(&y, &p.y));
                }
                xp.fill(0.0);
                p.conv.backward(&p.dy, p.hw, xp);
                p.conv.crop_from(xp, p.hw, &mut dx);
                xp.fill(0.0);
                if rep == 0 {
                    worst = worst.max(error(&dx, &p.dx));
                }
                continue;
            }
            case.conv.forward(&case.x, case.hw, &mut y, &mut col);
            if rep == 0 {
                worst = worst.max(error(&y, &case.y));
            }
            case.conv.backward(&case.dy, case.hw, &mut dx, &mut col);
            if rep == 0 {
                worst = worst.max(error(&dx, &case.dx));
            }
        }
        if rep >= 2 {
            times.push(start.elapsed().as_secs_f64());
        }
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{{\"what\": \"kernel\", \"impl\": \"rust {}\", \"threads\": 1, \"layers\": {}, \"error\": {worst:.2e}, \"best_s\": {:.5}, \"median_s\": {:.5}}}",
        if direct { "direct" } else { "im2col" },
        cases.len(),
        times[0],
        times[times.len() / 2]
    );
    ensure!(worst < 1e-4, "PyTorch の値と合いません(相対誤差 {worst:.2e})");
    Ok(())
}
