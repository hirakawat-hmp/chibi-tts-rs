//! 試作の時間を測る。結果は1行の JSON で出す。比べる相手は `py/ref.py critics-time` と `block-time`。
//!
//!   bench critics [--backend cpu|gpu] [--crops 24] [--size 8192] [--steps 10] [--threads N]
//!   bench block [--utterances 12] [--frames 375] [--rank 4] [--steps 10] [--threads N]

use std::time::Instant;

use anyhow::{Context, Result, bail};
use tts_train_proto::Rng;
use tts_train_proto::block::Block;
use tts_train_proto::critics::Critics;

const WARMUP: usize = 2;
const FEATURE_MATCHING: f32 = 30.0;

/// 1回あたりの秒数の中央値。最初の数回は慣らしで捨てる。
fn timed(steps: usize, mut step: impl FnMut() -> Result<()>) -> Result<f64> {
    let mut times = Vec::new();
    for i in 0..WARMUP + steps {
        let start = Instant::now();
        step()?;
        if i >= WARMUP {
            times.push(start.elapsed().as_secs_f64());
        }
    }
    times.sort_by(f64::total_cmp);
    Ok(times[times.len() / 2])
}

struct Args(Vec<String>);

impl Args {
    fn get<T: std::str::FromStr>(&self, name: &str, default: T) -> Result<T> {
        match self.0.iter().position(|a| a == name) {
            Some(i) => self
                .0
                .get(i + 1)
                .and_then(|v| v.parse().ok())
                .with_context(|| format!("{name} の値を読めません")),
            None => Ok(default),
        }
    }
}

fn critics(args: &Args, threads: usize) -> Result<()> {
    let (crops, size, steps) =
        (args.get("--crops", 24)?, args.get("--size", 8192)?, args.get("--steps", 10)?);
    let backend: String = args.get("--backend", "cpu".to_string())?;
    let critics = Critics::random(1);
    let mut rng = Rng(7);
    let (fake, real) = (rng.vec(crops * size, 0.3), rng.vec(crops * size, 0.3));
    let (features_s, step_s, device);
    match backend.as_str() {
        "cpu" => {
            let mut features = Vec::new();
            features_s = timed(steps, || {
                features = critics.features(&real, size);
                Ok(())
            })?;
            step_s = timed(steps, || {
                std::hint::black_box(critics.generator_pass(&fake, size, &features, FEATURE_MATCHING));
                Ok(())
            })?;
            device = "cpu".to_string();
        }
        #[cfg(feature = "gpu")]
        "gpu" => {
            let gpu = tts_train_proto::gpu::GpuCritics::new(&critics, crops, size, FEATURE_MATCHING)?;
            // 本物の側は読み戻さないので、続けて1回勾配を求め、計算が終わるまで待ってから差を取る。
            gpu.set_real(&critics, &real);
            step_s = timed(steps, || gpu.generator_grad(&critics, &fake).map(drop))?;
            let both = timed(steps, || {
                gpu.set_real(&critics, &real);
                gpu.generator_grad(&critics, &fake).map(drop)
            })?;
            features_s = both - step_s;
            device = gpu.adapter.clone();
        }
        other => bail!("--backend は cpu か gpu です(gpu は feature \"gpu\" が要ります): {other}"),
    }
    println!(
        "{{\"what\": \"critics\", \"backend\": \"{backend}\", \"device\": \"{device}\", \"threads\": {threads}, \"crops\": {crops}, \"size\": {size}, \"real_features_s\": {features_s:.5}, \"frozen_cached_s\": {step_s:.5}, \"frozen_s\": {:.5}}}",
        features_s + step_s
    );
    Ok(())
}

fn block(args: &Args, threads: usize) -> Result<()> {
    let (utterances, frames, rank, steps) = (
        args.get("--utterances", 12)?,
        args.get("--frames", 375)?,
        args.get("--rank", 4)?,
        args.get("--steps", 10)?,
    );
    let block = Block::random(1, rank);
    let mut rng = Rng(7);
    let batch: Vec<_> = (0..utterances)
        .map(|_| (rng.vec(frames * block.channels, 1.0), rng.vec(frames * block.channels, 1.0)))
        .collect();
    let step_s = timed(steps, || {
        std::hint::black_box(block.step(&batch));
        Ok(())
    })?;
    println!(
        "{{\"what\": \"block\", \"backend\": \"cpu\", \"threads\": {threads}, \"utterances\": {utterances}, \"frames\": {frames}, \"rank\": {rank}, \"step_s\": {step_s:.5}}}"
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args(std::env::args().skip(1).collect());
    let threads = args.get("--threads", 0)?;
    if threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    }
    let threads = rayon::current_num_threads();
    match args.0.first().map(String::as_str) {
        Some("critics") => critics(&args, threads),
        Some("block") => block(&args, threads),
        _ => {
            bail!("使い方: bench critics|block [オプション]。オプションは src/bin/bench.rs の先頭にあります")
        }
    }
}
