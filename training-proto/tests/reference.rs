//! `py/ref.py` が倍精度の PyTorch で求めた値と勾配に、Rust の計算が一致することを確かめる。
//! 先に `python py/ref.py critics-fixture fx/critics.safetensors` と `block-fixture fx/block.safetensors` を実行しておく。

use std::path::Path;

use tts_train_proto::critics::Critics;
use tts_train_proto::fixture::Fixture;

pub fn fixture(name: &str) -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fx").join(name);
    Fixture::read(&path).unwrap_or_else(|e| panic!("{e:#}。README の「照合」の手順で fx/ を作ってください"))
}

/// 2つの配列の差の大きさを、基準の大きさで割った値。
pub fn relative(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let diff: f64 = got.iter().zip(want).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum();
    let norm: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
    (diff / norm.max(1e-30)).sqrt()
}

#[test]
fn critics_match_pytorch() {
    let f = fixture("critics.safetensors");
    let critics = Critics::from_fixture(&f).unwrap();
    let (fake, real) = (f.get("fake").unwrap(), f.get("real").unwrap());
    let size = fake.shape[1];
    let features = critics.features(&real.data, size);
    let pass = critics.generator_pass(&fake.data, size, &features, 30.0);
    let (adversarial, matching) = (f.get("adversarial").unwrap().data[0], f.get("matching").unwrap().data[0]);
    assert!(
        (pass.adversarial / adversarial - 1.0).abs() < 1e-4,
        "敵対的損失 {} / {adversarial}",
        pass.adversarial
    );
    assert!((pass.matching / matching - 1.0).abs() < 1e-4, "特徴の一致 {} / {matching}", pass.matching);
    let error = relative(&pass.grad, &f.get("grad").unwrap().data);
    assert!(error < 1e-3, "波形への勾配の相対誤差 {error}");
}

#[test]
fn block_matches_pytorch() {
    use tts_train_proto::block::Block;
    let f = fixture("block.safetensors");
    let block = Block::from_fixture(&f).unwrap();
    let (y, d_x, g) = block.forward_backward(&f.get("x").unwrap().data, &f.get("seed").unwrap().data);
    let check = |name: &str, got: &[f32]| {
        let error = relative(got, &f.get(name).unwrap().data);
        assert!(error < 1e-3, "{name} の相対誤差 {error}");
    };
    check("y", &y);
    check("grad.x", &d_x);
    for (name, g) in [("qkv", &g.qkv), ("out", &g.out), ("expand", &g.expand), ("project", &g.project)] {
        check(&format!("grad.{name}.a"), &g.a);
        check(&format!("grad.{name}.b"), &g.b);
        check(&format!("grad.{name}.d"), &g.d);
    }
    for (name, g) in [("norm1", &g.norm1), ("norm2", &g.norm2)] {
        check(&format!("grad.{name}.dw"), &g.dw);
        check(&format!("grad.{name}.d"), &g.d);
    }
    check("grad.depthwise.d", &g.depthwise_d);
}

/// wgpu 版の勾配が CPU 版と一致すること。GPU がない環境では何もしない。
#[cfg(feature = "gpu")]
#[test]
fn gpu_critics_match_cpu() {
    use tts_train_proto::gpu::GpuCritics;
    let f = fixture("critics.safetensors");
    let critics = Critics::from_fixture(&f).unwrap();
    let (fake, real) = (f.get("fake").unwrap(), f.get("real").unwrap());
    let (crops, size) = (fake.shape[0], fake.shape[1]);
    let gpu = match GpuCritics::new(&critics, crops, size, 30.0) {
        Ok(gpu) => gpu,
        Err(e) => return eprintln!("GPU の確認を飛ばしました: {e:#}"),
    };
    eprintln!("GPU: {}", gpu.adapter);
    gpu.set_real(&critics, &real.data);
    let grad = gpu.generator_grad(&critics, &fake.data).unwrap();
    let error = relative(&grad, &f.get("grad").unwrap().data);
    assert!(error < 1e-3, "波形への勾配の相対誤差 {error}");
    // 2回目も同じ値になること(バッファを使い回しても前回の値が残らない)。
    let again = gpu.generator_grad(&critics, &fake.data).unwrap();
    assert!(relative(&again, &grad) < 1e-6);
}
