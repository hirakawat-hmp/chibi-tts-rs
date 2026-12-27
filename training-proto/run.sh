#!/bin/bash
# 試作1と2を、照合してから計測する。Mac でも Linux でも同じ。
#   bash run.sh            照合と計測
#   bash run.sh check      照合だけ(計測しない)
# 必要: Rust(rustup)、Python 3.11 以降。PyTorch は .venv に入れる(約1 GB)。
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { python3 -m venv .venv && .venv/bin/pip install -q torch safetensors numpy; }
PY=.venv/bin/python
features=gpu
[ "$(uname)" = Darwin ] && features=gpu,accelerate      # Mac では行列積に Accelerate を使う
mkdir -p fx results

echo "== 照合: Rust の値と勾配が、倍精度の PyTorch と一致するか"
$PY py/ref.py critics-fixture fx/critics.safetensors
$PY py/ref.py block-fixture fx/block.safetensors
cargo test --release --features "$features" -- --nocapture 2>&1 | grep -E "^test |GPU|panicked|相対誤差" || true
cargo test --release --features "$features" >/dev/null       # 失敗したらここで止まる
[ "${1:-}" = check ] && exit 0

echo "== 計測: PyTorch"
rm -f results/*.json
$PY py/ref.py critics-time | tee -a results/torch.json
$PY py/ref.py block-time | tee -a results/torch.json
if ! grep -q '"device": "cpu"' results/torch.json; then      # GPU で測ったときは、CPU だけの PyTorch とも比べる
  $PY py/ref.py critics-time --device cpu --steps 5 | tee -a results/torch.json
  $PY py/ref.py block-time --device cpu | tee -a results/torch.json
fi
echo "== 計測: Rust"
cargo build --release --features "$features"
bench=target/release/bench
$bench critics --backend cpu | tee -a results/rust.json
$bench critics --backend gpu | tee -a results/rust.json || echo "GPU 版は動きませんでした(上のエラーを知らせてください)"
$bench block | tee -a results/rust.json
if [ "$(uname)" = Darwin ]; then        # Accelerate なしの行列積とも比べる
  cargo build --release --features gpu
  $bench block | sed 's/"backend": "cpu"/"backend": "cpu(Accelerate なし)"/' | tee -a results/rust.json
fi
echo
$PY py/summary.py results | tee results/summary.txt
