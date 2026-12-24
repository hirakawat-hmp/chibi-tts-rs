#!/bin/sh
# npm パッケージの中身を dist/ に作る。wasm-bindgen 0.2.130 のコマンドが要る
set -eu
cd "$(dirname "$0")/.."

build() { # 名前 命令セット
  RUSTFLAGS="-C target-feature=$2" cargo build --release --lib --target wasm32-unknown-unknown --target-dir "../target/web-$1"
  wasm-bindgen --target web --no-typescript --omit-default-module-path --out-dir "../target/web-$1/web" "../target/web-$1/wasm32-unknown-unknown/release/chibi_tts_web.wasm"
}
build simd +simd128 & simd=$!
build relaxed +simd128,+relaxed-simd
wait $simd

# 命令セットが違っても、JavaScript 側は同じものになる。違ったら、1つを使い回せない
cmp ../target/web-simd/web/chibi_tts_web.js ../target/web-relaxed/web/chibi_tts_web.js

mkdir -p dist
cp ../target/web-simd/web/chibi_tts_web.js dist/
cp ../target/web-simd/web/chibi_tts_web_bg.wasm dist/simd.wasm
cp ../target/web-relaxed/web/chibi_tts_web_bg.wasm dist/relaxed.wasm
cp ../crates/chibi-tts-rs/lexibit/lexibit.wasm dist/
# 使わない既定の場所を外す。残すと、webpack がないファイルを探して止まる
{
  echo '// chibi-tts-web: createYomi の既定の場所(new URL)を外した。ほかは公開版のまま'
  sed -E 's/^  (wasm|dictionary|model) = new URL\(.*, import\.meta\.url\),$/  \1,/' ../crates/chibi-tts-rs/lexibit/lexibit.mjs
} > dist/lexibit.mjs
if grep -q import.meta.url dist/lexibit.mjs; then echo 'lexibit.mjs の既定の場所を外せませんでした' >&2; exit 1; fi
cp ../LICENSE ../NOTICE dist/
ls -l dist
