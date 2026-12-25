# 本家 chibi-runtime との対応

推論部分は、[simulacra-inc/chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) のコミット `bb96ae2`(0.4.0相当)の `crates/{core,tts,yomi}` と `js/frontend.js` をもとに書き直したものです。ライセンスは本家と同じApache-2.0(`LICENSE`)です。

| `crates/chibi-tts-rs/` | 本家 | 変更 |
|---|---|---|
| `src/simd/` | (なし) | 新規。WASMのSIMD命令と同じ名前の関数を、arm64のNEON、x86-64のAVX2、命令セットに頼らないRustで用意。x86-64では、AVX-512とAVX-VNNIも使う。`lanes.rs` は、同じ計算をCPUのベクトルの幅に合わせて書くためのもの |
| `src/matrix.rs` | `core/src/{integer,linear}.rs` | 3ビットと4ビットの重みを8ビットへ詰め直して掛ける方式に変更。32ビット小数の計算は比較用に残した |
| `src/nn.rs`、`src/math.rs` | `core/src/{ops,fastmath}.rs`、`tts/src/{ops,fastmath}.rs`、`yomi/src/ops.rs` | attentionを16列ずつの計算に変更し、2つのモデルで共用 |
| `src/weights.rs`、`src/gguf.rs` | `core/src/{weights,gguf}.rs` | 読み込み後にファイルの中身を手放せるように変更。下の3つの型を追加 |
| `src/voice/` | `tts/src/` | 長い発話を区切って計算し、位相の雑音をその場で作るように変更。比較用の入出力を削除 |
| `src/yomi/` | `yomi/src/` | 上の行列計算とattentionを使うように変更。`words.rs` と `layer1.rs` の規則は無変更 |
| `src/text.rs` | `js/frontend.js` | Rustに移植。Haqumeiの出力を読む部分は入れていない |

長すぎる文の扱いも本家と違います。本家は512字を超える文を読まずに飛ばし、音声が約32秒を超える文ではエラーになります。ここでは、どちらも読点などで分けて読みます。

`crates/chibi-tts-rs/tests/fixtures/upstream.json` は、本家の `js/frontend.js` と、32ビット小数で計算するWASM版(`simd`)の出力です。`layers` の入力は本家の `test/layer1.json` から取りました。

## 重みの形式

使うのは、本家が公開しているGGUFです。ほかに、[karikari-tts](https://github.com/hirakawat-hmp/karikari-tts) の小さいモデルのために、この実装だけの型を3つ足しました。型1003は64個ずつの3ビット、型1004は64個ずつの4ビット、型1005は行ごとの3値です。並びは `src/weights.rs` にあります。これらを使うファイルは、本家のchibi-runtimeでは読めません。

## ブラウザとNode.js用

`web/` のAPIは新しく書いたもので、本家の `js/` とは互換性がありません。`web/dist/lexibit.mjs` は、公開版から既定のファイルの場所だけをビルド時に外したものです。

## LexiBit-Yomi

[sizumita/lexibit-yomi](https://huggingface.co/sizumita/lexibit-yomi) のリビジョン `807f1885c333020bd889d24b43977377ea508c95` を使っています。

- `crates/chibi-tts-rs/lexibit/lexibit.wasm`: 公開されている推論本体で、無変更です(Apache-2.0、SHA-256 `e42f034e98403737a33cf81b973015a4c3139911fa61539b115595089e1f9d00`)。ソースは公開されていません。`build.rs` が、中に入っているrelaxed SIMD版を取り出して機械語に変換します。
- `crates/chibi-tts-rs/lexibit/lexibit.mjs`: 上のwasmをブラウザで動かすための公開版のコードで、無変更です(Apache-2.0、SHA-256 `65a1eb514ba03f1db1b14e09f8dfaf82d52bf7c0785617fdfe78f6258677a2aa`)。
- `crates/chibi-tts-rs/src/lexibit.rs`: `lexibit-runtime/bridge.mjs`(Apache-2.0)の `lexibitToLayer1` をRustに移植したものです。
- 重み(`.lbq`)と辞書(`.lyx`)はCC BY-SA 4.0で、このリポジトリには入れていません。配布するときは、表示と継承の条件がつきます。

`crates/chibi-tts-rs/tests/fixtures/lexibit.tsv` は、公開版の `lexibit.wasm`、`bridge.mjs` と、chibi-runtime 0.4.0の `js/frontend.js` で求めた、文ごとの音素とアクセントです。
