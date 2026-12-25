<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/images/header-dark.svg">
    <img alt="chibi-tts-rs: 日本語音声合成 chibi-tts の高速な推論エンジン。Rust製で、GPUなしで動く" src=".github/images/header-light.svg" width="100%">
  </picture>
</h1>

<p align="center">
  <a href="https://github.com/hirakawat-hmp/chibi-tts-rs/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/hirakawat-hmp/chibi-tts-rs/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Rust 1.95" src="https://img.shields.io/badge/rust-1.95-b7410e?logo=rust">
  <img alt="WebAssembly SIMD" src="https://img.shields.io/badge/WebAssembly-SIMD-654ff0?logo=webassembly&logoColor=white">
  <img alt="Linux, macOS, Windows" src="https://img.shields.io/badge/os-Linux%20%7C%20macOS%20%7C%20Windows-555">
</p>

*A fast CPU inference engine in Rust for the Japanese text-to-speech model [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts). It runs the published weights as they are, natively, in browsers and in Node.js. Unofficial.*

日本語の文章を音声に変換する、CPU向けの推論エンジンです。Simulacraが公開している [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts) の重みを、再学習も再変換もせずにそのまま使い、計算方法の改良だけで高速化しました。GPUもサーバーも不要で、入力した文章を外部に送信しません。

- M1 Proでは1スレッドでリアルタイムの約100倍、8スレッドで約550倍の速さで合成します。
- 文章の読みを推定するモデルは、標準の [chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi) と、容量が小さく分数も読める [LexiBit-Yomi](https://huggingface.co/sizumita/lexibit-yomi) から選べます。
- コマンド、Rustのライブラリ、ブラウザ、Node.jsのどれから使っても、同じエンジンで動きます。
- LLMの返答のように少しずつ届く文章を、全文がそろう前から順に読み上げられます。

モデルの容量をさらに小さくしたいときは、このエンジンで動く0.67 MBの声のモデル [karikari-tts](https://github.com/hirakawat-hmp/karikari-tts) を使えます。このリポジトリは個人による非公式の実装で、Simulacraとは関係ありません。

## 音声の例

[![動画を再生する。mioが「こんにちは。今日は朝から晴れているので、散歩に行きます。」、yamatoが「駅前のパン屋さんで、焼きたてのメロンパンを買いました。」と話す](.github/images/speech.png)](https://cdn.jsdelivr.net/gh/hirakawat-hmp/chibi-tts-rs@main/.github/images/speech.mp4)

画像を押すと動画が開き、`mio` と `yamato` の声を順に聞けます(11秒)。

## 速度

同じ重みを使い、同じ文章(音声にして約128秒)を、同じCPUの1スレッドで合成して比べました。

| | 読みのモデル | 速度(リアルタイム比) |
|---|---|---:|
| 本家 [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) 0.4.0(Node.js) | chibi-yomi | 27倍 |
| **chibi-tts-rs**(Node.js) | chibi-yomi | 31倍 |
| **chibi-tts-rs**(Node.js) | LexiBit-Yomi | 37倍 |
| **chibi-tts-rs**(ネイティブ) | chibi-yomi | 127倍 |
| **chibi-tts-rs**(ネイティブ) | LexiBit-Yomi | **143倍** |

測定にはクラウドのIntel Xeon 2.30GHzを使いました(2026-12-25)。本家が公開しているのはWebAssembly版だけなので、ネイティブ版どうしの比較ではありません。Macやブラウザでの速度、メモリの使用量、測定方法、音声への影響は [計測と検証](docs/benchmark.md) に載せています。

## しくみ

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/images/pipeline-dark.svg">
  <img alt="読みのモデルが文章をカナとアクセントに変換し、声のモデルがそれを24 kHzの音声に変換する" src=".github/images/pipeline-light.svg" width="100%">
</picture>

高速化のために、主に次のことをしています。

- 4ビットの重みを計算の直前に8ビットへ展開し、整数のまま乗算する
- arm64のNEON、x86-64のAVX2とAVX-512、WebAssemblyのrelaxed SIMDを、CPUに合わせて使い分ける
- attentionを16列ずつまとめて計算する
- LexiBit-Yomiの公開版wasmを、ビルド時に機械語へ変換しておく

本家からの変更は [UPSTREAM.md](UPSTREAM.md) にまとめています。

## 使い方

### コマンド

ビルドにはRust([rustup](https://rustup.rs/))が必要です。

```sh
git clone https://github.com/hirakawat-hmp/chibi-tts-rs && cd chibi-tts-rs
scripts/fetch-models.sh     # 公開モデルを models/ に取得(約13 MB)
cargo build --release       # 初回は数分
target/release/chibi-tts-rs -v mio -o hello.wav "今日は雨が降っています。"
```

声は `yamato` と `mio` の2種類です。読みのモデルをLexiBit-Yomiに切り替えるには `-r lexibit` を付けます。ほかのオプションは `--help` で確認できます。

少しずつ届く文章を読み上げるには `chibi-tts-stream` を使います。出力を [SoX](https://sourceforge.net/projects/sox/) の `play` に渡すと、合成できた部分から順に再生されます。

```sh
文章を出すコマンド | target/release/chibi-tts-stream -v mio --markdown | play -t raw -r 24000 -e signed -b 16 -c 1 -
```

### Rust

crates.ioには公開していないので、GitHubのリポジトリを指定します。

```toml
[dependencies]
chibi-tts-rs = { git = "https://github.com/hirakawat-hmp/chibi-tts-rs" }
```

```rust
use chibi_tts_rs::{Engine, Options, Precision, Reader, read_model};

let models = std::path::Path::new("models");
let reader = Reader::from_folder(models, "chibi")?;
let engine = Engine::new(read_model(&models.join("chibi-tts-int4.gguf"))?, reader, Precision::default())?;
let samples = engine.speak("今日は雨が降っています。", &Options::default())?; // 24 kHz、f32
```

少しずつ届く文章を読み上げるには [`chibi-tts-stream`](crates/chibi-tts-stream/) を使います。LexiBit-Yomiを使わない場合は、`default-features = false` を指定すると依存パッケージとビルド時間を減らせます。

### ブラウザとNode.js

```js
import { ChibiTTS } from "chibi-tts-web";

const tts = await ChibiTTS.load({ voice: "mio" });
const speech = await tts.speak("今日は雨が降っています。");
speech.toWav(); // WAVファイルの中身(Uint8Array)

// LLMの返答のように少しずつ届く文章を、順に読み上げる
for await (const speech of tts.stream(llm, { markdown: true })) play(speech);
```

パッケージのビルド方法と、単語の読みを登録する方法は [web/](web/) に載せています。

## 読みのモデルの選び方

| | chibi-yomi(既定) | LexiBit-Yomi Fast |
|---|---:|---:|
| 声と読みのモデルの合計容量 | 10.1 MB | **4.9 MB** |
| 速度(M1 Pro、1スレッド) | 102倍 | **119倍** |
| 速度(M1 Pro、8スレッド) | 549倍 | **600倍** |
| 最大メモリ(M1 Pro、3.4秒の1文) | **20 MB** | 38 MB |
| 「1/4」などの分数 | 読み誤ることがある | 読める |
| 読みのモデルのライセンス | Apache-2.0 | CC BY-SA 4.0 |

メモリの使用量を抑えたいときや、配布の条件を簡単にしたいときはchibi-yomiが向いています。容量と速度を優先するときはLexiBit-Yomiが向いています。

## 対応環境

次の環境ですべてのテストを実行しています。x86-64のLinuxとブラウザでは変更のたびに、すべての環境ではリリースの前に実行します。

| 環境 | テストの内容 |
|---|---|
| Linux(x86-64、arm64)、macOS(Apple Silicon、Intel)、Windows(x86-64) | 公開モデルで合成できること、読みが本家の出力と一致すること |
| Node.js 22、26 | 読み上げ、ストリーム、単語の読みの登録 |
| Chromium、Firefox、WebKit | ページを開いて音声を合成できること |

Intel Mac向けのSIMDにはまだ対応しておらず、ほかの環境より遅くなります。スマートフォンの実機ではテストしていません。

<details>
<summary>CPUに合わせたビルド</summary>

x86-64のLinuxとWindowsでは、`.cargo/config.toml` の設定により、AVX2とFMAに対応したCPU(IntelはHaswell以降、AMDはExcavator以降)向けにビルドします。CPUがAVX-512やAVX-VNNIに対応していれば、実行時に検出して使います。AVX2とFMAに対応していないCPUで動かすには `RUSTFLAGS="-C target-cpu=x86-64"` を付けてビルドしてください。速度は落ちますが動きます。

この設定はこのリポジトリの中でビルドするときだけ有効です。ライブラリとして使うときは、自分のプロジェクトにも同じ設定を置いてください。

arm64のLinuxでは、`RUSTFLAGS="-C target-feature=+dotprod"` を付けると速くなります(ARMv8.2以降)。

</details>

## 開発

```sh
cargo test                       # モデルを使わないテスト
cargo test -- --include-ignored  # models/ のモデルを使うテストも含める
cd web && scripts/build.sh && npm test
```

リリースするときは、`Cargo.toml` と `web/package.json` のバージョンを上げてから、Actionsの「Release」を `publish` を選んで実行するか、同じ番号のタグ(`v0.1.0` など)をpushします。すべての環境でテストとビルドが成功したときだけ、GitHubのReleasesに実行ファイルとnpmパッケージを公開します。リリースノートには、その場で測った本家との速度の比較も載せます。公開する前に確認するには、`publish` を選ばずに「Release」を実行します。

| フォルダ | 内容 |
|---|---|
| [`crates/chibi-tts-rs/`](crates/chibi-tts-rs/) | エンジンとコマンド |
| [`crates/chibi-tts-stream/`](crates/chibi-tts-stream/) | 少しずつ届く文章の読み上げ |
| [`web/`](web/) | ブラウザとNode.js用のパッケージ |

## ライセンス

コードはApache-2.0です([LICENSE](LICENSE)、[NOTICE](NOTICE))。chibi-runtimeとLexiBit-Yomiのランタイム(どちらもApache-2.0)をもとにした部分を含みます。

モデルはこのリポジトリに含まれていないので、公開元から取得します。chibi-ttsとchibi-yomiはApache-2.0、LexiBit-Yomiの重みと辞書はCC BY-SA 4.0です。
