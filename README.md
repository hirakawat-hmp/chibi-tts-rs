<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/images/header-dark.svg">
    <img alt="chibi-tts-rs: 重みはそのまま、推論だけを速く。日本語音声合成chibi-ttsの、Rust製CPUエンジン" src=".github/images/header-light.svg" width="100%">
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

日本語の文章を音声にするエンジンです。Simulacraが公開している [chibi-tts](https://huggingface.co/simulacra-inc/chibi-tts) の重みを、再学習も再変換もせずに使い、計算のしかたの工夫だけで速くしました。GPUもサーバーも要らず、文章を外に送りません。

- **速い**: M1 Proの1スレッドで再生時間の約100倍、8スレッドで約550倍の速さ
- **読みを選べる**: 標準の [chibi-yomi](https://huggingface.co/simulacra-inc/chibi-yomi) と、小さくて分数も読める [LexiBit-Yomi](https://huggingface.co/sizumita/lexibit-yomi)
- **どこでも同じエンジン**: コマンド、Rustのライブラリ、ブラウザ、Node.js
- **届いたところから話す**: LLMの返答のように少しずつ届く文章を、待たずに読み上げる

もっと小さくしたいときは、このエンジンで動く0.67 MBの声、[karikari-tts](https://github.com/hirakawat-hmp/karikari-tts) があります。個人による非公式の実装で、Simulacraとは関係ありません。

## どのくらい速いか

同じ重みで、同じ文章(約128秒の音声)を、同じCPUの1スレッドで合成した結果です。

| | 読み | 再生時間に対する速さ |
|---|---|---:|
| 本家 [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) 0.4.0(Node.js) | chibi-yomi | 19倍 |
| **chibi-tts-rs**(Node.js) | chibi-yomi | 22倍 |
| **chibi-tts-rs**(Node.js) | LexiBit-Yomi | 27倍 |
| **chibi-tts-rs**(ネイティブ) | chibi-yomi | 56倍 |
| **chibi-tts-rs**(ネイティブ) | LexiBit-Yomi | **63倍** |

クラウドのIntel Xeon 2.10GHzで測りました(2026-12-24)。本家が公開しているのはWebAssembly版だけなので、ネイティブ版どうしの比較ではありません。Macやブラウザでの値、メモリ、測り方、音声への影響は、[計測と検証](docs/benchmark.md) にあります。

## しくみ

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/images/pipeline-dark.svg">
  <img alt="文章を、読みのモデルがカナとアクセントに変え、声のモデルが24 kHzの音声にする" src=".github/images/pipeline-light.svg" width="100%">
</picture>

速くするために、主に次のことをしています。

- 4ビットの重みを、使う直前に8ビットへ詰め直し、整数のまま掛ける
- arm64のNEON、x86-64のAVX2とAVX-512、WebAssemblyのrelaxed SIMDを、CPUに合わせて使い分ける
- attentionを16列ずつまとめて計算する
- LexiBit-Yomiの公開版wasmを、ビルド時に機械語へ変換しておく

本家からの変更は [UPSTREAM.md](UPSTREAM.md) にまとめています。

## 使う

### コマンド

Rust([rustup](https://rustup.rs/))が要ります。

```sh
git clone https://github.com/hirakawat-hmp/chibi-tts-rs && cd chibi-tts-rs
scripts/fetch-models.sh     # 公開モデルを models/ に取得(約13 MB)
cargo build --release       # 初回は数分
target/release/chibi-tts-rs -v mio -o hello.wav "今日は雨が降っています。"
```

声は `yamato` と `mio` です。LexiBit-Yomiで読むには `-r lexibit` を付けます。ほかのオプションは `--help` で確認できます。

少しずつ届く文章は `chibi-tts-stream` に渡します。[SoX](https://sourceforge.net/projects/sox/) の `play` につなぐと、届いたところから聞けます。

```sh
文章を出すコマンド | target/release/chibi-tts-stream -v mio --markdown | play -t raw -r 24000 -e signed -b 16 -c 1 -
```

### Rust

crates.ioには公開していません。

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

少しずつ届く文章には [`chibi-tts-stream`](crates/chibi-tts-stream/) を使います。LexiBit-Yomiが要らなければ、`default-features = false` で依存とビルド時間を減らせます。

### ブラウザとNode.js

```js
import { ChibiTTS } from "chibi-tts-web";

const tts = await ChibiTTS.load({ voice: "mio" });
const speech = await tts.speak("今日は雨が降っています。");
speech.toWav(); // WAVファイルの中身(Uint8Array)

for await (const speech of tts.stream(llm, { markdown: true })) play(speech);
```

作り方と、単語の読みの登録は [web/](web/) にあります。

## 読みのモデルを選ぶ

| | chibi-yomi(既定) | LexiBit-Yomi Fast |
|---|---:|---:|
| 声と読みのモデルの容量 | 10.1 MB | **4.9 MB** |
| M1 Pro、1スレッド | 102倍速 | **119倍速** |
| M1 Pro、8スレッド | 549倍速 | **600倍速** |
| 最大メモリ(M1 Pro、3.4秒の1文) | **20 MB** | 38 MB |
| 「1/4」などの分数 | 読み誤ることがある | 読める |
| モデルのライセンス | Apache-2.0 | CC BY-SA 4.0 |

メモリを抑えたいときや、配布の条件を簡単にしたいときはchibi-yomi、容量と速さを優先するときはLexiBit-Yomiが向いています。

## 対応する環境

次の環境で全テストを動かしています。変更のたびにx86-64のLinuxとブラウザで、リリースの前にはすべての環境で確かめます。

| 環境 | 確かめていること |
|---|---|
| Linux(x86-64、arm64)、macOS(Apple Silicon、Intel)、Windows(x86-64) | 公開モデルでの合成と、読みが本家の出力と一致すること |
| Node.js 22、26 | 読み上げ、ストリーム、単語の読みの登録 |
| Chromium、Firefox、WebKit | ページを開いて音声ができること |

Intel Mac向けのSIMDはまだなく、ほかの環境より遅くなります。スマートフォンの実機では確かめていません。

<details>
<summary>CPUに合わせたビルド</summary>

x86-64のLinuxとWindowsでは、`.cargo/config.toml` の設定により、AVX2とFMAのあるCPU(IntelはHaswell、AMDはExcavator以降)向けにビルドします。AVX-512があれば、実行時に見つけて使います。古いCPU向けには `RUSTFLAGS="-C target-cpu=x86-64"` を付けてください。遅くなりますが動きます。

この設定は、このリポジトリの中でビルドするときだけ効きます。ライブラリとして使うときは、自分のプロジェクトにも同じ設定を置いてください。

arm64のLinuxでは、`RUSTFLAGS="-C target-feature=+dotprod"` を付けると速くなります(ARMv8.2以降)。

</details>

## 開発

```sh
cargo test                       # モデルなしで動くもの
cargo test -- --include-ignored  # models/ を使うものも
cd web && scripts/build.sh && npm test
```

リリースは、`Cargo.toml` と `web/package.json` のバージョンを上げてから、同じ番号のタグ(`v0.1.0` など)をpushして作ります。すべての環境でテストとビルドが通ったときだけ、GitHubのReleasesに実行ファイルとnpmパッケージが載ります。タグを打つ前に試すには、Actionsの「Release」を手動で実行します。

| フォルダ | 中身 |
|---|---|
| [`crates/chibi-tts-rs/`](crates/chibi-tts-rs/) | エンジンとコマンド |
| [`crates/chibi-tts-stream/`](crates/chibi-tts-stream/) | 少しずつ届く文章の読み上げ |
| [`web/`](web/) | ブラウザとNode.js用のパッケージ |

## ライセンス

コードはApache-2.0です([LICENSE](LICENSE)、[NOTICE](NOTICE))。chibi-runtimeとLexiBit-Yomiのランタイム(どちらもApache-2.0)をもとにした部分を含みます。

モデルはこのリポジトリに入れておらず、公開元から取得します。chibi-ttsとchibi-yomiはApache-2.0、LexiBit-Yomiの重みと辞書はCC BY-SA 4.0です。
