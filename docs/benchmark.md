# 計測と検証

[README](../README.md) の数値の詳細です。

## 速さと大きさ

声のモデルは、どれもchibi-ttsの公開版(4ビット、3.10 MB)です。

### 本家との比較

同じ重みで、同じ14本の文章(約128秒の音声)を、同じクラウドのCPU(Intel Xeon 2.10GHz、AVX-512 VNNIあり)の1スレッドで合成しました(2026-12-24)。

| | 読み | 文章から音声まで |
|---|---|---:|
| 本家 chibi-runtime 0.4.0(Node.js 22) | chibi-yomi | 19倍速 |
| chibi-tts-rs(Node.js 22) | chibi-yomi | 22倍速 |
| 同上 | LexiBit-Yomi Fast | 27倍速 |
| chibi-tts-rs(ネイティブ) | chibi-yomi | 56倍速 |
| 同上 | LexiBit-Yomi Fast | 63倍速 |

本家が公開しているのはWebAssembly版だけなので、ネイティブ版どうしは比べていません。Node.jsは1回目を除く5回、ネイティブは5回の中央値です。

```sh
cd web && scripts/build.sh && npm install --no-save chibi-runtime@0.4.0 && node bench/compare.mjs
cargo run --release --example bench models crates/chibi-tts-stream/examples/replies.txt [--lexibit]
```

### Mac(M1 Pro)

M1 Pro(性能コア6、効率コア2)で、16文、43秒分の音声を作って測りました(2026-12-23)。

| | chibi-yomi | LexiBit-Yomi Fast | LexiBit-Yomi Standard |
|---|---:|---:|---:|
| 声と読みのモデルの容量 | 10.1 MB | 4.9 MB | 5.8 MB |
| 読み込み | 32 ms | 186 ms | 188 ms |
| 読み(1文) | 4.8 ms | 0.6 ms | 1.4 ms |
| 文章から音声まで、1スレッド | 102倍速 | 119倍速 | 116倍速 |
| 同、8スレッド | 549倍速 | 600倍速 | 569倍速 |
| 最大メモリ(3.4秒の1文) | 20 MB | 38 MB | 46 MB |
| 最大メモリ(43秒、1スレッド) | 31 MB | 48 MB | 54 MB |

最大メモリはプロセス全体の値です。LexiBit-Yomiのほうが多いのは、wasmが辞書を27 MBの領域に展開するためです。スレッド数を変えても音声は同じです。実行ファイルは2.3 MBです。

重みは3ビットや4ビットのまま持ち、使う直前に8ビットへ展開します。`--fast` を付けると、8ビットのまま持ちます。音声は同じで、chibi-yomiの場合、1スレッドで114倍速、1文の最大メモリは34 MBになります。

### Linux(x86-64)

クラウドの仮想マシン(Intel Xeon、4コア、AVX-512 VNNIあり)で、同じ16文を合成しました(2026-12-23)。CPUが違うので、上の表とは直接比べられません。

| | chibi-yomi | LexiBit-Yomi Fast |
|---|---:|---:|
| 読み込み | 47 ms | 192 ms |
| 読み(1文) | 5.4 ms | 1.4 ms |
| 文章から音声まで、1スレッド | 91倍速 | 106倍速 |
| 同、4スレッド | 325倍速 | 372倍速 |
| 最大メモリ(3.4秒の1文) | 19 MB | 36 MB |
| 最大メモリ(43秒、1スレッド) | 27 MB | 44 MB |

AVX-512を使わないと、chibi-yomiは1スレッドで71倍速です。AVX2も使わない汎用のコードでは11倍速です。`--fast` では、1スレッドで100倍速(chibi-yomi)と112倍速(LexiBit-Yomi)です。実行ファイルは2.6 MBです。

### ブラウザ

上のLinuxのChromium(relaxed SIMD)では、同じ16文がchibi-yomiで44倍速、LexiBit-Yomi Fastで53倍速でした。wasmのメモリは、chibi-yomiが24 MB、LexiBit-Yomiが43 MB(合成16 MB、読み27 MB)です。

M1 ProのNode.jsでは、chibi-yomi(relaxed SIMD)で85倍速でした。本家0.4.0は同じ条件で64倍速です。wasmは0.54 MB、メモリは16文を合成したあとで23 MB(本家は約20 MB)です。

## 音声への影響

8ビットに丸めるため、32ビット小数で計算した音声とはわずかに違います。

- chibi-yomiの読みは、1042文のうち7文で違いました。2文は句の切れ目、5文はアクセントの違いです。
- 声の側では、15文を2つの声で合成したとき、1234音のうち16音で長さが変わりました。そのうち1か所(「明日の東京は晴れのち曇り。」、yamato)では、短い間が消えました。
- `--exact` を付けると、32ビット小数で計算します。この場合、chibi-yomiの読みは本家と1042文すべてで一致します。
- LexiBit-Yomiの読みは、公開版の `lexibit.wasm` と `bridge.mjs` の出力と1071文すべてで一致します。

高速化の前と後の音声1組(M1 Proで作成)を耳で聞き比べ、違和感がないことを確かめました(2026-12-23)。
