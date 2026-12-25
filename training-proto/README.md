# training-proto

声の追加学習(LoRA)を、専用に作り込んだ Rust のエンジンで PyTorch より速くできるかを確かめる試作です。学習エンジン本体ではなく、時間のかかる2か所を切り出して測ります。推論エンジンのワークスペースには入れておらず、CI の対象でもありません。

| 試作 | 内容 | 場所 |
|---|---|---|
| 0 | 識別器の計算を減らしても LoRA の音が保てるか(Python) | [`proto0/`](proto0/) |
| 1 | 固定した識別器8個の、生成側の損失と波形への勾配。CPU 版と wgpu 版 | [`src/critics.rs`](src/critics.rs)、[`src/gpu.rs`](src/gpu.rs) |
| 2 | 変換ブロック1個と LoRA の順伝播と逆伝播。CPU 版 | [`src/block.rs`](src/block.rs) |

計算の定義は [chibi-tts](https://github.com/simulacra-inc/chibi-tts)(Apache-2.0、コミット `3434ee5`)の `losses.py` と `model.py` です。[`py/ref.py`](py/ref.py) に、比べる相手になる PyTorch の同じ計算があります。

## 試作1と2を動かす

Rust([rustup](https://rustup.rs/))と Python 3.11 以降が要ります。モデルやデータは要りません。重みは乱数で、時間は重みの値によりません。

```sh
bash run.sh          # 照合してから計測する
bash run.sh check    # 照合だけ
```

`run.sh` は次のことをします。

1. `.venv` に PyTorch を入れる(初回だけ、約1 GB)。
2. 倍精度の PyTorch で値と勾配を求め、Rust の CPU 版と wgpu 版が一致することを確かめる。
3. PyTorch(Mac では GPU)と Rust で同じ計算の時間を測り、`results/` に書く。
4. 表と、先へ進む基準との比較を出す(`results/summary.txt`)。

Mac では、行列積に Apple の Accelerate を使う版(`--features accelerate`)と使わない版の両方を測ります。

### 測る大きさ

LoRA の1ステップ(合計4,500フレーム)を想定した大きさです。発話の数は仮の値なので、実際の学習の記録に合わせて変えられます。

| | 既定 | 変えるには |
|---|---|---|
| ブロック | 12発話 × 375フレーム、rank 4 | `--utterances`、`--frames`、`--rank` |
| 識別器 | 24本 × 8,192サンプルの切り出し | `--crops`、`--size` |

```sh
.venv/bin/python py/ref.py critics-time --crops 32
target/release/bench critics --backend gpu --crops 32
```

### 先へ進む基準

比べるのは「ブロック1個 × 11層 + 識別器の生成側」の時間です。Mac(M5 Pro)で、Rust が PyTorch 以下なら進み、2倍までなら相談し、2倍を超えたらやめます。波形の生成、長さや高さの予測、スペクトルの損失は、どちらの側にも入っていません。

## 試作0を動かす

LoRA の学習を6通り(今のまま、識別器を固定、固定して切り出し1つ、周期の5個だけ、スペクトログラムの3個だけ、識別器なし)回し、時間、音色の誤差、音素の誤り率を並べます。

こちらは、LoRA の試作の一式(`common.py`、`finish.py`、`evaluate.py`、学習データ、土台の chibi-tts の `base/`)が要ります。この一式はこのリポジトリには入っていません。一式の `chibi-lora/` で実行します。

```sh
cd tts-lora/chibi-lora
PY=<Python の場所> bash <このフォルダ>/proto0/run.sh        # 300ステップ × 6通り
```

最後に表が出ます。音は `eval/p0-*/` にあるので、数値が近いものは聞き比べます。

## 確かめたこと、確かめていないこと

GPU のない Linux で確かめたのは、次の点です。速度は測っていません。

- 試作1の CPU 版と wgpu 版、試作2が、倍精度の PyTorch の値と勾配に一致する(相対誤差 0.1% 未満)。wgpu 版は、ソフトウェアの Vulkan(llvmpipe)で動かしました。
- `run.sh` の各コマンドと `py/summary.py` が、小さい大きさで最後まで動く。

確かめていないのは、次の点です。

- **Metal での wgpu 版。** 実物の GPU では一度も動かしていません。
- **Accelerate を使う行列積**(`src/mm.rs`)。Mac でしかビルドできないので、照合のテストが最初の確認になります。
- **試作0のスクリプト。** 土台のモデルとデータのない環境で書いたので、文法の確認だけです。

## いまの作りの限界

- wgpu のシェーダーは、定義どおりに素直に書いただけです。調整はこれからで、最初の数字は遅く出るはずです。
- 試作1は識別器を固定した場合だけです。識別器も学習する場合の、重みの勾配は入っていません。
- 試作2は dropout を入れていません。発話は1本ずつ自分の長さで計算し、発話の間で並列にしています。
- GPU 版は損失の値を求めず、勾配だけを返します。
