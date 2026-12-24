# chibi-tts-web

日本語の文章を、ブラウザとNode.jsの中だけで音声にするパッケージです。[chibi-tts-rs](../README.md) をWebAssemblyにして包んでいます。npmには公開していません。

```js
import { ChibiTTS } from "chibi-tts-web";

const tts = await ChibiTTS.load({ voice: "mio" });
const speech = await tts.speak("今日は雨が降っています。");
speech.samples;  // Float32Array、24 kHz、モノラル
speech.toWav();  // WAVファイルの中身(Uint8Array)
```

LLMの返答のように少しずつ届く文章は、届いたところから音声にできます。`llm` は、文字列を順に出すもの(`AsyncIterable<string>` など)です。

```js
for await (const speech of tts.stream(llm, { markdown: true })) {
  play(speech); // 順につなげて再生する
}
```

型の定義は [`js/index.d.ts`](js/index.d.ts) にあります。

## 作る

Rust([rustup](https://rustup.rs/))とNode.js 22以降が要ります。

```sh
cargo install wasm-bindgen-cli --version 0.2.130
npm run build                 # dist/ を作る
node example/node.mjs "今日は雨が降っています。" speech.wav
python3 -m http.server 8000   # http://localhost:8000/example/ を開く
```

ほかのプロジェクトで使うには、`npm pack` でできる `.tgz` を `npm install` します。使う側にRustは要りません。

## モデル

`load` のたびに、公開元のHugging Faceから取ります(ブラウザではキャッシュが効くことがあります)。文章は外に送りません。

| モデル | 容量 | ライセンス |
|---|---:|---|
| 声(chibi-tts) | 3.10 MB | Apache-2.0 |
| 読み、`reader: "chibi"`(既定) | 6.96 MB | Apache-2.0 |
| 読み、`reader: "lexibit"` | 1.85 MB | CC BY-SA 4.0 |

自分の場所から配るには、[`fetch-models.sh`](../scripts/fetch-models.sh) で取ったファイルを置き、`load({ models: "/models/" })` と渡します。Node.jsではフォルダのパスも渡せます。`load({ voiceModel })` には、同じ形式の別の声のモデル(GGUFの中身)を渡せます。

## 単語の読みを決める

社名や人名、英単語の読みを、`words` で登録できます。

```js
const tts = await ChibiTTS.load({
  reader: "lexibit",
  words: {
    "chibi-tts": "チビティーティーエス",
    "平川": { reading: "ヒラカワ", accent: 2 }, // 2拍目の「ラ」のあとで下がる
  },
});
```

- **読み**は、ひらがなかカタカナで書きます。
- **アクセント**は、声が下がる直前の拍の番号です。下がらなければ0です。省くと、LexiBitが読みから推定します。推定は外れることがあるので、不自然なら指定してください。`reader: "chibi"` では指定が効かず、モデルが決めます。
- **英字の語**は、長い語の途中では当たりません(`cat` は `catalog` に効きません)。英字が4文字以上なら、大文字と小文字を区別しません。
- **日本語の語**は、長い語の途中でも当たります。「東」を登録すると「東京」も変わります。重なるときは、長い登録が先です。
- **登録できない語**: 「モーニング娘。」や「Yahoo!」のように、句読点、「!」「?」、改行を含む語です。そこで文を区切るためです。
- 登録は `load` のときだけです。5,000語まで登録でき、2,500語で読み込みが約1秒延びます。合成の速さは変わりません。

## 決まりごと

- **合成中は、そのスレッドが止まります。** `stream` は音声を1つ返すたびに手を止めますが、画面の動きを滑らかに保つには、Web Workerの中で使ってください。Workerで動くことはChromiumで確かめました。
- **`stream` は、次の音声を求められたときに進みます。** 再生の終わりを待たずに受け取り、順に並べて再生してください。`for await` を途中で抜けると止まります。
- **使い終えたら** `tts.free()` でメモリを手放せます。

## テスト

```sh
../scripts/fetch-models.sh
npm run build && npm test
```
