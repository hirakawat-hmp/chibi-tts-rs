// 本家の chibi-runtime と、同じ重み・同じ文章・同じマシンの1スレッドで速さを比べ、Markdown の表を出す
//   scripts/build.sh && npm install --no-save chibi-runtime@0.4.0 && node bench/compare.mjs
import { execFileSync } from "node:child_process";
import { readFile } from "node:fs/promises";
import { cpus } from "node:os";
import { fileURLToPath } from "node:url";
import { load as loadVoice } from "chibi-runtime/tts";
import { load as loadReader } from "chibi-runtime/yomi";
import { ChibiTTS } from "chibi-tts-web";

const root = new URL("../../", import.meta.url);
const model = (name) => readFile(new URL(`models/${name}`, root));
const upstream = JSON.parse(await readFile(new URL("../node_modules/chibi-runtime/package.json", import.meta.url))).version;
const replies = "crates/chibi-tts-stream/examples/replies.txt";
const text = (await readFile(new URL(replies, root), "utf8")).trim();

const reader = await loadReader(await model("chibi-yomi-int4.gguf"), { words: `${await model("words.tsv")}` });
const original = await loadVoice(await model("chibi-tts-int4.gguf"), { reader });
const models = fileURLToPath(new URL("models/", root));
const chibi = await ChibiTTS.load({ reader: "chibi", models });
const lexibit = await ChibiTTS.load({ reader: "lexibit", models });
const node = `Node.js ${process.versions.node.split(".")[0]}`;
const rows = [
  { name: `本家 chibi-runtime ${upstream}(${node})`, reader: "chibi-yomi", speak: () => original.speak(text).audio.length },
  { name: `chibi-tts-rs(${node})`, reader: "chibi-yomi", speak: async () => (await chibi.speak(text)).samples.length },
  { name: `chibi-tts-rs(${node})`, reader: "LexiBit-Yomi Fast", speak: async () => (await lexibit.speak(text)).samples.length },
];
// 1回ずつ交代で測る。マシンの速さが途中で変わっても、どれかだけが損をしない
for (let i = 0; i < 6; i++) {
  for (const row of rows) {
    const start = performance.now();
    const seconds = await row.speak() / 24000;
    // 1回目は、JIT が温まるまでの分が混ざる
    if (i) (row.runs ??= []).push(seconds * 1e3 / (performance.now() - start));
  }
}
for (const row of rows) row.speed = row.runs.sort((a, b) => a - b)[row.runs.length >> 1];

for (const [name, flags] of [["chibi-yomi", []], ["LexiBit-Yomi Fast", ["--lexibit"]]]) {
  const out = execFileSync("cargo", ["run", "--release", "--locked", "--example", "bench", "models", replies, ...flags],
    { cwd: root, encoding: "utf8", stdio: ["ignore", "pipe", "inherit"] });
  const [, seconds] = out.match(/([\d.]+) s of audio/);
  const [, ms] = out.match(/speak, 1 threads: ([\d.]+) ms/);
  rows.push({ name: "chibi-tts-rs(ネイティブ)", reader: name, speed: seconds * 1e3 / ms });
}

console.log(`## 本家との速度の比較

| | 読みのモデル | 速度(リアルタイム比) | 本家との比 |
|---|---|---:|---:|
${rows.map((r) => `| ${r.name} | ${r.reader} | ${r.speed.toFixed(0)}倍 | ${(r.speed / rows[0].speed).toFixed(1)}倍 |`).join("\n")}

同じ声の重みと同じ文章(音声にして約${(original.speak(text).audio.length / 24000).toFixed(0)}秒)を使い、${cpus()[0].model.trim()} の1スレッドで合成した、5回の中央値です。本家が公開しているのはWebAssembly版だけなので、ネイティブ版どうしの比較ではありません。測定に使うマシンは毎回同じとは限らないため、ほかのリリースの値とは比べられません。`);
