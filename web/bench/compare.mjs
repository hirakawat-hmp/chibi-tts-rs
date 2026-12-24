// 本家の chibi-runtime と、同じ重み・同じ文章で速さを比べる。1スレッド
//   scripts/build.sh && npm install --no-save chibi-runtime@0.4.0 && node bench/compare.mjs
import { readFile } from "node:fs/promises";
import { load } from "chibi-runtime/tts";
import { ChibiTTS } from "chibi-tts-web";

const text = (await readFile(new URL("../../crates/chibi-tts-stream/examples/replies.txt", import.meta.url), "utf8")).trim();
const upstream = await load();
const engines = {
  "chibi-runtime 0.4.0、chibi-yomi": () => upstream.speak(text).audio.length,
};
for (const reader of ["chibi", "lexibit"]) {
  const tts = await ChibiTTS.load({ reader });
  engines[`chibi-tts-rs、${reader}`] = async () => (await tts.speak(text)).samples.length;
}

const runs = Object.fromEntries(Object.keys(engines).map((name) => [name, []]));
for (let i = 0; i < 6; i++) {
  for (const [name, speak] of Object.entries(engines)) {
    const start = performance.now();
    const seconds = await speak() / 24000;
    // 1回目は、JIT が温まるまでの分が混ざる
    if (i) runs[name].push({ seconds, speed: seconds * 1e3 / (performance.now() - start) });
  }
}
for (const [name, all] of Object.entries(runs)) {
  const { seconds, speed } = all.sort((a, b) => a.speed - b.speed)[all.length >> 1];
  console.log(`${name}: ${speed.toFixed(1)}倍速（音声 ${seconds.toFixed(1)}秒）`);
}
