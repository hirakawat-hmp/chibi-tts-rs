// ../scripts/fetch-models.sh で用意したモデルを使う。先に npm run build
import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { ChibiTTS } from "chibi-tts-web";

const models = fileURLToPath(new URL("../../models", import.meta.url));
const TEXT = "今日は朝から晴れているので、散歩に行きます。帰りにパンを買いました。";
const engines = await Promise.all(["lexibit", "chibi"].map((reader) => ChibiTTS.load({ reader, models })));
const [tts] = engines;

const collect = async (stream) => {
  const out = [];
  for await (const speech of stream) out.push(speech);
  return out;
};
const total = (pieces) => pieces.reduce((sum, speech) => sum + speech.duration, 0);

test("文章を音声にする", async () => {
  for (const engine of engines) {
    const speech = await engine.speak(TEXT);
    assert.equal(speech.sampleRate, 24000);
    assert(speech.duration > 4 && speech.duration < 8, `${speech.duration}秒`);
    const loudest = speech.samples.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
    assert(loudest > 0.1 && loudest <= 1);
  }
});

test("声と速さを選べる", async () => {
  assert.deepEqual(tts.voices, ["yamato", "mio"]);
  const [yamato, mio, fast] = await Promise.all([
    tts.speak(TEXT), tts.speak(TEXT, { voice: "mio" }), tts.speak(TEXT, { speed: 2 }),
  ]);
  assert.notDeepEqual(yamato.samples, mio.samples);
  assert(Math.abs(yamato.duration / fast.duration - 2) < 0.3);
  const other = await ChibiTTS.load({ reader: "lexibit", voice: "mio", models });
  assert.deepEqual((await other.speak(TEXT)).samples, mio.samples);
  other.free();
});

test("少しずつ届く文章を、届いたところから音声にする", async () => {
  let sent = 0;
  const letters = async function* () {
    for (const c of TEXT) { sent++; yield c; }
  };
  const pieces = [];
  let first;
  for await (const speech of tts.stream(letters())) {
    first ??= sent;
    pieces.push(speech);
  }
  assert.equal(pieces.length, 3);
  assert.equal(first, "今日は朝から晴れているので、".length);
  assert(Math.abs(total(pieces) / total(await collect(tts.stream(TEXT))) - 1) < 0.05);
});

test("Markdown の記号を読まない", async () => {
  const plain = await collect(tts.stream("大事なのは、速さです。"));
  const marked = await collect(tts.stream("**大事**なのは、`速さ`です。", { markdown: true }));
  assert.equal(total(marked), total(plain));
});

test("途中でやめても、次を読める", async () => {
  for await (const _ of tts.stream(TEXT)) break;
  assert.equal((await collect(tts.stream(TEXT))).length, 2);
});

test("WAV にする", async () => {
  const speech = await tts.speak("はい。");
  const wav = speech.toWav();
  assert.equal(wav.length, 44 + 2 * speech.samples.length);
  assert.equal(new TextDecoder().decode(wav.subarray(0, 4)), "RIFF");
  const view = new DataView(wav.buffer);
  const at = speech.samples.findIndex((v) => Math.abs(v) > 0.1);
  assert(Math.abs(view.getInt16(44 + 2 * at, true) / 32767 - speech.samples[at]) < 1e-4);
});

test("使い方の誤りを知らせる", async () => {
  await assert.rejects(ChibiTTS.load({ reader: "other", models }), RangeError);
  await assert.rejects(ChibiTTS.load({ voice: "other", models }), RangeError);
  await assert.rejects(ChibiTTS.load({ voiceModel: new Uint8Array(8), models }));
  await assert.rejects(ChibiTTS.load({ models: "/nowhere" }), /ENOENT/);
  await assert.rejects(tts.speak(TEXT, { voice: "other" }), RangeError);
  await assert.rejects(tts.speak(TEXT, { speed: 0 }), RangeError);
  await assert.rejects(tts.speak("…"));
  await tts.speak(TEXT); // 誤りのあとも使える
});

const samples = async (engine, text) => (await engine.speak(text)).samples;

test("登録した読みで読む", async () => {
  const words = { "karikari-runtime": "カリカリランタイム", "平川": "ひらがわ", "IT": "アイティー" };
  for (const reader of ["lexibit", "chibi"]) {
    const [plain, engine] = await Promise.all([{}, words].map((words) => ChibiTTS.load({ reader, models, words })));
    for (const text of ["平川さん。", "新しいKarikari-Runtimeを使う。"]) {
      assert.notDeepEqual(await samples(engine, text), await samples(plain, text), text);
    }
    // 長い語の途中と、登録していない語は、そのまま
    for (const text of ["今日は雨です。", "EDITを見る。", "it is。"]) {
      assert.deepEqual(await samples(engine, text), await samples(plain, text), text);
    }
    if (reader === "chibi") {
      assert.deepEqual(await samples(engine, "平川さん。"), await samples(plain, "ヒラガワさん。"));
    }
    plain.free();
    engine.free();
  }
});

test("アクセントを選べる", async () => {
  const load = (accent) => ChibiTTS.load({ reader: "lexibit", models, words: { "平川": { reading: "ヒラカワ", accent } } });
  const [guessed, flat, second] = await Promise.all([undefined, 0, 2].map(load));
  const text = "平川です。";
  assert.notDeepEqual(await samples(flat, text), await samples(second, text));
  assert.deepEqual(await samples(guessed, text), await samples(second, text));
});

test("登録した語が途中で切れて届いても、登録した読みで読む", async () => {
  const text = "今日は、karikari-runtimeを、平川さんが試します。";
  for (const reader of ["lexibit", "chibi"]) {
    const engine = await ChibiTTS.load({
      reader, models, words: { "karikari-runtime": "カリカリランタイム", "平川": "ヒラガワ" },
    });
    const kana = await ChibiTTS.load({ reader, models });
    const letters = await collect(engine.stream([...text]));
    const whole = await collect(engine.stream(["今日は、karikari-runtimeを、", "平川さんが試します。"]));
    assert.equal(letters.length, 3);
    assert(Math.abs(total(letters) / total(whole) - 1) < 0.05);
    const spoken = total(await collect(kana.stream("今日は、カリカリランタイムを、ヒラガワさんが試します。")));
    assert(Math.abs(total(letters) / spoken - 1) < 0.1, `${total(letters)}秒と${spoken}秒`);
  }
});

test("元と同じ読みを登録しても、音声は変わらない", async () => {
  const engine = await ChibiTTS.load({ reader: "lexibit", models, words: { "平川": "ヒラカワ" } });
  for (const text of ["平川です。", "これは平川？", "「本当？平川」"]) {
    assert.deepEqual(await samples(engine, text), await samples(tts, text), text);
  }
});

test("登録の誤りを知らせる", async () => {
  const bad = [
    { "": "ア" }, { "モーニング娘。": "モーニングムスメ" }, { "Yahoo!": "ヤフー" }, { "a\nb": "ア" },
    { "平川": "hirakawa" }, { "平川": "" }, { "平川": "ー" }, { "平川": null }, { "平川": "ヒラ カワ" },
    { "平川": { reading: "ヒラカワ", accent: 5 } }, { "平川": { reading: "ヒラカワ", accent: 1.5 } },
  ];
  for (const words of bad) await assert.rejects(ChibiTTS.load({ models, words }), RangeError, JSON.stringify(words));
  const many = Object.fromEntries(Array.from({ length: 5001 }, (_, i) => [`単語${i}`, "ア"]));
  await assert.rejects(ChibiTTS.load({ reader: "lexibit", models, words: many }), /5000/);
});
