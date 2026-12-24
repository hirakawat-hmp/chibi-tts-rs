// ブラウザと Node.js で共通の部分。ファイルの読み方だけが違い、browser.js と node.js が setPlatform で渡す。
import init, { isReading, Runtime } from "../dist/chibi_tts_web.js";
import { createYomi } from "../dist/lexibit.mjs";

let platform;
export const setPlatform = (given) => { platform = given; };

// モデルは、models を渡されなければ公開元から取る。版は scripts/fetch-models.sh と同じ
const HUB = "https://huggingface.co/";
const TTS = `${HUB}simulacra-inc/chibi-tts/resolve/f1d97065f3bd87586e2af41aef24e9acc8569c95/`;
const CHIBI = `${HUB}simulacra-inc/chibi-yomi/resolve/d76d99c3c193db5bdd3086cb1723e80fb70749fd/`;
const LEXIBIT = `${HUB}sizumita/lexibit-yomi/resolve/807f1885c333020bd889d24b43977377ea508c95/`;
const VOICE = `${TTS}chibi-runtime/chibi-tts-int4.gguf`;
const FILES = {
  lexibit: [`${LEXIBIT}dictionary.lyx`, `${LEXIBIT}lexibit-runtime/lexibit-yomi-fast.lbq`],
  chibi: [`${CHIBI}chibi-runtime/chibi-yomi-int4.gguf`, `${CHIBI}words.tsv`],
};

// i32x4.relaxed_dot_i8x16_i7x16_add_s だけの関数が通れば relaxed SIMD がある
const relaxed = () => WebAssembly.validate(Uint8Array.of(
  0, 97, 115, 109, 1, 0, 0, 0, 1, 8, 1, 96, 3, 123, 123, 123, 1, 123, 3, 2, 1, 0,
  10, 13, 1, 11, 0, 32, 0, 32, 1, 32, 2, 253, 147, 2, 11));

let ready;
const start = () => ready ??= platform
  .read(relaxed() ? new URL("../dist/relaxed.wasm", import.meta.url) : new URL("../dist/simd.wasm", import.meta.url))
  .then((bytes) => init({ module_or_path: bytes }))
  .catch((error) => { ready = undefined; throw error; });

const pause = () => new Promise((resolve) => setTimeout(resolve));

/** 音声。samples は -1〜1 の Float32Array(モノラル)。 */
export class Speech {
  constructor(samples, sampleRate) {
    this.samples = samples;
    this.sampleRate = sampleRate;
  }

  /** 長さ(秒) */
  get duration() {
    return this.samples.length / this.sampleRate;
  }

  /** 16ビットの WAV ファイルの中身 */
  toWav() {
    const { samples, sampleRate } = this;
    const out = new DataView(new ArrayBuffer(44 + 2 * samples.length));
    const name = (at, text) => [...text].forEach((c, i) => out.setUint8(at + i, c.charCodeAt(0)));
    name(0, "RIFF"); out.setUint32(4, 36 + 2 * samples.length, true); name(8, "WAVEfmt ");
    out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
    out.setUint32(24, sampleRate, true); out.setUint32(28, 2 * sampleRate, true);
    out.setUint16(32, 2, true); out.setUint16(34, 16, true);
    name(36, "data"); out.setUint32(40, 2 * samples.length, true);
    samples.forEach((v, i) => out.setInt16(44 + 2 * i, Math.round(32767 * Math.max(-1, Math.min(1, v))), true));
    return new Uint8Array(out.buffer);
  }
}

export class ChibiTTS {
  /** 同梱の声のモデルの URL。なければ公開元か models から取る。karikari-tts が、自分の声に替えるのに使う */
  static bundledVoice;
  /** 既定の読みのモデル */
  static defaultReader = "chibi";

  #runtime;
  #voice;

  /** load() を使う。 */
  constructor(runtime, voice) {
    this.#runtime = runtime;
    this.#voice = this.#index(voice ?? this.voices[0]);
  }

  static async load({ voice, reader = this.defaultReader, models, voiceModel, words = {} } = {}) {
    if (!Object.hasOwn(FILES, reader)) throw new RangeError(`読みのモデルは "lexibit" か "chibi" です: ${reader}`);
    const at = models === undefined ? undefined : platform.directory(models);
    const place = (url) => at ? new URL(url.split("/").pop(), at) : new URL(url);
    const [weights, first, second, yomiWasm] = await Promise.all([
      voiceModel ?? platform.read(this.bundledVoice ?? place(VOICE)),
      ...FILES[reader].map((url) => platform.read(place(url))),
      reader === "lexibit" ? platform.read(new URL("../dist/lexibit.wasm", import.meta.url)) : undefined,
      start(),
    ]);
    const list = Object.entries(words).map(([written, value]) => word(written, value));
    const written = list.map((w) => w.written);
    if (reader === "chibi") {
      const readings = list.map((w) => w.reading);
      return new this(Runtime.withChibi(weights, first, new TextDecoder().decode(second), written, readings), voice);
    }
    const yomi = await createYomi({ wasm: yomiWasm, dictionary: first, model: second });
    const read = (text) => JSON.stringify(yomi.read(text));
    return new this(Runtime.withLexiBit(weights, read, written, await register(yomi, list)), voice);
  }

  get voices() {
    return this.#runtime.voices();
  }

  get sampleRate() {
    return this.#runtime.sampleRate();
  }

  /** 文章全体を1つの音声にする。 */
  async speak(text, { voice, speed = 1 } = {}) {
    return new Speech(this.#runtime.speak(text, this.#index(voice), checked(speed)), this.sampleRate);
  }

  /** 文章を、届いたところから順に音声にする。text は文字列か、文字列を順に出すもの。 */
  async *stream(text, { voice, speed = 1, markdown = false } = {}) {
    const stream = this.#runtime.stream(this.#index(voice), checked(speed), markdown);
    const made = async function* (sampleRate) {
      for (let samples; (samples = stream.nextAudio()); ) {
        yield new Speech(samples, sampleRate);
        await pause(); // 合成が続いても、画面や通信を止めたままにしない
      }
    };
    try {
      for await (const piece of typeof text === "string" ? [text] : text) {
        stream.push(piece);
        yield* made(this.sampleRate);
      }
      stream.finish();
      yield* made(this.sampleRate);
    } finally {
      stream.free();
    }
  }

  /** モデルのメモリを手放す。このあとは使えない。 */
  free() {
    this.#runtime.free();
  }

  #index(voice) {
    if (voice === undefined) return this.#voice;
    const index = this.voices.indexOf(voice);
    if (index < 0) throw new RangeError(`声は ${this.voices.join("、")} です: ${voice}`);
    return index;
  }
}

// 文はここで切れるので、これを含む語は見つけられない
const BREAKS = /[。．！？!?…、，\p{Cc}]/u;

/** words の1組を確かめて、{ written, reading, accent } にする。 */
function word(written, value) {
  const given = typeof value === "string" ? value : value?.reading;
  const at = `words の「${written}」`;
  if (!written.trim() || BREAKS.test(written)) throw new RangeError(`${at}: 空の語と、句読点や「!」「?」、改行を含む語は登録できません`);
  const reading = `${given ?? ""}`.normalize("NFKC").replace(/[ぁ-ゖ]/g, (c) => String.fromCharCode(c.charCodeAt(0) + 96));
  if (!isReading(reading)) throw new RangeError(`${at}: 読みは、ひらがなかカタカナだけで書いてください: ${given}`);
  const accent = typeof value === "string" ? undefined : value.accent;
  const most = moras(reading);
  if (accent !== undefined && !(Number.isInteger(accent) && accent >= 0 && accent <= most)) {
    throw new RangeError(`${at}: アクセントは 0〜${most} です: ${accent}`);
  }
  return { written: written.replace(/\s+/g, " "), reading, accent };
}

// 割り当てる文字が6,136字、追加辞書が65,536字まで
const MOST = 5000;

// 拍の数。lexibit.mjs の compilePatch と同じ数え方
const moras = (reading) => reading.replace(/[^ァィゥェォャュョヮンッー][ァィゥェォャュョヮ]/gu, "ア").length;

/**
 * 語を LexiBit の追加辞書に入れ、文の中で語の代わりに置く文字を返す。
 * 語をそのまま辞書に入れると、catalog の cat のような途中にも当たる。そこで、日本語の文には出ない文字
 * (西夏文字)を1語に1つ割り当てて辞書に入れ、語を探して置き換えるのはエンジンに任せる。
 * 私用領域の文字は使わない。エンジンが文字と見なさず、「え？平川」のような文を、語の前の「？」で終わると取り違える。
 */
async function register(yomi, list) {
  if (!list.length) return [];
  if (list.length > MOST) throw new RangeError(`words は ${MOST} 語までです: ${list.length} 語`);
  const marks = list.map((_, i) => String.fromCodePoint(0x17000 + i));
  await yomi.patch(yomi.compilePatch(
    list.map(({ reading, accent }, i) => `${marks[i]}\t${reading}\t${accent ?? guess(yomi, reading)}`).join("\n")));
  return marks;
}

/** 読みだけを LexiBit に読ませたときのアクセント。句が分かれたら、最後の句で下がるところ。 */
function guess(yomi, reading) {
  const { phrases } = yomi.read(reading);
  const last = phrases.pop();
  if (!last?.accent) return 0;
  return Math.min(moras(reading), phrases.reduce((sum, phrase) => sum + phrase.moras.length, last.accent));
}

function checked(speed) {
  if (!(speed >= 0.25 && speed <= 4)) throw new RangeError(`速さは 0.25〜4 です: ${speed}`);
  return speed;
}
