// ES module with no external JS dependencies. Each load creates an independent engine.
async function bytes(source) {
  if (source instanceof Uint8Array) return source;
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  const response = await fetch(source);
  if (!response.ok)
    throw new Error("HTTP " + response.status + " loading " + source);
  return new Uint8Array(await response.arrayBuffer());
}

// Small standalone LYX1 overlays: no shared bases, costs, context table or XZ.
// A patch works with either inference model and can be applied by Python too.
export function compilePatch(source) {
  if (typeof source !== "string" || source.length > 65536)
    throw Error("差分辞書は65,536文字以内で入力してください。");
  const kana = (s) =>
    s.replace(/[ぁ-ゖ]/g, (c) => String.fromCharCode(c.charCodeAt(0) + 96));
  const root = { children: new Map() };
  const freq = new Map();
  let count = 1;
  for (const [i, line] of source
    .normalize("NFKC")
    .split(/\r\n?|\n/)
    .entries()) {
    if (!line.trim() || line.startsWith("# ")) continue;
    const fields = line.includes("\t")
      ? line.split("\t")
      : line.trim().split(/ +/);
    const [surface, pronunciation = "", accent = "0", join = "0"] = fields;
    const reading = kana(pronunciation);
    function invalid(reason) {
      throw Error(i + 1 + "行目の" + reason + "を確認してください。");
    }
    if (fields.length < 2 || fields.length > 4) invalid("列数（2〜4列）");
    if (
      !surface.trim() ||
      [...surface].length > 256 ||
      /[\u0000-\u001f\ud800-\udfff]/u.test(surface)
    )
      invalid("見出し");
    if (!/^[ァ-ヺー]{1,1024}$/u.test(reading)) invalid("読み（かな）");
    // Match phonology.moras: only a full, non-special syllable can take a small kana.
    const length = reading.replace(
      /[^ァィゥェォャュョヮンッー][ァィゥェォャュョヮ]/gu,
      "ア",
    ).length;
    if (!/^[0-9]+$/.test(accent) || +accent > length)
      invalid("核位置（0〜" + length + "）");
    if (!/^[0-3]$/.test(join)) invalid("結合クラス（0〜3）");
    let node = root;
    for (const ch of surface) {
      if (!node.children.has(ch)) {
        node.children.set(ch, { children: new Map() });
        freq.set(ch, (freq.get(ch) ?? 0) + 1);
        count++;
      }
      node = node.children.get(ch);
    }
    node.surface = surface;
    node.entries ??= new Map();
    node.entries.set(reading + "/" + +accent + "/" + join, {
      reading,
      k: +accent,
      join: +join,
    });
  }
  if (count === 1) throw Error("見出しと読みを入力してください。");
  function uint(list, n) {
    while (n >= 128) {
      list.push((n & 127) | 128);
      n >>>= 7;
    }
    list.push(n);
  }
  function mark(bits, i) {
    bits[i >> 3] |= 1 << (i & 7);
  }
  const alphabet = [...freq.keys()].sort(
    (a, b) => freq.get(b) - freq.get(a) || a.codePointAt(0) - b.codePointAt(0),
  );
  const codes = new Map(),
    symbols = [],
    labels = [],
    heads = [],
    extra = [],
    exceptions = [];
  for (const ch of alphabet) {
    codes.set(ch, codes.size);
    uint(symbols, ch.codePointAt(0));
  }
  const louds = new Uint8Array(Math.ceil((2 * count - 1) / 8));
  const terminals = new Uint8Array(Math.ceil(count / 8));
  const queue = [root];
  let bit = 0;
  for (const [i, node] of queue.entries()) {
    let previous = -1;
    for (const ch of [...node.children.keys()].sort(
      (a, b) => codes.get(a) - codes.get(b),
    )) {
      mark(louds, bit++);
      uint(labels, codes.get(ch) - previous - 1);
      previous = codes.get(ch);
      queue.push(node.children.get(ch));
    }
    bit++;
    if (!node.entries) continue;
    mark(terminals, i);
    let remaining = node.entries.size;
    let literal = "",
      last = "";
    for (const ch of node.surface) {
      if (ch !== "々" || !last) last = ch;
      if (last !== "・") literal += kana(last);
    }
    for (const { reading, k, join } of node.entries.values()) {
      const mode = literal === reading ? 0 : 3;
      heads.push(
        Math.min(k, 7) | (join << 3) | (--remaining ? 32 : 0) | (mode << 6),
      );
      if (k >= 7) uint(extra, k - 7);
      if (mode === 3) {
        for (const ch of reading) exceptions.push(ch.charCodeAt(0) - 0x30a0);
        exceptions[exceptions.length - 1] |= 128;
      }
    }
  }
  const columns = [symbols, louds, terminals, labels, heads, extra, exceptions];
  const data = new Uint8Array(
    columns.reduce((size, column) => size + column.length, 36),
  );
  const view = new DataView(data.buffer);
  data.set([76, 89, 88, 49, 2, 0, 16, 0]); // LYX1, patch flag, header length
  view.setUint32(8, data.length - 16, true);
  view.setUint32(16, count, true);
  view.setUint32(20, heads.length, true);
  view.setUint32(24, alphabet.length, true);
  let offset = 36;
  for (const column of columns) {
    data.set(column, offset);
    offset += column.length;
  }
  let crc = -1;
  for (const chunk of [data.subarray(0, 12), data.subarray(16)]) {
    for (const byte of chunk) {
      crc ^= byte;
      for (let i = 0; i < 8; i++)
        crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
  }
  view.setUint32(12, ~crc, true);
  return data;
}

// The primary module needs SIMD128 only. An optional Wasm custom section
// encodes the second build as reads from the primary module plus literals.
async function instantiateYomi(data, relaxed) {
  const base = await WebAssembly.compile(data);
  const sections = relaxed ? WebAssembly.Module.customSections(base, "lexibit.relaxed") : [];
  if (sections.length === 1) {
    const delta = new DataView(sections[0]);
    const size = delta.getUint32(0, true);
    if (size > 2 * data.length) throw Error("Invalid Wasm size");
    const code = new Uint8Array(size);
    let at = 0;
    for (let p = 4; p < delta.byteLength; ) {
      const tag = delta.getUint16(p, true);
      p += 2;
      const n = tag & 32767;
      if (!n) throw Error("Invalid Wasm block");
      const src = tag & 32768
        ? new Uint8Array(delta.buffer, p, n)
        : new Uint8Array(data.buffer, data.byteOffset + delta.getUint32(p, true), n);
      if (!(tag & 32768) && src.byteOffset + n > data.byteOffset + data.byteLength)
        throw Error("Invalid Wasm offset");
      code.set(src, at);
      at += n;
      p += tag & 32768 ? n : 4;
    }
    if (at !== size) throw Error("Incomplete Wasm module");
    if (WebAssembly.validate(code)) {
      const { instance } = await WebAssembly.instantiate(code);
      return { instance, simd: "relaxed" };
    }
  }
  return { instance: await WebAssembly.instantiate(base), simd: "simd128" };
}

export async function createYomi({
  wasm = new URL("./lexibit.wasm", import.meta.url),
  dictionary = new URL("./dictionary.lyx", import.meta.url),
  model = new URL("./model.lbq", import.meta.url),
  relaxed = true,
} = {}) {
  const [{ instance, simd }, lex, weights] = await Promise.all([
    bytes(wasm).then((data) => instantiateYomi(data, relaxed)),
    bytes(dictionary),
    bytes(model),
  ]);
  const api = instance.exports;
  const utf8 = new TextDecoder("utf-8", { fatal: true });
  const encoder = new TextEncoder();
  function reserve(count) {
    const address = api.reserve(count);
    // The call may have grown memory, invalidating earlier views.
    return new Uint8Array(api.memory.buffer, address, count);
  }
  function output() {
    return utf8.decode(
      new Uint8Array(api.memory.buffer, api.result_ptr(), api.result_len()),
    );
  }
  function check(status) {
    if (status !== 0) throw new Error(output());
  }
  const body = reserve(lex.byteLength + weights.byteLength);
  body.set(lex);
  body.set(weights, lex.byteLength);
  check(api.load(lex.byteLength));
  return Object.freeze({
    simd,
    compilePatch,
    read(text) {
      if (typeof text !== "string") throw new TypeError("expected a string");
      const data = encoder.encode(text.normalize("NFKC"));
      reserve(data.byteLength).set(data);
      check(api.read());
      return JSON.parse(output());
    },
    async patch(source) {
      const data = await bytes(source);
      reserve(data.byteLength).set(data);
      check(api.patch());
    },
    clearPatches() {
      check(api.clear_patches());
    },
    get memoryBytes() {
      return api.memory.buffer.byteLength;
    },
  });
}
