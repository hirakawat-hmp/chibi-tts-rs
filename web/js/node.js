import { readFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";
import { setPlatform } from "./tts.js";

setPlatform({
  directory: (path) => {
    const url = /^(https?|file):/.test(path) ? `${path}` : pathToFileURL(path).href;
    return new URL(url.replace(/\/?$/, "/"));
  },
  // Node.js の fetch は file: を読めない
  read: async (url) => {
    if (url.protocol === "file:") return new Uint8Array(await readFile(url));
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    return new Uint8Array(await response.arrayBuffer());
  },
});

export { ChibiTTS, Speech } from "./tts.js";
