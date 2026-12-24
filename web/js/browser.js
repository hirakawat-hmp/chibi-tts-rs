import { setPlatform } from "./tts.js";

setPlatform({
  directory: (path) => new URL(`${path}`.replace(/\/?$/, "/"), globalThis.location?.href),
  read: async (url) => {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    return new Uint8Array(await response.arrayBuffer());
  },
});

export { ChibiTTS, Speech } from "./tts.js";
