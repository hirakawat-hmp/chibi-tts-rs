// node example/node.mjs "今日は雨が降っています。" 出力.wav
import { writeFile } from "node:fs/promises";
import { ChibiTTS } from "chibi-tts-web";

const [text = "今日は雨が降っています。", file = "speech.wav"] = process.argv.slice(2);
const tts = await ChibiTTS.load({ voice: "mio" });
const speech = await tts.speak(text);
await writeFile(file, speech.toWav());
console.log(`${file}: ${speech.duration.toFixed(1)}秒`);
