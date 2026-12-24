// 試し用のページを本物のブラウザで開き、音声ができるかを確かめる。playwright とビルド済みの dist/、models/ が要る
//   node scripts/browser-test.mjs chromium firefox webkit
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { extname } from "node:path";

const { default: playwright } = await import(createRequire(import.meta.url).resolve("playwright"));
const [page = "web/example/", module = "web/js/browser.js", name = "ChibiTTS", models = "models/"] =
  (process.env.PAGE ?? "").split(" ").filter(Boolean);
const root = new URL(process.env.ROOT ?? "../../", import.meta.url);
const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm" };
const server = createServer(async (request, response) => {
  const { pathname } = new URL(request.url, "http://localhost");
  try {
    const file = await readFile(new URL(`.${pathname.replace(/\/$/, "/index.html")}`, root));
    response.writeHead(200, { "content-type": types[extname(pathname) || ".html"] ?? "application/octet-stream" }).end(file);
  } catch {
    response.writeHead(404).end();
  }
}).listen(0);
await new Promise((resolve) => server.once("listening", resolve));
const at = `http://localhost:${server.address().port}/`;

let failed = false;
for (const kind of process.argv.slice(2)) {
  const browser = await playwright[kind].launch();
  try {
    const tab = await browser.newPage();
    const errors = [];
    tab.on("pageerror", (error) => errors.push(error));
    await tab.goto(`${at}${page}?models=/${models}`);
    await tab.waitForFunction(() => document.getElementById("status").textContent === "準備ができました。", null, { timeout: 60_000 });
    for (const reader of ["chibi", "lexibit"]) {
      const { duration, loudest, speed } = await tab.evaluate(async ([module, name, models, reader]) => {
        const tts = await (await import(module))[name].load({ reader, models });
        const text = "今日は朝から晴れているので、散歩に行きます。帰りにパンを買いました。";
        await tts.speak(text);
        const start = performance.now();
        const speech = await tts.speak(text);
        const speed = speech.duration * 1e3 / (performance.now() - start);
        return { duration: speech.duration, loudest: speech.samples.reduce((m, v) => Math.max(m, Math.abs(v)), 0), speed };
      }, [`/${module}`, name, `/${models}`, reader]);
      if (!(duration > 4 && duration < 8 && loudest > 0.1 && loudest <= 1)) throw new Error(`${duration}秒、最大 ${loudest}`);
      console.log(`${kind} ${browser.version()}、${reader}: ${duration.toFixed(1)}秒の音声、${speed.toFixed(0)}倍速`);
    }
    if (errors.length) throw errors[0];
  } catch (error) {
    failed = true;
    console.error(`${kind}: ${error.stack}`);
  }
  await browser.close();
}
server.close();
process.exitCode = failed ? 1 : 0;
