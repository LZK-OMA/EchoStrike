// 只截取虚构样例。强制使用无图模式，不接收比赛目录，也不复制本机底图。
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { chromium } = require("playwright-core");

const root = path.resolve(__dirname, "../..");
const prepare = String.raw`
import json, sys, tempfile, threading, wave
from pathlib import Path
from examples.replay.build_sample import build
from src.multiasr import review
from src.replay.verification import calibrate_sync

with tempfile.TemporaryDirectory(dir="outputs") as t:
    folder = Path(t)/"sample"
    build(folder, with_audio=True)
    # 两个合成音的文件起点、实测起音与预设时刻仅用于演示核对。
    anchors = []
    for line in (folder/"utterances.jsonl").read_text("utf8").splitlines():
        clip = json.loads(line)
        start = clip["start_ms"]
        with wave.open(str(folder/clip["audio"])) as stream:
            samples = memoryview(stream.readframes(stream.getnframes())).cast("h")
            tone = next(i for i, v in enumerate(samples) if v)*1000//stream.getframerate()
        anchors.extend([dict(audio_ms=start, replay_ms=start),
                        dict(audio_ms=start+tone, replay_ms=clip["onset_ms"])])
    file = folder/"match.json"
    match = json.loads(file.read_text("utf8"))
    match["sync"] = calibrate_sync(anchors)
    assert match["sync"]["verified"] and match["sync"]["errors_ms"] == [0]*4
    file.write_text(json.dumps(match), "utf8")
    review.OVERVIEW = folder/"no-background"
    handler = review.handler(review.ReviewReplay(folder))
    with review.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        sys.stdin.read()
        server.shutdown()
        thread.join()
`;

async function main() {
  fs.mkdirSync(path.join(root, "outputs"), { recursive: true });
  const server = spawn(process.env.PYTHON || "python", ["-B", "-S", "-c", prepare], {
    cwd: root, stdio: ["pipe", "pipe", "inherit"], windowsHide: true,
    env: { ...process.env, PYTHONUTF8: "1", PYTHONPATH: "" },
  });
  let browser;
  try {
    const [line] = await once(server.stdout, "data", { signal: AbortSignal.timeout(15000) });
    const url = line.toString().match(/http:\/\/127\.0\.0\.1:\d+\//)[0];
    browser = await chromium.launch({ channel: "chrome", args: ["--mute-audio"] });
    const page = await browser.newPage({ viewport: { width: 1200, height: 855 }, deviceScaleFactor: 1.5 });
    await page.goto(url);
    await page.waitForSelector("#play:enabled", { timeout: 8000 });
    assert.equal(await page.textContent("#match"), "sample01");
    assert.equal(await page.getAttribute("#radar > img", "src"), null);
    assert.match(await page.textContent("#region-base text"), /区域示意/);
    await page.locator("#seek").evaluate(input => {
      input.value = 6200;
      input.dispatchEvent(new Event("input"));
    });
    await page.evaluate(() => document.fonts.ready);
    assert.equal(await page.locator("#dots > g").count(), 10);
    assert.equal(await page.textContent(".caption.active .text"), "A大两名");
    const result = await page.textContent("#verification");
    assert.match(result, /A大.*报 2 人，人数不一致/);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
      document.querySelector(".transport").getBoundingClientRect().bottom <= innerHeight));
    const file = path.join(root, "report", "figures", "replay-zh.png");
    await page.screenshot({ path: file });
    console.log(result, file);
  } finally {
    await browser?.close();
    server.stdin.end();
    if (server.exitCode === null) await once(server, "exit", { signal: AbortSignal.timeout(8000) });
    assert.equal(server.exitCode, 0);
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
