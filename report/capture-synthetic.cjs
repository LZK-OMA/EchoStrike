// From the project root: node report/capture-synthetic.cjs
// Requires playwright-core, Chrome and Python with the project's correction dependencies.
// Only the fictional build_sample round is served. The synchronized tones and the
// staged homophone below demonstrate viewer behavior, not measured ASR performance.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { execFileSync, spawn } = require("node:child_process");
const { once } = require("node:events");

const root = path.resolve(__dirname, "..");
const outputs = path.join(root, "outputs");
fs.mkdirSync(outputs, { recursive: true });
const work = fs.mkdtempSync(path.join(outputs, "capture-synthetic-"));
const fixture = path.join(work, "fixture");
const file = path.join(__dirname, "figures", "replay-synthetic.png");
const python = process.env.PYTHON || "python";
Object.assign(process.env, {
  TEMP: work, TMP: work, TMPDIR: work, PYTHONUTF8: "1", PYTHONDONTWRITEBYTECODE: "1",
});

const prepare = String.raw`
import json, sys, wave
from pathlib import Path
from examples.replay.build_sample import build
from src.correction import Corrector
from src.replay.verification import calibrate_sync

root = Path(sys.argv[1])
build(root, with_audio=True)
labels = root / "utterances.jsonl"
rows = [json.loads(line) for line in labels.read_text("utf8").splitlines()]
# Simulate a recognizer's spelling. The actual corrector and parser must yield
# exactly the original sample's caption and structured call.
rows[0]["raw_text"] = "诶大两名"
engine = Corrector()
corrected, _ = engine.correct(rows[0]["raw_text"])
assert corrected == rows[0]["text"] and engine.parser.parse(corrected) == rows[0]["calls"]
labels.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf8")

# Synthetic audio starts and measured tone onsets share the sample's clock by
# construction. Only this disposable fixture gets sync.verified = true.
anchors = []
for r in rows:
    start = r["start_ms"]
    with wave.open(str(root / r["audio"])) as wav:
        samples = memoryview(wav.readframes(wav.getnframes())).cast("h")
        onset = next(i for i, sample in enumerate(samples) if sample) * 1000 // wav.getframerate()
    anchors.extend([dict(audio_ms=start, replay_ms=start),
                    dict(audio_ms=start+onset, replay_ms=r["onset_ms"])])
match_path = root / "match.json"
match = json.loads(match_path.read_text("utf8"))
match["sync"] = calibrate_sync(anchors)
assert match["sync"]["verified"] and match["sync"]["errors_ms"] == [0]*4
match_path.write_text(json.dumps(match), "utf8")
`;

async function capture() {
  const { chromium } = require("playwright-core");
  execFileSync(python, ["-B", "-c", prepare, fixture], { cwd: root });
  const server = spawn(python, ["-B", "-m", "src.replay", fixture, "--port", "0"], {
    cwd: root, stdio: ["ignore", "pipe", "inherit"], windowsHide: true,
  });
  let browser;
  try {
    const [line] = await once(server.stdout, "data", { signal: AbortSignal.timeout(15000) });
    const url = line.toString().match(/http:\/\/127\.0\.0\.1:\d+\//)[0];
    browser = await chromium.launch({ channel: "chrome", args: ["--mute-audio"] });
    const page = await browser.newPage({
      viewport: { width: 1248, height: 950 }, deviceScaleFactor: 2,
    });
    await page.goto(url);
    await page.waitForSelector("#play:enabled");
    await page.locator("#seek").evaluate(input => {
      input.value = 6200;
      input.dispatchEvent(new Event("input"));
    });
    await page.evaluate(() => Promise.all([document.fonts.ready, document.querySelector("#radar img").decode()]));
    assert.equal(await page.textContent("#match"), "sample01");
    assert.equal(await page.textContent(".caption.active .raw"), "诶大两名");
    assert.equal(await page.textContent(".caption.active .text"), "A大两名");
    assert.equal(await page.locator("#dots > g").count(), 10);
    const verification = await page.textContent("#verification");
    assert.match(verification, /A大.*报 2 人，人数(不)?一致/);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
      document.querySelector(".transport").getBoundingClientRect().bottom <= innerHeight));
    fs.mkdirSync(path.dirname(file), { recursive: true });
    await page.screenshot({ path: file });
    console.log(verification, file);
  } finally {
    await browser?.close();
    server.kill();
  }
}

capture().catch(error => {
  console.error(error);
  process.exitCode = 1;
}).finally(() => {
  if (path.dirname(work) === outputs && path.basename(work).startsWith("capture-synthetic-"))
    fs.rmSync(work, { recursive: true, force: true, maxRetries: 3 });
});
