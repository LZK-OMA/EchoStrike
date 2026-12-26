// Run from the repository root with Node, playwright-core and Google Chrome.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const { spawn, execFileSync } = require("node:child_process");
const { once } = require("node:events");
const { chromium } = require("playwright-core");

const python = process.env.PYTHON || "python";
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "echostrike-browser-"));
const folder = path.join(tmp, "fixture");
function fixture() {
  execFileSync(python, ["-m", "examples.replay.build_sample", folder, "--with-audio"]);
  const matchFile = path.join(folder, "match.json");
  const match = JSON.parse(fs.readFileSync(matchFile));
  match.sync.verified = true; // Synthetic synchronized timeline only.
  match.rounds.push({ round: 2, start_ms: 20000, end_ms: 36000 });
  fs.writeFileSync(matchFile, JSON.stringify(match));
  const file = path.join(folder, "utterances.jsonl");
  const [first, second] = fs.readFileSync(file, "utf8").trim().split("\n").map(JSON.parse);
  const overlap = { ...first, speaker: "p02", id: "overlap", start_ms: 6100, end_ms: 7100 };
  const missing = { ...second, id: "missing", audio: null, start_ms: 12000, onset_ms: null, end_ms: 13000 };
  fs.writeFileSync(file, [first, overlap, second, missing].map(r => JSON.stringify(r)).join("\n"));
}

async function check(page, url) {
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.addInitScript(() => {
    window.clips = [];
    window.Audio = class extends Audio {
      constructor() {
        super();
        window.clips.push(this);
      }
    };
  });
  await page.goto(url);
  await page.waitForSelector("#play:enabled");
  const seek = ms => page.locator("#seek").evaluate((s, m) => {
    s.value = m;
    s.dispatchEvent(new Event("input"));
  }, ms);
  const silent = () => page.evaluate(() => clips.every(c => c.paused));
  await page.selectOption("#speed", "0.5");
  await page.locator(".caption").first().click();
  assert.ok(await page.evaluate(() => +document.querySelector("#seek").value >= 4200 &&
    +document.querySelector("#seek").value < 5000));
  assert.ok(await silent());
  await page.selectOption("#speed", "2");
  await page.waitForFunction(() => document.querySelector(".caption.active") &&
    clips.some(c => !c.paused && c.playbackRate === 2 && c.currentTime > 0));
  await page.selectOption("#speed", "0.5");
  // At 2x the overlap lasts only 450 ms. Re-enter it after selectOption,
  // then check both media clocks in the same frame, including after a seek.
  const waitForOverlap = minTime => page.waitForFunction(min => {
    const playing = clips.filter(c => !c.paused);
    return document.querySelectorAll(".caption.active").length === 2 &&
      playing.length === 2 && playing.every(c =>
        !c.seeking && c.playbackRate === 0.5 && c.currentTime >= min);
  }, minTime);
  await seek(6150);
  await waitForOverlap(0.25);
  await seek(6510);
  await waitForOverlap(0.4);
  await page.click("#play");
  assert.ok(await silent());
  await seek(8400);
  await page.click("#play");
  await page.waitForFunction(() => clips.some(c => !c.paused && c.currentTime > 0.1));
  await page.click("#mute");
  assert.ok(await silent());
  await page.click("#mute");
  await page.waitForFunction(() => clips.some(c => !c.paused));
  await page.click("#next");
  await page.waitForSelector("#play:enabled");
  assert.ok(await silent());
  assert.equal(await page.locator(".caption").count(), 0);
  assert.equal(await page.textContent("#verification"), "");
  await page.click("#prev");
  await page.waitForSelector(".caption");
  await page.locator(".caption").last().click();
  assert.match(await page.locator(".caption").last().textContent(), /无法试听/);
  assert.match(await page.textContent("#verification"), /开口时间未知/);
  await page.click("#play");
  await seek(6200);
  assert.match(await page.textContent("#verification"), /位置不匹配/);
  for (const [width, height] of [[1366, 768], [390, 844]]) {
    await page.setViewportSize({width, height});
    const layout = await page.evaluate(() => {
      const box = selector => document.querySelector(selector).getBoundingClientRect();
      return document.body.scrollWidth <= innerWidth &&
        box("#verification").bottom <= box(".transport").top &&
        box("#verification").bottom <= box(".caption-panel").bottom &&
        (innerWidth < 800 || box("#play").bottom <= innerHeight);
    });
    if (process.env.SCREENSHOTS) await page.screenshot({
      path: path.join(process.env.SCREENSHOTS, width + ".png"), fullPage: true,
    });
    assert.ok(layout, "Layout at " + width);
  }
  assert.deepEqual(errors, []);
}

async function main() {
  fixture();
  const server = spawn(python, ["-m", "src.replay", folder, "--port", "0"], {
    env: { ...process.env, PYTHONUTF8: "1" }, stdio: ["ignore", "pipe", "inherit"],
  });
  let browser;
  try {
    const [line] = await once(server.stdout, "data", { signal: AbortSignal.timeout(10000) });
    const url = line.toString().match(/http:\/\/127\.0\.0\.1:\d+\//)[0];
    browser = await chromium.launch({ channel: "chrome" });
    const page = await browser.newPage({viewport:{width:1366, height:768}});
    page.setDefaultTimeout(6000);
    await check(page, url);
    console.log("Replay browser checks passed");
  } finally {
    await browser?.close();
    server.kill();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
}).finally(() => fs.rmSync(tmp, { recursive: true, force: true }));
