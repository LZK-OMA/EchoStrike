// Run from the repository root with Node, playwright-core and Google Chrome.
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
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
  match.rounds.push({ round: 2, start_ms: 20000, end_ms: 36000,
    track_status: {missing: 1, no_activity: 2, no_coverage: 1} });
  fs.writeFileSync(matchFile, JSON.stringify(match));
  const file = path.join(folder, "utterances.jsonl");
  const [first, second] = fs.readFileSync(file, "utf8").trim().split("\n").map(JSON.parse);
  const overlap = { ...first, speaker: "p02", id: "overlap", start_ms: 6100, end_ms: 7100 };
  const preRoll = { ...second, speaker: "p03", id: "preroll", start_ms: 8000, onset_ms: 8200, end_ms: 9000 };
  const missing = { ...second, id: "missing", audio: null, start_ms: 12000, onset_ms: null, end_ms: 13000,
    raw_text: "", raw_status: "unavailable", selected: "tiny-contrast", reason: "site-repeat" };
  fs.writeFileSync(file, [first, overlap, preRoll, second, missing].map(r => JSON.stringify(r)).join("\n"));
}

async function checkFresh(page, seek, silent, run, match, rows, frames) {
  const [round] = match.rounds;
  assert.deepEqual([match.match, round.round, rows.length, rows.flatMap(r => r.calls).length, frames.length],
    [run.match, run.round, run.clips, run.calls, run.frames]);
  assert.ok(frames.length);
  await page.click("#start");
  await page.click("#after");
  assert.equal(await page.textContent("#tick"), "TICK " + (frames.find(f => f.time > round.start_ms) || frames.at(-1)).tick);
  await page.click("#before");
  assert.equal(await page.textContent("#tick"), "TICK " + frames[0].tick);
  await page.click("#zones");
  assert.ok(await page.isVisible("#areas"));
  if (process.env.REVIEW_MAP) {
    const overview = await page.locator("#radar > img").evaluate(img =>
      [img.getAttribute("src"), img.naturalWidth, img.naturalHeight]);
    if (match.regions.every(r => r.overview === "regions-only")) {
      assert.deepEqual(overview, [null, 0, 0]);
      assert.equal(await page.locator("#region-base polygon").count(), match.regions.length);
      assert.match(await page.locator("#region-base text").textContent(), /区域示意/);
      assert.equal(await page.locator("#region-base text").evaluate(t => getComputedStyle(t).stroke), "none");
    } else {
      assert.deepEqual(overview, ["/dust2-overview.png", 1024, 1024]);
    }
    assert.equal(await page.getAttribute("#drawing", "viewBox"), "0 0 900 900");
    for (const [id, player] of Object.entries(frames[0].players)) {
      const [x, y] = player.xyz;
      const projected = [(x + 2476) * 900 / 4505.6, (3239 - y) * 900 / 4505.6];
      const drawn = await page.locator('#dots [data-player="' + id + '"]').evaluate(node => {
        const matrix = node.transform.baseVal.consolidate().matrix;
        return [matrix.e, matrix.f];
      });
      assert.ok((player.linear_pos || player.pos).every((value, i) => Math.abs(value - projected[i]) < 0.001));
      assert.ok(drawn.every((value, i) => Math.abs(value - player.pos[i]) < 0.001));
    }
    assert.equal(await page.locator("#areas polygon").count(), match.regions.length);
    assert.equal(await page.locator("#areas .measured[data-location=blue_car]").count(), 1);
    assert.equal(await page.locator("#areas .measured[data-location=big_box] text").textContent(), "B点大箱");
    assert.equal(await page.locator("#areas [data-location=short_b]").count(), 0);
    assert.deepEqual(await page.locator("#areas [data-location=barrels]").evaluateAll(
      groups => groups.map(g => g.dataset.qualified)), ["中路油桶", "B包点油桶"]);
    const smokeFrame = frames.find(f => f.smokes?.length);
    if (smokeFrame) {
      await seek(smokeFrame.time - round.start_ms);
      const centers = await page.locator("#smokes circle").evaluateAll(nodes =>
        nodes.map(n => [+n.getAttribute("cx"), +n.getAttribute("cy")]));
      assert.deepEqual(centers, smokeFrame.smokes.map(s => s.pos));
      await seek(0);
      assert.equal(await page.locator("#smokes circle").count(), frames[0].smokes.length);
    }
    if (process.env.MAP_SNAPSHOT) await page.locator("#radar").screenshot({path:process.env.MAP_SNAPSHOT});
  }
  await page.click("#trails");
  assert.equal(await page.locator("#paths polyline").count(), 0);
  await page.click("#trails");
  if (await page.isVisible("#freeze")) {
    await page.click("#freeze");
    assert.equal(await page.textContent("#tick"), "TICK " + round.freeze_end_tick);
  }
  const player = page.locator(".person:not(.missing)").first();
  if (await player.isVisible()) {
    await player.click();
    assert.match(await page.textContent("#inspect"), /XYZ/);
    await player.click();
  }
  for (const row of rows) {
    const response = await page.request.get("/audio/" + row.audio.split("/").map(encodeURIComponent).join("/"));
    assert.equal(response.status(), 200);
    assert.equal(createHash("sha256").update(await response.body()).digest("hex"), row.sha256);
    assert.equal(row.verification.length, row.calls.length);
  }
  if (!rows.length) {
    assert.ok(await page.isDisabled("#mute"));
    assert.ok(await page.isHidden("#next-call"));
    return;
  }
  const callsInOrder = rows.flatMap((r, i) =>
    r.verification.length || r.movement || r.place_hints?.length || r.smoke_hint ? [i] : []);
  for (const i of callsInOrder) {
    const call = rows[i];
    const other = rows.find(r => !r.verification.length && !r.movement && !r.place_hints?.length && !r.smoke_hint &&
      Math.max(r.start_ms, call.start_ms) < Math.min(r.end_ms, call.end_ms));
    if (!other) continue;
    await seek(Math.max(other.start_ms, call.start_ms) - round.start_ms);
    const current = await page.locator(".caption").evaluateAll(buttons =>
      buttons.findIndex(b => b.getAttribute("aria-current") === "true"));
    assert.ok(callsInOrder.includes(current), "An overlapping voice hid the report");
  }
  assert.equal(await page.isVisible("#next-call"), callsInOrder.length !== 0);
  // 当前报点在默认视图也要可见。只切换其他区域，不能打断选中的字幕。
  const marked = rows.findIndex(r => r.verification.some(c => c.current_count != null && !c.scope));
  if (marked >= 0 && process.env.REVIEW_MAP) {
    await page.locator(".caption").nth(marked).evaluate(b => {
      b.click();
      document.querySelector("#play").click();
    });
    if (await page.locator("#areas .reported").count()) {
      const toggle = page.locator("#zones");
      const before = await toggle.getAttribute("aria-pressed");
      if (before === "true") await toggle.click();
      assert.ok(await page.locator("#areas .reported polygon").first().isVisible());
      assert.equal(await page.locator("#areas g:not(.reported):not(.suggested):visible").count(), 0);
      await toggle.click();
      assert.ok(await page.locator("#areas g:not(.reported):visible").count() > 0);
      if (before === "false") await toggle.click();
    }
  }
  if (callsInOrder.length) {
    const order = await page.evaluate(n => {
      const buttons = [...document.querySelectorAll(".caption")];
      buttons[n].click();
      const visits = [];
      for (let i = 0; i < buttons.length; i++) {
        document.querySelector("#next-call").click();
        const j = buttons.findIndex(b => b.getAttribute("aria-current") === "true");
        visits.push(j);
        if (j === n) break;
      }
      document.querySelector("#play").click();
      return visits;
    }, callsInOrder.at(-1));
    assert.deepEqual(order, callsInOrder);
  }
  // Another speaker may still be talking during a clicked caption's pre-roll.
  for (const [i, item] of rows.entries()) {
    const [pos, text] = await page.locator(".caption").nth(i).evaluate(button => {
      button.click();
      const snapshot = [+document.querySelector("#seek").value, document.querySelector("#verification").textContent];
      document.querySelector("#play").click();
      return snapshot;
    });
    assert.equal(pos, Math.max(0, (item.onset_ms == null ? item.start_ms : item.onset_ms-2000) - round.start_ms));
    if (item.refinement) assert.equal(await page.locator(".caption").nth(i).locator(".revision").count(), 1);
    assert.equal(await page.isVisible("#listen-pair"), !!(item.count_link || item.acoustic?.peer_id || item.dialogue));
    if (item.comparison) {
      const title = await page.locator(".caption").nth(i).locator(".revision").getAttribute("title");
      assert.ok(title.includes(item.comparison.basis));
      if (Number.isFinite(item.comparison.margin)) {
        assert.ok(title.includes(item.comparison.margin.toFixed(2)) && title.includes(item.comparison.contrast.toFixed(2)));
        assert.ok(title.includes("分差不代表正确率"));
      }
    }
    if (item.dialogue) {
      const title = await page.locator(".caption").nth(i).locator(".revision").getAttribute("title");
      assert.ok(title.includes(rows.find(r => r.id === item.dialogue.peer_id).text));
      assert.ok(text.includes(item.dialogue.gap_ms + " ms"));
      if (item.dialogue.question_id) assert.equal(await page.textContent("#listen-pair"), "连听问答");
    }
    if (item.acoustic) {
      const title = await page.locator(".caption").nth(i).locator(".revision").getAttribute("title");
      assert.ok(title.includes(item.acoustic.basis) && title.includes(item.acoustic.candidate));
      assert.ok(title.includes(item.acoustic.gap.toFixed(2)) && title.includes(item.acoustic.control.toFixed(2)));
    }
    if (item.refinement === "acoustic-context") {
      assert.ok(item.acoustic.peer_id && text.includes(item.acoustic.gap_ms + " ms"));
      assert.match(text, /同人连报/);
    }
    if (item.refinement === "footsteps") {
      assert.match(text, /脚步提醒.*人数未知/);
      assert.equal(item.calls[0].count, null);
    }
    if (item.refinement === "pit-entry") {
      assert.equal(item.calls.length, 1);
      assert.equal(item.calls[0].location, "pit");
      if (item.calls[0].count == null) assert.match(text, /大坑.*人数未知/);
      else assert.ok(text.includes("报 " + item.calls[0].count + " 人"));
    }
    if (item.refinement === "sniper-pair") {
      assert.equal(item.calls.length, 2);
      assert.equal(item.calls[0].location, item.sniper_location);
      assert.notEqual(item.calls[0].location, item.calls[1].location);
      assert.ok(item.calls.every(c => c.count === null));
      if (item.verification.every(c => c.current_count != null))
        assert.match(text, /有狙，至少 1 人.*人数未知/);
    }
    if (["b1", "b2"].includes(item.sniper_location) && item.refinement !== "sniper-pair") {
      const shooter = item.calls.find(c => c.location === item.sniper_location);
      assert.ok(shooter);
      if (item.refinement === "sniper-position")
        assert.deepEqual(item.calls, [{location: item.sniper_location, count: null}]);
      const line = await page.locator(".caption").nth(i).locator(".text").textContent();
      assert.ok(line.toUpperCase().includes(item.sniper_location.toUpperCase()));
      assert.match(text, shooter.count == null ? /有狙，至少 1 人/ : /报 \d+ 人，有狙/);
    }
    if (item.refinement === "place-alias") {
      const line = await page.locator(".caption").nth(i).locator(".text").textContent();
      if (item.calls.some(c => c.location === "l_corner")) assert.match(line, /L\s*位/i);
      if (item.calls.some(c => c.location === "barrels")) assert.match(line, /油箱/);
    }
    if (item.count_link) {
      const link = item.count_link;
      assert.ok(text.includes(link.gap_ms + " ms") && text.includes(link.count + " 人"));
      assert.match(text, link.status === "linked" ? /同人连报/ : /关联待确认/);
    }
    assert.equal(await page.locator("#movement line").count(), item.movement ? 1 : 0);
    const hints = item.place_hints || [];
    const outlines = await page.locator("#smoke-hint polygon").evaluateAll(nodes =>
      nodes.map(n => [n.getAttribute("points"), n.getAttribute("stroke-dasharray")]));
    assert.deepEqual(outlines, hints.filter(h => h.outline).map(h => [
      h.outline.map(p => p.join(",")).join(" "), h.inferred ? "5 4" : "none"]));
    assert.deepEqual(await page.locator("#smoke-hint text").allTextContents(),
      hints.filter(h => h.location === "yellow_car").map(h => h.inferred ? "黄车 · 推测" : "黄车"));
    for (const hint of hints) {
      assert.ok(text.includes(hint.name || hint.source));
      assert.match(text, /未核对人数/);
      if (hint.inferred && hint.pos) assert.match(text, /位置推测/);
      if (hint.basis === "last_alive") assert.match(text, /秒前最后存活位置/);
      if (!hint.pos) assert.match(text, /无可靠说话人位置|两处距离相近/);
    }
    if (item.movement) {
      if (process.env.REVIEW_MAP) assert.equal(await page.locator("#movement .turn").count(), 1);
      assert.match(text, /防守方从中门往 B 走.*沙地.*不核对定点人数/);
        if (item.movement.inferred) {
          assert.equal(item.refinement, "crossing-review");
          assert.match(text, /按报点习惯推测/);
          if (item.movement.count) {
            assert.match(item.text, /B过了|过B/);
          } else {
            assert.match(item.before_text, /你/);
            assert.equal(item.text, item.before_text.replaceAll("你", "B"));
          }
          assert.ok(item.raw_text);
        } else if (item.refinement === "crossing-review") {
          assert.match(text, /待听辨/);
        }
      if (item.movement.count) assert.ok(text.includes(item.movement.count + " 人 · 防守方"));
      if (item.calls.length) assert.match(text, /另报/);
      assert.deepEqual(await page.locator("#movement polygon").evaluateAll(
        nodes => nodes.map(n => n.dataset.possible)), ["sand", "site_b"]);
      if (!item.calls.length) assert.equal(await page.locator("#areas .reported").count(), 0);
    }
    else if (item.smoke_hint) {
      assert.match(text, /烟.*不核对人数/);
      assert.equal(await page.locator("#smoke-hint circle").count(), item.smoke_hint.pos ? 1 : 0);
    }
    else if (item.side_reports?.length) {
      if (!item.caller_side) assert.match(text, /阵营未知/);
      else {
        assert.ok(text.includes(item.caller_side));
        if (item.side_reports.some(r => r.kind === "site"))
          assert.match(text, item.caller_side === "CT" ? /敌方转点/ : /己方行动/);
        if (item.side_reports.some(r => r.kind === "flash"))
          assert.match(text, item.caller_side === "CT" ? /外侧有人丢闪/ : /己方道具/);
      }
    }
    else if (item.damage_hint) assert.match(text, /我方用狙打残一人/);
    else if (item.enemy_down) {
      assert.ok(text.includes("语音称对方阵亡 " + item.enemy_down.count + " 人"));
      if (!item.calls.length) assert.match(text, /其余人数未知/);
    }
    else if (item.refinement === "home-report") assert.match(text, /我们家/);
    else if (item.refinement === "bomb-sound") assert.match(text, /掉包.*不核对人数/);
    else if (item.refinement === "relative-door") {
      assert.ok(text.includes(item.text.includes("门口") ? "“门口”" : "未指明的门"));
      assert.match(text, /推测.*仅供参考/);
      assert.equal(item.calls[0].location, item.door_basis === "nearby" ? "b_doors" : "long_doors");
      assert.equal(item.verification[0].position_match, null);
    }
    else if (item.refinement === "flash-side") {
      assert.equal(item.calls.length, item.flash_side === "CT" ? 1 : 0);
      assert.match(text, item.flash_side === "CT" ? /CT.*丢闪.*人数未知/ : /不核对人数/);
    }
    else if (["head-hit", "head-down"].includes(item.refinement)) {
      assert.match(text, /头部中弹/);
      assert.equal(item.calls.length, 0);
    }
    else if (item.refinement === "cover-echo" && !hints.length) assert.match(text, /未确定具体箱子/);
    else if (item.refinement === "domain-utility") assert.match(text, /道具沟通.*未计入/);
    else if (item.refinement === "equipment-talk") assert.match(text, /装备位置.*未报敌人/);
    else if (item.refinement === "place-question") assert.match(text, /询问敌情.*未确认报点/);
    else if (item.refinement === "place-reply") assert.match(text, /复述确认.*未新增敌情/);
    else if (item.refinement === "mid-clear") assert.match(text, /中路报空/);
    else if (["flash-request","sniper-hold","sniper-action"].includes(item.refinement)) assert.match(text, /不核对人数/);
    else if (item.refinement?.endsWith("-review")) assert.match(text, /待听辨/);
    else if (item.refinement === "short-action") assert.match(text, /战术沟通/);
    else if (["smoke-inside", "smoke-edge", "smoke-fade", "boost", "boost-linked"].includes(item.refinement))
      assert.match(text, /战术用语.*不核对人数/);
    else if (item.refinement === "tentative") assert.match(text, /推测/);
    else if (item.hint_location) {
      assert.match(text, /(移动提示|提醒留意|描述此前情况).*不核对(当前)?人数/);
      assert.equal(item.calls.length, 0);
      if (process.env.REVIEW_MAP)
        assert.equal(await page.locator("#areas .reported[data-location=" + item.hint_location + "]").count(), 1);
    }
    else if (!item.calls.length && !item.count_link && !hints.length)
      assert.equal(text, "无结构化报点", "Caption " + (i+1));
    for (const check of item.verification) {
      if (["yellow_car", "car"].includes(check.location) && hints.length) {
        assert.ok(hints.some(h => h.source === (check.location === "car" ? "车位" : "黄车")));
        assert.equal(check.current_count, null);
        assert.equal(check.position_match, null);
        continue;
      }
      assert.ok(text.includes(match.location_names[check.location]), "Place on caption " + (i+1));
      const location = check.mapped_location || check.location;
      if (process.env.REVIEW_MAP && match.regions.some(r => r.id === location && !r.candidate)) {
        const highlighted = await page.locator("#areas .reported").evaluateAll(gs => gs.map(g => g.dataset.location));
        for (const id of check.scope || [location]) assert.ok(highlighted.includes(id));
      }
      if (check.speaker_hint) assert.match(text, /位置推测/);
      else if (check.reason === "location_uncalibrated") assert.match(text, check.detail ? /未核对人数/ : /点位未标定/);
      if (check.reason === "team_unused") assert.match(text, /队内不使用该叫法/);
      if (check.flash_warning && check.current_count !== null) {
        assert.match(text, /仅供参考/);
        assert.doesNotMatch(text, /位置匹配|位置不匹配/);
        assert.equal(check.position_match, null);
      }
      if (check.broad_warning && check.current_count !== null) {
        const warning = ["site_a", "site_b"].includes(check.location) ? "只喊区域" : "区域人数仅供参考";
        assert.ok(text.includes(warning));
        assert.doesNotMatch(text.split("；").find(line => line.includes(warning)), /位置不匹配/);
        if (check.reported_count != null) assert.ok(text.includes("报 " + check.reported_count + " 人"));
      }
      if (check.current_count !== null) assert.ok(text.includes("当前 " + check.current_count));
      if (check.window_min !== null) assert.ok(text.includes("前两秒 " + check.window_min + "–" + check.window_max));
    }
  }
  for (const [i, item] of rows.entries()) {
    if (item.count_link?.role !== "place" && !item.acoustic?.peer_id && !item.dialogue) continue;
    const peer = rows.find(r => r.id === (item.dialogue || item.count_link || item.acoustic).peer_id);
    let first = peer;
    if (item.dialogue) {
      const team = Object.values(match.teams).find(t => t.includes(item.speaker));
      assert.ok(team.includes(peer.speaker));
      assert.equal(peer.source, item.source);
      assert.equal(peer.round, item.round);
      assert.equal(item.start_ms - peer.end_ms, item.dialogue.gap_ms);
      if (item.dialogue.question_id) {
        first = rows.find(r => r.id === item.dialogue.question_id);
        assert.ok(team.includes(first.speaker) && first.end_ms <= peer.start_ms);
      }
    } else assert.equal(peer.speaker, item.speaker);
    if (item.count_link) assert.equal(peer.count_link.peer_id, item.id);
    else if (item.acoustic?.peer_id) {
      assert.equal(peer.source, item.source);
      assert.equal(peer.round, item.round);
      assert.equal(item.start_ms - peer.end_ms, item.acoustic.gap_ms);
      assert.ok(item.acoustic.gap_ms >= 0 && item.acoustic.gap_ms <= 900);
    }
    await page.selectOption("#speed", "2");
    const start = await page.locator(".caption").nth(i).evaluate(btn => {
      btn.click();
      document.querySelector("#listen-pair").click();
      return +document.querySelector("#seek").value;
    });
    assert.equal(start, Math.max(0, Math.min(item.start_ms, first.start_ms) - round.start_ms));
    await page.waitForSelector('#play[aria-label="播放"]');
    assert.equal(+await page.inputValue("#seek"), Math.max(item.end_ms, peer.end_ms) - round.start_ms);
    assert.ok(await silent());
  }
  // An unfamiliar round may contain no calls, overlapping speakers or a clipped onset.
  const longest = candidates => candidates.reduce((a, b) => a.duration_ms >= b.duration_ms ? a : b);
  const calls = rows.filter(row => row.calls.length);
  const row = longest(calls.length ? calls : rows);
  const caption = page.locator(".caption").nth(rows.indexOf(row));
  const target = Math.max(0, (row.onset_ms == null ? row.start_ms : row.onset_ms - 2000) - round.start_ms);
  await page.selectOption("#speed", "0.5");
  // Inspect the click in the same task before playback can activate a different speaker.
  const [ms, tick, message] = await caption.evaluate(button => {
    button.click();
    return [+document.querySelector("#seek").value, document.querySelector("#tick").textContent,
      document.querySelector("#verification").textContent];
  });
  assert.equal(ms, target);
  const now = round.start_ms + ms;
  const frame = frames.findLast(f => f.time <= now);
  assert.equal(tick, "TICK " + (frame && now - frame.time <= match.sample_ms ? frame.tick : "—"));
  if (row.movement) assert.match(message, /不核对定点人数/);
  else if (row.place_hints?.length) assert.match(message, /未核对人数/);
  else if (row.smoke_hint) assert.match(message, /烟.*不核对人数/);
  else if (row.refinement === "domain-utility") assert.match(message, /道具沟通.*未计入/);
  else if (row.refinement?.endsWith("-review")) assert.match(message, /待听辨/);
  else if (row.count_link) assert.match(message, /同人连报|关联待确认/);
  else if (row.refinement === "short-action") assert.match(message, /战术沟通/);
  else if (row.refinement === "tentative") assert.match(message, /推测/);
  else if (row.hint_location) assert.match(message, /移动提示|提醒留意|描述此前情况/);
  else if (row.enemy_down) assert.match(message, /对方阵亡/);
  else if (row.refinement === "home-report") assert.match(message, /我们家/);
  else if (row.refinement === "cover-echo") assert.match(message, /未确定具体箱子/);
  else if (row.side_reports?.length && !row.calls.length) assert.match(message, /阵营未知|己方/);
  else if (!calls.length && !row.refinement) assert.equal(message, "无结构化报点");
  else if (row.verification.every(c => c.reason === "team_unused")) assert.match(message, /不核对人数/);
  else if (!match.sync.verified) assert.match(message, /未校时/);
  else assert.doesNotMatch(message, /未校时|无结构化报点/);
  await seek(row.start_ms - round.start_ms);
  await page.waitForFunction(i => document.querySelectorAll(".caption")[i].classList.contains("active") &&
    clips.some(c => !c.paused && !c.seeking && c.currentTime > 0 && c.playbackRate === 0.5), rows.indexOf(row));
  await page.click("#mute");
  assert.ok(await silent());
  await page.click("#play");
  // A clip link should focus the same pre-roll as a click, without sound.
  const index = rows.findIndex(item => item.acoustic?.peer_id || item.refinement === "footsteps");
  const clip = index < 0 ? rows.length - 1 : index;
  await page.evaluate(fragment => { window.location.hash = fragment; },
    "round=" + round.round + "&clip=" + (clip+1));
  const linked = rows[clip];
  const time = (linked.onset_ms ?? linked.start_ms) - (linked.onset_ms == null ? 0 : 2000);
  await page.waitForFunction(([i, pos]) =>
    document.querySelectorAll(".caption")[i]?.getAttribute("aria-current") === "true" &&
    +document.querySelector("#seek").value === pos &&
    document.querySelector("#play").getAttribute("aria-label") === "播放",
    [clip, Math.max(0, time-round.start_ms)]);
  assert.ok(await silent());
}

async function checkDevelopment(page, seek, silent, run) {
  const match = await (await page.request.get("/api/match")).json();
  const [round] = match.rounds;
  const route = "/api/round/" + round.round;
  const rows = await (await page.request.get(route + "/verification")).json();
  const frames = await (await page.request.get(route)).json();
  const captions = page.locator(".caption");
  assert.equal(match.sync.verified, run.sync.verified);
  const offline = run.sync.verified && run.sync.method === "demo-opus-v1";
  assert.equal(await page.textContent("#sync"), offline ? "DEMO 校时" : run.sync.verified ? "已校时" : "未校时");
  const shown = await captions.locator(".text").evaluateAll(nodes =>
    nodes.map(n => ({caption: n.textContent, original: n.title})));
  assert.equal(shown.length, rows.length);
  for (const [i, row] of rows.entries()) {
    const {caption, original} = shown[i];
    let expected = row.text || "";
    if (["b1", "b2"].includes(row.sniper_location)) {
      const level = row.sniper_location === "b1" ? "[一1]" : "[二2]";
      const spelling = new RegExp("B\\s*" + level +
        "(?=\\s*(?:有个|有把|有一把|一把|有)?(?:大狙|鸟狙|狙|AWP))", "gi");
      expected = expected.replace(spelling, row.sniper_location.toUpperCase())
        .replace(/狙(?=(?:[AB][一二12]?)?再)/i, "狙，");
    }
    if (row.refinement === "place-alias") {
      if (row.calls.some(c => c.location === "l_corner"))
        expected = expected.replace(/[艾诶埃爱]尔位|E?L\s*(?:位|WAY|WEI)/gi, "L位");
      if (row.calls.some(c => c.location === "barrels")) expected = expected.replace(/邮箱/g, "油箱");
    }
    assert.equal(caption, expected);
    if (expected !== row.text && row.text) assert.equal(original, "模型转写 " + row.text);
  }
  const raw = await captions.locator(".raw").allTextContents();
  if (run.split === "dev" && [10, 22].includes(round.round))
    assert.equal(rows.filter(r => r.raw_status === "unavailable").length, 1);
  for (const [i, row] of rows.entries()) {
    if (row.raw_status === "unavailable") {
      assert.match(raw[i], /原始转写不可用/);
      assert.equal(await captions.nth(i).locator(".raw").getAttribute("title"),
        row.selected + " · " + row.reason);
    } else assert.equal(raw[i], row.raw_text || "（空转写）");
    assert.ok(row.audio_available);
    if (run.sync.verified) assert.ok(row.verification.every(v => v.reason !== "sync_unverified"));
    else assert.ok(row.verification.every(v =>
      (v.reason === "sync_unverified" || v.reason === "team_unused") && v.current_count === null));
  }
  // A locally re-parsed fast-both export needs the same playback checks
  // as a fresh export, even when its manifest describes that extra pass.
  if (/^fast-both(?:-domain)?(?:$| \+ )/.test(run.recipe)) return checkFresh(page, seek, silent, run, match, rows, frames);
  if (round.round !== 7) return;
  assert.deepEqual([rows.length, rows.flatMap(r => r.calls).length, frames.length], [20, 9, 726]);
  assert.equal(rows.filter(r => r.raw_status === "recovered").length, 2);
  const i = rows.findIndex(r => r.selected === "ctc-94");
  assert.ok(i >= 0);
  const row = rows[i];
  const start = row.start_ms - round.start_ms;
  const target = row.onset_ms - round.start_ms - 2000;
  await page.selectOption("#speed", "0.5");
  await captions.nth(i).click();
  const [ms, tick] = await page.evaluate(() => [
    +document.querySelector("#seek").value, document.querySelector("#tick").textContent,
  ]);
  assert.ok(ms >= target && ms < target + 400);
  assert.equal(tick, "TICK " + frames.findLast(f => f.time <= ms + round.start_ms).tick);
  assert.match(await page.textContent("#verification"), /无法验证（未校时）/);
  assert.ok(await silent());
  await page.selectOption("#speed", "2");
  const playing = rate => page.waitForFunction(rate => document.querySelector(".caption.active") &&
    clips.some(c => !c.paused && !c.seeking && c.currentTime > 0.05 && c.playbackRate === rate), rate);
  await playing(2);
  await page.click("#play");
  assert.ok(await silent());
  await seek(start + 350);
  assert.equal(await captions.nth(i).evaluate(b => b.classList.contains("active")), true);
  await page.selectOption("#speed", "0.5");
  await page.click("#play");
  await playing(0.5);
  await page.click("#mute");
  assert.ok(await silent());
  await page.click("#play");
}

async function check(page, url, development) {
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
  if (development) {
    await checkDevelopment(page, seek, silent, development);
    assert.deepEqual(errors, []);
    return;
  }
  await page.selectOption("#speed", "0.5");
  // The Chinese numeral belongs to the floor only for an identified sniper.
  const labels = await page.evaluate(() => [
    ["B 一狙，B 再去一个", "b1"],
    ["B 一有个狙，警家一个", "b1"],
    ["B 一狙，B一狙", "b1"],
    ["B 一把狙", "site_b"],
    ["B 包狙", "site_b"],
    ["B 二狙，B一狙吗", "b2"],
    ["B 一个人", "b1"],
  ].map(([text, sniper_location]) => displayCaption({text, sniper_location})));
  assert.deepEqual(labels, [
    "B1狙，B 再去一个", "B1有个狙，警家一个", "B1狙，B1狙",
    "B 一把狙", "B 包狙", "B2狙，B一狙吗", "B 一个人",
  ]);
  // At 6.2 s both earlier Long A clips are active. The clicked caption
  // should still show its own Mid Doors report throughout pre-roll.
  await page.locator(".caption").nth(2).click();
  assert.match(await page.textContent("#verification"), /中门/);
  await page.click("#play");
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
  assert.match(await page.textContent("#caption-status"), /缺少 1 条音轨.*1 条音轨未覆盖本回合.*2 条音轨未检测到语音/);
  assert.equal(await page.textContent("#verification"), "");
  await page.click("#prev");
  await page.waitForSelector(".caption");
  assert.doesNotMatch(await page.textContent("#caption-status"), /缺少|未覆盖|未检测/);
  await page.locator(".caption").last().click();
  assert.match(await page.locator(".caption .raw").last().textContent(), /原始转写不可用/);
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

async function runBundle(browser, bundle) {
  const moduleName = process.env.REVIEW_MAP ? "src.multiasr.review" : "src.replay";
  const server = spawn(python, ["-m", moduleName, bundle, "--port", "0"], {
    env: { ...process.env, PYTHONUTF8: "1" }, stdio: ["ignore", "pipe", "inherit"],
  });
  try {
    const [line] = await once(server.stdout, "data", { signal: AbortSignal.timeout(10000) });
    const url = line.toString().match(/http:\/\/127\.0\.0\.1:\d+\//)[0];
    const page = await browser.newPage({baseURL: url, viewport:{width:1366, height:768}});
    page.setDefaultTimeout(6000);
    const run = bundle === folder ? null : JSON.parse(fs.readFileSync(path.join(bundle, "run.json"), "utf8"));
    await check(page, url, run);
    await page.close();
    console.log("Replay browser checks passed", path.basename(bundle));
  } finally {
    server.kill();
  }
}

async function main() {
  fixture();
  const browser = await chromium.launch({ channel: "chrome" });
  try {
    await runBundle(browser, folder);
    // Optionally include private dev-fast-v1 or fresh multi-model exports.
    for (const bundle of process.argv.slice(2)) await runBundle(browser, bundle);
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
}).finally(() => fs.rmSync(tmp, { recursive: true, force: true }));
