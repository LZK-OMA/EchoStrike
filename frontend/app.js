"use strict";
const $ = (id) => document.getElementById(id);
const color = { CT: "#53c8ff", T: "#ffad57" };
const pad = (n) => String(n).padStart(2, "0");
const format = (ms) =>
  pad(Math.floor(ms / 60000)) +
  ":" +
  pad(Math.floor(ms / 1000) % 60) +
  "." +
  (Math.floor(ms / 100) % 10);
const enabled = (id) => $(id).getAttribute("aria-pressed") === "true";
const svg = (tag, attrs, text = "") => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.textContent = text;
  return node;
};
let match,
  round,
  frames = [],
  position = 0,
  duration = 0,
  freeze = null,
  selected = null,
  lastFrame,
  generation = 0;
let running = false,
  lastTime,
  request,
  ready = false;
let captions = [], activeCaption = null;
const regions = new Map(),
  cards = new Map(),
  sides = new Map();

async function get(url) {
  const r = await fetch(url);
  if (!r.ok) throw Error("数据加载失败");
  return await r.json();
}
function buildMap() {
  const labels = {
    long_a: [883, 394],
    mid_doors: [405, 318],
    short_a: [753, 365],
    ct_spawn: [601, 194],
    t_spawn: [407, 927],
    long_doors: [695, 586],
    pit: [1013, 725],
    upper_tunnel: [198, 418],
    lower_tunnel: [389, 403],
    b_doors: [315, 127],
    mid: [422, 554],
    a_ramp: [1027, 126],
    under_a: [812, 327],
  };
  for (const region of match.regions) {
    regions.set(region.id, region.name);
    $("areas").append(svg("polygon", { points: region.points.map((p) => p.join(",")).join(" ") }));
    const label = labels[region.id];
    if (label) $("labels").append(svg("text", { x: label[0], y: label[1] }, region.name));
  }
  $("areas").style.display = "none";
  for (const player of Object.values(match.teams).flat().sort()) {
    const button = document.createElement("button");
    button.className = "person";
    button.innerHTML =
      '<span class="badge"></span><span class="place"></span><span class="hp"></span><div class="health"><div></div></div>';
    button.querySelector(".badge").textContent = player.replace(/^p/, "");
    button.title = player + " · 选中或取消高亮";
    button.onclick = () => focusPlayer(player);
    cards.set(player, button);
  }
}
function audioUrl(relative) {
  return "/audio/" + relative.split("/").map(encodeURIComponent).join("/");
}
function verificationText(row) {
  const checks = row.verification || [];
  if (!checks.length) return "无结构化报点";
  return checks.map((check) => {
    const place = regions.get(check.location) || check.location;
    if (check.status !== "ok") return place + " · 无法验证（" + (check.reason || "未知原因") + "）";
    const range = check.window_min + "–" + check.window_max;
    const count = check.reported_count === null ? "未报人数" :
      "报 " + check.reported_count + "，" + (check.count_match ? "人数一致" : "人数不一致");
    return place + " · 当前 " + check.current_count + " · 前两秒 " + range + " · " + count;
  }).join("；");
}
function renderCaptions(now = round?.start_ms || 0) {
  const list = $("caption-list");
  if (!list) return;
  let current = null;
  list.replaceChildren();
  for (const row of captions) {
    const button = document.createElement("button");
    const active = now >= row.start_ms && now < row.end_ms;
    if (active && !current) current = row;
    button.className = "caption" + (active ? " active" : "");
    button.type = "button";
    button.innerHTML = '<time></time><span class="speaker"></span><span class="raw"></span><span class="text"></span>';
    button.querySelector("time").textContent = format(row.onset_ms - round.start_ms);
    button.querySelector(".speaker").textContent = row.speaker || "团队";
    button.querySelector(".raw").textContent = row.raw_text || "（空转写）";
    button.querySelector(".text").textContent = row.text || "";
    button.title = "点击跳到开口前 2 秒";
    button.onclick = () => {
      const target = Math.max(round.start_ms, row.onset_ms - 2000);
      seek(target - round.start_ms);
      const audio = $("audio");
      if (row.audio) {
        audio.src = audioUrl(row.audio);
        audio.currentTime = 0;
        audio.play().catch(() => {});
      }
      $("verification").textContent = verificationText(row);
    };
    list.append(button);
  }
  if (current && current !== activeCaption) {
    activeCaption = current;
    $("verification").textContent = verificationText(current);
  }
  $("caption-status").textContent = captions.length ? captions.length + " 条字幕" : "当前回合没有字幕";
}
function focusPlayer(player) {
  selected = selected === player ? null : player;
  render(true);
}
function roster(players) {
  for (const [id, p] of Object.entries(players)) sides.set(id, p.side);
  for (const side of ["CT", "T"]) {
    const members = [...cards.keys()].filter((id) => sides.get(id) === side);
    const alive = members.filter((id) => players[id]?.alive).length;
    const missing = members.filter((id) => !players[id]).length;
    const panel = $(side),
      list = panel.querySelector(".players");
    panel.querySelector("strong").textContent =
      (missing ? alive + "+?" : alive) + " / " + members.length;
    panel.querySelector("strong").title = "确认存活 / 阵容人数，缺失 " + missing + " 人";
    for (const [i, id] of members.entries()) {
      const button = cards.get(id),
        p = players[id];
      if (list.children[i] !== button) list.insertBefore(button, list.children[i] || null);
      button.className = "person" + (!p ? " missing" : p.alive ? "" : " dead");
      button.setAttribute("aria-pressed", selected === id);
      button.querySelector(".place").textContent = !p
        ? "状态缺失"
        : !p.alive
          ? "已阵亡"
          : regions.get(p.location) || "未知";
      button.querySelector(".hp").textContent = !p ? "—" : p.hp + " HP";
      button.querySelector(".health div").style.width = (p?.alive ? p.hp : 0) + "%";
    }
  }
}
function draw(frame, index) {
  const players = frame?.players || {};
  roster(players);
  const missing = cards.size - Object.keys(players).length;
  $("notice").textContent = !frame ? "此时没有有效采样" : missing ? missing + " 名玩家状态缺失" : "";
  $("tick").textContent = frame ? "TICK " + frame.tick : "TICK —";
  const active = players[selected];
  $("inspect").textContent = !selected
    ? "选择玩家查看坐标"
    : !active
      ? selected + " · 缺失"
      : selected.toUpperCase() +
        " · " +
        (regions.get(active.location) || "未知") +
        " · XYZ " +
        active.xyz.map(Math.round).join(" / ");
  $("dots").replaceChildren();
  $("paths").replaceChildren();
  const ids = Object.keys(players).sort(
    (a, b) => (a === selected ? 2 : +players[a].alive) - (b === selected ? 2 : +players[b].alive),
  );
  for (const id of ids) {
    const p = players[id],
      tone = color[p.side],
      focused = selected === id;
    if (enabled("trails") && p.alive) {
      const path = [p.pos];
      for (let i = index - 1; i >= 0 && frame.time - frames[i].time <= 2000; i--) {
        const snapshot = frames[i].players[id];
        if (!snapshot?.alive || frames[i + 1].time - frames[i].time > match.sample_ms + 1) break;
        path.push(snapshot.pos);
      }
      $("paths").append(
        svg("polyline", {
          points: path.join(" "),
          stroke: tone,
          "stroke-width": focused ? 8 : 5,
          opacity: selected && !focused ? 0.22 : 0.64,
        }),
      );
    }
    const marker = svg("g", {
      transform: "translate(" + p.pos.join(" ") + ")",
      opacity: selected && !focused ? 0.45 : 1,
    });
    const playerName =
      id.toUpperCase() +
      " · " +
      p.side +
      " · " +
      (p.alive ? p.hp + " HP" : "已阵亡") +
      " · " +
      (regions.get(p.location) || "未知");
    marker.append(svg("title", {}, playerName));
    marker.onclick = () => focusPlayer(id);
    if (focused)
      marker.append(svg("circle", { r: 32, fill: "none", stroke: "white", "stroke-width": 3 }));
    if (p.alive) {
      marker.append(
        svg("circle", { r: 22, fill: tone, stroke: "#0a111b", "stroke-width": 4 }),
        svg("text", { y: 8 }, id.replace(/^p/, "")),
      );
    } else {
      marker.append(
        svg("circle", { r: 16, fill: "#121b26", stroke: tone, "stroke-width": 2 }),
        svg("path", { d: "M-7 -7 7 7M7 -7 -7 7", stroke: tone, "stroke-width": 5 }),
      );
    }
    $("dots").append(marker);
  }
}
function frameAt(now) {
  let lo = 0,
    hi = frames.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].time <= now) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}
function render(force = false) {
  if (!ready) return;
  position = Math.min(duration, Math.max(0, position));
  const now = round.start_ms + Math.floor(position);
  const index = frameAt(now);
  const candidate = frames[index];
  const frame = candidate && now - candidate.time <= match.sample_ms ? candidate : null;
  if (force || lastFrame !== frame) {
    draw(frame, index);
    lastFrame = frame;
  }
  renderCaptions(now);
  $("current").textContent = format(position);
  $("clock").textContent = "录像 " + format(now);
  $("phase").textContent =
    position >= duration ? "回合结束" : freeze !== null && position < freeze ? "冻结时间" : "回合进行中";
  $("seek").value = position;
  $("seek").style.setProperty("--progress", (position / duration) * 100 + "%");
  $("seek").setAttribute("aria-valuetext", format(position));
}
function animate(time) {
  if (!running) return;
  position += (time - lastTime) * Number($("speed").value);
  lastTime = time;
  render();
  if (position >= duration) play(false);
  else request = requestAnimationFrame(animate);
}
function play(value) {
  running = value && ready;
  cancelAnimationFrame(request);
  $("play").setAttribute("aria-label", running ? "暂停" : "播放");
  $("play")
    .querySelector("path")
    .setAttribute("d", running ? "M6 4h4v16H6ZM14 4h4v16h-4Z" : "M7 4v16l13-8Z");
  if (running) {
    if (position >= duration) position = 0;
    lastTime = performance.now();
    request = requestAnimationFrame(animate);
  }
}
async function loadRound(index, preview = false) {
  if (index < 0 || index >= match.rounds.length) return;
  const token = ++generation;
  play(false);
  ready = false;
  $("play").disabled = $("seek").disabled = true;
  $("round").selectedIndex = index;
  $("prev").disabled = index === 0;
  $("next").disabled = index === match.rounds.length - 1;
  $("notice").textContent = "正在读取回合…";
  $("dots").replaceChildren();
  $("paths").replaceChildren();
  for (const id of ["CT", "T"]) {
    $(id).querySelector(".players").replaceChildren();
    $(id).querySelector("strong").textContent = "";
  }
  round = match.rounds[index];
  try {
    const data = await get("/api/round/" + round.round);
    const rows = await get("/api/round/" + round.round + "/verification");
    if (token !== generation) return;
    frames = data;
    captions = rows;
    activeCaption = null;
    duration = round.end_ms - round.start_ms;
    const freezeFrame = frames.find((f) => f.tick === round.freeze_end_tick);
    freeze = freezeFrame ? freezeFrame.time - round.start_ms : null;
    $("freeze").hidden = freeze === null;
    $("freeze").style.left = (100 * freeze) / duration + "%";
    $("seek").max = duration;
    $("duration").textContent = format(duration);
    sides.clear();
    for (const f of frames)
      for (const [id, p] of Object.entries(f.players)) if (!sides.has(id)) sides.set(id, p.side);
    // Only infer a missing teammate's panel from a known member of this round.
    for (const team of Object.values(match.teams)) {
      const side = team.map((id) => sides.get(id)).find(Boolean);
      for (const id of team) if (!sides.has(id) && side) sides.set(id, side);
    }
    position = preview && freeze !== null ? freeze + Math.min(12000, (duration - freeze) / 2) : 0;
    if (preview && frames.length === 1) position = frames[0].time - round.start_ms;
    ready = true;
    $("play").disabled = $("seek").disabled = false;
    render(true);
  } catch (error) {
    if (token === generation) $("notice").textContent = "无法读取回合，请检查本地服务与数据。";
  }
}
$("round").onchange = (e) => loadRound(e.target.selectedIndex);
$("prev").onclick = () => loadRound($("round").selectedIndex - 1);
$("next").onclick = () => loadRound($("round").selectedIndex + 1);
$("play").onclick = () => play(!running);
function seek(value) {
  if (!ready) return;
  position = value;
  lastTime = performance.now();
  render();
}
$("seek").oninput = (e) => seek(Number(e.target.value));
function step(direction) {
  if (!ready || !frames.length) return;
  play(false);
  const index = frameAt(round.start_ms + Math.floor(position));
  const target = direction === -1 && !lastFrame ? index : index + direction;
  seek(frames[Math.max(0, Math.min(target, frames.length - 1))].time - round.start_ms);
}
$("before").onclick = () => step(-1);
$("after").onclick = () => step(1);
$("start").onclick = () => seek(0);
$("freeze").onclick = () => seek(freeze);
$("back").onclick = () => seek(position - 5000);
$("forward").onclick = () => seek(position + 5000);
for (const id of ["zones", "trails"])
  $(id).onclick = () => {
    $(id).setAttribute("aria-pressed", !enabled(id));
    $("areas").style.display = enabled("zones") ? "" : "none";
    render(true);
  };
document.addEventListener("keydown", (e) => {
  if (!ready || e.target.tagName === "SELECT" || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.code === "Space") {
    if (e.target.tagName === "BUTTON" && e.target.matches(":focus-visible")) return;
    play(!running);
  } else if (e.key === "ArrowLeft") seek(position - 5000);
  else if (e.key === "ArrowRight") seek(position + 5000);
  else if (e.code === "Comma") step(-1);
  else if (e.code === "Period") step(1);
  else if (e.key === "Home") seek(0);
  else if (e.key === "End") seek(duration);
  else return;
  e.preventDefault();
});
async function init() {
  match = await get("/api/match");
  $("match").textContent = match.match;
  $("sync").textContent = match.sync.verified ? "已校时" : "未校时";
  for (const r of match.rounds) $("round").add(new Option("第 " + pad(r.round) + " 回合", r.round));
  buildMap();
  await loadRound(0, true);
}
init().catch(() => {
  $("notice").textContent = "无法读取比赛，请检查本地服务与数据。";
});
