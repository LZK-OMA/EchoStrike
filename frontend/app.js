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
  for (const [id, name] of Object.entries(match.location_names || {})) regions.set(id, name);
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
const reasons = {
  sync_unverified: "未校时",
  invalid_call: "报点或时间无效",
  unknown_onset: "开口时间未知",
  location_uncalibrated: "点位未标定",
  unknown_speaker_team: "说话人队伍未知",
  no_preceding_frame: "没有起始帧",
  frame_gap: "采样帧过旧",
  missing_player_data: "玩家状态缺失或位置不确定",
  window_incomplete: "前两秒采样不完整",
};
function verificationText(row) {
  if (!row.verification.length) return "无结构化报点";
  return row.verification.map((check) => {
    const place = regions.get(check.location) || check.location;
    const reason = reasons[check.reason] || "数据不足";
    const claim = check.reported_count == null ? "至少 1 人" : "报 " + check.reported_count + " 人";
    if (check.current_count == null) return [place, claim, "无法验证（" + reason + "）"].join(" · ");
    const range = check.window_min == null ? reason :
      "前两秒 " + check.window_min + "–" + check.window_max;
    const count = claim + "，" + (check.reported_count == null ?
      (check.minimum_match ? "符合下限" : "未达下限") :
      (check.count_match ? "人数一致" : "人数不一致"));
    return [place, "当前 " + check.current_count, check.position_match ? "位置匹配" : "位置不匹配",
      range, count].join(" · ");
  }).join("；");
}

// Each overlapping speaker has a separate clip. Only the replay clock controls playback.
function releaseClip(row) {
  if (!row.clip) return;
  const clip = row.clip;
  row.clip = null;
  clip.onerror = null;
  clip.pause();
  clip.removeAttribute("src");
  clip.load();
  if (row.objectUrl) URL.revokeObjectURL(row.objectUrl);
  row.objectUrl = null;
}
function syncClip(row, now, active, seeking) {
  if (!row.audio_available) return;
  if (now >= row.end_ms || now < row.start_ms - 2000) {
    releaseClip(row);
    return;
  }
  if (!row.clip) {
    const clip = new Audio();
    row.clip = clip;
    clip.preload = "auto";
    clip.onerror = () => {
      if (row.clip !== clip) return;
      row.audio_available = false;
      row.button.querySelector(".audio-state").textContent = "无法试听";
      releaseClip(row);
    };
    // A local blob is seekable even when the server sends the whole WAV in one response.
    fetch(audioUrl(row.audio.replaceAll("\\", "/")))
      .then((response) => {
        if (!response.ok) throw Error("无法读取片段");
        return response.blob();
      })
      .then((blob) => {
        if (row.clip !== clip) return;
        row.objectUrl = URL.createObjectURL(blob);
        clip.src = row.objectUrl;
      })
      .catch(() => clip.onerror?.());
  }
  const clip = row.clip;
  if (!clip.readyState) return;
  if (!active || !running || enabled("mute")) {
    if (!clip.paused) clip.pause();
    return;
  }
  const offset = (now - row.start_ms) / 1000;
  const rate = Number($("speed").value);
  if (clip.playbackRate !== rate) clip.playbackRate = rate;
  if (offset >= clip.duration) return;
  const drift = Math.abs(clip.currentTime - offset);
  const needsCorrection = drift > 0.15 * rate && performance.now() > row.retryAt;
  // Let a seek settle before correcting normal output-device latency again.
  if (seeking || (!clip.seeking && (clip.paused || needsCorrection))) {
    row.retryAt = performance.now() + 250;
    clip.currentTime = offset;
  }
  if (clip.paused && !row.playBlocked) {
    clip.play().catch((error) => {
      if (row.clip !== clip || error.name === "AbortError") return;
      row.playBlocked = true;
      row.button.querySelector(".audio-state").textContent = "播放失败，请重新播放";
    });
  }
}
function buildCaptions(rows) {
  for (const row of captions) releaseClip(row);
  captions = rows;
  activeCaption = null;
  const list = $("caption-list");
  list.replaceChildren();
  $("verification").textContent = rows.length ? "点击字幕，从开口前 2 秒播放" : "";
  $("caption-status").textContent = rows.length ? rows.length + " 条字幕" : "当前回合没有字幕";
  $("mute").disabled = !rows.some((row) => row.audio_available);
  for (const row of rows) {
    const button = document.createElement("button");
    row.button = button;
    button.className = "caption";
    button.type = "button";
    button.innerHTML = '<time></time><span class="speaker"></span><span class="raw"></span>' +
      '<span class="text"></span><span class="audio-state"></span>';
    const time = row.onset_ms ?? row.start_ms;
    button.querySelector("time").textContent = format(time - round.start_ms);
    button.querySelector(".speaker").textContent = row.speaker || "团队";
    button.querySelector(".raw").textContent = row.raw_text || "（空转写）";
    button.querySelector(".text").textContent = row.text || "";
    if (!row.audio_available) button.querySelector(".audio-state").textContent = "缺少音频，无法试听";
    button.title = row.onset_ms == null ? "开口时间未知，从片段起点播放" : "点击跳到开口前 2 秒";
    button.onclick = () => {
      const target = row.onset_ms == null ? row.start_ms : row.onset_ms - 2000;
      seek(target - round.start_ms);
      activeCaption = row;
      $("verification").textContent = verificationText(row);
      play(true);
    };
    list.append(button);
  }
}
function renderCaptions(now, seeking = false) {
  let current = null;
  for (const row of captions) {
    const active = now >= row.start_ms && now < row.end_ms;
    if (active) current = row;
    if (active !== row.active) {
      row.active = active;
      row.button.classList.toggle("active", active);
      if (active) {
        const list = $("caption-list");
        const top = row.button.offsetTop;
        if (top < list.scrollTop || top + row.button.offsetHeight > list.scrollTop + list.clientHeight)
          list.scrollTop = top;
      }
    }
    syncClip(row, now, active, seeking);
  }
  if (activeCaption?.active) current = activeCaption;
  if (current && current !== activeCaption) {
    activeCaption = current;
    $("verification").textContent = verificationText(current);
  }
}
$("mute").onclick = () => {
  $("mute").setAttribute("aria-pressed", !enabled("mute"));
  $("mute").textContent = enabled("mute") ? "取消静音" : "静音";
  render();
};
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
function render(force = false, seeking = false) {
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
  renderCaptions(now, seeking);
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
    if (position >= duration) seek(0);
    for (const row of captions) {
      if (row.playBlocked && row.audio_available) {
        row.playBlocked = false;
        row.button.querySelector(".audio-state").textContent = "";
      }
    }
    lastTime = performance.now();
    request = requestAnimationFrame(animate);
  }
  if (ready) renderCaptions(round.start_ms + Math.floor(position));
}
async function loadRound(index, preview = false) {
  if (index < 0 || index >= match.rounds.length) return;
  const token = ++generation;
  play(false);
  ready = false;
  buildCaptions([]);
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
    const url = "/api/round/" + round.round;
    const [data, rows] = await Promise.all([get(url), get(url + "/verification")]);
    if (token !== generation) return;
    frames = data;
    buildCaptions(rows);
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
  activeCaption = null;
  $("verification").textContent = captions.length ? "点击字幕，从开口前 2 秒播放" : "";
  lastTime = performance.now();
  render(false, true);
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
