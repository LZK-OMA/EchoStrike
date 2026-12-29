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
let captions = [], activeCaption = null, pinnedCaption = null;
let pairUntil = null;
const regions = new Map(),
  cards = new Map(),
  sides = new Map();

async function get(url) {
  const r = await fetch(url);
  if (!r.ok) throw Error("数据加载失败");
  return await r.json();
}
async function buildMap() {
  const native = match.regions.some(region => region.space === "dust2-900");
  const image = document.querySelector("#radar > img");
  const updated = match.regions.some(r => r.overview === "dust2-overview.png");
  const outlines = native && match.regions.every(r => r.overview === "regions-only");
  if (outlines) {
    image.hidden = true;
    // Keep the 900-unit projection even without a locally supplied image.
    const base = svg("g", {id: "region-base", "aria-label": "未加载底图，仅显示区域示意"});
    for (const r of match.regions) {
      base.append(svg("polygon", {points: r.points.map(p => p.join(",")).join(" ")}));
    }
    base.append(svg("text", {x:450, y:873}, "区域示意 · 未加载本地底图"));
    $("drawing").prepend(base);
  } else {
    image.src = updated ? "/dust2-overview.png" : native ? "/dust2.png" : "/dust2.svg";
    try {
      await image.decode();
    } catch {
      throw Error("沙二底图加载失败，请检查本地地图文件");
    }
  }
  if (native) {
    const side = updated ? 1024 : 900;
    if (!outlines && (image.naturalWidth !== side || image.naturalHeight !== side))
      throw Error("沙二底图与坐标标定尺寸不符");
    // Labels and landmarks use a fixed square viewBox, independent of PNG resolution.
    $("drawing").setAttribute("viewBox", "0 0 900 900");
    $("radar").classList.add("overview");
  }
  // Older replay services use the original 1100-unit diagram.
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
    const group = svg("g", { "data-location": region.id, class: region.candidate ? "candidate" : "measured" });
    const outline = svg("polygon", { points: region.points.map((p) => p.join(",")).join(" ") });
    outline.append(svg("title", {}, region.qualified_name || region.name));
    if (region.qualified_name) group.dataset.qualified = region.qualified_name;
    group.append(outline);
    $("areas").append(group);
    const label = region.label || labels[region.id];
    if (label) {
      const name = region.qualified_name === "中路L位" ? "中远L位" : region.qualified_name || region.name;
      const text = svg("text", { x: label[0], y: label[1] }, name);
      if (region.qualified_name === "B包点油桶") text.setAttribute("dy", "-22");
      if (native && ["long_a", "short_a", "long_doors", "site_a", "site_b", "mid",
                     "mid_doors", "ct_spawn", "t_spawn", "b_doors", "b_tunnels"].includes(region.id)) {
        $("labels").append(text);
      } else if (region.label) group.append(text);
      else $("labels").append(text);
    }
  }
  $("areas").style.display = "none";
  if (match.regions.some(r => r.candidate)) {
    $("zones").title = "黄色虚线区有同名点位。单说 L 位默认中远。油桶可参考说话人位置，位置推测不计人数。";
  }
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
  team_unused: "队内不使用该叫法",
  sync_unverified: "未校时",
  invalid_call: "报点或时间无效",
  unknown_onset: "开口时间未知",
  location_uncalibrated: "点位未标定",
  missing_speaker_side: "开口时说话人的阵营不明",
  unknown_speaker_team: "说话人队伍未知",
  no_preceding_frame: "没有起始帧",
  frame_gap: "采样帧过旧",
  missing_player_data: "玩家状态缺失或位置不确定",
  window_incomplete: "前两秒采样不完整",
};
function drawMovement(move) {
  const layer = $("movement");
  layer.replaceChildren();
  if (!move) return;
  const region = id => match.regions.find(area => area.id === id && !area.candidate);
  const origin = region(move.origin), target = region(move.toward);
  if (!origin || !target) return;
  const center = area => [0, 1].map(axis =>
    area.points.reduce((sum, point) => sum + point[axis], 0) / area.points.length);
  for (const id of move.possible) {
    const area = region(id);
    if (!area) continue;
    const shape = svg("polygon", {
      "data-possible": id, points: area.points.map(p => p.join(",")).join(" "),
    });
    shape.append(svg("title", {}, area.name + "附近 · 可能去向"));
    layer.append(shape);
  }
  // Stop short of the site. This is a directional cue, not a tracked player.
  let [x, y] = center(origin), [tx, ty] = center(target);
  if (origin.space === "dust2-900" && move.origin === "mid_doors" && move.toward === "site_b") {
    // Bend at the mouth of mid doors. A diagonal cuts across the courtyard wall.
    layer.append(svg("path", { d: "M407 302 V231 Q407 213 389 213 H373", class: "turn" }));
    [x, y] = [373, 213];
    [tx, ty] = [218, 213];
  }
  const angle = Math.atan2(ty - y, tx - x) * 180 / Math.PI;
  const length = Math.hypot(tx - x, ty - y) * 0.58;
  const arrow = svg("g", { transform: "translate(" + x + " " + y + ") rotate(" + angle + ")" });
  arrow.append(svg("circle", { r: 6 }), svg("line", { x1: 6, x2: length - 10 }),
    svg("path", { d: "M" + length + " 0 l-23 -14 5 14 -5 14Z" }));
  layer.append(arrow);
}
function displayReport(row) {
  drawMovement(row?.movement);
  const target = $("smoke-hint");
  target.replaceChildren();
  if (row?.smoke_hint?.pos) {
    const [cx, cy] = row.smoke_hint.pos;
    const ring = svg("circle", { cx, cy, r: 31, fill: "none", stroke: "#ffdf6b",
      "stroke-dasharray": "6 4", "stroke-width": 4 });
    ring.append(svg("title", {}, "开口时推测的烟雾位置，未核对敌人数"));
    target.append(ring);
  }
  for (const c of captions) {
    if (c.button) c.button.setAttribute("aria-current", String(c === row));
  }
  const link = row?.count_link || (row?.refinement === "acoustic-context" && row.acoustic);
  const peer = link?.peer_id && captions.find(c => c.id === link.peer_id && c.speaker === row.speaker &&
    c.source === row.source && c.round === row.round);
  const listen = $("listen-pair");
  listen.hidden = !peer;
  listen.disabled = !row?.audio_available || !peer?.audio_available;
  listen.onclick = peer ? () => {
    seek(Math.min(row.start_ms, peer.start_ms) - round.start_ms);
    pairUntil = Math.min(duration, Math.max(row.end_ms, peer.end_ms) - round.start_ms);
    pinnedCaption = activeCaption = link.role === "number" ? peer : row;
    displayReport(activeCaption);
    play(true);
  } : null;
  for (const group of $("areas").children) {
    const suggested = group.dataset.qualified && row?.verification.some(c =>
      c.location === group.dataset.location && c.speaker_hint === group.dataset.qualified);
    group.classList.toggle("suggested", Boolean(suggested));
    const match = row?.verification.some(c => (c.scope || [c.location]).includes(group.dataset.location) &&
      (!group.dataset.qualified || c.qualified_name === group.dataset.qualified));
    group.classList.toggle("reported", Boolean(match) || row?.enemy_down?.location === group.dataset.location || (row?.hint_location != null &&
      row.hint_location === group.dataset.location));
  }
  $("verification").textContent = row ? verificationText(row) :
    captions.length ? "点击字幕，从开口前 2 秒播放" : "";
}
function verificationText(row) {
  if (row.refinement === "acoustic-context" && row.acoustic?.peer_id)
    return "同人连报 · 间隔 " + row.acoustic.gap_ms + " ms ｜ " + reportText(row);
  if (row.refinement === "footsteps")
    return "脚步提醒 · 有敌情，人数未知 ｜ " + reportText(row);
  if (row.refinement === "number-review")
    return "人数待听辨 · 末尾的“一”不够清楚 ｜ " + reportText(row);
  if (row.refinement === "acoustic-review")
    return "待听辨 · " + row.acoustic.hint + "，未计入报点";
  if (row.refinement === "bomb-sound")
    return "掉包提醒 · 未报具体位置，不核对人数";
  if (row.smoke_hint) {
    const {description, count, pos} = row.smoke_hint;
    return description + " · " + (count == null ? "人数未知" : "语音报 " + count + " 人") +
      (pos ? " · 黄圈为开口时最近的烟（推测）" : " · 无法确定是哪颗烟") + " · 不核对人数";
  }
  if (row.enemy_down) {
    const { location, count } = row.enemy_down;
    const place = location === "site_a" ? "A 区" : location === "site_b" ? "B 区" : regions.get(location);
    const message = place + " · 语音称对方阵亡 " + count + " 人";
    return message + (row.verification.length ? " ｜ 仍有人 · " + reportText(row) : " · 其余人数未知");
  }
  if (row.refinement === "home-report")
    return row.home_side ? row.home_side + " 方报“我们家” · " + reportText(row) :
      "我们家 · 未确认开口时的阵营，不核对人数";
  if (row.refinement === "flash-side") {
    if (row.flash_side === "CT") return "CT 提醒外侧有人丢闪 · 人数未知 ｜ " + reportText(row);
    if (row.flash_side === "T") return "T 方闪光弹沟通 · 不核对人数";
    return "爆闪 · 开口时阵营未知，不核对人数";
  }
  if (row.refinement === "head-hit")
    return "语音称对手头部中弹 · 不据此推算存活人数";
  if (row.refinement === "head-down")
    return "语音称此前头部中弹的对手已阵亡 · 其余人数未知";
  if (row.refinement === "head-down-review")
    return "待听辨 · 可能在说此前头部中弹的对手已阵亡，未计入人数";
  if (row.refinement === "pair-review")
    return "待听辨 · 可能连报两处地点，未计入人数";
  const damage = "我方用狙打残一人（语音提示）";
  const details = row.damage_hint ? damage + (row.verification.length ? " ｜ " + reportText(row) :
    " · 没有点位，不核对人数") : reportText(row);
  const link = row.count_link;
  if (!link) return details;
  const place = link.location ? regions.get(link.location) : "位置未确定";
  const label = link.status === "linked" ? "同人连报" : "关联待确认，未计入人数";
  const summary = [label, place + " · " + link.count + " 人", "间隔 " + link.gap_ms + " ms"].join(" · ");
  return row.verification.length || row.refinement === "short-side-review" ? summary + " ｜ " + details : summary;
}
function reportText(row) {
  if (row.refinement === "close-review") return "待听辨 · 可能提到小道近点，未计入报点";
  if (row.refinement === "long-repeat-review") return "待听辨 · 可能连喊 A 大，未计入人数";
  if (row.refinement === "drop-review") return "待听辨 · “掉”后人数不清，不核对存活人数";
  if (row.refinement === "dark-review") return "待听辨 · 可能提到暗道，未确认当前位置";
  if (row.refinement === "cover-echo") return "同一人连续提到箱后 · 未确定具体箱子，不核对人数";
  if (row.refinement === "cover-sound-review") return "待听辨 · 可能提到箱后，未确定具体位置";
  if (row.refinement === "cover-review")
    return "待听辨 · 同一人刚说过“箱子后面”，可能指 " + row.text.trim()[0].toUpperCase() +
      " 区箱后，未确定具体箱子，不核对人数";
  if (row.refinement === "sniper-review") return "待听辨 · 可能是“狙一枪”，未确认伤害";
  if (row.refinement === "mid-clear") return "中路报空 · 不计作有人报点";
  if (row.refinement === "flash-request") return "闪光弹沟通 · 不核对人数";
  if (["sniper-hold", "sniper-action"].includes(row.refinement)) return "我方狙击战术 · 不核对人数";
  if (row.refinement === "barrel-review")
    return "油桶待听辨 · 仅提示词复核支持，未计入报点";
  if (row.refinement === "boost-review")
    return "双架待听辨 · 未计入报点";
  if (["smoke-inside", "smoke-edge", "smoke-fade", "boost", "boost-linked"].includes(row.refinement))
    return "战术用语 · 没有固定地图点位，不核对人数";
  if (row.movement) {
    const prefix = row.refinement === "crossing-review" ? "待听辨 · " : "";
    return prefix + "防守方从中门往 B 走 · 可能在沙地、B 包点或附近 · 不核对定点人数";
  }
  if (row.floor_candidate)
    return "短句待听辨 · " + row.floor_candidate + " 与序数或 B 区说法有歧义，未判定楼层或人数";
  if (row.refinement === "short-side-review")
    return "短句待听辨 · A大和A小的识别结果有分歧，未计入报点";
  if (row.refinement === "tentative") return "推测性报点，未确认敌情";
  if (row.refinement === "short-action") return "战术沟通，不核对敌人数";
  if (row.refinement === "site-review")
    return "短句待听辨 · 可能提到 B 区，无法区分指令和报点";
  if (row.refinement === "earlier")
    return (regions.get(row.hint_location) || row.hint_location) + " · 描述此前情况，不核对当前人数";
  if (row.refinement === "ramp-review")
    return "短句待听辨 · “小波”和“斜坡”可能混淆，未计入报点";
  if (row.refinement === "caution")
    return (regions.get(row.hint_location) || row.hint_location) + " · 提醒留意，未确认敌情，不核对人数";
  if (row.hint_location && !row.verification.length)
    return (regions.get(row.hint_location) || row.hint_location) + " · 移动提示，未说明敌我，不核对人数";
  if (row.refinement === "ordinal-review")
    return "短句待听辨 · 序数和 B 层报点容易混淆，未计入报点";
  if (!row.verification.length) return "无结构化报点";
  const reports = row.verification.map((check) => {
    if (check.speaker_hint)
      return "位置推测 · " + check.speaker_hint + " ｜ 说话人近 0.75 秒在附近，未核对敌人数";
    if (check.reason === "location_uncalibrated" && check.detail)
      return [regions.get(check.location), check.detail, "未核对人数"].join(" · ");
    const place = check.scope?.length ? check.speaker_side + " 报中路 · 核对" +
      check.scope.map(id => regions.get(id)).join("、") :
      check.qualified_name === "中路L位" ? "中远L位" :
      check.qualified_name || regions.get(check.location) || check.location;
    if (check.reason === "team_unused") return place + " · " + reasons.team_unused + "，不核对人数";
    const reason = reasons[check.reason] || "数据不足";
    if (check.door_basis) {
      const basis = check.door_basis === "nearby" ? "开口时在 B 门附近" : "按队内习惯";
      return ["“门口”推测为" + place, basis,
        check.reported_count == null ? "人数未知" : "报 " + check.reported_count + " 人",
        check.current_count == null ? reason : "当前 " + check.current_count,
        check.window_min == null ? "" : "前两秒 " + check.window_min + "–" + check.window_max,
        "仅供参考"].filter(Boolean).join(" · ");
    }
    const area = place + "（候选）" + (check.reported_count == null ? "" : " · 报 " + check.reported_count + " 人");
    if (check.broad_warning && check.current_count == null)
      return [area, "只喊区域，未明确包点", reason].join(" · ");
    const claim = check.reported_count == null ? "至少 1 人" : "报 " + check.reported_count + " 人";
    if (check.current_count == null)
      return [place, claim, "无法验证（" + reason + "）", check.detail].filter(Boolean).join(" · ");
    const range = check.window_min == null ? reason :
      "前两秒 " + check.window_min + "–" + check.window_max;
    if (check.flash_warning)
      return [place + "范围仅供参考", "当前 " + check.current_count, range, "不判定投掷位置"].join(" · ");
    if (check.broad_warning)
      return [area, "当前 " + check.current_count, range, "只喊区域，未明确包点"].join(" · ");
    const count = claim + "，" + (check.reported_count == null ?
      (check.minimum_match ? "符合下限" : "未达下限") :
      (check.count_match ? "人数一致" : "人数不一致"));
    return [place, "当前 " + check.current_count, check.position_match ? "位置匹配" : "位置不匹配",
      range, count].join(" · ");
  }).join("；");
  if (row.refinement === "sand-conflict") return reports + "；“沙地”和“杀的”有分歧，未核对沙地";
  return row.refinement === "cutoff-review" ? reports + "；末尾待听辨，第二处未计入" : reports;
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
const refinements = {
    "footsteps": "脚步提醒",
    "number-review": "人数待听辨",
    "clipped-number": "截断报数",
    "door-contact": "门口报点",
    "relative-door": "门口 · 位置推测",
    "short-contact": "短句报点",
    "bomb-sound": "掉包提醒",
    "acoustic-review": "声学候选待听辨",
    "acoustic-name": "短音节复听",
    "acoustic-context": "同人连报复听",
    "acoustic-close": "近点复听",
    "acoustic-exit": "出人复听",
    "close-review": "近点待听辨",
    "top-mid-exit": "中远出点",
    "door-alias": "A 口 · A 门",
    "head-hit": "头部中弹",
    "head-down": "敲头后阵亡",
    "head-down-review": "敲头待听辨",
    "pair-review": "两处地名待听辨",
    "pair-confirmed": "同队连报 · 人数未知",
    "repeat-confirmed": "重复地名复听",
    "place-exclusion": "已排除否定地点",
    "short-vote": "短音复核",
    "close-contact": "近点纠音",
    "count-echo": "重复报数",
    "exit-phonetic": "出点纠音",
    "flash-side": "爆闪 · 按阵营解释",
    "door-count": "中门报数复核",
    "smoke-fade": "烟雾与双架",
    "dark-place": "暗道复听",
    "long-repeat-review": "A 大待听辨",
    "dark-count": "暗道人数",
    "partial-dark": "暗道 · 后半待听辨",
    "landmark-tail": "句末地标",
    "mid-weapons": "中路人数与武器",
    "mid-short": "中路与 A 小",
    "mid-count": "中路人数",
    "weapon-place": "武器报点",
    "route-exit": "出口连报",
    "sand-conflict": "沙地待听辨",
    "home-report": "己方出生点",
    "enemy-down": "对方阵亡提示",
    "drop-review": "阵亡待听辨",
    "dark-review": "暗道待听辨",
    "dark-motion": "暗道动向",
    "cover-sound-review": "箱后待听辨",
    "cover-echo": "箱后连报",
    "cover-review": "箱后待听辨",
    "site-number": "区域人数",
    "mid-box": "中远与 X 箱",
    "l-sniper": "L 位狙",
    "sniper-hit": "狙击伤害提示",
    "sniper-review": "狙一枪待听辨",
    "flash-request": "闪光沟通",
    "mid-clear": "中路报空",
    "sniper-hold": "架狙",
    "sniper-action": "狙击沟通",
    "smoke-inside": "烟里纠音",
    "smoke-edge": "烟边纠音",
    "boost": "双架纠音",
    "boost-linked": "双架 · 队友连报",
    "boost-review": "双架待听辨",
    "barrel-review": "油桶待听辨",
    "mid-burst": "中路连报",
    "sand-motion": "沙地动向",
    "repeat-split": "分区连报",
  "ct-spawn": "CT · 警家",
  "crossing": "中门 → B",
  "crossing-review": "过 B 待听辨",
  "sand-phonetic": "沙地纠音",
  "exit-report": "敌方出点",
  "ramp-motion": "斜坡动向",
  "floor-review": "楼层待听辨",
  "floor-action-review": "楼层待听辨",
  "floor-confirmed": "楼层复核",
  "short-side-review": "A区待听辨",
  "short-action": "A小战术",
  "tentative": "推测",
  "cutoff-review": "末尾待听辨",
  "split-sites": "分区人数",
  "landmark-suffix": "补充点位",
  "site-review": "待听辨",
  "report-before-order": "先报点后指令",
  "short-a-letter": "A小纠错",
  "long-a-letter": "A大纠错",
  "site-letter": "区域提醒",
  "earlier": "此前动向",
  "group-location": "集中报点",
  "site-order": "行动指令",
  "flash-offer": "闪光沟通",
  "ramp-review": "待听辨",
  "caution": "注意点位",
  "pit-motion": "大坑动向",
  "ordinal-review": "待听辨",
  "jump-peek": "术语纠错",
  "short-a-consensus": "小道纠错",
  "remaining-sniper": "狙击提醒",
  "location-chain": "连续报点",
  "box-homophone": "叉箱纠错",
};
function captionStatus(rows, tracks) {
  const summary = rows.length ? [rows.length + " 条字幕"] : [];
  if (tracks?.missing) summary.push("缺少 " + tracks.missing + " 条音轨");
  if (tracks?.no_coverage) summary.push(tracks.no_coverage + " 条音轨未覆盖本回合");
  if (!rows.length && tracks?.no_activity)
    summary.push(tracks.no_activity + " 条音轨未检测到语音");
  return summary.join(" · ") || "当前回合没有字幕";
}
function buildCaptions(rows, tracks) {
  pairUntil = null;
  for (const row of captions) releaseClip(row);
  captions = rows;
  pinnedCaption = activeCaption = null;
  const list = $("caption-list");
  list.replaceChildren();
  displayReport(null);
  $("caption-status").textContent = captionStatus(rows, tracks);
  const reports = rows.filter(r => r.verification.length || r.movement);
  const next = $("next-call");
  next.hidden = !reports.length;
  next.title = "本回合 " + reports.length + " 句报点或过 B 提示，循环跳转到开口前两秒";
  next.onclick = () => {
    if (!ready || !reports.length) return;
    const selected = reports.indexOf(activeCaption);
    const row = selected >= 0 ? reports[(selected + 1) % reports.length] :
      reports.find(r => (r.onset_ms ?? r.start_ms) >= round.start_ms + position) || reports[0];
    row.button.click();
    list.scrollTop = row.button.offsetTop - (list.clientHeight - row.button.offsetHeight) / 2;
  };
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
    const raw = button.querySelector(".raw");
    raw.textContent = row.raw_status === "unavailable"
      ? "（原始转写不可用 · 声学候选评分）"
      : row.raw_text || "（空转写）";
    if (row.selected) raw.title = [row.selected, row.reason].filter(Boolean).join(" · ");
    button.querySelector(".text").textContent = row.text || "";
    if (row.refinement && refinements[row.refinement]) {
      const tag = document.createElement("span");
      tag.className = "revision";
      tag.textContent = refinements[row.refinement];
      tag.title = row.refinement === "number-review" ? "地点已保留，尾音不足以确定人数" :
        row.refinement === "cutoff-review" ? "保留首个点位，第二个点位有分歧" :
        row.movement ? "中门往 B 的方向提示，未确认落点。原字幕：" + row.before_text :
        row.refinement.endsWith("-review") ? "点击听原声，未计入报点" :
        row.hint_location ? "只标出位置，不计入敌情报点" :
        row.text === row.before_text ? "保留原字幕，补充了点位解析" :
        "修正前：" + row.before_text;
      if (row.acoustic) {
        const info = row.acoustic;
        tag.title += "\n" + info.basis + "\n同类候选首位“" + info.candidate + "” · " +
          info.votes + "/2 个模型支持\n领先“" + info.runner + "” " + info.gap.toFixed(2) +
          " 分 · 相对原话等对照 " + info.control.toFixed(2) + " 分（仅供比较）";
      }
      button.querySelector(".audio-state").before(tag);
    }
    if (row.count_link) {
      const tag = document.createElement("span");
      tag.className = "association";
      tag.textContent = row.count_link.status === "linked" ? "连报 " + row.count_link.count + " 人" : "关联待确认";
      button.querySelector(".audio-state").before(tag);
    }
    if (!row.audio_available) button.querySelector(".audio-state").textContent = "缺少音频，无法试听";
    button.title = row.onset_ms == null ? "开口时间未知，从片段起点播放" : "点击跳到开口前 2 秒";
    button.onclick = () => selectCaption(row, true);
    list.append(button);
  }
}
function selectCaption(row, autoplay) {
  const target = row.onset_ms == null ? row.start_ms : row.onset_ms - 2000;
  seek(target - round.start_ms);
  pinnedCaption = activeCaption = row;
  displayReport(row);
  if (autoplay) play(true);
}
function captionPriority(row) {
  if (!row) return -1;
  return row.verification.length || row.movement ? 2 :
    row.damage_hint || row.enemy_down || ["head-hit", "head-down", "bomb-sound"].includes(row.refinement) ? 1 : 0;
}
function renderCaptions(now, seeking = false) {
  let current = null;
  for (const row of captions) {
    const active = now >= row.start_ms && now < row.end_ms;
    if (active && captionPriority(row) >= captionPriority(current)) current = row;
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
  // A click selects its report immediately, even if another voice is
  // audible in the two seconds before this clip. A manual seek clears it.
  if (pinnedCaption && now >= pinnedCaption.end_ms) pinnedCaption = null;
  if (pinnedCaption) current = pinnedCaption;
  else if (activeCaption?.active && captionPriority(activeCaption) === captionPriority(current))
    current = activeCaption;
  if (current && current !== activeCaption) {
    activeCaption = current;
    displayReport(current);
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
  $("smokes").replaceChildren(...(frame?.smokes || []).map(({pos: [cx, cy]}) => {
    const marker = svg("circle", { cx, cy, r: 22, fill: "#dae4ef", "fill-opacity": .45,
      stroke: "#ffffff", "stroke-width": 2, "stroke-dasharray": "4 3" });
    marker.append(svg("title", {}, "录像中的烟雾中心 · 圆圈仅作示意"));
    return marker;
  }));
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
        active.xyz.map(Math.round).join(" / ") + (active.linear_pos ? " · 底图边缘校准" : "");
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
      "data-player": id,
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
        svg("circle", { r: 18, fill: tone, stroke: "#0a111b", "stroke-width": 3 }),
        svg("text", { y: 6.5 }, id.replace(/^p/, "")),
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
  if (pairUntil !== null && position >= pairUntil) {
    position = pairUntil;
    pairUntil = null;
    play(false);
    render();
    return;
  }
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
  $("smokes").replaceChildren();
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
    buildCaptions(rows, round.track_status);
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
  pairUntil = null;
  if (!ready) return;
  position = value;
  pinnedCaption = activeCaption = null;
  displayReport(null);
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
// Local review links use the actual round number and the one-based caption
// index. Keep them in the fragment, with no file paths, names or auto-play.
async function openReviewLink() {
  const params = new URLSearchParams(window.location.hash.slice(1));
  const n = params.get("round");
  const index = match.rounds.findIndex(r => String(r.round) === n);
  await loadRound(index < 0 ? 0 : index, true);
  if (index < 0 || !ready || round !== match.rounds[index]) return;
  const clip = params.get("clip");
  if (!/^[1-9]\d*$/.test(clip) || Number(clip) > captions.length) return;
  const row = captions[Number(clip) - 1];
  selectCaption(row, false);
  const list = $("caption-list");
  list.scrollTop = row.button.offsetTop - (list.clientHeight - row.button.offsetHeight) / 2;
}
async function init() {
  match = await get("/api/match");
  $("match").textContent = match.match;
  const offlineClock = match.sync.verified && match.sync.method === "demo-opus-v1";
  $("sync").textContent = offlineClock ? "DEMO 校时" : match.sync.verified ? "已校时" : "未校时";
  if (offlineClock) $("sync").title =
    "独立解码语音，与录像时钟对齐。四点最大残差 " + Math.max(...match.sync.errors_ms) +
    " ms。未测量游戏客户端的播放延迟。";
  for (const r of match.rounds) $("round").add(new Option("第 " + pad(r.round) + " 回合", r.round));
  try {
    await buildMap();
  } catch (error) {
    $("notice").textContent = error.message;
    return;
  }
  window.addEventListener("hashchange", openReviewLink);
  await openReviewLink();
}
init().catch(() => {
  $("notice").textContent = "无法读取比赛，请检查本地服务与数据。";
});
