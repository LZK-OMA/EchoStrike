"use strict";

// Render API text with textContent. A DEMO filename is local, untrusted input.
const $ = id => document.getElementById(id);
const list = $("matches");
const phaseLabel = {
  queued: "排队中", parsing: "解析地图", extracting: "提取语音",
  recognizing: "识别中", paused: "已暂停", failed: "处理失败", complete: "已完成",
};
const working = new Set(["queued", "parsing", "extracting", "recognizing"]);
const stages = {loading:"加载模型", initial:"语音转写", review:"复听核对", terms:"术语复核", domain:"报点复核"};
const controls = {
  pause: ["暂停识别", "pause"], resume: ["继续识别", "play"], retry: ["重试", "retry"],
};
const pending = new Set();
const records = new Map();
let items = [];
let readOnly = true; // Do not accept drops before the server confirms its mode.
let connected = null;
let uploading = false;
let noticeTimer, refreshTimer, requestVersion = 0;

function el(tag, cls = "", text = "") {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== "") node.textContent = text;
  return node;
}

function icon(name, spin = false) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", spin ? "icon spin" : "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}

function duration(ms) {
  if (!ms || ms < 0) return "—";
  const total = Math.round(ms / 1000);
  const units = [Math.floor(total / 60) % 60, total % 60];
  if (total >= 3600) units.unshift(Math.floor(total / 3600));
  return units.map(n => String(n).padStart(2, "0")).join(":");
}

const watchPath = item => "/watch/" + encodeURIComponent(item.id) + "/";

function notify(text, warning = false, item = null) {
  const node = $("message");
  node.classList.toggle("warning", warning);
  node.replaceChildren(icon(warning ? "warning" : "check"), el("span", "", text));
  if (item?.playable) {
    const link = el("a", "", "进入复盘");
    link.href = watchPath(item);
    link.title = "进入复盘 · " + item.title;
    link.setAttribute("aria-label", link.title);
    link.append(icon("arrow"));
    node.append(link);
  }
  $("notification").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => {
    if (!$("notification").matches(":focus-within, :hover")) $("notification").hidden = true;
  }, warning ? 8500 : 5500);
}

function heading(item) {
  const title = el("h3", "match-title", item.title || "未命名比赛");
  title.title = title.textContent;
  const imported = item.origin === "upload" && item.created > 0 ? new Date(item.created * 1000) : null;
  if (imported) title.title += "\n导入于 " + imported.toLocaleString("zh-CN");
  const thumb = el("div", item.playable ? "thumb" : "thumb no-map");
  thumb.setAttribute("aria-hidden", "true");
  thumb.append(el("span", "thumb-name", item.playable ? "DUST II" : "DEMO"));
  const meta = el("div", "metadata");
  if (!item.playable) {
    meta.append(imported ? "导入于 " + imported.toLocaleDateString("zh-CN", {month: "2-digit", day: "2-digit"}) : "本地录像");
  } else if (item.duration_ms > 0) {
    meta.append(icon("clock"), duration(item.duration_ms));
    meta.title = "比赛时长";
  } else {
    meta.append("Dust II");
  }
  if (item.playable && !item.verified) {
    const badge = el("span", "not-synced", "未校时");
    badge.title = "可观看地图、字幕和原声，暂不核对报点人数";
    meta.append(badge);
  }
  const name = el("div", "name-group");
  name.append(title, meta);
  const box = el(item.playable ? "a" : "div", "match-heading");
  if (item.playable) {
    box.href = watchPath(item);
    box.setAttribute("aria-label", "打开比赛 · " + title.textContent);
  }
  box.append(thumb, name);
  return box;
}

function stat(label, value) {
  const number = el("div", "stat");
  const missing = value == null;
  number.classList.toggle("unknown", missing);
  number.setAttribute("aria-label", label + (missing ? "待生成" : value));
  number.append(el("small", "", label), missing ? "—" : value.toLocaleString("zh-CN"));
  return number;
}

function chart(item) {
  const box = el("div", "chart");
  box.setAttribute("role", "group");
  box.setAttribute("aria-label", "各回合报点分布。使用方向键选择回合，按回车进入复盘");
  const rounds = item.round_status || [];
  if (!rounds.length || !item.playable) {
    box.append(el("span", "no-data", item.phase === "failed" ? "暂无数据" : "等待语音"));
    return box;
  }
  const peak = Math.max(1, ...rounds.map(r => r.state === "ready" ? r.calls : 0));
  for (const r of rounds) {
    const bar = el("a", "bar");
    bar.href = watchPath(item) + "#round=" + r.round;
    bar.dataset.round = r.round;
    // Avoid adding every round in a long match to the tab order.
    bar.tabIndex = r === rounds[0] ? 0 : -1;
    const done = r.state === "ready";
    const caption = done ? r.calls + " 处报点" + (r.alerts != null ? " · " + r.alerts + " 段提醒" : "") :
      r.state === "recognizing" ? "识别中" : r.state === "failed" ? "识别失败" : "待识别";
    bar.setAttribute("aria-label", "第 " + r.round + " 回合 · " + caption);
    if (done) {
      bar.style.setProperty("--h", Math.max(10, Math.round(100 * r.calls / peak)) + "%");
      bar.classList.toggle("zero", !r.calls);
    } else {
      bar.classList.add(r.state === "recognizing" ? "recognizing" : "pending");
    }
    box.append(bar);
  }
  return box;
}

function statusCell(item) {
  const tray = el("div", "tray");
  const status = el("div", "status");
  const label = el("div", "status-line");
  if (item.phase === "complete") label.append(icon("check"));
  else if (item.phase === "failed") label.append(icon("warning"));
  else if (item.phase === "paused") label.append(icon("pause"));
  else if (item.phase === "queued") label.append(icon("clock"));
  else label.append(icon("loading", true));
  const finishing = item.phase === "paused" && item.current?.length;
  const detail = item.phase === "recognizing" && stages[item.stage];
  label.append(finishing ? "暂停中" : detail || phaseLabel[item.phase] || "等待状态");
  status.append(label);
  if (item.rounds && ["paused", "recognizing", "queued"].includes(item.phase)) {
    const done = Math.min(item.rounds, item.ready || 0);
    const line = el("div", "recognition-progress");
    line.style.setProperty("--done", (done / item.rounds * 100) + "%");
    status.title = "已完成 " + done + " / " + item.rounds + " 回合";
    if (item.clips && item.recognized != null) {
      status.title += "，已识别 " + item.recognized + " / " + item.clips + " 段语音";
    }
    if (item.current?.length) {
      status.title += "，正在处理第 " + item.current.join("、") + " 回合";
      if (item.started) status.title += "，本批开始于 " + new Date(item.started*1000).toLocaleTimeString("zh-CN");
    }
    status.append(el("span", "progress-detail", done + "/" + item.rounds), line);
  }
  tray.append(status);
  const command = item.phase === "failed" ? "retry" :
    item.phase === "paused" ? "resume" :
    ["queued", "extracting", "recognizing"].includes(item.phase) ? "pause" : null;
  if (command) {
    const [title, symbol] = controls[command];
    const button = el("button", "icon-button");
    button.type = "button";
    button.dataset.action = command;
    button.title = title;
    button.setAttribute("aria-label", title + " · " + item.title);
    // Keep keyboard focus while the pending set blocks repeated requests.
    const busy = pending.has(item.id);
    if (busy) button.setAttribute("aria-disabled", "true");
    button.append(busy ? icon("loading", true) : icon(symbol));
    tray.append(button);
  }
  return tray;
}

function watchButton(item) {
  if (!item.playable) {
    return el("span", "enter unavailable", item.phase === "failed" ? "暂无回放" : "地图准备中");
  }
  const link = el("a", "enter");
  link.href = watchPath(item);
  link.setAttribute("aria-label", "进入复盘 · " + item.title);
  link.append(icon("play"), "进入复盘");
  return link;
}

function record(item) {
  const outer = el("article", "record state-" + item.phase);
  outer.dataset.id = item.id;
  const row = el("div", "record-body row-grid");
  const done = item.phase === "complete";
  const clips = item.clips || done ? item.clips : null;
  const calls = item.ready || done ? item.calls : null;
  const voices = stat("语音片段", clips);
  if (item.audio_info?.players) {
    const {tracks, players} = item.audio_info;
    voices.title = "录像包含 " + tracks + " / " + players + " 名玩家的音轨，已识别 " + item.recognized + " 段语音。";
  }
  const locations = stat("战术报点", calls);
  if (calls != null && item.alerts != null) {
    locations.title = "已识别 " + calls + " 处报点，同一句多处分别计数。含方向等提醒的语音共 " + item.alerts + " 段。";
  }
  row.append(
    heading(item),
    stat("回合", item.rounds || null),
    voices,
    locations,
    chart(item), statusCell(item), watchButton(item),
  );
  outer.append(row);
  if (item.error) outer.append(el("p", "task-error", item.error));
  return outer;
}

function stateMessage(loading, filtered) {
  const empty = $("empty");
  const title = loading ? "正在读取比赛库…" : !connected ? "暂时无法读取比赛" :
    filtered ? "没有符合条件的比赛" : "还没有比赛，导入录像后就可以在这里复盘。";
  if (empty.dataset.title === title) return;
  empty.dataset.title = title;
  empty.replaceChildren(icon(loading ? "loading" : filtered ? "search" : "stack", loading), el("p", "", title));
  if (filtered && connected) {
    const reset = el("button", "", "清除筛选");
    reset.type = "button";
    reset.onclick = () => {
      resetFilters();
      render();
      $("search").focus();
    };
    empty.append(reset);
  }
}

function resetFilters() {
  $("search").value = "";
  $("filter").value = "all";
}

function focusRound(bar) {
  const chart = bar.parentElement;
  for (const b of chart.children) b.tabIndex = b === bar ? 0 : -1;
  bar.focus({preventScroll: true});
}

function render() {
  const query = $("search").value.trim().toLocaleLowerCase("zh-CN");
  const filter = $("filter").value;
  const filtered = query !== "" || filter !== "all";
  $("count").textContent = connected === null ? "—" : String(items.length);
  const current = new Set(items.map(item => item.id));
  for (const [id, {node}] of records) {
    if (!current.has(id)) {
      node.remove();
      records.delete(id);
    }
  }
  let visible = 0;
  let cursor = list.firstElementChild;
  for (const item of items) {
    const match = (filter === "all" || (filter === "working" ? working.has(item.phase) : item.phase === filter)) &&
      (item.title + " " + item.id + " dust ii 沙二").toLocaleLowerCase("zh-CN").includes(query);
    const key = JSON.stringify(item) + pending.has(item.id);
    let entry = records.get(item.id);
    if (!entry || entry.key !== key) {
      const old = entry?.node;
      const node = record(item);
      const active = document.activeElement;
      const restore = old?.contains(active);
      if (old) {
        if (old === cursor) cursor = node;
        old.replaceWith(node);
      }
      entry = {node, key};
      records.set(item.id, entry);
      if (restore && match) {
        const dest = active.dataset.round
          ? Array.from(node.querySelectorAll(".bar")).find(b => b.dataset.round === active.dataset.round)
          : node.querySelector(active.matches("button") ? "button:enabled" : active.matches(".match-heading") ? "a.match-heading" : "a.enter");
        if (dest?.dataset.round) focusRound(dest);
        else (dest || node.querySelector("a.enter"))?.focus({preventScroll: true});
      }
    }
    if (cursor !== entry.node) list.insertBefore(entry.node, cursor);
    cursor = entry.node.nextElementSibling;
    entry.node.hidden = !match;
    if (match) visible += 1;
  }
  $("empty").hidden = visible > 0;
  if (!visible) stateMessage(connected === null, filtered);
}

function showLibraryMode(offline) {
  readOnly = offline;
  for (const name of ["copy", "help", "help-note"]) {
    $("import-" + name).hidden = offline;
    $("replay-" + name).hidden = !offline;
  }
  $("file").disabled = offline;
  $("drop-area").setAttribute("aria-labelledby", offline ? "replay-title" : "heading");
  if (!offline) return;
  const sample = items.length === 1 && items[0].origin === "sample";
  $("replay-title").textContent = sample ? "模拟回合复盘" : "离线比赛复盘";
  const rounds = items.reduce((sum, m) => sum + m.rounds, 0);
  const clips = items.reduce((sum, m) => sum + m.recognized, 0);
  $("replay-summary").textContent = sample
    ? "虚构玩家轨迹 · 预设字幕 · 合成测试音"
    : items.length + " 场比赛 · " + rounds + " 个回合 · " + clips.toLocaleString("zh-CN") + " 段语音";
  const first = items.find(m => m.playable);
  $("play-replay").disabled = !first;
  $("play-replay").onclick = () => { if (first) location.assign(watchPath(first)); };
}

function networkState(online) {
  if (connected === online) return;
  connected = online;
  $("connection").className = "connection " + (online ? "online" : "offline");
  $("connection").textContent = online ? "本地服务在线" : "本地服务离线";
  $("offline").hidden = online;
}

async function api(path, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 12000);
  try {
    const response = await fetch(path, {cache: "no-store", ...options, signal: controller.signal});
    // A running older server can serve the updated page before it has this route.
    if (path === "/api/resources" && response.status === 404) return {missing: []};
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "服务暂时无法处理这项请求");
    return result;
  } finally {
    clearTimeout(timeout);
  }
}

function scheduleRefresh() {
  clearTimeout(refreshTimer);
  if (closedByUser) return;
  refreshTimer = setTimeout(refresh, document.hidden ? 15000 : 2000);
}

let closedByUser = false;

async function refresh() {
  if (closedByUser) return;
  clearTimeout(refreshTimer);
  const version = ++requestVersion;
  try {
    const result = await api("/api/library");
    if (version !== requestVersion) return;
    if (!Array.isArray(result.items)) throw new Error("缺少比赛记录");
    items = result.items;
    showLibraryMode(result.offline === true);
    networkState(true);
  } catch {
    if (version !== requestVersion) return;
    networkState(false);
  }
  render();
  scheduleRefresh();
}

function upsert(item) {
  requestVersion += 1;
  const index = items.findIndex(it => it.id === item.id);
  if (index === -1) items.unshift(item);
  else items[index] = item;
  networkState(true);
  scheduleRefresh();
}

async function control(id, command) {
  if (!controls[command] || pending.has(id)) return;
  pending.add(id);
  render();
  try {
    const updated = await api("/api/library/" + encodeURIComponent(id) + "/" + command, {
      method: "POST",
      headers: {"X-EchoStrike": "1", "Content-Type": "application/json"},
      body: "{}",
    });
    upsert(updated);
    const text = updated.phase === "complete" ? "这场比赛已完成识别。" : command === "pause"
      ? updated.current?.length ? "当前批次结束后暂停识别。" : "已暂停后台识别。"
      : command === "resume" ? "已继续识别。" : "已重新提交处理。";
    notify(text);
  } catch (e) {
    notify(e.name === "Error" ? e.message : "操作未完成，请检查本地服务并重试。", true);
  } finally {
    pending.delete(id);
    render();
    refresh();
  }
}

function showMissingResources(missing) {
  const panel = $("resource-warning");
  const names = $("missing-resources");
  names.replaceChildren(...missing.map(name => el("li", "", name)));
  panel.hidden = false;
  panel.scrollIntoView({block: "nearest"});
}

function sendFile(file) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload?name=" + encodeURIComponent(file.name));
    xhr.responseType = "json";
    xhr.timeout = 10 * 60 * 1000;
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.setRequestHeader("X-EchoStrike", "1");
    xhr.upload.onprogress = event => {
      if (!event.lengthComputable || !event.total) return;
      const pct = Math.min(100, Math.floor(event.loaded / event.total * 100));
      $("upload-progress").value = pct;
      $("percent").textContent = pct === 100 ? "校验录像中…" : "正在上传 " + pct + "%";
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300 && xhr.response?.item) resolve(xhr.response);
      else if (Array.isArray(xhr.response?.missing) && xhr.response.missing.length) resolve(xhr.response);
      else reject(new Error(xhr.response?.error || "导入失败，请检查文件后重试。"));
    };
    xhr.onerror = () => reject(new Error("上传中断，请检查本地服务并重试。"));
    xhr.ontimeout = () => reject(new Error("上传超时，请重新选择文件。"));
    xhr.send(file);
  });
}

async function upload(files) {
  clearDrag();
  if (closedByUser) return;
  if (uploading) return notify("正在准备或上传录像，请稍候。", true);
  if (!files.length) return;
  if (files.length !== 1) return notify("一次只能导入一场比赛。", true);
  const file = files[0];
  if (!/\.(dem|zip)$/i.test(file.name)) return notify("请选择 .dem 录像或单场 .zip 压缩包。", true);
  if (!file.size) return notify("这个文件为空，请重新选择。", true);
  if (file.size > 2 ** 30) return notify("文件超过 1 GiB，无法导入。", true);
  uploading = true;
  $("choose").disabled = true;
  $("notification").hidden = true;
  $("resource-warning").hidden = true;
  $("filename").textContent = file.name;
  $("percent").textContent = "正在检查本地资源…";
  $("upload-progress").value = 0;
  $("transfer").hidden = false;
  $("choose").parentNode.hidden = true;
  try {
    const resources = await api("/api/resources").catch(() => null);
    if (closedByUser) return;
    if (!Array.isArray(resources?.missing)) {
      return notify("无法检查本地资源，录像尚未上传。请确认本地服务已开启后重试。", true);
    }
    if (resources.missing.length) return showMissingResources(resources.missing);
    $("percent").textContent = "上传中 0%";
    const {item, duplicate, missing} = await sendFile(file);
    if (missing?.length) return showMissingResources(missing);
    upsert(item);
    resetFilters();
    render();
    const card = records.get(item.id).node;
    card.classList.remove("highlight");
    requestAnimationFrame(() => {
      card.classList.add("highlight");
      card.scrollIntoView({block: "nearest", behavior: "instant"});
      if (document.activeElement === document.body) {
        card.querySelector("a.enter")?.focus({preventScroll: true});
      }
    });
    if (duplicate) {
      const name = Array.from(item.title || "未命名比赛");
      const brief = name.length > 24 ? name.slice(0, 23).join("") + "…" : name.join("");
      notify("录像已在库中，已定位到原记录「" + brief + "」。", false, item);
    } else {
      notify("已导入录像，地图就绪后即可复盘。", false, item);
    }
  } catch (e) {
    notify(e.message || "导入失败，请稍后重试。", true);
  } finally {
    uploading = false;
    $("choose").disabled = closedByUser;
    $("transfer").hidden = true;
    $("choose").parentNode.hidden = false;
    refresh();
  }
}

function clearDrag() {
  $("drop-area").classList.remove("dragging");
}

$("choose").onclick = () => $("file").click();
$("file").onchange = event => {
  const files = Array.from(event.target.files);
  event.target.value = "";
  if (files.length) upload(files);
};
$("open-help").onclick = () => {
  $("stop-message").textContent = "";
  $("stop-server").textContent = "退出本地服务";
  $("stop-server").disabled = closedByUser;
  $("help").showModal();
};
$("stop-server").onclick = async () => {
  const btn = $("stop-server");
  if (btn.textContent !== "确认退出") {
    btn.textContent = "确认退出";
    $("stop-message").textContent = readOnly ? "这会关闭离线比赛库。重新运行启动命令即可打开。" :
      "这会关闭当前比赛库，已保存的结果会保留。再次双击启动网页即可打开。";
    return;
  }
  btn.disabled = true;
  try {
    const result = await api("/api/stop", {method:"POST",headers:{"X-EchoStrike":"1"}});
    if (!result.stopped) throw new Error("本地服务未退出，请稍后重试。");
    closedByUser = true;
    ++requestVersion;
    clearTimeout(refreshTimer);
    $("help").close();
    networkState(false);
    $("offline").replaceChildren(el("span", "", readOnly ? "服务已退出，重新运行启动命令可再次打开。" :
      "服务已退出，复盘结果已保留。双击启动网页可再次打开。"));
    $("play-replay").disabled = true;
    $("choose").disabled = true;
    list.inert = true;
  } catch (err) {
    $("stop-message").textContent = err.message;
    btn.disabled = false;
    btn.textContent = "退出本地服务";
  }
};
$("close-help").onclick = () => $("help").close();
$("help").onclick = event => {
  if (event.target !== $("help")) return;
  const box = $("help").getBoundingClientRect();
  if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) {
    $("help").close();
  }
};
$("dismiss").onclick = () => { $("notification").hidden = true; };
$("dismiss-resources").onclick = () => {
  $("resource-warning").hidden = true;
  $("choose").focus();
};
$("search").oninput = render;
$("filter").onchange = render;
$("reconnect").onclick = refresh;
list.addEventListener("click", event => {
  const button = event.target.closest("button[data-action]");
  if (button) control(button.closest("[data-id]").dataset.id, button.dataset.action);
});
list.addEventListener("keydown", event => {
  const bar = event.target.closest(".bar");
  if (!bar) return;
  const chart = bar.parentElement;
  let next;
  if (event.key === "ArrowLeft") next = bar.previousElementSibling;
  if (event.key === "ArrowRight") next = bar.nextElementSibling;
  if (event.key === "Home") next = chart.firstElementChild;
  if (event.key === "End") next = chart.lastElementChild;
  if (next) {
    event.preventDefault();
    focusRound(next);
  }
});

window.addEventListener("dragover", event => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  if (readOnly) {
    event.dataTransfer.dropEffect = "none";
    return;
  }
  event.dataTransfer.dropEffect = uploading ? "none" : "copy";
  if (!uploading && !$("help").open) $("drop-area").classList.add("dragging");
});
window.addEventListener("dragleave", event => { if (!event.relatedTarget) clearDrag(); });
window.addEventListener("drop", event => {
  event.preventDefault();
  clearDrag();
  if (readOnly) return notify("当前比赛库不接收新录像。", true);
  if (!$("help").open) upload(Array.from(event.dataTransfer.files));
});
window.addEventListener("blur", clearDrag);
window.addEventListener("pageshow", event => { if (event.persisted) refresh(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
refresh();
