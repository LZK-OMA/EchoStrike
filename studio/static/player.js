"use strict";

// Keep the original map, playback clock, clip player and report verifier together.
// Scope only the three legacy data URLs to the match shown in this tab.
(() => {
  const id = location.pathname.match(/^\/watch\/([a-z0-9_-]+)\/?$/i)?.[1];
  if (!id) return;
  const root = "/watch/" + id;
  const infoUrl = "/api/library/" + id;
  const request = window.fetch.bind(window);
  window.fetch = (url, options) => {
    if (typeof url === "string" && /^\/(?:api\/(?:match$|round\/)|audio\/)/.test(url)) {
      url = root + url;
    }
    return request(url, options);
  };

  // app.js owns the playback state. Both deferred scripts have run at this point.
  document.addEventListener("DOMContentLoaded", () => {
    Object.assign(refinements, {
      "team-cover-order": "队友指令", "long-follow": "同人追报", "long-contact": "报点提醒"
    });
    const baseVerification = verificationText;
    verificationText = row => {
      if (row?.refinement === "team-cover-order") return "说话人负责断后，提醒队友先走 · 未报敌情";
      if (row?.refinement === "long-follow") {
        return "同人追报 · 间隔 " + row.dialogue.gap_ms + " ms ｜ " + reportText(row);
      }
      return baseVerification(row);
    };
    const phaseNames = {
      parsing: "正在解析", extracting: "提取语音", queued: "排队中", recognizing: "AI 识别中",
      paused: "已暂停", failed: "处理失败", complete: "识别完成", offline: "重新连接中"
    };
    const roundNames = {
      waiting: "等待分轨", queued: "等待识别", recognizing: "正在识别", ready: "识别完成", failed: "识别失败"
    };
    const stages = {loading:"加载模型", initial:"语音转写", review:"复听核对", terms:"术语复核", domain:"报点复核"};
    const states = new Map();
    const selectors = new Map();
    let item, seenRound = -1, shownRevision, fetchingRevision, timer, toastTimer, sequence = 0;
    let pending = false, offline = false, priorityGeneration = -1, pendingLink;
    const state = () => states.get(round?.round);
    const finished = () => state()?.state === "ready";
    const canPrioritize = () => !!item && !offline && ["waiting", "queued"].includes(state()?.state)
      && !["complete", "paused", "failed"].includes(item.phase);
    const update = (el, text) => {
      if (el.textContent !== text) el.textContent = text;
    };
    function toast(message) {
      clearTimeout(toastTimer);
      update($("toast"), message);
      $("toast").hidden = false;
      toastTimer = setTimeout(() => { $("toast").hidden = true; }, 3600);
    }

    function showProgress() {
      if (!item && !offline) return;
      const phase = offline ? "offline" : item.phase;
      $("analysis").dataset.state = phase;
      const finishing = phase === "paused" && item.current?.length;
      const detail = phase === "recognizing" && stages[item?.stage];
      const progressText = detail && item.current?.length && innerWidth >= 900
        ? "第 " + item.current.join("、") + " 回合 · " + detail : detail;
      update($("phase-status"), finishing ? "暂停中" : progressText || phaseNames[phase] || "准备中");
      update($("amount"), item?.rounds ? item.ready + "/" + item.rounds + " 回合" : "");
      $("analysis").title = item?.error || (item?.current?.length
        ? "正在识别第 " + item.current.join("、") + " 回合" : "完成语音识别的回合数");
      if (item?.started) {
        const seconds = Math.max(0, Math.floor(Date.now()/1000 - item.started));
        $("analysis").title += "，本回合已用 " + Math.floor(seconds/60) + " 分 " + seconds%60 + " 秒";
      }
      const progress = $("progress");
      progress.hidden = !item?.rounds || ["complete", "offline"].includes(phase);
      if (!progress.hidden) {
        progress.max = item.rounds;
        progress.value = item.ready;
      }
      const toggle = $("job-toggle");
      toggle.hidden = ["complete", "offline"].includes(phase);
      const failed = phase === "failed";
      const paused = phase === "paused";
      toggle.dataset.action = failed ? "retry" : paused ? "resume" : "pause";
      update(toggle, failed ? "重试" : paused ? "继续识别" : "暂停识别");
      toggle.title = failed ? "重试未完成的处理" : paused ? "继续处理未完成的回合" : "当前批次完成后暂停 AI 识别";
      toggle.disabled = pending;
      if (item?.title) {
        update($("match-title"), item.title);
        $("match-title").title = item.title;
        const title = item.title + " · EchoStrike";
        if (document.title !== title) document.title = title;
      }
    }

    function showRounds(center = false) {
      if (!match?.rounds || !$("round").options.length) return;
      const strip = $("round-strip");
      if (!selectors.size) {
        for (const [index, r] of match.rounds.entries()) {
          const button = document.createElement("button");
          button.className = "round-number";
          button.textContent = pad(r.round);
          button.dataset.round = r.round;
          button.onclick = () => {
            if (round === r && ready) {
              if (canPrioritize()) promote(true);
              return;
            }
            loadRound(index);
          };
          selectors.set(r.round, button);
          strip.append(button);
        }
        $("round").disabled = false;
      }
      for (const [number, button] of selectors) {
        const info = states.get(number);
        const label = "第 " + number + " 回合";
        const suffix = info ? " · " + (roundNames[info.state] || "准备中") +
          (info.clips != null ? " · " + info.clips + " 段语音" : "") +
          (info.state === "ready" ? " · " + info.calls + " 处报点" : "") : "";
        if (button.title !== label + suffix) {
          button.title = label + suffix;
          button.setAttribute("aria-label", label + suffix);
          button.dataset.status = info?.state || "";
        }
        const current = round?.round === number;
        if (current !== button.hasAttribute("aria-current")) {
          if (current) button.setAttribute("aria-current", "true");
          else button.removeAttribute("aria-current");
        }
        if (current && center && strip.scrollWidth > strip.clientWidth) {
          const left = button.getBoundingClientRect().left - strip.getBoundingClientRect().left;
          strip.scrollLeft += left - (strip.clientWidth - button.offsetWidth) / 2;
        }
      }
    }

    function showQueue() {
      const current = state();
      const canPromote = canPrioritize();
      const queuedHere = item?.priority === round?.round;
      $("queue").hidden = !current || current.state === "ready";
      $("prioritize").hidden = !canPromote || queuedHere;
      $("prioritize").disabled = pending;
      if (!$("queue").hidden) {
        const status = offline ? "正在重新连接本机服务" :
          current.state === "recognizing" ? "本回合正在识别，字幕将自动更新" :
          item.phase === "failed" || current.state === "failed" ? item.error || "本回合识别失败，可在顶部重试" :
          item.phase === "paused" ? "识别已暂停，已生成的地图可照常回放" :
          queuedHere ? "已优先安排本回合，完成后自动更新字幕" :
          current.state === "waiting" ? "正在提取语音，可先观看地图" : "本回合等待识别";
        update($("this-status"), status);
      }
      const onlyCalls = enabled("call-filter");
      const tracks = current?.track_status || round?.track_status;
      const empty = !captions.length || (onlyCalls && !captions.some(hasReport));
      $("caption-list").hidden = empty;
      $("empty").hidden = !empty;
      if (empty) {
        const text = onlyCalls && captions.length
          ? ["本回合暂无报点提醒", "切回全部字幕可试听队内语音"]
          : current && !finished()
            ? ["字幕尚未生成", "地图回放和回合切换不受影响"]
            : [tracks?.no_activity ? "本回合未检测到语音" : "本回合没有可用语音", "可以继续回放地图或切换回合"];
        update($("empty-title"), text[0]);
        update($("empty-message"), text[1]);
      }
      if (!captions.length && match?.sync.verified) {
        update($("verification"), finished() ? "本回合没有可核对的语音" : "语音识别完成后自动核对报点");
      }
      const statusText = $("caption-status");
      statusText.hidden = !ready || (!finished() && !captions.length) ||
        (!tracks?.missing && !tracks?.no_coverage && !!captions.length);
      if (!statusText.hidden) {
        const summary = captionStatus(captions, tracks);
        update(statusText, captions.some(c => c.pending) ? summary.replace(" 条字幕", " 段语音") : summary);
      }
      $("raw-filter").disabled = !captions.length || captions.every(c => c.pending);
    }

    function teamSpeaking() {
      const active = new Set(captions.filter(c => c.active).map(c => c.speaker));
      for (const [speaker, button] of cards) button.toggleAttribute("data-speaking", active.has(speaker));
      if (activeCaption?.pending) update($("verification"), "该语音仍在等待识别，完成后自动更新报点。");
    }
    function addLabels(row) {
      const button = row.button;
      const side = sides.get(row.speaker);
      button.style.setProperty("--team", side === "CT" ? "var(--ct)" : side === "T" ? "var(--t)" : "var(--dim)");
      const speaker = row.speaker ? row.speaker.toUpperCase() : "团队";
      update(button.querySelector(".speaker"), side ? side + " · " + speaker : speaker);
      const tags = document.createElement("span");
      tags.className = "tag-list";
      function tag(text) {
        const badge = document.createElement("span");
        badge.className = "call-tag";
        badge.textContent = text;
        tags.append(badge);
      }
      // Only display what was reported here. The on-map counts remain in the verifier.
      for (const check of row.verification) {
        if (row.place_hints?.length && ["car", "yellow_car"].includes(check.location)) continue;
        const location = check.speaker_hint || check.qualified_name || regions.get(check.location) || check.location;
        const area = check.broad_warning && ({site_a: "A 区", site_b: "B 区"})[check.location];
        const place = area || (location === "中路L位" ? "中远L位" : location);
        const prefix = check.door_basis || check.speaker_hint ? "推测 " : check.broad_warning ? "候选 " : "";
        const sniper = row.sniper_location === check.location;
        const count = check.reported_count == null ? (sniper ? "至少 1 人" : "人数未知") : check.reported_count + " 人";
        tag(prefix + place + (sniper ? "有狙" : check.flash_warning ? "闪光提醒" : "") + " · " + count);
      }
      if (row.movement) {
        const prefix = row.movement.inferred ? "推测 " : "";
        const count = Number.isInteger(row.movement.count) ? row.movement.count + " 人" : "";
        tag(prefix + count + "往 B 移动");
      }
      if (row.smoke_hint) {
        const {pos, count} = row.smoke_hint;
        tag((pos ? "推测烟雾附近" : "烟雾位置待确认") + " · " + (count == null ? "人数未知" : count + " 人"));
      }
      for (const hint of row.place_hints || []) {
        const place = !hint.pos ? (hint.source || "位置") + "待确认" :
          (hint.inferred ? "推测 " : "") + (hint.name || hint.source);
        tag(place + " · " + (hint.count == null ? "人数未知" : hint.count + " 人"));
      }
      if (row.sound_warning && row.refinement !== "footsteps") tag(footstepsLabel(row));
      tags.append(...button.querySelectorAll(".revision, .association"));
      if (tags.childElementCount) button.querySelector(".audio-state").before(tags);
      const label = button.querySelector(".text");
      if (row.pending || !label.textContent.trim()) {
        label.textContent = row.pending ?
          (row.audio_available ? "原声可试听 · 等待字幕" : "等待字幕") : "未识别出文字";
        if (row.pending) button.querySelector(".raw").hidden = true;
        label.classList.add("muted-copy");
      }
    }
    function scrollToCurrent() {
      const list = $("caption-list");
      const button = activeCaption?.button;
      if (button && !button.hidden)
        list.scrollTop = button.offsetTop - (list.clientHeight - button.offsetHeight) / 2;
    }
    function filter(onlyCalls) {
      $("call-filter").setAttribute("aria-pressed", String(onlyCalls));
      $("all-filter").setAttribute("aria-pressed", String(!onlyCalls));
      for (const row of captions) row.button.hidden = onlyCalls && !hasReport(row);
      $("caption-list").scrollTop = 0;
      showQueue();
      scrollToCurrent();
    }
    function annotate() {
      const marks = $("speech-ticks");
      marks.replaceChildren();
      for (const row of captions) {
        addLabels(row);
        const tick = document.createElement("span");
        if (hasReport(row)) tick.className = "call";
        tick.title = (hasReport(row) ? "报点提醒" : "语音片段") + " · " +
          format((row.onset_ms ?? row.start_ms) - round.start_ms) + " · 点击试听";
        tick.onclick = event => {
          event.stopPropagation();
          if (!hasReport(row) && enabled("call-filter")) filter(false);
          row.button.click();
          scrollToCurrent();
        };
        const start = Math.max(0, row.start_ms - round.start_ms);
        const end = Math.min(duration, row.end_ms - round.start_ms);
        tick.style.left = 100 * start / duration + "%";
        tick.style.width = 100 * Math.max(0, end - start) / duration + "%";
        marks.append(tick);
      }
      $("track").title = "灰色为语音片段，橙色为报点或位置提醒";
      update($("all-count"), String(captions.length));
      update($("call-count"), String(captions.filter(hasReport).length));
      $("sync").dataset.verified = String(match.sync.verified);
      $("unsynced").hidden = !!match.sync.verified;
      teamSpeaking();
      filter(enabled("call-filter"));
    }

    function revision() {
      const info = state();
      if (!info || (info.state !== "ready" && !info.clips)) return null;
      return [generation, info.state === "ready" ? "final" : "audio", info.clips, info.calls].join(":");
    }

    // Audio callbacks close over their row object. Reuse it when a transcript
    // arrives for the same WAV so the original player keeps speaking mid-clip.
    function keepAudio(rows) {
      const loaded = new Map(captions.filter(c => c.clip && c.pending).map(c => [c.id, c]));
      if (!loaded.size) return;
      const kept = new Set();
      for (const [i, row] of rows.entries()) {
        const previous = loaded.get(row.id);
        if (!previous || !row.audio_available || row.audio !== previous.audio ||
            row.start_ms !== previous.start_ms || row.end_ms !== previous.end_ms) continue;
        rows[i] = Object.assign(previous, {pending: false, active: undefined, raw_status: null}, row);
        kept.add(previous);
      }
      // buildCaptions releases all previous clips that were not transferred.
      captions = captions.filter(row => !kept.has(row));
    }

    // Only replace captions when the selected round gains audio or a final result.
    // Keep the frame buffer, clock, selected player and playback state intact.
    async function refreshCaptions() {
      const key = revision();
      if (!ready || !key || key === shownRevision || key === fetchingRevision) return;
      const info = state();
      if ((info.clips == null || info.clips === captions.length) &&
          (!finished() || !captions.some(c => c.pending))) {
        shownRevision = key;
        return;
      }
      fetchingRevision = key;
      const roundId = round.round;
      try {
        const rows = await get("/api/round/" + roundId + "/verification");
        if (!ready || key !== revision() || roundId !== round.round) return;
        if (info.clips != null && rows.length !== info.clips) return;
        if (finished() && rows.some(row => row.pending)) return;
        const selectedId = activeCaption?.id;
        const pinnedId = pinnedCaption?.id;
        const stopAt = pairUntil;
        const scroll = $("caption-list").scrollTop;
        keepAudio(rows);
        buildCaptions(rows, state()?.track_status || round.track_status);
        activeCaption = rows.find(c => c.id === selectedId) || null;
        pinnedCaption = rows.find(c => c.id === pinnedId) || null;
        if (pinnedCaption) pairUntil = stopAt;
        displayReport(activeCaption);
        annotate();
        $("caption-list").scrollTop = scroll;
        render();
        shownRevision = key;
        if (pendingLink && !running && !activeCaption && position === pendingLink.position &&
            pendingLink.index < rows.length) {
          selectCaption(rows[pendingLink.index], false);
          scrollToCurrent();
        }
        pendingLink = null;
        if (finished() && rows.length) toast("第 " + pad(roundId) + " 回合的字幕已更新");
      } catch {
        if (key === revision()) toast("字幕暂未加载，稍后自动重试");
      } finally {
        if (fetchingRevision === key) fetchingRevision = null;
      }
    }

    function accept(data) {
      item = data;
      if (item.clock?.verified && match?.sync && !match.sync.verified) {
        match.sync = item.clock;
        const measured = item.clock.method === "demo-opus-v1";
        $("sync").textContent = measured ? "DEMO 校时" : "已校时";
        $("sync").dataset.verified = "true";
        $("unsynced").hidden = true;
        if (measured) {
          $("sync").title = "独立解码语音，与录像时钟对齐。四点最大残差 " +
            Math.max(...item.clock.errors_ms) + " ms。未测量游戏客户端的播放延迟。";
        }
        toast("语音与地图已完成校时");
      }
      states.clear();
      for (const r of item.round_status || []) states.set(r.round, r);
      showProgress();
      showRounds();
      if (ready) {
        showQueue();
        refreshCaptions();
        schedulePriority();
      }
    }
    function later() {
      clearTimeout(timer);
      const busy = offline || !item || item.phase !== "complete" || revision() !== shownRevision;
      if (busy) timer = setTimeout(poll, document.hidden ? 6000 : 2000);
    }
    async function poll() {
      clearTimeout(timer);
      if (pending) return;
      const token = ++sequence;
      try {
        const response = await request(infoUrl, {cache: "no-store", signal: AbortSignal.timeout(8000)});
        if (!response.ok) throw Error("无法读取状态");
        const data = await response.json();
        if (token !== sequence) return;
        offline = false;
        accept(data);
      } catch {
        if (token !== sequence) return;
        offline = true;
        showProgress();
        if (ready) showQueue();
      } finally {
        if (token === sequence) later();
      }
    }
    async function action(name, body = {}) {
      if (pending) return;
      ++sequence;
      clearTimeout(timer);
      pending = true;
      showProgress();
      try {
        const response = await request(infoUrl + "/" + name, {
          method: "POST", headers: {"Content-Type": "application/json", "X-EchoStrike": "1"},
          body: JSON.stringify(body), signal: AbortSignal.timeout(12000)
        });
        const data = await response.json();
        if (!response.ok) throw Error(data.error || "操作未完成");
        offline = false;
        if (name === "pause") toast("将暂停后续批次，当前批次会继续完成");
        accept(data);
      } catch (error) {
        toast(error.name === "TimeoutError" || error instanceof TypeError ? "本机服务没有响应" : error.message);
      } finally {
        pending = false;
        showProgress();
        if (ready) showQueue();
        schedulePriority();
        later();
      }
    }
    function schedulePriority() {
      if (!ready || pending || priorityGeneration === generation || !canPrioritize()) return;
      priorityGeneration = generation;
      const token = generation;
      setTimeout(() => {
        if (token === generation && ready) promote(false);
      }, 150);
    }
    function promote(manual) {
      if (pending || !canPrioritize() || (!manual && item.priority === round.round)) return;
      action("prioritize", {round: round.round});
    }

    function roundChange() {
      showRounds(true);
      if (!ready) {
        $("speech-ticks").replaceChildren();
        $("prioritize").hidden = true;
        return;
      }
      if (seenRound === generation) return;
      seenRound = generation;
      shownRevision = null;
      annotate();
      const query = new URLSearchParams(location.hash.slice(1));
      pendingLink = null;
      if (Number(query.get("round")) !== round.round) {
        history.replaceState(null, "", "#round=" + round.round);
      } else if (!captions.length && /^[1-9]\d*$/.test(query.get("clip"))) {
        pendingLink = {index: Number(query.get("clip")) - 1, position};
      }
      if (item) {
        refreshCaptions();
        schedulePriority();
      }
    }
    new MutationObserver(roundChange).observe($("play"), {attributes: true, attributeFilter: ["disabled"]});
    // The original player pauses at round end. Continue only after a natural
    // finish, never after manual navigation, explicit end seeks or a linked pair.
    let holdEnd = false;
    function manualSeek() {
      holdEnd = position >= duration || pairUntil !== null;
    }
    new MutationObserver(records => {
      if (running) {
        holdEnd = pairUntil !== null;
        return;
      }
      if (!ready || holdEnd || position < duration || !enabled("continuous") ||
          !records.some(change => change.oldValue === "暂停")) return;
      const next = $("round").selectedIndex + 1;
      if (next >= match.rounds.length) return;
      const token = generation + 1;
      loadRound(next).then(() => {
        if (generation === token && ready && enabled("continuous")) play(true);
      });
    }).observe($("play"), {attributeOldValue: true, attributeFilter: ["aria-label"]});
    $("continuous").onclick = () => $("continuous").setAttribute("aria-pressed", String(!enabled("continuous")));
    $("seek").addEventListener("input", manualSeek);
    for (const button of ["before", "after", "back", "forward", "start", "freeze"])
      $(button).addEventListener("click", manualSeek);
    document.addEventListener("keydown", event => {
      if (event.defaultPrevented && ["Home", "End", "ArrowLeft", "ArrowRight", ",", "."].includes(event.key))
        manualSeek();
    });
    new MutationObserver(teamSpeaking).observe($("caption-list"), {
      attributes: true, attributeFilter: ["class", "aria-current"], subtree: true
    });
    new MutationObserver(() => {
      if ($("notice").querySelector("button") || !$("notice").textContent.startsWith("无法读取")) return;
      const retry = document.createElement("button");
      retry.textContent = "重新加载";
      retry.onclick = () => location.reload();
      $("notice").append(retry);
    }).observe($("notice"), {childList: true});

    $("job-toggle").onclick = () => action($("job-toggle").dataset.action);
    $("prioritize").onclick = () => promote(true);
    $("all-filter").onclick = () => filter(false);
    $("call-filter").onclick = () => filter(true);
    $("caption-list").addEventListener("click", event => {
      const button = event.target.closest(".caption");
      const index = captions.findIndex(row => row.button === button);
      if (index >= 0) history.replaceState(null, "", "#round=" + round.round + "&clip=" + (index + 1));
    });
    $("track").addEventListener("click", event => {
      if (!ready || event.target.closest("button,input")) return;
      const box = $("seek").getBoundingClientRect();
      seek((event.clientX - box.left - 6) / Math.max(1, box.width - 12) * duration);
      manualSeek();
    });
    $("raw-filter").onclick = () => {
      $("raw-filter").setAttribute("aria-pressed", String(!enabled("raw-filter")));
      $("caption-list").classList.toggle("show-raw", enabled("raw-filter"));
      scrollToCurrent();
    };
    $("mute").addEventListener("click", () => {
      const title = enabled("mute") ? "取消静音" : "静音";
      $("mute").setAttribute("aria-label", title);
      $("mute").title = title + " (M)";
    });
    $("mute").title = "静音 (M)";
    $("keys").onclick = () => $("shortcuts").showModal();
    $("fullscreen").hidden = !document.fullscreenEnabled;
    $("fullscreen").onclick = async () => {
      try {
        if (document.fullscreenElement) await document.exitFullscreen();
        else await document.documentElement.requestFullscreen();
      } catch { toast("当前浏览器无法进入全屏"); }
    };
    document.addEventListener("fullscreenchange", () => {
      const full = !!document.fullscreenElement;
      const label = full ? "退出全屏" : "全屏";
      $("fullscreen").title = label;
      $("fullscreen").setAttribute("aria-label", label);
      $("fullscreen").querySelector("path").setAttribute("d",
        full ? "M8 3v6H2m14-6v6h6M2 15h6v6m14-6h-6v6" : "M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5");
    });
    document.addEventListener("keydown", event => {
      if ($("shortcuts").open) {
        event.stopImmediatePropagation();
        return;
      }
      if (!ready || event.target.tagName === "SELECT" || event.ctrlKey || event.metaKey || event.altKey ||
          event.repeat || event.isComposing) return;
      if (event.code === "KeyN" && !$("next-call").hidden) $("next-call").click();
      if (event.code === "KeyM" && !$("mute").disabled) $("mute").click();
    }, true);
    document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
    new ResizeObserver(() => showRounds(true)).observe($("round-strip"));
    window.addEventListener("pageshow", e => { if (e.persisted) poll(); });
    poll();
    if (ready) roundChange();
  });
})();
