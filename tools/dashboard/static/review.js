(() => {
  "use strict";

  const byId = id => document.getElementById(id);
  const reviewer = byId("reviewer");
  const editor = byId("editor");
  const video = byId("video");
  const list = byId("task-list");
  const verdicts = ["未审", "通过", "待讨论", "需修改"];
  const scenes = new Map(Object.entries({
    citysample: "City Sample", city_sample: "City Sample", soulcity: "Soul City",
    cargo_port: "夜间货港", snow_village: "雪村", fishing_village: "水上渔村",
    industrial_plant: "化工厂区", ridge_ruins: "山顶遗迹", arctic: "极地冰湾",
  }));
  const drafts = new Map();
  let tasks = [];
  let reviews = [];
  let filtered = [];
  let selected;
  let author = "";
  let saving = false;
  let previous;

  function message(element, text, error = false) {
    element.textContent = text;
    element.classList.toggle("error", error);
    element.hidden = !text;
  }

  async function request(options) {
    const response = await fetch("/api/review", { cache: "no-store", ...options });
    const data = await response.json();
    if (!response.ok || data.error) throw new Error(data.error || "请求失败，请稍后重试。");
    return data;
  }

  const taskCode = task => [task.parent_task_id || task.id, task.scene_slot].join(" ");
  const scene = task => task.scene_name || scenes.get(task.scene_id) || task.scene_id;
  const taskTitle = task => [task.id, task.parent_task_id].includes(task.title) ? "" : task.title;
  const key = (task, name) => JSON.stringify([task.id, task.version, name]);
  const latest = new Map();

  function indexReviews(records) {
    reviews = records.slice().reverse();
    latest.clear();
    const active = new Map(tasks.map(task => [task.id, task]));
    for (const task of tasks) task.status = "未审";
    const originals = new Map();
    for (const entry of reviews) {
      const task = active.get(entry.task_id);
      if (!task) continue;
      if (task.original_version === entry.version) {
        if (!originals.has(task)) originals.set(task, new Map());
        const records = originals.get(task);
        if (!records.has(entry.reviewer)) records.set(entry.reviewer, entry.verdict);
        continue;
      }
      if (task.version !== entry.version) continue;
      const id = key(task, entry.reviewer);
      if (latest.has(id)) continue;
      latest.set(id, entry);
      if (verdicts.indexOf(entry.verdict) > verdicts.indexOf(task.status)) {
        task.status = entry.verdict;
      }
    }
    for (const [task, records] of originals) {
      if (task.status !== "未审") continue;
      for (const verdict of records.values()) {
        if (verdicts.indexOf(verdict) > verdicts.indexOf(task.status)) task.status = verdict;
      }
    }
    const count = tasks.filter(task => task.status !== "未审").length;
    byId("progress").max = tasks.length || 1;
    byId("progress").value = count;
    byId("counts").textContent = `已审 ${count} / ${tasks.length}`;
    byId("export").disabled = !reviews.length;
  }

  function badge(node, verdict) {
    node.textContent = verdict;
    const tone = { "通过": "passed", "待讨论": "blocked", "需修改": "failed" };
    node.className = "badge pill " + (tone[verdict] || "");
  }

  function drawList() {
    list.replaceChildren();
    for (const task of filtered) {
      const row = byId("task-template").content.firstElementChild.cloneNode(true);
      row.querySelector("strong").textContent = taskCode(task);
      row.querySelector(".summary").textContent = [taskTitle(task), scene(task)].filter(Boolean).join(" · ");
      badge(row.querySelector(".badge"), task.status);
      if (task === selected) row.setAttribute("aria-current", "true");
      row.onclick = () => select(task);
      list.append(row);
    }
    const active = list.querySelector("[aria-current]");
    if (active) {
      list.scrollTop = active.offsetTop - (list.clientHeight - active.offsetHeight) / 2;
      list.scrollLeft = active.offsetLeft - (list.clientWidth - active.offsetWidth) / 2;
    }
    const index = filtered.indexOf(selected);
    byId("prev").disabled = index < 1;
    byId("next").disabled = index >= filtered.length - 1;
    byId("advance").disabled = byId("next").disabled;
  }

  function filter(preferred) {
    const term = byId("search").value.trim().toLowerCase();
    const level = byId("level").value;
    const status = byId("status").value;
    filtered = tasks.filter(task => {
      const haystack = [taskCode(task), task.id, task.title, task.scene_id, scene(task), task.instruction];
      return (!level || taskCode(task).startsWith(level)) && (!status || task.status === status)
        && haystack.join(" ").toLowerCase().includes(term);
    });
    select(filtered.includes(preferred) ? preferred : filtered[0]);
  }

  function drawHistory() {
    const history = byId("history");
    history.replaceChildren();
    for (const entry of reviews.filter(row => row.task_id === selected.id)) {
      const row = byId("record-template").content.firstElementChild.cloneNode(true);
      row.querySelector("strong").textContent = entry.reviewer;
      badge(row.querySelector(".badge"), entry.verdict);
      row.querySelector("p").textContent = entry.comment;
      const version = entry.version === selected.version ? "当前版本" :
        entry.version === selected.original_version ? "原片评审 · 仅调整版式" : "历史版本";
      const date = entry.updated_at && new Date(entry.updated_at).toLocaleString("zh-CN", { timeZone: "Asia/Shanghai", hour12: false });
      row.querySelector("small").textContent = date ? `${version} · ${date}` : version;
      history.append(row);
    }
    if (!history.children.length) {
      const empty = document.createElement("p");
      empty.textContent = "本题暂无评审记录。";
      empty.className = "muted";
      history.append(empty);
    }
  }

  function loadForm() {
    editor.reset();
    const id = key(selected, author);
    previous = latest.get(id);
    const draft = drafts.get(id);
    const data = draft || previous;
    if (data) {
      editor.elements.verdict.value = data.verdict;
      byId("comment").value = data.comment;
    }
    byId("fields").disabled = !selected.video_url || Boolean(video.error);
    if (byId("fields").disabled) {
      message(byId("save-info"), "视频不可用，本题仅供查看。");
    } else if (draft) {
      message(byId("save-info"), "本页有未保存的意见。");
    } else {
      message(byId("save-info"), previous ? "已载入你的评审意见。" : "保存后可在主看板单独同步评审意见。");
    }
  }

  function select(task) {
    if (saving) return;
    const changed = task !== selected;
    selected = task;
    drawList();
    byId("empty").hidden = !!task;
    byId("review").hidden = !task;
    if (changed) {
      video.pause();
      video.removeAttribute("src");
      byId("time").disabled = true;
      if (task?.video_url) video.src = task.video_url;
      video.load();
    }
    if (!task) return;
    history.replaceState(null, "", "?task=" + encodeURIComponent(task.id));
    byId("identity").textContent = taskCode(task) + "　" + scene(task);
    byId("title").textContent = taskTitle(task) || "仿真视频评审";
    byId("instruction").textContent = task.instruction || "暂无任务指令";
    byId("description-section").hidden = !task.description;
    byId("description").textContent = task.description;
    byId("milestones").replaceChildren();
    for (const item of task.milestones_zh) {
      const li = document.createElement("li");
      li.textContent = item;
      byId("milestones").append(li);
    }
    byId("milestones").parentElement.hidden = !task.milestones_zh.length;
    if (changed) {
      video.hidden = !task.video_url;
      message(byId("video-info"), task.video_url ? "正在加载视频…" : "本题暂无演示视频。");
      document.querySelector("main").scrollTop = 0;
    }
    drawHistory();
    loadForm();
  }

  function recordDraft() {
    const id = key(selected, author);
    const verdict = editor.elements.verdict.value;
    const comment = byId("comment").value;
    if (verdict === (previous?.verdict || "") && comment === (previous?.comment || "")) {
      drafts.delete(id);
      message(byId("save-info"), "");
      return;
    }
    const revision = drafts.get(id)?.expected_updated_at ?? previous?.updated_at ?? "";
    drafts.set(id, { verdict, comment, expected_updated_at: revision });
    message(byId("save-info"), "未保存 · 切换题目会在本页保留草稿。");
  }

  function setAuthor() {
    const name = reviewer.value.trim();
    if (author === name) return;
    if (selected && !author && name) {
      const anonymous = key(selected, "");
      const named = key(selected, name);
      if (drafts.has(anonymous) && !drafts.has(named) && !latest.has(named)) {
        drafts.set(named, drafts.get(anonymous));
        drafts.delete(anonymous);
      }
    }
    author = name;
    if (selected) loadForm();
  }

  function setSaving(value) {
    saving = value;
    for (const field of [reviewer, byId("fields"), byId("level"), byId("status"), byId("search")]) {
      field.disabled = value;
    }
    list.inert = value;
  }

  async function save(event) {
    event.preventDefault();
    if (saving || !selected.video_url || video.error) return;
    setAuthor();
    if (!author) {
      message(byId("save-info"), "请先填写评审人姓名。", true);
      reviewer.focus();
      return;
    }
    const id = key(selected, author);
    const draft = drafts.get(id);
    const target = event.submitter === byId("advance") ? filtered[filtered.indexOf(selected) + 1] : selected;
    if (!draft && previous) {
      if (target !== selected) select(target);
      else message(byId("save-info"), "意见已保存，暂无变更。");
      return;
    }
    if (!draft?.verdict) {
      message(byId("save-info"), "请选择评审结论。", true);
      return;
    }
    setSaving(true);
    message(byId("save-info"), "正在保存…");
    try {
      const result = await request({
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          task_id: selected.id, version: selected.version, reviewer: author, ...draft,
        }),
      });
      indexReviews(result.reviews);
      drafts.delete(id);
    } catch (error) {
      message(byId("save-info"), error.message + " 当前草稿已保留。", true);
      return;
    } finally {
      setSaving(false);
    }
    const saved = taskCode(selected);
    if (byId("status").value && byId("status").value !== target.status) byId("status").value = "";
    filter(target);
    message(byId("notice"), saved + " 评审意见已保存。");
  }

  function csvCell(value) {
    const text = String(value ?? "");
    const safe = /^[\s\uFEFF]*[=+@-]/.test(text) ? "'" + text : text;
    return '"' + safe.replaceAll('"', '""') + '"';
  }

  async function exportReviews() {
    try {
      const data = await request();
      const rows = [["任务编号", "版本", "评审人", "结论", "意见", "更新时间"]];
      for (const r of data.reviews) {
        rows.push([r.task_id, r.version, r.reviewer, r.verdict, r.comment, r.updated_at]);
      }
      const csv = rows.map(row => row.map(csvCell).join(",")).join("\r\n");
      const link = document.createElement("a");
      link.download = "CoFly-S-全部评审意见.csv";
      link.href = URL.createObjectURL(new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }));
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      message(byId("notice"), `已导出 ${data.reviews.length} 条已保存意见，含历史版本。`);
    } catch (error) {
      message(byId("notice"), "导出失败。" + error.message, true);
    }
  }

  function timestamp(seconds) {
    const pad = n => String(Math.floor(n)).padStart(2, "0");
    return pad(seconds / 60) + ":" + pad(seconds % 60);
  }

  video.onloadedmetadata = () => {
    byId("time").disabled = false;
    message(byId("video-info"), "视频时长 " + timestamp(video.duration));
  };
  video.onerror = () => {
    if (!video.hasAttribute("src")) return;
    byId("fields").disabled = true;
    message(byId("video-info"), "视频加载失败，请刷新页面后重试。", true);
    message(byId("save-info"), "视频不可用，本题仅供查看。");
  };
  byId("time").onclick = () => {
    const area = byId("comment");
    area.setRangeText(timestamp(video.currentTime) + " ", area.selectionStart, area.selectionEnd, "end");
    area.focus();
    recordDraft();
  };
  byId("prev").onclick = () => select(filtered[filtered.indexOf(selected) - 1]);
  byId("next").onclick = () => select(filtered[filtered.indexOf(selected) + 1]);
  byId("export").onclick = exportReviews;
  for (const field of ["search", "status", "level"]) byId(field).oninput = () => filter(selected);
  reviewer.onchange = setAuthor;
  editor.oninput = recordDraft;
  editor.onsubmit = save;
  window.addEventListener("beforeunload", event => {
    if (!drafts.size) return;
    event.preventDefault();
    event.returnValue = true;
  });

  async function start() {
    const data = await request();
    tasks = data.tasks;
    indexReviews(data.reviews);
    author = reviewer.value.trim();
    const id = new URLSearchParams(location.search).get("task");
    const task = tasks.find(item => item.id === id);
    message(byId("notice"), id && !task ? "未找到指定题目，已打开评审清单。" : "");
    byId("workspace").hidden = false;
    filter(task);
  }

  start().catch(error => message(byId("notice"), "评审清单加载失败。" + error.message, true));
})();
