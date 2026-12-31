"use strict";

const byId = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const embedded = window.parent !== window && params.has("embed");
if (embedded) {
  const parentOrigin = location.protocol + "//" + location.hostname + ":8415";
  document.body.classList.add("embedded");
  byId("start").target = "_top";
  const detailsLink = document.createElement("a");
  detailsLink.className = "mini-btn";
  detailsLink.textContent = "查看明细";
  detailsLink.href = "/";
  detailsLink.target = "_top";
  byId("refresh").before(detailsLink);
  new ResizeObserver(([entry]) => {
    window.parent.postMessage({ reviewHeight: entry.target.offsetHeight }, parentOrigin);
  }).observe(document.querySelector("main"));
  window.addEventListener("message", (event) => {
    if (event.origin === parentOrigin && event.source === window.parent && event.data === "refresh") refresh();
  });
}
const verdicts = new Map([
  ["需修改", "failed"], ["待讨论", "blocked"], ["通过", "passed"], ["未审", ""],
]);
const states = {
  unknown: ["未检查", ""], checking: ["检查中", "running"], uploading: ["上传中", "running"],
  downloading: ["下载中", "running"],
  synced: ["已同步", "passed"], pending: ["待同步", "blocked"],
  conflict: ["存在冲突", "failed"], error: ["同步异常", "failed"],
};
let entries = [];
let pollTimer;
let syncing = false;
let downloading = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function timestamp(value) {
  if (!value) return "—";
  return new Date(value).toLocaleString("zh-CN", {
    timeZone: "Asia/Shanghai", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false,
  });
}

async function request(path, payload) {
  const options = { cache: "no-store" };
  if (payload) {
    options.method = "POST";
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(payload);
  }
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok || data.error) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}

function reviewEntries(tasks, reviews) {
  const grouped = new Map(tasks.map((task) => [task.id, { task, byReviewer: new Map(), original: new Map() }]));
  for (const review of reviews.slice().reverse()) {
    const entry = grouped.get(review.task_id);
    if (!entry) continue;
    const records = entry.task.version === review.version ? entry.byReviewer : entry.original;
    if (records === entry.original && entry.task.original_version !== review.version) continue;
    if (!records.has(review.reviewer)) records.set(review.reviewer, review);
  }
  return Array.from(grouped.values(), ({ task, byReviewer, original }) => {
    const current = [...(byReviewer.size ? byReviewer : original).values()];
    const status = [...verdicts.keys()].find((key) => current.some((r) => r.verdict === key)) || "未审";
    const code = `${task.parent_task_id} ${task.scene_slot}`;
    const scene = task.scene_name || task.scene_id;
    const search = [code, task.id, task.title, task.instruction, scene, task.scene_id,
      ...current.flatMap((r) => [r.reviewer, r.comment])].join(" ").toLowerCase();
    return {
      task, code, scene, status, search, level: task.parent_task_id.split("-")[0],
      latest: current[0], count: current.length, url: "/review/?task=" + encodeURIComponent(task.id),
    };
  });
}

function progress() {
  const reviewed = (list) => list.filter((entry) => entry.count).length;
  const done = reviewed(entries);
  const total = entries.length;
  byId("totals").textContent = `已审 ${done} / ${total} 个场景`;
  byId("percent").textContent = total ? `${Math.floor(100 * done / total)}%` : "—";
  byId("overall").max = total || 1;
  byId("overall").value = done;
  const first = entries.find((entry) => !entry.count && entry.task.video_url);
  byId("start").href = first?.url || "/review/";
  byId("start").textContent = first ? "评审下一项" : "进入评审";
  const summaries = [["未审", ""], ["待讨论", "run"], ["需修改", "warn"], ["通过", "ok"]];
  byId("counts").replaceChildren(...summaries.map(([status, style]) => {
    const summary = element("div", null, "progress-total " + style);
    const label = element("dt");
    const button = element("button");
    button.append(element("i", null, "dot"), status);
    label.append(button);
    summary.append(label, element("dd", entries.filter((entry) => entry.status === status).length));
    button.onclick = () => {
      if (embedded) {
        window.top.location.href = location.origin + "/?status=" + encodeURIComponent(status);
        return;
      }
      byId("search").value = byId("level").value = byId("scene").value = "";
      byId("status").value = status;
      renderTable();
      byId("detail-title").scrollIntoView({ block: "center" });
    };
    return summary;
  }));
  byId("levels").replaceChildren(...["L1", "L2", "L3"].map((level) => {
    const group = entries.filter((entry) => entry.level === level);
    const line = element("div", null, "level");
    const bar = element("progress");
    bar.max = group.length || 1;
    bar.value = reviewed(group);
    bar.setAttribute("aria-label", level + " 已审场景");
    line.append(element("b", level), bar, element("span", `${bar.value} / ${group.length}`));
    return line;
  }));
}

function renderRow({ task, code, scene, status, latest, count, url }) {
  const row = element("tr");
  const taskLink = element("a", code, "task-link");
  taskLink.href = url;
  const id = element("td");
  id.append(taskLink);
  const title = element("td", task.title);
  title.append(element("span", scene, "task-id-sub"));
  const result = element("td");
  result.append(element("span", status, "badge pill " + verdicts.get(status)));
  if (task.original_version) {
    result.append(element("span", latest?.version === task.original_version ? "原片评审 · 仅调整版式" : "仅调整版式", "task-id-sub"));
  }
  if (count > 1) result.append(element("span", `${count} 条记录`, "task-id-sub"));
  const opinion = element("td");
  opinion.append(element("div", latest?.comment || "—", "comment"));
  const author = element("td", latest ? `${latest.reviewer} · ${latest.verdict}` : "—");
  if (latest) author.append(element("span", timestamp(latest.updated_at), "task-id-sub"));
  const action = element("td");
  const link = element("a", count ? "复审" : "评审", "mini-btn");
  link.href = url;
  action.append(link);
  row.append(id, title, result, opinion, author, action);
  return row;
}

function renderTable() {
  const query = byId("search").value.trim().toLowerCase();
  const filters = ["level", "scene", "status"].filter((key) => byId(key).value);
  const rows = entries.filter((entry) =>
    entry.search.includes(query) && filters.every((key) => entry[key] === byId(key).value));
  if (byId("sort").value === "recent") {
    const updated = (entry) => entry.latest ? Date.parse(entry.latest.updated_at) : 0;
    rows.sort((a, b) => updated(b) - updated(a));
  }
  byId("matches").textContent = `${rows.length} / ${entries.length}`;
  byId("empty").hidden = rows.length > 0;
  byId("rows").replaceChildren(...rows.map(renderRow));
}

async function loadReviews() {
  const error = byId("review-error");
  byId("refresh").disabled = true;
  try {
    const { tasks, reviews } = await request("/api/review");
    entries = reviewEntries(tasks, reviews);
    const scene = byId("scene");
    const selected = scene.value;
    const scenes = new Set(entries.map((entry) => entry.scene));
    scene.replaceChildren(new Option("全部场景", ""), ...[...scenes].map((name) => new Option(name, name)));
    if (scenes.has(selected)) scene.value = selected;
    progress();
    renderTable();
    error.hidden = true;
  } catch (err) {
    byId("totals").textContent = "评审数据未刷新";
    error.textContent = err.message;
    error.hidden = false;
  } finally {
    byId("refresh").disabled = false;
  }
}

function addChannel(kind, label) {
  const card = byId("channel").content.firstElementChild.cloneNode(true);
  card.id = kind;
  card.querySelector("strong").textContent = label;
  for (const button of card.querySelectorAll("button")) {
    button.dataset.kind = kind;
    button.setAttribute("aria-label", label + "：" + button.textContent);
  }
  byId("channels").append(card);
}

function renderChannel(card, channel) {
  const [label, tone] = states[channel.state];
  const badge = card.querySelector(".badge");
  badge.textContent = label;
  badge.className = "badge pill " + tone;
  card.querySelector(".path").textContent = channel.path;
  card.querySelector(".checked").textContent = timestamp(channel.checked_at);
  card.querySelector(".synced").textContent = timestamp(channel.synced_at);
  const message = card.querySelector(".message");
  message.textContent = channel.message;
  message.classList.toggle("error", tone === "failed");
}

async function sync(payload, delay = 200) {
  if (syncing) return;
  syncing = true;
  clearTimeout(pollTimer);
  const buttons = document.querySelectorAll("[data-action]");
  const error = byId("sync-error");
  buttons.forEach((button) => { button.disabled = true; });
  try {
    const result = await request("/api/sync", payload);
    const channels = ["tasks", "reviews", "evals"];
    for (const kind of channels) renderChannel(byId(kind), result[kind]);
    buttons.forEach((button) => { button.disabled = result.busy; });
    if (result.busy) {
      downloading ||= channels.some((kind) => result[kind].state === "downloading");
      pollTimer = setTimeout(() => sync(undefined, Math.min(delay * 2, 1000)), delay);
    } else if (downloading) {
      downloading = false;
      loadReviews();
    }
    error.hidden = true;
  } catch (err) {
    error.textContent = "同步状态未刷新，请重新检查。" + err.message;
    error.hidden = false;
    buttons.forEach((button) => { button.disabled = button.dataset.action !== "check"; });
  } finally {
    syncing = false;
  }
}

function refresh() {
  if (!byId("refresh").disabled) loadReviews();
  sync();
}

byId("bench").href = `${location.protocol}//${location.hostname}:8415/`;
addChannel("tasks", "题目");
addChannel("reviews", "评审意见");
addChannel("evals", "零特权评测");
document.querySelectorAll("[data-action]").forEach((button) => {
  button.onclick = () => sync({ kind: button.dataset.kind, action: button.dataset.action });
});
byId("refresh").onclick = refresh;
if (verdicts.has(params.get("status"))) byId("status").value = params.get("status");
byId("search").oninput = renderTable;
for (const id of ["scene", "status", "sort", "level"]) byId(id).onchange = renderTable;
window.addEventListener("pageshow", refresh);
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
