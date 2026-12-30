"use strict";

const byId = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const embedded = window.parent !== window && params.has("embed");
if (embedded) {
  const parentOrigin = location.protocol + "//" + location.hostname + ":8415";
  document.body.classList.add("embedded");
  byId("start").target = "_top";
  const detailsLink = document.createElement("a");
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
  ["需修改", "problem"], ["待讨论", "attention"], ["通过", "good"], ["未审", "neutral"],
]);
const states = {
  unknown: ["未检查", "neutral"], checking: ["检查中", "busy"], uploading: ["上传中", "busy"],
  synced: ["已同步", "good"], pending: ["待同步", "attention"],
  conflict: ["存在冲突", "problem"], error: ["同步异常", "problem"],
};
let entries = [];
let pollTimer;
let syncing = false;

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
  const grouped = new Map(tasks.map((task) => [task.id, { task, byReviewer: new Map() }]));
  for (const review of reviews.slice().reverse()) {
    const entry = grouped.get(review.task_id);
    if (entry && entry.task.version === review.version && !entry.byReviewer.has(review.reviewer)) {
      entry.byReviewer.set(review.reviewer, review);
    }
  }
  return Array.from(grouped.values(), ({ task, byReviewer }) => {
    const current = [...byReviewer.values()];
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
  byId("counts").replaceChildren(...["未审", "需修改", "待讨论", "通过"].map((status) => {
    const button = element("button");
    const label = element("span");
    label.append(element("i", null, "dot " + verdicts.get(status)), status);
    button.append(label, element("strong", entries.filter((entry) => entry.status === status).length));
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
    return button;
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
  const taskLink = element("a", code);
  taskLink.href = url;
  const id = element("td");
  id.append(taskLink);
  const title = element("td", task.title);
  title.append(element("span", scene, "sub"));
  const result = element("td");
  result.append(element("span", status, "badge " + verdicts.get(status)));
  if (count > 1) result.append(element("span", `${count} 条记录`, "sub"));
  const opinion = element("td");
  opinion.append(element("div", latest?.comment || "—", "comment"));
  const author = element("td", latest ? `${latest.reviewer} · ${latest.verdict}` : "—");
  if (latest) author.append(element("span", timestamp(latest.updated_at), "sub"));
  const action = element("td");
  const link = element("a", count ? "复审" : "评审");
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
  card.querySelector("h3").textContent = label;
  for (const button of card.querySelectorAll("button")) button.dataset.kind = kind;
  card.querySelector('[data-action="upload"]').textContent = "一键同步" + label;
  byId("channels").append(card);
}

function renderChannel(card, channel) {
  const [label, tone] = states[channel.state];
  const badge = card.querySelector(".badge");
  badge.textContent = label;
  badge.className = "badge " + tone;
  card.querySelector(".path").textContent = channel.path;
  card.querySelector(".checked").textContent = "上次检查 " + timestamp(channel.checked_at);
  card.querySelector(".synced").textContent = "上次同步 " + timestamp(channel.synced_at);
  const message = card.querySelector(".message");
  message.textContent = channel.message;
  message.classList.toggle("error", tone === "problem");
}

async function sync(payload) {
  if (syncing) return;
  syncing = true;
  clearTimeout(pollTimer);
  const buttons = document.querySelectorAll("[data-action]");
  const error = byId("sync-error");
  buttons.forEach((button) => { button.disabled = true; });
  try {
    const result = await request("/api/sync", payload);
    const channels = ["tasks", "reviews"];
    const busy = channels.some((kind) => ["checking", "uploading"].includes(result[kind].state));
    for (const kind of channels) renderChannel(byId(kind), result[kind]);
    buttons.forEach((button) => {
      const { action, kind } = button.dataset;
      button.disabled = busy || (action === "upload" && result[kind].state === "conflict");
    });
    if (busy) pollTimer = setTimeout(() => sync(), 2000);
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
document.querySelectorAll("[data-action]").forEach((button) => {
  button.onclick = () => sync({ kind: button.dataset.kind, action: button.dataset.action });
});
byId("refresh").onclick = refresh;
if (verdicts.has(params.get("status"))) byId("status").value = params.get("status");
byId("search").oninput = renderTable;
for (const id of ["scene", "status", "sort", "level"]) byId(id).onchange = renderTable;
window.addEventListener("pageshow", refresh);
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
