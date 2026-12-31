/* Swarm-Flow Drone Task-Construction Dashboard frontend (vanilla JS, zero deps). */
(function () {
  const state = {
    data: null,
    route: { view: "progress", taskId: null },
    filters: { category: "all", owner: "all", status: "all", slot: "all", q: "" },
    selectedRunIdx: 0,
    selectedStream: "demo",
    selectedEvalKey: null,
  };

  const $ = (sel, root) => (root || document).querySelector(sel);
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function parseRoute() {
    const hash = window.location.hash.replace(/^#/, "");
    const p = hash || window.location.pathname || "/progress/";
    if (p.startsWith("/task/")) {
      return { view: "detail", taskId: decodeURIComponent(p.slice(6).replace(/\/+$/, "")) };
    }
    if (p.startsWith("/evals")) return { view: "evals", taskId: null };
    if (p.startsWith("/tasks")) return { view: "tasks", taskId: null };
    if (p.startsWith("/scenes")) return { view: "scenes", taskId: null };
    if (p.startsWith("/runs")) return { view: "runs", taskId: null };
    return { view: "progress", taskId: null };
  }

  function navigate(path) {
    if (window.__SWARMFLOW_STATIC_DATA__ || window.location.protocol === "file:") {
      window.location.hash = "#" + path;
    } else {
      window.history.pushState({}, "", path);
      state.route = parseRoute();
      render();
    }
  }

  async function fetchOverview() {
    if (window.__SWARMFLOW_STATIC_DATA__) {
      state.data = window.__SWARMFLOW_STATIC_DATA__;
      updateHeaderStatus(true);
      render();
      return;
    }
    try {
      const resp = await fetch("/api/overview", { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      state.data = await resp.json();
      $("#error-box").hidden = true;
      updateHeaderStatus(false);
      render();
    } catch (err) {
      $("#error-box").hidden = false;
      $("#error-box").textContent = "加载看板数据失败: " + err.message;
      $("#conn-dot").className = "signal offline";
      $("#conn-text").textContent = "离线";
    }
  }

  function updateHeaderStatus(isStatic) {
    const d = state.data;
    const r = d.readiness || {};
    $("#conn-dot").className = "signal " + (r.blocker_active ? "warn" : "online");
    $("#conn-text").textContent = (isStatic ? "静态快照 · " : "实时扫描 · ") + (d.generated_at || "");
    const notice = $("#env-notice");
    if (r.blocker_active && r.blocker_summary) {
      notice.hidden = false;
      notice.innerHTML = `<strong>环境状态提示：</strong>${esc(r.blocker_summary)} <span class="muted">（一旦实机运行目录同步至 <code>datasets/multidrone_language/runs/</code>，看板将自动更新阶段状态并展示视频与指标）</span>`;
    } else {
      notice.hidden = true;
    }
    $("#foot-meta").textContent = `UE ${r.ue_version || "5.8.3"} · ${d.counts.scenes} 场景 · ${d.counts.total} 任务 · ${d.counts.runs} 次实机录制`;
  }

  function filteredTasks() {
    const f = state.filters;
    const q = f.q.trim().toLowerCase();
    return (state.data.tasks || []).filter((t) => {
      if (f.category !== "all" && t.category !== f.category) return false;
      if (f.owner !== "all" && t.owner !== f.owner) return false;
      if (f.status !== "all" && t.status !== f.status) return false;
      if (f.slot !== "all" && (t.scene_slot || "S1") !== f.slot) return false;
      if (q) {
        const hay = `${t.number} ${t.id} ${t.parent_task_id || ""} ${t.scene_slot || ""} ${t.title} ${t.instruction} ${t.scene_id} ${t.owner} ${(t.tags || []).join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  function renderProgressView() {
    const d = state.data;
    const c = d.counts;
    const rows = filteredTasks();
    const cats = d.category_labels || {};
    const f = state.filters;
    const catBtns = [`<button class="seg-btn ${f.category === "all" ? "active" : ""}" data-cat="all" type="button">全部</button>`]
      .concat(Object.entries(cats).map(([k, v]) => `<button class="seg-btn ${f.category === k ? "active" : ""}" data-cat="${esc(k)}" type="button">${esc(v)}</button>`))
      .join("");

    const ownerOpts = `<option value="all">全部负责人</option>` + (d.owners || []).map((o) => `<option value="${esc(o)}" ${f.owner === o ? "selected" : ""}>${esc(o)}</option>`).join("");
    const statusOpts = [
      ["all", "全部状态"], ["completed", "已完成"], ["blocked", "受阻"], ["in_progress", "进行中"],
    ].map(([k, v]) => `<option value="${k}" ${f.status === k ? "selected" : ""}>${v}</option>`).join("");

    const slotOpts = [
      ["all", "全部场景槽位"], ["S1", "仅 S1 (主场景)"], ["S2", "仅 S2 (扩展场景 2)"], ["S3", "仅 S3 (扩展场景 3)"],
    ].map(([k, v]) => `<option value="${k}" ${f.slot === k ? "selected" : ""}>${v}</option>`).join("");

    const bodyRows = rows.map((t) => {
      const steps = (t.stages || []).map((st) =>
        `<li><span class="progress-step ${esc(st.status)}" title="${esc(st.short)} · ${esc(st.status_label)}: ${esc(st.note || st.description)}"></span></li>`
      ).join("");
      const slotBadge = t.scene_slot ? `<span class="slot-badge ${esc(t.scene_slot)}">${esc(t.scene_slot)}</span>` : "";
      const sibCount = (t.siblings || []).length;
      const sibHint = sibCount > 1 ? ` · ${sibCount} 场景` : "";
      return `<tr>
        <td class="muted">#${t.number}</td>
        <th scope="row">
          ${slotBadge}<a class="task-link" href="/task/${encodeURIComponent(t.id)}" data-task="${esc(t.id)}">${esc(t.title)}</a>
          <span class="task-id-sub">${esc(t.id)}${esc(sibHint)}</span>
        </th>
        <td><span class="pill ${esc(t.status)}">${esc(t.status_label)}</span></td>
        <td><span class="tag">${esc(t.category_label)}</span></td>
        <td class="muted">${esc(t.scene_id)}</td>
        <td class="muted">${t.drone_count} 架</td>
        <td class="muted">${esc(t.owner)}</td>
        <td>
          <ol class="progress-steps" aria-label="5阶段构题进度">${steps}</ol>
          <span class="muted">${t.completed_stages}/${t.total_stages} 阶段</span>
        </td>
        <td class="muted">${t.run_count} 次</td>
        <td class="muted">${esc(t.updated || "—")}</td>
        <td><a class="mini-btn" href="/task/${encodeURIComponent(t.id)}" data-task="${esc(t.id)}">详情</a></td>
      </tr>`;
    }).join("");

    const remoteJobs = (d.remote_jobs || []).map((job) => `
      <article class="remote-job-row">
        <div><code>${esc(job.job_id)}</code><span class="pill ${esc(job.state)}">${esc({queued: "排队中", claimed: "已领取", running: "GPU 渲染中", completed: "已完成", failed: "失败"}[job.state] || job.state)}</span></div>
        <span class="muted">${esc((job.site_ref || {}).id || "")} · ${Number(job.done || 0)} / ${Number(job.total || 0)} · ${esc(job.message || "")}</span>
      </article>`).join("");
    const remotePanel = (d.remote_jobs || []).length
      ? `<section class="surface remote-panel"><div class="section-head"><h2>ModelScope 服务器任务</h2><span class="muted">${(d.remote_jobs || []).length} 个任务</span></div>${remoteJobs}</section>`
      : "";

    const mx = d.scene_matrix || {};
    const matrixBar = mx.base_tasks ? `<div class="matrix-bar">
      <span><strong>CoFly-S 多场景矩阵</strong>（${mx.total_items || 0} / ${mx.target_items || 126} 变体，已完成 ${mx.completed_items || 0}）</span>
      <span><span class="slot-badge S1">S1</span>${mx.s1 || 0}/${mx.base_tasks} &nbsp; <span class="slot-badge S2">S2</span>${mx.s2 || 0}/${mx.base_tasks} &nbsp; <span class="slot-badge S3">S3</span>${mx.s3 || 0}/${mx.base_tasks}</span>
    </div>` : "";

    const zp = d.evals || d.zero_priv_eval || {};
    const zpEntries = zp.entries || [];
    const evalStatusLabel = { queued: "排队中", running: "评测中", completed: "已完成", failed: "失败" };
    const evalStatusTone = { queued: "blocked", running: "running", completed: "passed", failed: "failed" };
    const zpPanel = `<section class="surface eval-panel">
      <div class="section-head">
        <h2>零特权闭环评测（过程分）</h2>
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
          <span class="muted">${zpEntries.length ? `已完成 ${zp.completed || 0}/${zp.total || 0} · 通过 ${zp.passed || 0} (${zp.pass_rate || 0}%) · 平均过程分 ${zp.avg_process_score || 0} · 里程碑 ${zp.avg_milestone_score || 0}% · 安全 ${zp.avg_safety_score || 0}%` : "等待 tools/cofly_eval/results/ 写入评测记录…"}</span>
          <a class="mini-btn primary" href="/evals/" data-nav="evals">进入零特权评测页 →</a>
        </div>
      </div>
      ${zpEntries.length ? `<div class="progress-table-wrap"><table class="progress-table" style="min-width:760px">
        <thead><tr><th>任务</th><th>等级</th><th>场景</th><th>状态</th><th>Binary</th><th>过程分</th><th>里程碑</th><th>安全分</th><th></th></tr></thead>
        <tbody>${zpEntries.map((e) => `<tr>
          <td><strong>${esc(e.task_id)}</strong><span class="task-id-sub">${esc(e.model)}</span></td>
          <td><span class="tag">${esc(e.level)}</span></td>
          <td class="muted">${esc(e.scene_id || "—")}</td>
          <td><span class="pill ${esc(evalStatusTone[e.status] || "partial")}">${esc(evalStatusLabel[e.status] || e.status)}</span></td>
          <td>${e.status === "completed" || e.status === "failed" ? `<span class="pill ${e.binary_success ? "passed" : "failed"}">${e.binary_success ? "PASS" : "FAIL"}</span>` : `<span class="muted">—</span>`}</td>
          <td><strong>${typeof e.process_score_pct === "number" ? e.process_score_pct.toFixed(1) : "—"}</strong></td>
          <td class="muted">${typeof e.milestone_score_pct === "number" ? e.milestone_score_pct.toFixed(1) + "%" : "—"} (${e.milestones_passed || 0}/${e.milestones_total || 0})</td>
          <td class="muted">${typeof e.safety_score_pct === "number" ? e.safety_score_pct.toFixed(1) + "%" : "—"}</td>
          <td><a class="mini-btn" href="/evals/" data-eval-open="${esc(e.run_key || e.task_id)}">查看详情</a></td>
        </tr>`).join("")}</tbody>
      </table></div>` : ""}
    </section>`;

    return `${remotePanel}${zpPanel}${matrixBar}
      <dl class="progress-summary" aria-label="构题概况">
        <div class="progress-total"><dt><span class="dot"></span>任务 / 变体总数</dt><dd>${c.total}</dd></div>
        <div class="progress-total run"><dt><span class="dot"></span>进行中 / 已配置</dt><dd>${c.in_progress}</dd></div>
        <div class="progress-total warn"><dt><span class="dot"></span>受阻</dt><dd>${c.blocked}</dd></div>
        <div class="progress-total ok"><dt><span class="dot"></span>已完成 / 实机录制</dt><dd>${c.completed} <span class="muted">/ ${c.runs} runs</span></dd></div>
      </dl>
      <div class="seg" role="group" aria-label="按分类筛选">${catBtns}</div>
      <div class="dash-toolbar">
        <div class="search-wrap"><input id="flt-q" class="dash-search" type="search" value="${esc(f.q)}" placeholder="搜索任务名、任务 ID、场景、指令或标签…"></div>
        <select id="flt-slot" aria-label="按场景槽位筛选">${slotOpts}</select>
        <select id="flt-owner" aria-label="按负责人筛选">${ownerOpts}</select>
        <select id="flt-status" aria-label="按状态筛选">${statusOpts}</select>
        <span class="dash-count">显示 ${rows.length} / ${c.total} 项任务</span>
      </div>
      <div class="surface progress-table-wrap">
        <table class="progress-table">
          <thead><tr>
            <th>ID</th><th>任务名称 / Task ID</th><th>当前状态</th><th>分类</th><th>场景</th><th>机群</th><th>负责人</th><th>5 阶段进度（设/实/录/验/同）</th><th>录制数</th><th>更新时间</th><th></th>
          </tr></thead>
          <tbody>${bodyRows || `<tr><td colspan="11" class="empty">没有匹配的构题任务</td></tr>`}</tbody>
        </table>
      </div>`;
  }

  function renderBarCard(title, obj) {
    const entries = Object.entries(obj || {});
    const maxVal = Math.max(1, ...entries.map(([, v]) => v));
    const bars = entries.map(([k, v]) =>
      `<div class="bar-row"><span>${esc(k)}</span><div class="bar-track"><div class="bar-fill" style="width:${Math.round((v / maxVal) * 100)}%"></div></div><span style="text-align:right">${v}</span></div>`
    ).join("");
    return `<section class="surface chart-card"><h3>${esc(title)}</h3>${bars}</section>`;
  }

  function renderTasksView() {
    const d = state.data;
    const rows = filteredTasks();
    const charts = `<div class="charts-row">
      ${renderBarCard("按任务分类分布", d.charts.category)}
      ${renderBarCard("按 UE 场景分布", d.charts.scene)}
      ${renderBarCard("按无人机规模分布", d.charts.drones)}
    </div>`;
    const cards = rows.map((t) => `
      <a class="surface card" href="/task/${encodeURIComponent(t.id)}" data-task="${esc(t.id)}">
        <div class="card-head">
          <strong>${t.scene_slot ? `<span class="slot-badge ${esc(t.scene_slot)}">${esc(t.scene_slot)}</span>` : ""}${esc(t.id)}</strong>
          <span class="pill ${esc(t.status)}">${esc(t.status_label)}</span>
        </div>
        <h3 class="card-title">${esc(t.title)}</h3>
        <canvas width="420" height="236" data-canvas-task="${esc(t.id)}"></canvas>
        <p class="card-prompt">${esc(t.instruction || "—")}</p>
        <div class="card-foot">
          <span>${esc(t.scene_id)} · ${t.drone_count} drones · ${esc(t.category_label)}</span>
          <span>${t.completed_stages}/${t.total_stages} stages · ${t.run_count} runs</span>
        </div>
      </a>`).join("");
    return charts + `<div class="grid">${cards || `<p class="empty">无匹配任务</p>`}</div>`;
  }

  function renderScenesView() {
    const d = state.data;
    const r = d.readiness;
    const sceneCards = (d.scenes || []).map((s) => `
      <article class="surface panel">
        <div class="card-head">
          <strong>${esc(s.key)} · ${esc(s.map_asset)}</strong>
          <span class="pill ${esc(s.status)}">${esc(s.status_label)}</span>
        </div>
        <h2 style="margin-top:8px">${esc(s.title)}</h2>
        <p style="margin:0 0 12px;color:var(--g-700)">${esc(s.description)}</p>
        <dl class="facts">
          <div><dt>UE 版本锁定</dt><dd>${esc(s.ue_version)}</dd></div>
          <div><dt>AirSim Commit</dt><dd>${esc(s.airsim_commit || "—")}</dd></div>
          <div><dt>数据集仓库</dt><dd>${esc(s.dataset_repo || "—")}</dd></div>
          <div><dt>启动脚本</dt><dd>${esc(s.launch_script || "—")}</dd></div>
        </dl>
      </article>`).join("");

    const siteRows = (d.sites || []).map((st) => `<tr>
      <td><strong>${esc(st.name)}</strong><span class="task-id-sub">${esc(st.id)}</span></td>
      <td class="muted">${esc(st.scene_id)}</td>
      <td class="muted">${st.target_count} 个</td>
      <td><span class="pill ${st.flight_verified ? "passed" : "partial"}">${st.flight_verified ? "已验证" : "待实飞复核"}</span></td>
      <td class="muted">${esc(st.source_file)}</td>
    </tr>`).join("");

    const actorRows = (d.actors || []).map((a) => `<tr>
      <td><strong>${esc(a.label)}</strong></td>
      <td class="muted">${esc(a.body)}</td>
      <td class="muted">[${(a.position_ue_cm || []).map((n) => Number(n).toFixed(1)).join(", ")}]</td>
      <td class="muted">${esc(a.actor_package)}</td>
    </tr>`).join("");

    return `
      <section class="surface panel">
        <h2>运行环境与双端同步就绪度（ZW ↔ CFS）</h2>
        <dl class="facts">
          <div><dt>目标引擎</dt><dd>UE ${esc(r.ue_version)} (Linux)</dd></div>
          <div><dt>UE 5.8.3 部署状态</dt><dd>${r.ue_present_local ? "本地已就绪" : (r.cfs_ue_ready ? "CFS 已部署就绪" : "缺失（外部阻塞）")}</dd></div>
          <div><dt>CFS GPU 节点</dt><dd>${esc(r.cfs_gpu_node)}</dd></div>
          <div><dt>CFS / 录制状态</dt><dd>${esc(r.cfs_prestage_status)}</dd></div>
          <div><dt>Cosys-AirSim / Venv</dt><dd>${r.airsim_present ? "✓" : "✗"} AirSim · ${r.venv_present ? "✓" : "✗"} venv</dd></div>
          <div><dt>ZW 同步目录</dt><dd>datasets/multidrone_language/runs</dd></div>
        </dl>
        <p class="muted" style="margin:12px 0 0">${esc(r.cfs_prestage_note)}</p>
      </section>
      <div class="two-col">${sceneCards}</div>
      <section class="surface panel">
        <h2>已注册出生点与采集站点（${(d.sites || []).length}）</h2>
        <div class="progress-table-wrap"><table class="progress-table">
          <thead><tr><th>站点名称 / ID</th><th>场景</th><th>地标目标数</th><th>飞行核验</th><th>配置文件</th></tr></thead>
          <tbody>${siteRows}</tbody>
        </table></div>
      </section>
      <section class="surface panel">
        <h2>已验证场景关键 Actor（two_junction_cars/verified.json）</h2>
        <div class="progress-table-wrap"><table class="progress-table">
          <thead><tr><th>Actor Label</th><th>StaticMesh Body</th><th>UE 坐标 (cm)</th><th>Actor Package</th></tr></thead>
          <tbody>${actorRows}</tbody>
        </table></div>
      </section>`;
  }

  function renderEvalsView() {
    const zp = state.data.evals || state.data.zero_priv_eval || {};
    const entries = zp.entries || [];
    const byLvl = zp.by_level || {};
    const statusLabel = { queued: "排队中", running: "评测中", completed: "已完成", failed: "失败" };
    const statusTone = { queued: "blocked", running: "running", completed: "passed", failed: "failed" };
    const fmt = (v, suffix) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(1) + (suffix || "") : "—");

    const cardDefs = [
      { key: "Total", title: "Total 总计", data: zp },
      { key: "L1", title: "L1 基础指令", data: byLvl.L1 || {} },
      { key: "L2", title: "L2 组合协同", data: byLvl.L2 || {} },
      { key: "L3", title: "L3 复杂异构", data: byLvl.L3 || {} },
    ];
    const cardsHtml = cardDefs.map(({ title, data }) => `
      <div class="eval-card">
        <h3><span>${esc(title)}</span><span class="muted">${data.completed || 0}/${data.total || 0} 完成</span></h3>
        <div class="eval-big">${fmt(data.avg_process_score, "")}<span class="muted" style="font-size:12px"> / 100 过程分</span></div>
        <div class="eval-sub">
          端到端通过: <strong>${data.passed || 0}/${data.completed || 0} (${fmt(data.pass_rate, "%")})</strong><br>
          里程碑 ${fmt(data.avg_milestone_score, "%")} · 检查项 ${fmt(data.avg_check_score, "%")} · 安全 ${fmt(data.avg_safety_score, "%")}
        </div>
      </div>`).join("");

    if (!entries.length) {
      return `<div class="eval-cards">${cardsHtml}</div>
        <section class="surface panel">
          <h2>零特权闭环评测结果</h2>
          <div class="notice info">暂无零特权评测记录。可在首页下载评测结果，或等待本机评测完成。</div>
        </section>`;
    }

    if (!state.selectedEvalKey || !entries.some((e) => (e.run_key || e.task_id) === state.selectedEvalKey)) {
      const preferred = entries.find((e) => e.status === "completed") || entries[0];
      state.selectedEvalKey = preferred ? (preferred.run_key || preferred.task_id) : null;
    }
    const sel = entries.find((e) => (e.run_key || e.task_id) === state.selectedEvalKey) || entries[0];

    const tableRows = entries.map((e) => {
      const rk = e.run_key || e.task_id;
      const isSel = sel && (sel.run_key || sel.task_id) === rk;
      const done = e.status === "completed" || e.status === "failed";
      return `<tr style="${isSel ? "background:var(--clay-soft)" : ""}">
        <td><strong>${esc(e.task_id)}</strong><span class="task-id-sub">${esc(e.model)} · ${esc(e.privilege_mode || "zero_privilege_fpv")}</span></td>
        <td><span class="tag">${esc(e.level)}</span></td>
        <td class="muted">${esc(e.scene_id || "—")}</td>
        <td><span class="pill ${esc(statusTone[e.status] || "partial")}">${esc(statusLabel[e.status] || e.status)}</span></td>
        <td>${done ? `<span class="pill ${e.binary_success ? "passed" : "failed"}">${e.binary_success ? "PASS" : "FAIL"}</span>` : `<span class="muted">—</span>`}</td>
        <td><strong>${fmt(e.process_score_pct, "")}</strong></td>
        <td class="muted">${fmt(e.milestone_score_pct, "%")} (${e.milestones_passed || 0}/${e.milestones_total || 0})</td>
        <td class="muted">${fmt(e.check_score_pct, "%")} (${e.checks_passed || 0}/${e.checks_total || 0})</td>
        <td class="muted">${fmt(e.safety_score_pct, "%")}</td>
        <td class="muted">${e.steps_taken != null ? e.steps_taken + " 步" : "—"} / ${e.duration_s != null ? e.duration_s + " s" : "—"}</td>
        <td><button class="mini-btn ${isSel ? "primary" : ""}" type="button" data-eval-select="${esc(rk)}">${isSel ? "已展开" : "详情"}</button></td>
      </tr>`;
    }).join("");

    const mItems = (sel.milestone_details || []).map((m) => `
      <li class="milestone-item ${m.passed ? "ok" : "fail"}">
        <span><strong>#${esc(m.index)}</strong> ${esc(m.title_zh)} ${m.reason ? `<span class="muted">· ${esc(m.reason)}</span>` : ""}</span>
        <span class="pill ${m.passed ? "passed" : "failed"}">${m.passed ? "PASS" : "FAIL"}</span>
      </li>`).join("");

    const detailPanel = `<section class="surface panel">
      <div class="detail-head" style="margin-bottom:12px">
        <div>
          <div class="eyebrow">${esc(sel.level)} · ${esc(sel.scene_id || "—")} · ${esc(sel.model)} · ${esc(sel.privilege_mode || "zero_privilege_fpv")}</div>
          <h2 style="margin:4px 0 6px">${esc(sel.task_id)} — 零特权闭环实飞详情</h2>
          <p style="margin:0;color:var(--ink-2)">${esc(sel.prompt_zh || "—")}</p>
        </div>
        <span class="pill ${esc(statusTone[sel.status] || "partial")}">${esc(statusLabel[sel.status] || sel.status)}</span>
      </div>
      <dl class="facts" style="margin-bottom:14px">
        <div><dt>过程分 (Process)</dt><dd>${fmt(sel.process_score_pct, " / 100")}</dd></div>
        <div><dt>里程碑 (Milestone)</dt><dd>${fmt(sel.milestone_score_pct, "%")} (${sel.milestones_passed || 0}/${sel.milestones_total || 0})</dd></div>
        <div><dt>检查项 (Checks)</dt><dd>${fmt(sel.check_score_pct, "%")} (${sel.checks_passed || 0}/${sel.checks_total || 0})</dd></div>
        <div><dt>安全分 (Safety)</dt><dd>${fmt(sel.safety_score_pct, "%")}</dd></div>
        <div><dt>碰撞次数 / 最小间距</dt><dd>${sel.collisions_count != null ? sel.collisions_count : "—"} 次 · ${sel.min_separation_m != null ? sel.min_separation_m + " m" : "—"}</dd></div>
        <div><dt>决策步数 / 飞行时长</dt><dd>${sel.steps_taken != null ? sel.steps_taken + " steps" : "—"} · ${sel.duration_s != null ? sel.duration_s + " s" : "—"}</dd></div>
      </dl>
      ${sel.notes ? `<div class="notice info" style="margin-bottom:14px">${esc(sel.notes)}</div>` : ""}
      ${sel.video_url ? `<h3 style="margin:0 0 8px;font:500 16px var(--serif)">零特权实飞录像（eval_video.mp4）</h3><video class="video-player" controls preload="metadata" src="${esc(sel.video_url)}"></video>` : `<p class="muted">当前状态（${esc(statusLabel[sel.status] || sel.status)}）暂无可播放实飞视频。</p>`}
      <h3 style="margin:16px 0 8px;font:500 16px var(--serif)">逐条里程碑达成明细（${(sel.milestone_details || []).length} 条）</h3>
      ${mItems ? `<ul class="milestone-list">${mItems}</ul>` : `<p class="muted">暂无里程碑明细（等待评测运行完成）</p>`}
    </section>`;

    return `<div class="eval-cards">${cardsHtml}</div>
      <section class="surface panel">
        <h2>零特权评测明细表（${entries.length} 题，已完成 ${zp.completed || 0}/${zp.total || 0}）</h2>
        <div class="progress-table-wrap"><table class="progress-table">
          <thead><tr><th>任务 / 模型</th><th>等级</th><th>场景</th><th>状态</th><th>Binary</th><th>过程分</th><th>里程碑</th><th>检查项</th><th>安全分</th><th>步数 / 时长</th><th></th></tr></thead>
          <tbody>${tableRows}</tbody>
        </table></div>
      </section>
      ${detailPanel}`;
  }

  function renderRunsView() {
    const runs = state.data.runs || [];
    if (!runs.length) {
      return `<section class="surface panel">
        <h2>实机运行与演示视频归档</h2>
        <div class="notice info">当前 <code>datasets/multidrone_language/runs/</code> 下暂无实机录制目录。完成 CFS UE 5.8.3 实机录制并经 <code>tar + sftp</code> 同步至 ZW 后，本页将自动发现运行记录、评分 JSON、特权位姿指标与多视角 MP4 视频。</div>
        <pre class="cmd-block"># CFS 实机录制命令 (GPU 4 空闲)：
.venv-airsim/bin/python datasets/multidrone_language/benchmarks/red_sedan/fly.py --graphics-adapter 4 --startup-timeout 3600

# 离线评分与 5 路视频完整性复核：
.venv-airsim/bin/python datasets/multidrone_language/benchmarks/red_sedan/verify.py datasets/multidrone_language/runs/&lt;YYYY-MM-DD&gt;/red_sedan_front_rear_&lt;id&gt;</pre>
      </section>`;
    }
    const trs = runs.map((r) => `<tr>
      <td><strong>${esc(r.run_id)}</strong><span class="task-id-sub">${esc(r.day)}</span></td>
      <td><a class="task-link" href="/task/${encodeURIComponent(r.task_id)}" data-task="${esc(r.task_id)}">${esc(r.task_id)}</a></td>
      <td><span class="pill ${r.success ? "passed" : "failed"}">${r.success ? "PASS" : "CHECK"}</span></td>
      <td class="muted">${r.duration_s != null ? r.duration_s.toFixed(2) + " s" : "—"}</td>
      <td class="muted">${r.joint_terminal_hold_s != null ? r.joint_terminal_hold_s.toFixed(2) + " s" : "—"}</td>
      <td class="muted">${r.min_separation_m != null ? r.min_separation_m.toFixed(2) + " m" : "—"}</td>
      <td class="muted">${Object.keys(r.videos || {}).join(", ") || "—"}</td>
      <td><a class="mini-btn" href="/task/${encodeURIComponent(r.task_id)}" data-task="${esc(r.task_id)}">查看视频与指标</a></td>
    </tr>`).join("");
    return `<section class="surface panel">
      <h2>已发现的实机录制（${runs.length}）</h2>
      <div class="progress-table-wrap"><table class="progress-table">
        <thead><tr><th>Run ID / 日期</th><th>所属任务</th><th>评分</th><th>总时长</th><th>联合悬停</th><th>最小间距</th><th>可用视频流</th><th></th></tr></thead>
        <tbody>${trs}</tbody>
      </table></div>
    </section>`;
  }

  function renderRunPanel(task) {
    const runs = task.runs || [];
    if (!runs.length) {
      return `<section class="surface panel">
        <h2>${task.category === "diagnostic" ? "诊断资料" : "演示视频与指标"}</h2>
        <div class="notice warning">${esc(task.stages.find(s => s.key === "recorded")?.note || "尚未发现可播放的录制结果。")}</div>
        ${task.launch_cmd ? `<div class="muted">CFS 实机录制命令：</div><pre class="cmd-block">${esc(task.launch_cmd)}</pre>` : ""}
        ${task.test_cmd ? `<div class="muted" style="margin-top:10px">离线单测验证命令：</div><pre class="cmd-block">${esc(task.test_cmd)}</pre>` : ""}
      </section>`;
    }
    const idx = Math.min(state.selectedRunIdx, runs.length - 1);
    const run = runs[idx];
    const streams = Object.keys(run.videos || {});
    if (!streams.includes(state.selectedStream) && streams.length) {
      state.selectedStream = streams.includes("demo") ? "demo" : streams[0];
    }
    const activeVideo = (run.videos || {})[state.selectedStream];
    const streamBtns = streams.map((s) =>
      `<button class="seg-btn ${s === state.selectedStream ? "active" : ""}" data-stream="${esc(s)}" type="button">${esc(s)}</button>`
    ).join("");
    const checksHtml = Object.entries(run.checks || {}).map(([k, ok]) =>
      `<span class="pill ${ok ? "passed" : "failed"}">${esc(k)}: ${ok ? "PASS" : "FAIL"}</span>`
    ).join(" ");
    const kpiHtml = `<dl class="facts" style="margin-bottom:14px">
      <div><dt>同步总帧数</dt><dd>${run.frames != null ? run.frames + " frames" : "—"}</dd></div>
      <div><dt>飞行总时长</dt><dd>${run.duration_s != null ? run.duration_s.toFixed(2) + " s" : "—"}</dd></div>
      <div><dt>终端联合悬停</dt><dd>${run.joint_terminal_hold_s != null ? run.joint_terminal_hold_s.toFixed(3) + " s" : "—"}</dd></div>
      <div><dt>最小机间距离</dt><dd>${run.min_separation_m != null ? run.min_separation_m.toFixed(3) + " m" : "—"}</dd></div>
      <div><dt>空中碰撞</dt><dd>${(run.collisions || []).length}</dd></div>
      <div><dt>视频流数量</dt><dd>${streams.length} 路</dd></div>
    </dl>`;
    const fmtNum = (v, digits) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "—");
    const fmtVec = (v, digits) => (Array.isArray(v) ? "[" + v.map((x) => (typeof x === "number" && Number.isFinite(x) ? x.toFixed(digits) : String(x))).join(", ") + "]" : "—");
    const fmtVal = (v) => {
      if (v == null) return "—";
      if (typeof v === "number") return Number.isFinite(v) ? String(Number(v.toFixed(4))) : String(v);
      if (typeof v === "boolean" || typeof v === "string") return String(v);
      if (Array.isArray(v)) return v.length <= 6 ? "[" + v.map((x) => (typeof x === "number" ? Number(x.toFixed(2)) : String(x))).join(", ") + "]" : `[${v.length} items]`;
      return JSON.stringify(v);
    };

    const finalObj = (run.final_metrics && typeof run.final_metrics === "object" && !Array.isArray(run.final_metrics)) ? run.final_metrics : {};
    const finalEntries = Object.entries(finalObj);
    const isPerDroneTable = finalEntries.length > 0 && finalEntries.every(([, m]) =>
      m && typeof m === "object" && !Array.isArray(m) &&
      ("position_error_m" in m || "xy_error_m" in m || "car_local_pos_m" in m || "local_pos_m" in m)
    );
    const isCarTask = isPerDroneTable && finalEntries.some(([, m]) => m.facing_dot != null || m.car_local_pos_m != null);
    const metricHead = isCarTask
      ? `<tr><th>无人机</th><th>车身局部坐标 (front,right,up m)</th><th>终点误差</th><th>朝向角误差</th><th>facing_dot</th><th>速度</th><th>可见锚点</th><th>判定</th></tr>`
      : `<tr><th>无人机</th><th>场地局部坐标 (fwd,east,agl m)</th><th>水平 XY 误差</th><th>AGL 高度</th><th>朝向角误差</th><th>速度</th><th>三维误差</th><th>判定</th></tr>`;
    const metricRows = isPerDroneTable ? finalEntries.map(([name, m]) => isCarTask ? `<tr>
      <td><strong>${esc(name)}</strong></td>
      <td class="muted">${esc(fmtVec(m.car_local_pos_m, 2))}</td>
      <td class="muted">${m.position_error_m != null ? fmtNum(m.position_error_m, 3) + " m" : "—"}</td>
      <td class="muted">${m.heading_error_deg != null ? fmtNum(m.heading_error_deg, 2) + "°" : "—"}</td>
      <td class="muted">${fmtNum(m.facing_dot, 4)}</td>
      <td class="muted">${m.speed_mps != null ? fmtNum(m.speed_mps, 3) + " m/s" : "—"}</td>
      <td class="muted">${m.visible_anchors != null ? m.visible_anchors + "/5" : "—"}</td>
      <td><span class="pill ${m.pass ? "passed" : "failed"}">${m.pass ? "PASS" : "FAIL"}</span></td>
    </tr>` : `<tr>
      <td><strong>${esc(name)}</strong></td>
      <td class="muted">${esc(fmtVec(m.local_pos_m, 3))}</td>
      <td class="muted">${m.xy_error_m != null ? fmtNum(m.xy_error_m, 4) + " m" : "—"}</td>
      <td class="muted">${m.agl_m != null ? fmtNum(m.agl_m, 3) + " m" : "—"}</td>
      <td class="muted">${m.heading_error_deg != null ? fmtNum(m.heading_error_deg, 3) + "°" : "—"}</td>
      <td class="muted">${m.speed_mps != null ? fmtNum(m.speed_mps, 3) + " m/s" : "—"}</td>
      <td class="muted">${m.position_error_m != null ? fmtNum(m.position_error_m, 3) + " m" : "—"}</td>
      <td><span class="pill ${m.pass ? "passed" : "failed"}">${m.pass ? "PASS" : "FAIL"}</span></td>
    </tr>`).join("") : "";
    const phaseRows = (run.phases || []).map((p, idx) => `<tr>
      <td class="muted">#${idx + 1}</td>
      <td><strong>${esc(p.name)}</strong></td>
      <td class="muted">${p.frame != null ? p.frame : "—"}</td>
      <td class="muted">${p.t_s != null ? fmtNum(p.t_s, 2) + " s" : "—"}</td>
      <td class="muted">${p.mean_agl_m != null ? fmtNum(p.mean_agl_m, 2) + " m" : "—"}</td>
      <td class="muted">${p.min_pair_m != null ? fmtNum(p.min_pair_m, 2) + " m" : "—"}</td>
      <td class="muted">${p.max_xy_error_m != null ? fmtNum(p.max_xy_error_m, 3) + " m" : "—"}</td>
      <td><span class="pill passed">REACHED</span></td>
    </tr>`).join("");
    const extraFacts = {};
    if (!isPerDroneTable) {
      for (const [k, v] of finalEntries) {
        if (k !== "agents") extraFacts[k] = v;
      }
    }
    for (const [k, v] of Object.entries(run.summary_metrics || {})) {
      if (!(k in extraFacts)) extraFacts[k] = v;
    }
    const summaryMetricsHtml = Object.entries(extraFacts).slice(0, 20).map(([k, v]) =>
      `<div><dt>${esc(k)}</dt><dd>${esc(fmtVal(v))}</dd></div>`
    ).join("");
    const previewImgs = Object.entries(run.previews || {}).map(([name, url]) =>
      `<figure style="margin:0"><figcaption class="muted">${esc(name)}</figcaption><img src="${esc(url)}" alt="${esc(name)}"></figure>`
    ).join("");

    return `<section class="surface panel">
      <div class="detail-head" style="margin-bottom:12px">
        <div><h2 style="margin:0">实机演示视频与特权指标</h2><span class="muted">${esc(run.day)}/${esc(run.run_id)}</span></div>
        <span class="pill ${run.success ? "passed" : "failed"}">${run.success ? "VERIFIED PASS" : "CHECK REQUIRED"}</span>
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:14px">${checksHtml}</div>
      ${kpiHtml}
      ${streams.length ? `<div class="seg" role="group" aria-label="视频流切换">${streamBtns}</div>` : ""}
      ${activeVideo ? `<video class="video-player" controls preload="metadata" src="${esc(activeVideo.url)}"></video>` : `<p class="muted">暂无可播放 MP4 视频流</p>`}
      ${phaseRows ? `<h3 style="margin:18px 0 8px;font:500 16px var(--serif)">有序编队阶段达成记录（${run.phases.length} 阶段）</h3>
        <div class="progress-table-wrap"><table class="progress-table" style="min-width:640px">
          <thead><tr><th>顺序</th><th>阶段</th><th>帧号</th><th>仿真时刻</th><th>平均 AGL</th><th>最小间距</th><th>最大 XY 误差</th><th>状态</th></tr></thead>
          <tbody>${phaseRows}</tbody>
        </table></div>` : ""}
      ${metricRows ? `<h3 style="margin:18px 0 8px;font:500 16px var(--serif)">终态特权位姿与指标（final_metrics）</h3>
        <div class="progress-table-wrap"><table class="progress-table" style="min-width:700px">
          <thead>${metricHead}</thead>
          <tbody>${metricRows}</tbody>
        </table></div>` : (summaryMetricsHtml ? `<h3 style="margin:18px 0 8px;font:500 16px var(--serif)">实机评测关键指标（metrics.json）</h3><dl class="facts">${summaryMetricsHtml}</dl>` : "")}
      ${previewImgs ? `<div class="preview-strip">${previewImgs}</div>` : ""}
    </section>`;
  }

  function renderDetailView(taskId) {
    const task = (state.data.tasks || []).find((t) => t.id === taskId);
    if (!task) return `<div class="notice error">未找到任务：${esc(taskId)}</div>`;

    const stagesHtml = (task.stages || []).map((st) => `
      <div class="stage-card ${esc(st.status)}">
        <h4><span>${esc(st.short)}</span><span class="pill ${esc(st.status)}">${esc(st.status_label)}</span></h4>
        <p>${esc(st.note || st.description)}</p>
      </div>`).join("");

    const criteriaHtml = Object.entries(task.criteria || {}).map(([k, v]) =>
      `<div><dt>${esc(k)}</dt><dd>${esc(typeof v === "object" ? JSON.stringify(v) : v)}</dd></div>`
    ).join("");

    const fmtPt = (p) => (Array.isArray(p) ? "[" + p.map((x) => (typeof x === "number" ? Number(x.toFixed(2)) : x)).join(", ") + "]" : "—");
    const agentRows = Object.entries(task.agents || {}).map(([name, ag]) => {
      if (!ag || typeof ag !== "object") return "";
      const stObj = (ag.start && typeof ag.start === "object") ? ag.start : null;
      const glObj = (ag.goal && typeof ag.goal === "object") ? ag.goal : null;
      const stPt = (stObj && (stObj.car_m || stObj.local_m || stObj.world_ned_m)) || ag.start_ned_m || ag.start_local_m;
      const glPt = (glObj && (glObj.car_m || glObj.local_m || glObj.world_ned_m)) || ag.goal_ned_m || ag.goal_local_m;
      const yawVal = (glObj && glObj.yaw_deg != null) ? glObj.yaw_deg : (stObj && stObj.yaw_deg != null ? stObj.yaw_deg : null);
      return `<tr>
        <td><strong>${esc(name)}</strong> (${esc(ag.role || "drone")})</td>
        <td class="muted">${esc(fmtPt(stPt))}</td>
        <td class="muted">${esc(fmtPt(glPt))}</td>
        <td class="muted">${yawVal != null && Number.isFinite(Number(yawVal)) ? Number(yawVal).toFixed(2) + "°" : "—"}</td>
      </tr>`;
    }).join("");

    const tagsHtml = (task.tags || []).map((tg) => `<span class="tag">${esc(tg)}</span>`).join(" ");
    const filesHtml = (task.source_files || []).map((f) => `<code>${esc(f)}</code>`).join(" · ");

    const milestonesHtml = (task.milestones_zh || []).length
      ? `<ol style="margin:10px 0 10px 20px;padding:0;color:var(--ink-2);font-size:13px">${task.milestones_zh.map((m) => `<li style="margin:4px 0">${esc(m)}</li>`).join("")}</ol>`
      : "";

    const siblings = task.siblings || [];
    const variantSwitcher = siblings.length > 0 ? `<div class="variant-switcher" aria-label="多场景变体切换">
      <span class="muted">场景变体 (${siblings.length}/3):</span>
      ${siblings.map((sb) => `<a class="variant-chip ${sb.id === task.id ? "active" : ""}" href="/task/${encodeURIComponent(sb.id)}" data-task="${esc(sb.id)}"><span>${esc(sb.scene_slot)}</span><span>·</span><span>${esc(sb.scene_id)}</span></a>`).join("")}
    </div>` : "";

    return `
      <nav class="breadcrumb"><a href="/progress/" data-nav="progress">← 返回构题进度</a> <span>/</span> <span>${esc(task.id)}</span></nav>
      ${variantSwitcher}
      ${task.review_id ? `<div class="notice">本页展示构建录像和对应评分。<a class="mini-btn" href="/review/?task=${encodeURIComponent(task.review_id)}">查看本轮复审视频和指令</a></div>` : ""}
      <div class="detail-head">
        <div>
          <div class="eyebrow">#${task.number} · ${task.scene_slot ? `${esc(task.scene_slot)} · ` : ""}${esc(task.category_label)} · ${esc(task.scene_id)} · ${task.drone_count} DRONES</div>
          <h1 class="detail-title">${esc(task.title)}</h1>
          <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center">${tagsHtml}</div>
        </div>
        <span class="pill ${esc(task.status)}">${esc(task.status_label)}</span>
      </div>

      <section class="surface panel">
        <h2>任务指令与目标语义</h2>
        <p style="margin:0 0 10px;font-size:15px">${esc(task.instruction || "—")}</p>
        ${milestonesHtml}
        <div class="muted">Map: <code>${esc(task.map_asset)}</code> · Owner: <code>${esc(task.owner)}</code> · 源码: ${filesHtml || "—"}</div>
      </section>

      <section class="surface panel">
        <h2>构题管线 5 阶段进度（${task.completed_stages}/${task.total_stages} 已完成）</h2>
        <div class="stage-grid">${stagesHtml}</div>
      </section>

      <div class="two-col">
        <section class="surface panel" style="margin-bottom:0">
          <h2>俯视空间几何与航迹规划示意</h2>
          <canvas class="detail-canvas" width="720" height="450" data-canvas-detail="${esc(task.id)}"></canvas>
        </section>
        <section class="surface panel" style="margin-bottom:0">
          <h2>评测判定标准（Criteria）</h2>
          <dl class="facts">${criteriaHtml || `<div class="muted">无结构化阈值</div>`}</dl>
          ${agentRows ? `<h3 style="margin:16px 0 8px;font:500 16px var(--serif)">机群起终点与朝向（车身局部系 m）</h3>
            <div class="progress-table-wrap"><table class="progress-table" style="min-width:420px">
              <thead><tr><th>角色</th><th>起点 (前,右,上)</th><th>终点 (前,右,上)</th><th>目标 Yaw</th></tr></thead>
              <tbody>${agentRows}</tbody>
            </table></div>` : ""}
        </section>
      </div>
      ${renderRunPanel(task)}`;
  }

  function render() {
    if (!state.data) return;
    const r = state.route;
    document.querySelectorAll(".nav-links a").forEach((a) => {
      const target = a.dataset.nav;
      if (target === r.view || (r.view === "detail" && target === "progress")) {
        a.setAttribute("aria-current", "page");
      } else {
        a.removeAttribute("aria-current");
      }
    });

    const activeEl = document.activeElement;
    const restoreSearch = activeEl && activeEl.id === "flt-q"
      ? { start: activeEl.selectionStart, end: activeEl.selectionEnd }
      : null;

    const root = $("#app-root");
    try {
      if (r.view === "evals") root.innerHTML = renderEvalsView();
      else if (r.view === "tasks") root.innerHTML = renderTasksView();
      else if (r.view === "scenes") root.innerHTML = renderScenesView();
      else if (r.view === "runs") root.innerHTML = renderRunsView();
      else if (r.view === "detail") root.innerHTML = renderDetailView(r.taskId);
      else root.innerHTML = renderProgressView();
      $("#error-box").hidden = true;
    } catch (err) {
      $("#error-box").hidden = false;
      $("#error-box").textContent = "页面渲染异常: " + (err && err.message ? err.message : String(err));
      root.innerHTML = `<div class="notice error">渲染失败，请点击“刷新”重试。</div>`;
      return;
    }

    if (restoreSearch) {
      const nextInput = $("#flt-q", root);
      if (nextInput) {
        nextInput.focus();
        if (restoreSearch.start != null && restoreSearch.end != null) {
          nextInput.setSelectionRange(restoreSearch.start, restoreSearch.end);
        }
      }
    }

    // Paint canvases
    root.querySelectorAll("canvas[data-canvas-task]").forEach((cv) => {
      const t = state.data.tasks.find((x) => x.id === cv.dataset.canvasTask);
      window.SwarmCanvas.render(cv, t, true);
    });
    root.querySelectorAll("canvas[data-canvas-detail]").forEach((cv) => {
      const t = state.data.tasks.find((x) => x.id === cv.dataset.canvasDetail);
      window.SwarmCanvas.render(cv, t, false);
    });
  }

  document.addEventListener("click", (e) => {
    const evalOpen = e.target.closest("a[data-eval-open]");
    if (evalOpen) { e.preventDefault(); state.selectedEvalKey = evalOpen.dataset.evalOpen; navigate("/evals/"); return; }
    const evalSel = e.target.closest("button[data-eval-select]");
    if (evalSel) { state.selectedEvalKey = evalSel.dataset.evalSelect; render(); return; }
    const nav = e.target.closest("a[data-nav]");
    if (nav) { e.preventDefault(); navigate(nav.getAttribute("href")); return; }
    const taskLink = e.target.closest("a[data-task]");
    if (taskLink) { e.preventDefault(); state.selectedRunIdx = 0; navigate("/task/" + encodeURIComponent(taskLink.dataset.task)); return; }
    const catBtn = e.target.closest("button[data-cat]");
    if (catBtn) { state.filters.category = catBtn.dataset.cat; render(); return; }
    const streamBtn = e.target.closest("button[data-stream]");
    if (streamBtn) { state.selectedStream = streamBtn.dataset.stream; render(); return; }
  });

  document.addEventListener("input", (e) => {
    if (e.target.id === "flt-q" && !e.isComposing) { state.filters.q = e.target.value; render(); }
  });
  document.addEventListener("compositionend", (e) => {
    if (e.target.id === "flt-q") { state.filters.q = e.target.value; render(); }
  });
  document.addEventListener("change", (e) => {
    if (e.target.id === "flt-slot") { state.filters.slot = e.target.value; render(); }
    if (e.target.id === "flt-owner") { state.filters.owner = e.target.value; render(); }
    if (e.target.id === "flt-status") { state.filters.status = e.target.value; render(); }
  });
  window.addEventListener("popstate", () => { state.route = parseRoute(); render(); });
  window.addEventListener("hashchange", () => { state.route = parseRoute(); render(); });
  $("#btn-refresh").addEventListener("click", () => fetchOverview());

  state.route = parseRoute();
  fetchOverview();
  if (!window.__SWARMFLOW_STATIC_DATA__ && window.location.protocol !== "file:") {
    window.setInterval(() => {
      const vid = document.querySelector("video");
      if (state.route.view === "detail" || (vid && !vid.paused)) return;
      fetchOverview();
    }, 10000);
  }
})();
