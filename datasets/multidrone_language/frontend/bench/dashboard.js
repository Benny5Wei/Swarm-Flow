import {$, api, el, link} from '/shared/core.js';
import {sessionReady} from '/shared/session.js';
import {initLanguage} from '/bench/i18n.js';
import {initScenes} from '/bench/scenes.js';
import {initPicker} from '/bench/picker.js';

initLanguage();

function attachReviewBoard() {
  const origin = location.protocol + '//' + location.hostname + ':8416';
  const entry = link('评审与同步', origin + '/');
  $('sitesLink').after(entry);
  const frame = el('iframe');
  frame.title = 'CoFly-S 评审与同步';
  frame.height = '0';
  frame.style.cssText = 'display:block;width:100%;border:0';
  window.addEventListener('message', event => {
    if (event.origin !== origin || event.source !== frame.contentWindow) return;
    const height = event.data?.reviewHeight;
    if (Number.isFinite(height) && height > 0) {
      frame.height = String(Math.min(2400, Math.ceil(height)));
      frame.style.marginBottom = '18px';
    }
  });
  frame.src = origin + '/?embed=1';
  $('board').querySelector('.metric-grid').after(frame);
  $('refreshBoard').addEventListener('click', () => frame.contentWindow.postMessage('refresh', origin));
}

if (location.port === '8415') attachReviewBoard();

const kinds = {bench: 'bench', batches: 'batch', evaluations: 'evaluation'};
const labels = {
  running: '进行中', queued: '待开始', completed: '已结束', halted: '已停止',
  failed: '失败', interrupted: '已中断', incomplete: '产物未齐', unknown: '待确认',
};
const attention = new Set(['failed', 'halted', 'interrupted', 'incomplete', 'unknown']);
const dateFormat = new Intl.DateTimeFormat('zh-CN', {
  month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false,
});
const opened = new Map();
let nodes = [], warnings = [], remote = {jobs: [], repo_id: ''}, kind = 'bench', onBoard = true, loading = false, error = '', timer;
let recordsKey = null, nodeOptionsKey = null, showPicker;

function timeText(value) {
  const date = new Date(value);
  return value && Number.isFinite(date.getTime()) ? dateFormat.format(date) : '—';
}

function badge(label, state) {
  return el('span', label, 'badge ' + (attention.has(state) || state === 'offline' ? 'attention' : state));
}

function statusOf(row, node) {
  if ((error || node.status !== 'online') && ['running', 'queued'].includes(row.status)) return 'unknown';
  return row.status;
}

function progress(value, total, label) {
  const meter = document.createElement('progress');
  meter.max = Math.max(total, 1);
  meter.value = value;
  meter.setAttribute('aria-label', label);
  return meter;
}

function renderNodes() {
  const cards = nodes.map(node => {
    const card = el('div', '', 'node-card');
    const head = el('div', '', 'node-head');
    const state = error ? 'offline' : node.status;
    head.append(el('h3', node.label), badge({online: '在线', offline: '离线', connecting: '读取中'}[state], state));
    const running = node.jobs.filter(job => job.kind === 'bench' && statusOf(job, node) === 'running').length;
    const type = node.transport === 'ssh' ? 'SSH' : '本地';
    card.append(head, el('p', state === 'online' ? type + ' · ' + running + ' 个 bench 实例生成中' : type, 'meta'));
    for (const gpu of node.gpus) {
      const block = el('div', '', 'gpu');
      block.append(el('div', 'GPU ' + gpu.index + ' · ' + gpu.name));
      if (gpu.utilization != null) {
        block.append(el('span', '利用率 ' + gpu.utilization + '%', 'muted'),
          progress(gpu.utilization, 100, 'GPU 利用率'));
      }
      card.append(block);
    }
    if (node.error) card.append(el('p', node.error, 'note'));
    if (node.updated_at) card.append(el('p', '上次同步 ' + timeText(node.updated_at), 'meta'));
    return card;
  });
  $('nodes').replaceChildren(...cards);
  $('nodeCount').textContent = nodes.length + ' 个';
  const signature = JSON.stringify(nodes.map(({id, label}) => [id, label]));
  if (signature !== nodeOptionsKey) {
    const select = $('nodeFilter'), previous = select.value;
    select.replaceChildren(new Option('全部节点', ''), ...nodes.map(node => new Option(node.label, node.id)));
    if (nodes.some(node => node.id === previous)) select.value = previous;
    nodeOptionsKey = signature;
  }
}

function renderMetrics(rows) {
  const benches = rows.filter(({job}) => job.kind === 'bench');
  const hasData = nodes.some(node => node.updated_at);
  $('taskCount').textContent = hasData ? new Set(benches.map(({job}) => job.task)).size : '—';
  for (const [id, predicate] of [
    ['runningCount', state => state === 'running'],
    ['publishedCount', state => state === 'completed'],
    ['attentionCount', state => attention.has(state)],
  ]) $(id).textContent = hasData ? benches.filter(row => predicate(row.state)).length : '—';
}

function remoteStateLabel(state) {
  return {queued: '排队中', claimed: '已领取', running: 'GPU 渲染中', completed: '已完成', failed: '失败', cancelled: '已取消'}[state] || state || '待同步';
}

function renderRemote() {
  const jobs = remote.jobs || [];
  $('remoteRepo').href = 'https://modelscope.cn/datasets/' + (remote.repo_id || 'bennywei/swarm-flow_temp');
  if (!jobs.length) {
    $('remoteJobs').replaceChildren(el('p', remote.authenticated === false ? '暂无服务器任务 · 本机尚未登录 ModelScope，任务会保留在本地队列' : '暂无服务器任务', 'empty'));
    return;
  }
  const cards = jobs.slice().reverse().map(job => {
    const card = el('article', '', 'remote-job');
    const head = el('div', '', 'remote-job-head');
    head.append(el('code', job.job_id), badge(remoteStateLabel(job.state), job.state === 'failed' ? 'attention' : job.state));
    const status = job.status || {};
    const total = Number(status.total || 0), done = Number(status.done || status.completed_items || 0);
    card.append(head, el('p', [job.site_ref?.id, done || total ? `已完成 ${done} / ${total}` : '', status.message].filter(Boolean).join(' · '), 'meta'));
    if (status.result_manifest) card.append(link('查看回传清单 →', 'https://modelscope.cn/datasets/' + (remote.repo_id || 'bennywei/swarm-flow_temp') + '/blob/master/' + status.result_manifest));
    if (job.sync_error) card.append(el('p', job.sync_error, 'note'));
    return card;
  });
  $('remoteJobs').replaceChildren(...cards);
}

function instanceView({job, node, state}, showPreview) {
  const section = el('div', '', 'instance');
  const head = el('div', '', 'instance-head');
  const stateLabel = job.kind === 'bench' && state === 'completed' ? '已发布' : labels[state] || state;
  head.append(el('code', job.instance), badge(stateLabel, state));
  const source = node.label + (node.transport === 'ssh' ? ' (SSH)' : '');
  const parts = [source, job.gpu, job.stage, timeText(job.updated_at)];
  if (node.status !== 'online' || error) parts.unshift('上次同步记录');
  section.append(head, el('p', parts.filter(Boolean).join(' · '), 'meta'));
  if (job.kind === 'batch') {
    section.append(el('p', '已处理 ' + job.done + ' / ' + job.total + ' 项 · 自动质检通过 ' +
      job.passed + ' · 未通过 ' + job.failed, 'note'));
    if (Object.keys(job.tasks || {}).length) {
      const table = el('table', '', 'task-counts');
      const header = table.createTHead().insertRow();
      for (const text of ['任务', '计划', '质检通过', '质检未通过']) header.append(el('th', text));
      const body = table.createTBody();
      for (const [id, counts] of Object.entries(job.tasks).sort(([a], [b]) => a.localeCompare(b))) {
        const tr = body.insertRow();
        tr.append(el('th', id), el('td', counts.total), el('td', counts.passed), el('td', counts.failed));
      }
      section.append(table);
    }
  } else if (Number.isFinite(job.frames)) {
    const duration = Number.isFinite(job.duration_s) ? ' · ' + job.duration_s.toFixed(1) + ' 仿真秒' : '';
    section.append(el('p', job.frames + ' 帧' + duration, 'note'));
  }
  if (job.note) section.append(el('p', job.note, 'note'));
  section.append(el('code', job.output, 'location'));
  if (job.preview && node.id === 'local') {
    const [, day, instance] = job.output.split('/');
    const details = el('details', '', 'evidence');
    details.dataset.key = JSON.stringify(['preview', node.id, job.id]);
    details.open = opened.get(details.dataset.key) ?? showPreview;
    const img = document.createElement('img');
    img.alt = job.instance + ' 的机载首末帧';
    const load = () => {
      if (details.open && !img.hasAttribute('src'))
        img.src = '/api/bench/preview/' + encodeURIComponent(day) + '/' + encodeURIComponent(instance);
    };
    details.append(el('summary', '查看首末帧'), img);
    details.addEventListener('toggle', load);
    load();
    section.append(details);
  }
  return section;
}

function taskView(task, entries, first) {
  const {job} = entries[0];
  const group = el('details', '', 'record');
  group.dataset.key = JSON.stringify([kind, task]);
  group.open = opened.get(group.dataset.key) ?? (kind === 'bench' && first);
  const summary = el('summary');
  const name = el('div', '', 'record-title');
  name.append(el('strong', job.title));
  if (job.title !== task) name.append(el('code', task));
  const info = el('div', '', 'progress-info');
  const total = kind === 'batch' ? entries.reduce((n, x) => n + x.job.total, 0) : entries.length;
  const done = kind === 'batch' ? entries.reduce((n, x) => n + x.job.done, 0)
    : entries.filter(x => x.state === 'completed').length;
  const unit = {bench: '已发布', batch: '已处理', evaluation: '已有指标'}[kind];
  const text = unit + ' ' + done + ' / ' + total;
  info.append(el('span', text), progress(done, total, text));
  const ongoing = entries.filter(x => x.state === 'running').length;
  const issues = entries.filter(x => attention.has(x.state)).length;
  if (ongoing || issues) info.append(el('span', [ongoing && ongoing + ' 进行中', issues && issues + ' 需关注'].filter(Boolean).join(' · ')));
  else if (entries.some(x => x.state === 'queued')) info.append(el('span', '待开始'));
  summary.append(name, info);
  const list = el('div', '', 'instances');
  const showPreview = group.open && first && entries.length === 1;
  list.append(...entries.map(row => instanceView(row, showPreview)));
  group.append(summary, list);
  return group;
}

function renderRecords(rows) {
  const wantedNode = $('nodeFilter').value, stateFilter = $('statusFilter').value;
  const query = $('searchJobs').value.trim().toLowerCase();
  function contains(field) {
    const text = String(field ?? '');
    return text.toLowerCase().includes(query) ||
      (/[\u3400-\u9fff]/.test(text) && ConsolePreferences.translate(text, 'en').toLowerCase().includes(query));
  }
  const matches = rows.filter(({job, node, state}) =>
    job.kind === kind && (!wantedNode || node.id === wantedNode) &&
    (!stateFilter || (stateFilter === 'attention' ? attention.has(state) : stateFilter === state)) &&
    (!query || [job.title, job.task, job.instance, job.site_id, node.label, job.stage, ...Object.keys(job.tasks || {})].some(contains)));
  matches.sort((a, b) => Number(b.state === 'running') - Number(a.state === 'running') ||
    (b.job.updated_at || '').localeCompare(a.job.updated_at || '') || a.job.id.localeCompare(b.job.id));
  const groups = new Map();
  for (const row of matches) {
    if (!groups.has(row.job.task)) groups.set(row.job.task, []);
    groups.get(row.job.task).push(row);
  }
  $('recordCount').textContent = matches.length + ' 条记录';
  const empty = wantedNode || stateFilter || query ? '没有符合筛选条件的记录'
    : nodes.some(node => node.updated_at) ? '尚无此类记录'
    : nodes.length && nodes.every(node => node.status === 'offline') ? '暂无可读取的节点快照' : '等待节点数据';
  const signature = JSON.stringify([kind, empty, matches.map(({job, node, state}) => [job, node.id, node.label, node.status, state, !!error])]);
  if (signature === recordsKey) return;
  recordsKey = signature;
  const host = $('jobs');
  for (const item of host.querySelectorAll('details')) opened.set(item.dataset.key, item.open);
  const focusedKey = host.contains(document.activeElement) ? document.activeElement.closest('details')?.dataset.key : null;
  const elements = [...groups].map(([name, entries], i) => taskView(name, entries, i === 0));
  host.replaceChildren(...(elements.length ? elements : [el('p', empty, 'empty')]));
  if (focusedKey) Array.from(host.querySelectorAll('details')).find(item => item.dataset.key === focusedKey)
    ?.querySelector('summary')?.focus({preventScroll: true});
}

function render() {
  renderNodes();
  renderRemote();
  const rows = nodes.flatMap(node => node.jobs.map(job => ({job, node, state: statusOf(job, node)})));
  renderMetrics(rows);
  renderRecords(rows);
  const messages = [error, ...warnings, ...nodes.flatMap(node => node.warnings.map(text => node.label + ' · ' + text))].filter(Boolean);
  $('boardNotice').textContent = messages.join(' ｜ ');
  $('boardNotice').hidden = !messages.length;
  const local = nodes.find(node => node.id === 'local');
  $('syncTime').textContent = error ? '同步失败，等待重连' : local?.status === 'offline' ? '本机数据读取失败' : local?.updated_at
    ? '自动刷新 · 本机上次同步 ' + timeText(local.updated_at) : '正在读取执行节点…';
}

async function refresh() {
  clearTimeout(timer);
  if (loading || !onBoard || document.hidden) return;
  loading = true;
  $('refreshBoard').disabled = true;
  try {
    const [board, cloud] = await Promise.allSettled([api('/api/bench/overview'), api('/api/remote/jobs')]);
    if (board.status === 'rejected') throw board.reason;
    nodes = board.value.nodes; warnings = board.value.warnings;
    if (cloud.status === 'fulfilled') remote = cloud.value;
    error = '';
  } catch (failure) { error = '看板刷新失败 · ' + failure.message; }
  finally {
    loading = false;
    $('refreshBoard').disabled = false;
    render();
    if (onBoard && !document.hidden) timer = setTimeout(refresh, nodes.some(n => n.status === 'connecting') ? 1500 : 5000);
  }
}

function navigate() {
  const [page, params] = location.hash.slice(1).split('?');
  const onSites = ['sites', 'siteAuto'].includes(page);
  const onScenes = page === 'scenes';
  onBoard = !onSites && !onScenes;
  kind = kinds[page] || (location.pathname.startsWith('/evaluation') ? 'evaluation' : 'bench');
  $('board').hidden = !onBoard;
  $('sites').hidden = !onSites;
  $('scenes').hidden = !onScenes;
  for (const [id, current] of [['boardLink', onBoard], ['sitesLink', onSites], ['scenesLink', onScenes]]) {
    if (current) $(id).setAttribute('aria-current', 'page');
    else $(id).removeAttribute('aria-current');
  }
  for (const link of document.querySelectorAll('[data-kind]')) {
    if (link.dataset.kind === kind) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  $('searchJobs').value = new URLSearchParams(params).get('site') || '';
  $('statusFilter').value = '';
  $('nodeFilter').value = '';
  document.title = (onBoard ? 'Bench 生成看板' : onScenes ? '仿真场景' : '点位组') + ' · Colab UAVs';
  clearTimeout(timer);
  showPicker(onSites, new URLSearchParams(params).get('scene'));
  showScenes(onScenes);
  if (onBoard) { render(); void refresh(); }
}

const auth = await sessionReady;
const showScenes = initScenes(auth);
showPicker = initPicker(auth);
document.querySelector('.skip-link').addEventListener('click', event => {
  event.preventDefault();
  $('main').focus();
});
$('searchJobs').addEventListener('input', render);
for (const id of ['nodeFilter', 'statusFilter']) $(id).addEventListener('change', render);
$('refreshBoard').addEventListener('click', refresh);
window.addEventListener('hashchange', navigate);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && onBoard) void refresh();
  showPicker(!document.hidden && !$('sites').hidden);
  showScenes(!document.hidden && !$('scenes').hidden);
});
navigate();
