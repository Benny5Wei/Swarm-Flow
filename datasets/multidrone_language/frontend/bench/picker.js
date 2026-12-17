import {$, api, el} from '/shared/core.js';

const activeStates = new Set(['loading', 'selecting', 'ready', 'validating', 'committing', 'cancelling']);
const sessionKey = 'bench-site-picker';

export function initPicker(auth) {
  let health = null, session = null, sites = [], libraryKey = null, remoteJobs = [];
  let visible = false, polling = false, writing = false, revision = 0, timer;
  let feedback = '', connectionError = '', remembered = null, justSaved = null;
  const canOperate = auth && (!auth.enabled || ['admin', 'operator'].includes(auth.identity?.role));
  try { remembered = sessionStorage.getItem(sessionKey); } catch {}

  function accept(value) {
    session = value?.mode === 'site_auto' ? value : null;
    if (session?.status === 'site_saved') justSaved = session.site_ref?.id;
    remembered = activeStates.has(session?.status) ? session.id : null;
    try {
      if (remembered) sessionStorage.setItem(sessionKey, remembered);
      else sessionStorage.removeItem(sessionKey);
    } catch {}
  }

  function renderDetail() {
    const site = sites.find(row => row.site_ref.id === $('siteList').value);
    const detail = $('siteDetail');
    detail.replaceChildren();
    $('siteBatches').hidden = !site;
    $('remoteSubmit').disabled = !site || !canOperate || writing || remoteJobs.some(job => ['queued','claimed','running'].includes(job.state));
    $('remoteSubmit').textContent = remoteJobs.some(job => ['queued','claimed','running'].includes(job.state)) ? '服务器任务进行中' : '提交服务器渲染';
    $('remoteStatus').textContent = remoteJobs.map(job => `${job.job_id} · ${remoteStateLabel(job.state)}`).join(' ｜ ');
    if (!site) return;
    const facts = [
      ['地标', site.landmark_name || site.target],
      ['点位组 ID', site.site_ref.id],
      ['出生中心 · NED', site.center_world_ned_m.map(n => Number(n).toFixed(2)).join(', ') + ' m'],
      ['初始朝向', Number(site.heading_degrees).toFixed(1) + '°'],
      ['采集规模', site.options?.size_regime === 'scale_test' ? '规模测试' : '常规'],
      ['最多尝试', site.options?.limit ?? '全部可用组合'],
    ];
    for (const [name, value] of facts) detail.append(el('dt', name), el('dd', value));
    $('siteBatches').href = '#batches?site=' + encodeURIComponent(site.site_ref.id);
  }

  function remoteStateLabel(state) {
    return {queued: '排队中', claimed: '已领取', running: 'GPU 渲染中', completed: '已完成', failed: '失败'}[state] || state || '待同步';
  }

  function updateLibrary(items) {
    const key = JSON.stringify(items);
    const select = $('siteList');
    if (key !== libraryKey) {
      const previous = select.value;
      libraryKey = key;
      sites = items;
      select.replaceChildren(...items.map(site => new Option(
        (site.landmark_name || site.target) + ' · ' + site.site_ref.id, site.site_ref.id)));
      if (items.some(row => row.site_ref.id === previous)) select.value = previous;
      select.disabled = !items.length;
      $('siteCount').textContent = items.length + ' 组';
    }
    if (justSaved && items.some(row => row.site_ref.id === justSaved)) {
      select.value = justSaved;
      justSaved = null;
    }
    $('siteListStatus').textContent = items.length ? '' : '尚无已保存点位组';
    renderDetail();
  }

  function renderControls() {
    const active = activeStates.has(session?.status);
    const ready = health?.site_auto_schema === 'swarmflow-site-v1' && !health.selection_backend_restart_required;
    const busy = health?.any_busy || health?.selection_queue?.running;
    $('enterSite').disabled = !canOperate || writing || !ready || busy || active;
    $('cancelSelection').hidden = !active || !canOperate;
    $('cancelSelection').disabled = writing || !health || health.selection_id !== session?.id || session?.status === 'cancelling';
    let message = '本机可选点';
    if (active || session?.status === 'site_saved') {
      message = [session.message, session.preview?.landmark_name].filter(Boolean).join(' · ');
    } else if (!canOperate) message = '当前账户可查看已保存点位组';
    else if (!health) message = '正在连接本机服务…';
    else if (!ready) message = '本机选点服务需要加载匹配版本';
    else if (busy) message = '本机控制台已被其他任务占用';
    else if (session?.message) message = session.message;
    $('pickerStatus').textContent = connectionError || feedback || message;
  }

  async function poll() {
    clearTimeout(timer);
    if (!visible || polling || writing) return;
    polling = true;
    const token = revision;
    try {
      const selected = $('siteList').value;
      const requests = [api('/api/health'), api('/api/sites')];
      if (selected) requests.push(api('/api/sites/' + encodeURIComponent(selected)));
      const [state, library, detail] = await Promise.allSettled(requests);
      if (token !== revision) return;
      if (library.status === 'fulfilled') updateLibrary(library.value.items);
      else $('siteListStatus').textContent = '点位组刷新失败 · ' + library.reason.message;
      if (state.status === 'rejected') throw state.reason;
      health = state.value;
      if (detail?.status === 'fulfilled') remoteJobs = detail.value.remote_jobs || [];
      connectionError = '';
      const ident = health.selection_id || remembered;
      if (ident) {
        let value;
        try { value = await api('/api/selection-sessions/' + encodeURIComponent(ident)); }
        catch (error) {
          if (token === revision && !health.selection_id) accept(null);
          throw error;
        }
        if (token !== revision) return;
        accept(value);
        if (value.status === 'site_saved' && library.status === 'fulfilled')
          updateLibrary(library.value.items);
      }
    } catch (error) {
      if (token === revision) {
        health = null;
        connectionError = '选点状态读取失败 · ' + error.message;
      }
    } finally {
      polling = false;
      renderControls();
      if (visible && !writing) timer = setTimeout(poll, remembered ? 1800 : 6000);
    }
  }

  async function write(action, preserveSession = false) {
    if (writing) return;
    writing = true;
    revision++;
    feedback = '';
    renderControls();
    try {
      const result = await action();
      if (preserveSession) feedback = result?.job_id ? `已提交服务器任务 ${result.job_id}` : '服务器任务已提交';
      else accept(result);
    }
    catch (error) { feedback = error.message; }
    finally { writing = false; renderControls(); void poll(); }
  }

  $('siteList').addEventListener('change', renderDetail);
  $('remoteSubmit').addEventListener('click', () => {
    const site = sites.find(row => row.site_ref.id === $('siteList').value);
    if (!site || $('remoteSubmit').disabled) return;
    void write(() => api('/api/sites/' + encodeURIComponent(site.site_ref.id) + '/remote', {site_ref: site.site_ref}), true);
  });
  $('pickerForm').addEventListener('submit', event => {
    event.preventDefault();
    if ($('enterSite').disabled) return;
    const input = $('siteLimit');
    const limit = input.value === '' ? null : input.valueAsNumber;
    if (limit !== null && (!Number.isSafeInteger(limit) || limit < 1)) {
      feedback = '尝试次数须为正整数'; renderControls(); return;
    }
    void write(() => api('/api/selection-sessions', {
      scene_id: 'citysample', mode: 'site_auto', size_regime: $('siteRegime').value, limit,
    }));
  });
  $('cancelSelection').addEventListener('click', () => {
    if (!$('cancelSelection').disabled)
      void write(() => api('/api/selection-sessions/' + encodeURIComponent(session.id) + '/cancel', {}));
  });
  return show => {
    visible = show;
    clearTimeout(timer);
    if (visible) void poll();
  };
}
