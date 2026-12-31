import {$, api, el, raw} from '/shared/core.js';

const activeStates = new Set(['loading', 'selecting', 'ready', 'validating', 'committing', 'cancelling']);
const sessionKey = 'bench-site-picker';

export function initPicker(auth) {
  let health = null, session = null, sites = [], libraryKey = null, remoteJobs = [];
  let scenes = [], catalogKey = null, requestedScene = null;
  const sceneSelect = $('siteScene');
  const selectedScene = () => scenes.find(scene => scene.id === sceneSelect.value);
  const sceneName = id => scenes.find(scene => scene.id === id)?.name || id;
  let visible = false, polling = false, writing = false, revision = 0, timer;
  let feedback = '', connectionError = '', remembered = null, justSaved = null;
  const canOperate = auth && (!auth.enabled || ['admin', 'operator'].includes(auth.identity?.role));
  try { remembered = sessionStorage.getItem(sessionKey); } catch {}

  const frame = $('pickerFrame');
  let frameTimer, currentSession, sending = false;
  const pendingInput = [];

  function showPicker(id) {
    if (id === currentSession) return;
    currentSession = id;
    pendingInput.length = 0;
    clearTimeout(frameTimer);
    $('pickerViewport').hidden = !id;
    frame.removeAttribute('src');
    $('pickerError').textContent = '';
    if (!id) {
      if (document.fullscreenElement === frame) void document.exitFullscreen();
      return;
    }
    const refresh = () => {
      if (id !== currentSession) return;
      if (document.hidden) frameTimer = setTimeout(refresh, 800);
      else frame.src = '/api/selection-sessions/' + id + '/frame?t=' + Date.now();
    };
    let first = true;
    frame.onload = () => {
      if (first && canOperate && id === currentSession) frame.focus({preventScroll:true});
      first = false;
      frameTimer = setTimeout(refresh, 390);
    };
    frame.onerror = () => { frameTimer = setTimeout(refresh, 600); };
    refresh();
  }

  async function sendInput(data) {
    if (!currentSession || !canOperate || pendingInput.length >= 24) return;
    pendingInput.push(data);
    if (sending) return;
    sending = true;
    try {
      while (currentSession && pendingInput.length) {
        await api('/api/selection-sessions/' + currentSession + '/input', pendingInput.shift());
      }
      $('pickerError').textContent = '';
    } catch (error) {
      pendingInput.length = 0;
      $('pickerError').textContent = error.message;
    } finally {
      sending = false;
    }
  }

  $('pickerFullscreen').onclick = async () => {
    await frame.requestFullscreen();
    frame.focus();
  };
  // The image may have zero intrinsic dimensions while a new JPEG is loading.
  // Use the fixed UE viewport for both fullscreen letterboxing and inline clicks.
  frame.draggable = false;
  function frameGeometry() {
    const box = frame.getBoundingClientRect();
    const scale = Math.min(box.width / 1920, box.height / 1080);
    return {scale, cx:box.left + box.width / 2, cy:box.top + box.height / 2};
  }
  let drag;
  frame.oncontextmenu = event => event.preventDefault();
  frame.onpointerdown = event => {
    if (event.button === 2) {
      frame.setPointerCapture(event.pointerId);
      drag = {x:event.clientX, y:event.clientY};
    }
  };
  frame.onpointerup = event => {
    if (!drag || event.button !== 2) return;
    const scale = 1 / frameGeometry().scale;
    void sendInput({dx:(event.clientX - drag.x) * scale, dy:(event.clientY - drag.y) * scale});
    drag = null;
  };
  frame.onclick = event => {
    frame.focus();
    const {cx, cy, scale} = frameGeometry();
    const x = (event.clientX - cx) / (1920 * scale) + 0.5;
    const y = (event.clientY - cy) / (1080 * scale) + 0.5;
    if (x >= 0 && x < 1 && y >= 0 && y < 1) void sendInput({x, y});
  };
  frame.onkeydown = event => {
    if (event.altKey || event.metaKey || event.ctrlKey) return;
    const keys = {Enter:'Return', Backspace:'BackSpace', ' ':'space', F2:'F2',
      ArrowUp:'Up', ArrowDown:'Down', ArrowLeft:'Left', ArrowRight:'Right'};
    const key = keys[event.key] || (/^[a-z0-9]$/i.test(event.key) && event.key.toLowerCase());
    if (!key) return;
    event.preventDefault();
    if (!event.repeat || !sending) void sendInput({key});
  };

  function updateScenes(catalog) {
    const key = JSON.stringify(catalog);
    if (key === catalogKey && !requestedScene) return;
    const previous = requestedScene || sceneSelect.value;
    requestedScene = null;
    catalogKey = key;
    scenes = catalog.filter(s => s.site_selection_supported && !s.frozen && s.backend === 'airsim');
    sceneSelect.replaceChildren(...scenes.map(scene => {
      const reason = scene.available ? '选点插件未就绪' : '待接入 AirSim';
      const label = scene.site_selection_available ? scene.name : `${scene.name} · ${reason}`;
      const option = new Option(label, scene.id);
      option.disabled = !scene.site_selection_available;
      return option;
    }));
    // An explicit link to an unavailable map must never open a different scene.
    if (previous) sceneSelect.value = previous;
  }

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
    const batch = !!site?.site_batch_supported;
    $('siteBatches').hidden = !batch;
    $('remoteSiteActions').hidden = !batch;
    $('remoteSubmit').disabled = !batch || !canOperate || writing || remoteJobs.some(job => ['queued','claimed','running'].includes(job.state));
    $('remoteSubmit').textContent = remoteJobs.some(job => ['queued','claimed','running'].includes(job.state)) ? '服务器任务进行中' : '提交服务器渲染';
    $('remoteStatus').textContent = batch ? remoteJobs.map(job => `${job.job_id} · ${remoteStateLabel(job.state)}`).join(' ｜ ') : '';
    if (!site) return;
    const facts = [
      ['选点场景', sceneName(site.scene_id)],
      ['地标', site.landmark_name || site.target, true],
      ['点位组 ID', site.site_ref.id, true],
      ['出生中心 · NED', site.center_world_ned_m.map(n => Number(n).toFixed(2)).join(', ') + ' m'],
      ['初始朝向', Number(site.heading_degrees).toFixed(1) + '°'],
    ];
    if (batch) facts.push(['采集规模', site.options?.size_regime === 'scale_test' ? '规模测试' : '常规'],
                          ['最多尝试', site.options?.limit ?? '全部可用组合']);
    for (const [name, value, verbatim] of facts) {
      const item = el('dd', value);
      detail.append(el('dt', name), verbatim ? raw(item) : item);
    }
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
        [sceneName(site.scene_id), site.landmark_name || site.target, site.site_ref.id].join(' · '), site.site_ref.id)));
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
    const busy = health?.any_busy || health?.selection_queue?.running || !!health?.field_preview_id;
    if (active) sceneSelect.value = session.scene_id;
    const scene = selectedScene();
    sceneSelect.disabled = !canOperate || active || writing || !scenes.length;
    $('siteBatchOptions').hidden = !scene?.site_batch_supported;
    $('siteLimit').disabled = !scene?.site_batch_supported;
    $('enterSite').disabled = !canOperate || writing || !ready || busy || active || !scene?.site_selection_available;
    $('cancelSelection').hidden = !active || !canOperate;
    $('cancelSelection').disabled = writing || !health || health.selection_id !== session?.id || session?.status === 'cancelling';
    let message = '本机可选点', landmark;
    if (active || session?.status === 'site_saved') {
      message = session.message || '';
      landmark = session.preview?.landmark_name;
    } else if (!canOperate) message = '当前账户可查看已保存点位组';
    else if (!health) message = '正在连接本机服务…';
    else if (!ready) message = '本机选点服务需要加载匹配版本';
    else if (!scene?.site_selection_available) message = scene?.binding_error || '请检查 AirSim 工程、地图及选点插件';
    else if (health.field_preview_id) message = '已有场景正在运行，请先关闭该场景';
    else if (busy) message = '本机控制台已被其他任务占用';
    else if (session?.message) message = session.message;
    else if (!scene.site_batch_supported) message = '可交互选点并保存，暂不支持点位自动批次。';
    showPicker(visible && !writing && health?.browser_picker && ['selecting', 'ready'].includes(session?.status)
      && health.selection_id === session.id ? session.id : null);
    const status = $('pickerStatus');
    status.textContent = connectionError || feedback || message;
    if (landmark && !connectionError && !feedback) {
      status.append(message ? ' · ' : '', raw(el('span', landmark)));
    }
  }

  async function poll() {
    clearTimeout(timer);
    if (!visible || polling || writing) return;
    polling = true;
    const token = revision;
    try {
      const selected = $('siteList').value;
      const requests = [api('/api/health'), api('/api/sites'), api('/api/scenes')];
      if (sites.find(site => site.site_ref.id === selected)?.site_batch_supported)
        requests.push(api('/api/sites/' + encodeURIComponent(selected)));
      const [state, library, catalog, detail] = await Promise.allSettled(requests);
      if (token !== revision) return;
      if (catalog.status === 'rejected') throw catalog.reason;
      updateScenes(catalog.value);
      if (selected === $('siteList').value) remoteJobs = detail?.value?.remote_jobs || [];
      if (library.status === 'fulfilled') updateLibrary(library.value.items);
      else $('siteListStatus').textContent = '点位组刷新失败 · ' + library.reason.message;
      if (state.status === 'rejected') throw state.reason;
      health = state.value;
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

  sceneSelect.addEventListener('change', () => {
    if (!activeStates.has(session?.status)) session = null;
    feedback = '';
    renderControls();
  });
  $('siteList').addEventListener('change', () => { remoteJobs = []; renderDetail(); void poll(); });
  $('remoteSubmit').addEventListener('click', () => {
    const site = sites.find(row => row.site_ref.id === $('siteList').value);
    if (!site || $('remoteSubmit').disabled) return;
    void write(() => api('/api/sites/' + encodeURIComponent(site.site_ref.id) + '/remote', {site_ref: site.site_ref}), true);
  });
  $('pickerForm').addEventListener('submit', event => {
    event.preventDefault();
    const scene = selectedScene();
    if ($('enterSite').disabled || !scene?.site_selection_available) return;
    const input = $('siteLimit');
    const limit = !scene.site_batch_supported || input.value === '' ? null : input.valueAsNumber;
    if (limit !== null && (!Number.isSafeInteger(limit) || limit < 1)) {
      feedback = '尝试次数须为正整数'; renderControls(); return;
    }
    void write(() => api('/api/selection-sessions', {
      scene_id: scene.id, mode: 'site_auto',
      ...(scene.site_batch_supported ? {size_regime: $('siteRegime').value, limit} : {}),
    }));
  });
  $('cancelSelection').addEventListener('click', () => {
    if ($('cancelSelection').disabled) return;
    showPicker(null);
    void write(() => api('/api/selection-sessions/' + encodeURIComponent(session.id) + '/cancel', {}));
  });
  return (show, sceneId) => {
    visible = show;
    if (!visible) showPicker(null);
    if (show && sceneId) {
      requestedScene = sceneId;
      if (!activeStates.has(session?.status)) session = null;
      feedback = '';
      $('enterSite').disabled = true;
    }
    clearTimeout(timer);
    if (visible) void poll();
  };
}
