import {$, api, el} from '/shared/core.js';

export function initScenes(auth) {
  const operate = auth && (!auth.enabled || ['admin', 'operator'].includes(auth.identity?.role));
  let visible = false, writing = false, pending = false, timer, preview = null, catalog = '';
  const buttons = new Map();

  function filterCards(group) {
    for (const button of $('fieldGroups').children) {
      button.setAttribute('aria-pressed', String(button.dataset.group === group));
    }
    for (const card of $('fieldCards').children) {
      card.hidden = !!group && card.dataset.group !== group;
    }
  }

  function renderCatalog(scenes) {
    const signature = JSON.stringify(scenes);
    if (signature === catalog) return;
    catalog = signature;
    buttons.clear();
    const fields = scenes.filter(s => s.field_preview)
      .sort((a,b) => Number(b.backend === 'unrealzoo') - Number(a.backend === 'unrealzoo'));
    const current = $('fieldGroups').querySelector('[aria-pressed="true"]')?.dataset.group;
    const groups = new Set(fields.map(s => s.preview_group).filter(Boolean));
    $('fieldGroups').replaceChildren(...['', ...groups].map(group => {
      const count = fields.filter(s => !group || s.preview_group === group).length;
      const button = el('button', `${group || '全部预览'} · ${count}`);
      button.type = 'button';
      button.dataset.group = group;
      button.addEventListener('click', () => filterCards(group));
      return button;
    }));
    $('fieldCards').replaceChildren(...fields.map(scene => {
      const card = el('article', '', 'panel field-card');
      card.dataset.group = scene.preview_group || '';
      const image = el('img');
      image.src = `/bench/${scene.id}.jpg`;
      image.alt = scene.name + (scene.backend === 'unrealzoo' ? ' · UnrealZoo UE5.7 实拍' : ' · UE5 实拍');
      const cover = el('a');
      cover.href = image.src; cover.target = '_blank'; cover.rel = 'noopener';
      cover.append(image);
      const heading = el('div', '', 'panel-heading');
      heading.append(el('h2', scene.name), el('code', scene.id, 'muted'));
      const readyLabel = scene.backend === 'unrealzoo' ? '加载 UnrealZoo 三机预览' : '加载三机预览';
      const missingLabel = scene.backend === 'unrealzoo' ? 'UnrealZoo 运行环境未就绪' : '未安装地图';
      const button = el('button', scene.available ? readyLabel : missingLabel, 'primary');
      button.disabled = true;
      button.addEventListener('click', () => change('/api/scene/start', {preview_scene:scene.id}));
      if (scene.available) buttons.set(scene.id, button);
      card.append(cover, heading, el('p', scene.description), button);
      return card;
    }));
    filterCards(groups.has(current) ? current : '');
    const missingAirSim = fields.some(s => !s.available && s.backend !== 'unrealzoo');
    const missingUnrealZoo = fields.some(s => !s.available && s.backend === 'unrealzoo');
    const setup = [];
    if (missingAirSim) setup.push('缺少 AirSim 野外关卡时，在采集工程目录运行 tools/field_scenes/build.sh。');
    if (missingUnrealZoo) setup.push('UnrealZoo 场景需要解压 UnrealZoo_UE5_7_Linux_v3.1.5，并运行 tools/install_unrealzoo_runtime.sh。');
    $('fieldBuild').textContent = setup.join(' ');
    $('fieldBuild').hidden = setup.length === 0;
    $('cityList').textContent = scenes.filter(s => !s.field_preview)
      .map(s => s.name + (s.available ? '' : '（未安装）')).join(' · ');
  }

  function showSnapshot(token, agents) {
    if (preview === token) return;
    preview = token;
    $('fieldImages').hidden = !token;
    $('fieldImages').replaceChildren(...(token ? ['overview', 'Drone1', 'Drone2', 'Drone3'].map(name => {
      const figure = el('figure');
      const image = el('img');
      image.alt = name === 'overview' ? '场景全景' : name + ' · ' + (agents?.[name]?.landmark || '机载视角');
      image.src = `/api/field-preview/${token}/${name}`;
      const link = el('a');
      link.href = image.src; link.target = '_blank'; link.rel = 'noopener';
      link.append(image);
      figure.append(link,el('figcaption',image.alt));
      return figure;
    }) : []));
  }

  function disable() {
    for (const button of buttons.values()) button.disabled = true;
    $('fieldClose').disabled = true;
    $('fieldTrial').disabled = true;
  }

  async function refresh() {
    clearTimeout(timer);
    if (!visible || pending || writing || document.hidden) return;
    pending = true;
    let delay = 3500;
    try {
      const [scenes, health] = await Promise.all([api('/api/scenes'), api('/api/health')]);
      if (!visible || writing) return;
      renderCatalog(scenes);
      const scene = health.scene;
      const name = scenes.find(s => s.id === scene.scene_id)?.name || '本机 UE';
      const token = health.field_preview_id;
      const occupied = health.any_busy || ['starting', 'ready'].includes(scene.status) || !!token;
      for (const button of buttons.values()) button.disabled = !operate || occupied;
      $('fieldClose').hidden = !token || !operate;
      $('fieldClose').disabled = !token || health.any_busy;
      $('fieldTrial').hidden = !token || !operate || scene.backend !== 'unrealzoo';
      $('fieldTrial').disabled = !token || health.any_busy;
      showSnapshot(token, scene.scene_view?.scene_view?.agents);
      if (health.busy_owner === 'scene') delay = 1100;
      const sceneView = scene.scene_view || {};
      const trial = health.busy_owner === 'scene' && health.task_provenance?.kind === 'unrealzoo_trial';
      const result = !health.any_busy && scene.status === 'stopped' && scene.trial_output;
      $('fieldResult').hidden = !result;
      if (result) {
        const [, day, instance] = result.split('/');
        $('fieldResult').href = `/api/bench/preview/${encodeURIComponent(day)}/${encodeURIComponent(instance)}`;
      }
      $('fieldStatus').textContent = trial ? `${name} · 正在试飞并复核四路视频，完成后自动关闭场景。`
        : health.busy_owner === 'scene' ? `正在加载 ${name}，等待相机就绪…`
        : health.any_busy ? '本机正在执行任务，请稍后再试。'
        : scene.status === 'error' ? scene.message
        : token ? `${name} · ${sceneView.map || '预览已就绪'}。点击下方画面查看原图，切换地图前请关闭预览。`
        : result ? `${name} · 试飞已通过复核，已保存到 Bench 实例。`
        : scene.status === 'ready' ? `${name} 已由其他任务加载。`
        : operate ? '本机空闲，可选择地图加载预览。' : '当前账户仅可查看场景。';
    } catch (error) {
      disable();
      $('fieldStatus').textContent = '场景状态读取失败 · ' + error.message;
    } finally {
      pending = false;
      if (visible && !document.hidden) timer = setTimeout(refresh, delay);
    }
  }

  async function change(path, body) {
    if (!operate || writing) return;
    writing = true;
    clearTimeout(timer);
    disable();
    $('fieldError').hidden = true;
    $('fieldStatus').textContent = body.safety_confirmed ? '正在启动试飞…'
      : body.preview_id ? '正在关闭本次预览…' : '正在启动场景后端和三架无人机…';
    $('fieldResult').hidden = true;
    $('fieldSessionTitle').scrollIntoView({block:'center'});
    try {
      await api(path,body);
    } catch (error) {
      $('fieldError').textContent = error.message;
      $('fieldError').hidden = false;
    } finally {
      writing = false;
      void refresh();
    }
  }
  $('fieldClose').addEventListener('click', () => {
    if (preview) void change('/api/scene/stop', {preview_id:preview});
  });
  $('fieldTrial').addEventListener('click', () => {
    if (preview && window.confirm('三架无人机将在本机仿真中各前进 8 米并共同悬停 1 秒。保存轨迹和四路视频后自动关闭预览。开始试飞？')) {
      void change('/api/scene/trial', {preview_id:preview, safety_confirmed:true});
    }
  });
  return active => {
    visible = active;
    clearTimeout(timer);
    if (visible) void refresh();
  };
}
