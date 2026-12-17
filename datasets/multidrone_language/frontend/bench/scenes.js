import {$, api, el} from '/shared/core.js';

export function initScenes(auth) {
  const operate = auth && (!auth.enabled || ['admin', 'operator'].includes(auth.identity?.role));
  let visible = false, writing = false, pending = false, timer, preview = null, catalog = '';
  const buttons = new Map();

  function renderCatalog(scenes) {
    const signature = JSON.stringify(scenes);
    if (signature === catalog) return;
    catalog = signature;
    buttons.clear();
    const fields = scenes.filter(s => s.field_preview);
    $('fieldCards').replaceChildren(...fields.map(scene => {
      const card = el('article', '', 'panel field-card');
      const image = el('img');
      image.src = `/bench/${scene.id}.jpg`;
      image.alt = scene.name + ' · UE5 实拍';
      const heading = el('div', '', 'panel-heading');
      heading.append(el('h2', scene.name), el('code', scene.id, 'muted'));
      const button = el('button', scene.available ? '加载三机预览' : '未安装地图', 'primary');
      button.disabled = true;
      button.addEventListener('click', () => change('/api/scene/start', {preview_scene:scene.id}));
      if (scene.available) buttons.set(scene.id, button);
      card.append(image, heading, el('p', scene.description), button);
      return card;
    }));
    $('fieldBuild').hidden = fields.every(s => s.available);
    $('cityList').textContent = scenes.filter(s => !s.field_preview)
      .map(s => s.name + (s.available ? '' : '（未安装）')).join(' · ');
  }

  function showSnapshot(token) {
    if (preview === token) return;
    preview = token;
    $('fieldImages').hidden = !token;
    $('fieldImages').replaceChildren(...(token ? ['overview', 'Drone1', 'Drone2', 'Drone3'].map(name => {
      const figure = el('figure');
      const image = el('img');
      image.alt = name === 'overview' ? '场景全景' : name + ' 机载视角';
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
      showSnapshot(token);
      if (health.busy_owner === 'scene') delay = 1100;
      $('fieldStatus').textContent = health.busy_owner === 'scene' ? `正在加载 ${name}，等待相机就绪…`
        : health.any_busy ? '本机正在执行任务，请稍后再试。'
        : scene.status === 'error' ? scene.message
        : token ? `${name} · 已暂停，点击下方画面查看原图。切换地图前请关闭预览。`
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
    $('fieldStatus').textContent = body.preview_id ? '正在关闭本次预览…' : '正在启动本机 UE…';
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
  return active => {
    visible = active;
    clearTimeout(timer);
    if (visible) void refresh();
  };
}
