import {$, api, el} from '/shared/core.js';

export function initScenes(auth) {
  const operate = auth && (!auth.enabled || ['admin', 'operator'].includes(auth.identity?.role));
  let visible = false, writing = false, pending = false, timer, preview = null, catalog = '';
  const buttons = new Set();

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
      .sort((a, b) => Number(!!a.frozen) - Number(!!b.frozen));
    const groupOf = scene => scene.frozen ? '已冻结' : scene.preview_group;
    const current = $('fieldGroups').querySelector('[aria-pressed="true"]')?.dataset.group;
    const groups = new Set(fields.map(groupOf).filter(Boolean));
    $('fieldGroups').replaceChildren(...['', ...groups].map(group => {
      const count = fields.filter(s => !group || groupOf(s) === group).length;
      const button = el('button', `${group || '全部场景'} · ${count}`);
      button.type = 'button';
      button.dataset.group = group;
      button.addEventListener('click', () => filterCards(group));
      return button;
    }));
    $('fieldCards').replaceChildren(...fields.map(scene => {
      const card = el('article', '', 'panel field-card');
      card.dataset.scene = scene.id;
      card.dataset.group = groupOf(scene) || '';
      const image = el('img');
      image.src = `/bench/${scene.id}.jpg`;
      image.alt = scene.name + ' · 场景实拍';
      const cover = el(scene.frozen ? 'div' : 'a');
      if (scene.frozen) {
        card.classList.add('is-frozen');
        card.setAttribute('aria-disabled', 'true');
      } else {
        cover.href = image.src; cover.target = '_blank'; cover.rel = 'noopener';
      }
      cover.append(image);
      const heading = el('div', '', 'panel-heading');
      heading.append(el('h2', scene.name), el('code', scene.id, 'muted'));
      const label = scene.frozen ? '已冻结' : scene.available ? '加载场景' : '待接入 AirSim';
      const button = el('button', label, 'primary');
      button.setAttribute('aria-label', `${label} · ${scene.name}`);
      button.disabled = true;
      if (scene.available && !scene.frozen) {
        button.addEventListener('click', () => change('/api/scene/start', {preview_scene:scene.id}));
        buttons.add(button);
      }
      const actions = el('div', '', 'field-actions');
      actions.append(button);
      if (scene.site_selection_supported && !scene.frozen) {
        const pick = el('button', '新建点位组', 'secondary');
        pick.type = 'button';
        pick.setAttribute('aria-label', `新建点位组 · ${scene.name}`);
        pick.disabled = true;
        if (scene.site_selection_available) {
          pick.addEventListener('click', () => { location.hash = 'sites?scene=' + encodeURIComponent(scene.id); });
          buttons.add(pick);
        } else {
          pick.title = scene.binding_error || '请检查 AirSim 工程、地图及选点插件';
        }
        actions.append(pick);
      }
      card.append(cover, heading, el('p', scene.description), actions);
      return card;
    }));
    filterCards(groups.has(current) ? current : '');
    const missing = fields.filter(s => !s.frozen && !s.available);
    const setup = [];
    if (missing.some(s => s.id === 'citysample')) setup.push('请检查 City Sample 工程和 Big_City_LVL 地图是否已安装。');
    if (missing.some(s => s.id === 'soulcity')) setup.push('请检查 Blocks 工程和 Soul City 的 LV_Soul_Slum 地图是否已安装。');
    if (missing.some(s => s.source_map)) setup.push('待接入的场景需要 AirSim 工程、原始关卡和 NED 机位配置，详见 FIELD_SCENES.md。');
    $('fieldBuild').textContent = setup.join(' · ');
    $('fieldBuild').hidden = setup.length === 0;
  }

  function showSnapshot(token) {
    if (preview === token) return;
    preview = token;
    $('fieldImages').hidden = !token;
    $('fieldImages').replaceChildren(...(token ? ['overview', 'Drone1', 'Drone2', 'Drone3'].map(name => {
      const figure = el('figure');
      const image = el('img');
      image.alt = name === 'overview' ? '场景全景' : name + ' · 机载视角';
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
      const current = scenes.find(s => s.id === scene.scene_id);
      const name = current?.name || '本机场景';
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
        : token ? `${name} 已加载，仿真已暂停。点击画面查看原图，切换前请关闭当前场景。`
        : scene.status === 'ready' ? `${name} 已由其他任务加载。`
        : operate ? '本机空闲，请选择要加载的场景。' : '当前账户仅可查看场景。';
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
    $('fieldStatus').textContent = body.preview_id ? '正在关闭当前场景…' : '正在加载场景…';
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
  return active => {
    visible = active;
    clearTimeout(timer);
    if (visible) void refresh();
  };
}
