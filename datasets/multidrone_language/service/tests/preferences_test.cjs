// Presentation-only tests: no browser network and no service operations.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../../frontend/shared/preferences.js'), 'utf8');
function boot({stored = null, dark = false, blocked = false, languageOnly = false} = {}) {
  const events = {}, mediaEvents = {}, root = {dataset: {}, style: {}}, data = new Map();
  if (stored) data.set('colab.console.preferences.v1', stored);
  const media = {matches: dark, addEventListener: (name, fn) => mediaEvents[name] = fn};
  const sandbox = {
    document: {documentElement: root, readyState: 'loading', querySelector: () => null, addEventListener() {}, dispatchEvent() {}},
    window: {addEventListener: (name, fn) => events[name] = fn},
    localStorage: {getItem: key => {if (blocked) throw Error('disabled'); return data.get(key) ?? null;}, setItem: (key, value) => {if (blocked) throw Error('disabled'); data.set(key, value);}},
    matchMedia: () => media, CustomEvent: function(type, options) {Object.assign(this, {type, ...options});},
  };
  if (languageOnly) sandbox.document.currentScript = {hasAttribute: name => name === 'data-language-only'};
  vm.createContext(sandbox); vm.runInContext(source, sandbox);
  return {api: sandbox.ConsolePreferences, root, data, events, media, mediaEvents, sandbox};
}
test('default Chinese, synchronous system theme, and valid stored preference', () => {
  const system = boot({dark: true}); assert.equal(system.root.dataset.theme, 'dark'); assert.equal(system.root.lang, 'zh-CN');
  const explicit = boot({dark: true, stored: JSON.stringify({theme: 'light', language: 'en'})});
  assert.equal(explicit.root.dataset.theme, 'light'); assert.equal(explicit.root.lang, 'en');
  assert.equal(explicit.root.style.colorScheme, 'light');
});
test('invalid/corrupt preferences and blocked storage never break the page', () => {
  for (const stored of ['invalid', 'null', '[]', '{"theme":"inject","language":"xx"}']) {
    const {api} = boot({stored}); assert.equal(api.get().theme, 'system'); assert.equal(api.get().language, 'zh-CN');
  }
  const {api, root} = boot({blocked: true}); api.update({theme: 'dark', language: 'en'}); assert.equal(root.lang, 'en'); assert.equal(root.dataset.theme, 'dark');
});
test('settings persist, cross-tab updates work, and system changes respect overrides', () => {
  const {api, root, data, events, media, mediaEvents} = boot();
  api.update({theme: 'dark', language: 'en'}); assert.deepEqual(JSON.parse(data.get(api.key)), {theme: 'dark', language: 'en'});
  mediaEvents.change(); assert.equal(root.dataset.theme, 'dark');
  events.storage({key: api.key, newValue: '{"theme":"system","language":"zh-CN"}'});
  media.matches = true; mediaEvents.change(); assert.equal(root.dataset.theme, 'dark'); assert.equal(root.lang, 'zh-CN');
  events.storage({key: null, newValue: null}); assert.equal(api.get().theme, 'system');
});
test('static, formatted and composite UI messages translate without changing missing evidence', () => {
  const {api} = boot(); api.update({language: 'en'});
  assert.equal(api.translate('场景采集'), 'Scene capture');
  assert.equal(api.translate('第 2 / 8 页 · 150 项'), 'Page 2 / 8 · 150 items');
  assert.equal(api.translate('封装质检 · 已提交 2/3 · 未开始 1 · 自动 QA 通过 1 · 当前已人工归档 0'), 'Encoding and QA · Submitted 2/3 · Not started 1 · Automatic QA passed 1 · Currently human-archived 0');
  assert.equal(api.translate('UI_123 · 待人工复核'), 'UI_123 · Pending human review');
  assert.equal(api.translate('文件不能超过 2 MiB'), 'Files must not exceed 2 MiB');
  assert.equal(api.translate('未知／证据不足'), 'Unknown / insufficient evidence');
  assert.equal(api.translate('—'), '—');
  assert.equal(api.translate('用户原始文本 & <script>'), '用户原始文本 & <script>');
  assert.equal(api.translate('  关闭  '), '  Close  ');
  api.update({language: 'zh-CN'}); assert.equal(api.translate('场景采集'), '场景采集');
});
test('UI language does not silently translate Chinese flight commands', () => {
  const {api} = boot(); api.update({language: 'en'});
  const command='3架无人机横向一字起飞，保持一字编队向前飞行3米，然后原地一字落地。';
  assert.equal(api.translate(command), command);
});

function dashboard(options) {
  const state = boot({...options, languageOnly: true});
  const {sandbox} = state;
  const buttons = ['zh-CN', 'en'].map(lang => ({
    lang, addEventListener(name, fn) { this[name] = fn; }, setAttribute(name, value) { this[name] = value; },
  }));
  const listeners = {}, nodes = [];
  Object.assign(sandbox.document, {
    querySelectorAll: selector => selector === '#consoleLanguage button' ? buttons : [],
    addEventListener: (name, fn) => listeners[name] = fn,
    dispatchEvent: event => listeners[event.type]?.(event),
    createTreeWalker() { const it = nodes.values(); return {nextNode: () => it.next().value}; },
  });
  sandbox.NodeFilter = {SHOW_ELEMENT: 1, SHOW_TEXT: 4};
  sandbox.MutationObserver = class {
    constructor(fn) { state.notify = fn; }
    observe() {}
  };
  const bench = fs.readFileSync(path.join(__dirname, '../../frontend/bench/i18n.js'), 'utf8');
  vm.runInContext(bench.replace('export function initLanguage', 'function initLanguage') + '\ninitLanguage();', sandbox);
  return {...state, buttons, nodes};
}

test('dashboard language buttons persist and sync without changing the saved theme or rebuilding fields', () => {
  const {root, api, events, data, buttons, nodes, notify} = dashboard({stored: '{"theme":"dark","language":"zh-CN"}'});
  const text = {nodeType: 3, data: '仿真场景', parentElement: {closest: () => null}, isConnected: true};
  const siteName = {...text, data: '地标', parentElement: {closest: selector => selector.includes('[translate="no"]')}};
  const input = {nodeType: 1, value: '灯光球场', placeholder: '搜索任务、实例或点位组', closest: () => null,
    hasAttribute: name => name === 'placeholder', getAttribute(name) { return this[name]; }, setAttribute(name, value) { this[name] = value; }};
  nodes.push(text, siteName, input);
  assert.equal(buttons[0]['aria-pressed'], 'true');
  buttons[1].click();
  assert.deepEqual(JSON.parse(data.get(api.key)), {theme: 'dark', language: 'en'});
  assert.equal(root.dataset.theme, 'light');
  assert.equal(root.lang, 'en');
  assert.equal(text.data, 'Simulation scenes');
  assert.equal(siteName.data, '地标');
  assert.equal(input.placeholder, 'Search tasks, runs or sites');
  assert.equal(input.value, '灯光球场');
  text.data = '加载场景 · 灯光球场';
  notify([{type: 'characterData', target: text}]);
  assert.equal(text.data, 'Load scene · Floodlit Stadium');
  assert.equal(dashboard({stored: data.get(api.key)}).buttons[1]['aria-pressed'], 'true');
  events.storage({key: api.key, newValue: null});
  assert.equal(root.lang, 'zh-CN');
  assert.equal(buttons[1]['aria-pressed'], 'false');
  assert.equal(text.data, '加载场景 · 灯光球场');
  assert.equal(input.placeholder, '搜索任务、实例或点位组');
});

test('dashboard translates composed counts, scene states and captions even without browser storage', () => {
  const {api, buttons} = dashboard({blocked: true});
  assert.equal(api.translate('点位组'), '点位组');
  buttons[1].click();
  assert.equal(api.translate('点位组'), 'Sites');
  assert.equal(api.translate('本地 · 1 个 bench 实例生成中'), 'Local · 1 active run');
  assert.equal(api.translate('1 帧 · 0.1 仿真秒'), '1 frame · 0.1 s simulated');
  assert.equal(api.translate('已处理 4 / 8 项 · 自动质检通过 3 · 未通过 1'), 'Processed 4 / 8 · Auto QA passed: 3 · Failed: 1');
  assert.equal(api.translate('已冻结 · 红岩峡谷'), 'Frozen · Red Rock Canyon');
  assert.equal(api.translate('正在加载 河湾农舍，等待相机就绪…'), 'Loading Riverside Farm. Waiting for cameras…');
  assert.equal(api.translate('Drone1 · 红色岸桥'), 'Drone1 · Red gantry crane');
  assert.equal(api.translate('常规 · 3–6 架'), 'Standard · 3–6 drones');
  assert.equal(api.translate('SITE_a · 排队中 ｜ SITE_b · GPU 渲染中'), 'SITE_a · Queued | SITE_b · Rendering on GPU');
  buttons[0].click();
  assert.equal(api.translate('已冻结 · 红岩峡谷'), '已冻结 · 红岩峡谷');
});
