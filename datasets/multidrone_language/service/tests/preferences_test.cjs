// Presentation-only tests: no browser network and no service operations.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../../frontend/shared/preferences.js'), 'utf8');
function boot({stored = null, dark = false, blocked = false} = {}) {
  const events = {}, mediaEvents = {}, root = {dataset: {}, style: {}}, data = new Map();
  if (stored) data.set('colab.console.preferences.v1', stored);
  const media = {matches: dark, addEventListener: (name, fn) => mediaEvents[name] = fn};
  const sandbox = {
    document: {documentElement: root, readyState: 'loading', querySelector: () => null, addEventListener() {}, dispatchEvent() {}},
    window: {addEventListener: (name, fn) => events[name] = fn},
    localStorage: {getItem: key => {if (blocked) throw Error('disabled'); return data.get(key) ?? null;}, setItem: (key, value) => {if (blocked) throw Error('disabled'); data.set(key, value);}},
    matchMedia: () => media, CustomEvent: function(type, options) {Object.assign(this, {type, ...options});},
  };
  vm.createContext(sandbox); vm.runInContext(source, sandbox);
  return {api: sandbox.ConsolePreferences, root, data, events, media, mediaEvents};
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
