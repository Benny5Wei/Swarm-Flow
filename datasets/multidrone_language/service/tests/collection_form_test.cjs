// Fleet size is configuration; changing it never rewrites semantic instructions.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../../frontend/app.js'), 'utf8');
const code = source.slice(source.indexOf('let previewPending ='), source.indexOf('function setTab('));
const template = '保持三角编队，飞到广场圆形树池前方，停止。';
const elements = {instruction: {value: template, defaultValue: template}, droneCount: {valueAsNumber: 4},
  planButton: {disabled: false}, planPreview: {textContent: '', replaceChildren() {}, append() {}}};
const state = {plan: null, planKey: ''};
let raw = {drone_count: 4, capture: {obstacle_avoidance_enabled: true}};
const context = {state, $: id => elements[id], payload: () => raw,
  document: {createElement: () => ({append() {}})}, text: () => ({}),
  post: async () => ({phases: [{name: '起飞'}], warnings: []})};
vm.createContext(context); vm.runInContext(code, context);
(async () => {
  assert.doesNotMatch(source, /syncDefaultInstructionCount/);
  const tools = fs.readFileSync(path.join(__dirname, '../../frontend/collection-tools.js'), 'utf8');
  const defaults = vm.createContext({});
  vm.runInContext(tools.slice(tools.indexOf('const templates='), tools.indexOf('let context,')), defaults);
  for (const category of ['F', 'A']) {
    const base = vm.runInContext(`templates.${category}()`, defaults);
    for (const n of [1, 3, 4, 10]) {
      assert.equal(vm.runInContext(`templates.${category}(${n})`, defaults), base);
      defaults.request = {initial_state:{mode:'airborne_formation'},instruction_class: category, instruction: `${n}架无人机${base}`};
      assert.equal(vm.runInContext('restoredInstruction(request)', defaults), base);
    }
    assert.doesNotMatch(base, /[0-9一二两三四五六七八九十]+架/);
  }
  defaults.request = {initial_state:{mode:'airborne_formation'},instruction_class: 'F', instruction: `三架无人机${template}`};
  assert.equal(vm.runInContext('restoredInstruction(request)', defaults), template);
  defaults.request = {instruction_class:'F',instruction:'三架无人机横向一字起飞，保持一字编队向前飞行3米，然后原地一字落地。'};
  assert.equal(vm.runInContext('restoredInstruction(request)',defaults),'横向一字起飞，保持一字编队向前飞行3米，然后原地一字落地。');
  for(const [form,label] of Object.entries({line:'横向一字',column:'纵队',v:'V字',triangle:'三角',circle:'圆形'})) {
    defaults.form=form;
    assert.equal(vm.runInContext("templates.F('airborne_formation',form)",defaults),`保持${label}编队，飞到广场圆形树池前方，停止。`);
  }
  const custom = '三架无人机三角起飞1米，然后落地。';
  defaults.request.instruction = custom;
  assert.equal(vm.runInContext('restoredInstruction(request)', defaults), custom);
  const html = fs.readFileSync(path.join(__dirname, '../../frontend/index.html'), 'utf8');
  assert.equal(html.match(/<textarea[^>]*id="instruction"[^>]*>([^<]*)<\/textarea>/)[1], template);
  assert.match(html, /id="droneCount"/);
  assert.match(html, /id="instructionHint"/);
  let onCountChange, rerenders = 0;
  elements.droneCount.addEventListener = (type, fn) => {assert.equal(type, 'change'); onCountChange = fn;};
  elements.safety = {checked: true};
  context.renderPositions = reset => {assert.equal(reset, true); rerenders++;};
  context.toast = () => {};
  vm.runInContext(source.split('\n').find(line => line.startsWith("$('droneCount').addEventListener")), context);
  for (const instruction of [template, custom, '一字编队起飞4米，飞到路口蓝色邮箱组前方，悬停3秒，结束任务。']) {
    elements.instruction.value = instruction;
    for (const n of [1, 4, 10]) {
      elements.droneCount.valueAsNumber = n;
      elements.safety.checked = true;
      onCountChange();
      assert.equal(elements.instruction.value, instruction);
      assert.equal(elements.safety.checked, false);
    }
  }
  assert.equal(rerenders, 9);
  await context.preview();
  assert.equal(state.planKey, JSON.stringify(raw));
  state.planKey = '';
  context.post = async () => {throw new Error('指令中的飞机数量与节点设置不一致');};
  await assert.rejects(context.preview(), /数量与节点设置不一致/);
  assert.match(elements.planPreview.textContent, /计划未生成：.*数量与节点设置不一致/);
  assert.equal(state.plan, null);
  assert.equal(elements.planButton.disabled, false);
  let resolve;
  context.post = () => new Promise(done => {resolve = done;});
  const pending = context.preview();
  assert.equal(elements.planButton.disabled, true);
  await assert.rejects(context.preview(), /正在解析计划/);
  raw = {...raw, drone_count: 5};
  resolve({phases: [], warnings: []});
  await assert.rejects(pending, /参数已变化/);
  assert.equal(state.planKey, '');
  assert.equal(elements.planButton.disabled, false);
  console.log('PASS: independent count, count-free defaults, legacy draft migration, unchanged custom labels, preview guards');
})().catch(error => {console.error(error); process.exitCode = 1;});
