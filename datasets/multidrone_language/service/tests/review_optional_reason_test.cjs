const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const root = path.resolve(__dirname, '../..');
const captureSource = fs.readFileSync(path.join(root, 'frontend/app.js'), 'utf8');
const workspaceSource = fs.readFileSync(path.join(root, 'frontend/workspace/app.js'), 'utf8');

test('review cards and badge drop archived samples on refresh without removing them from the dataset', () => {
  const node=(tag,value='',cls='')=>({tag,value,cls,children:[],append(...items){this.children.push(...items);},replaceChildren(){this.children=[];},setAttribute(){},addEventListener(){}});
  const rows=node('div'),count=node('span'),state={entries:null,reviewKey:''};let badge=null;
  const render=vm.runInNewContext(captureSource.slice(captureSource.indexOf('function renderReviews('),captureSource.indexOf('async function submit('))+'\nrenderReviews;',{
    state,$:id=>({reviewList:rows,reviewCount:badge})[id],text:node,raw:e=>e,document:{createElement:node},artifact:()=>'',window:{consoleIdentity:{role:'viewer'}},labels:{pending_review:'待人工复核'},
  });
  render(true);assert.match(rows.textContent,/正在读取/);assert.equal(state.reviewKey,'');
  const pending={id:'P',status:'pending_review',request:{drone_count:1},quality:{pass:true}};
  state.entries=[{...pending,id:'S',status:'saved'},pending,{...pending,id:'C',status:'collecting'}];
  render();badge=count;render();assert.equal(count.textContent,1);assert.equal(rows.children.length,1);const card=rows.children[0];
  assert.match(card.children[0].children[0].value,/^P ·/);render();assert.equal(rows.children[0],card);
  pending.status='saved';render();assert.equal(count.textContent,0);assert.deepEqual(rows.children.map(n=>n.cls),['empty-review']);
  assert.equal(state.entries.filter(m=>m.status==='saved').length,2);
});

function captureHarness(reason, confirmed = true, {checked=true, qa=false}={}) {
  const requests = [], prompts = [], confirmations = [];
  const source = captureSource.match(/const decision=async approved=>\{[\s\S]*?\n      \};/);
  assert.ok(source, 'capture review callback exists');
  const decision = vm.runInNewContext(source[0] + '\ndecision;', {
    prompt: text => { prompts.push(text); return reason; },
    confirm: text => { confirmations.push(text); return confirmed; },
    uiText: text => text,
    window: {consoleIdentity: {username: 'reviewer'}},
    m: {id: 'ISOLATED'}, fail: {}, pass: {}, check: {checked}, quality: {pass: qa},
    api: async (url, options) => requests.push({url, ...options, body: JSON.parse(options.body)}),
    post: async (url, body) => {requests.push({url, method:'POST', body});return {};},
    toast: () => {}, refresh: async () => {},
  });
  return {decision, requests, prompts, confirmations};
}

function workspaceHarness(reason, options = {}) {
  const requests = [], confirmations = [];
  let saved = 0;
  const state = {review: {id: 'ISOLATED', status: 'pending_review', request: {}},
    reviewGeneration: 1, selected: new Set(['ISOLATED']), decisionPending: false, reviewSaving: false};
  const decision = vm.runInNewContext(
    workspaceSource.split('\n').find(line => line.startsWith('async function decision(pass)')) + '\ndecision;', {
      state, $: id => id === 'reviewConfirmed' ? {checked: options.checked !== false} : {value: reason},
      confirm: text => {confirmations.push(text); return options.confirmed !== false;},
      uiText: text => text, visualRetentionRequired: () => false,
      saveAnnotation: async () => {
        saved++;
        if (options.saveError) throw new Error('annotation save failed');
        if (options.stale) state.reviewGeneration++;
        return {revision: 1, reviewer: 'reviewer', reason, notes: 'kept'};
      },
      api: async (url, body, options) => requests.push({url, body, ...options}),
      updateDecision: () => {}, closeReview: () => {}, notice: () => {}, loadData: async () => {},
    });
  return {decision, requests, confirmations, state, saved: () => saved};
}

test('capture Pass submits once without a reason or confirmation dialog',async()=>{
  const h=captureHarness(null,false,{qa:true});
  await Promise.all([h.decision(true),h.decision(true)]);
  assert.equal(h.requests.length,1);assert.equal(h.requests[0].url,'/api/staged/ISOLATED/approve');
  assert.equal(h.requests[0].body.reviewer_decision,'pass');assert.equal(h.requests[0].body.reviewer,'reviewer');
  assert.equal(h.prompts.length,0);assert.equal(h.confirmations.length,0);
  for(const options of [{qa:true,checked:false},{qa:false,checked:true}]){
    const blocked=captureHarness('',true,options);await blocked.decision(true);assert.equal(blocked.requests.length,0);
  }
});
test('workspace Pass archives with existing annotations and no extra dialog',async()=>{
  const h=workspaceHarness('',{confirmed:false});await h.decision(true);
  assert.equal(h.confirmations.length,0);assert.equal(h.saved(),1);assert.equal(h.requests.length,1);
  assert.equal(h.requests[0].url,'/api/staged/ISOLATED/approve');assert.equal(h.requests[0].body.notes,'kept');
  assert.equal(h.requests[0].body.reviewer_decision,'pass');
});

for (const reason of ['', '   ', '轨迹偏离']) {
  test(`capture accepts optional Fail reason ${JSON.stringify(reason)} and preserves audit payload`, async () => {
    const h = captureHarness(reason);
    await h.decision(false);
    assert.equal(h.requests.length, 1);
    assert.equal(h.requests[0].method, 'DELETE');
    assert.equal(h.requests[0].body.reason, reason);
    assert.equal(h.requests[0].body.notes, reason);
    assert.equal(h.requests[0].body.reviewer, 'reviewer');
    assert.match(h.prompts[0], /可留空/);
    assert.equal(h.confirmations.length, 1);
  });
  test(`workspace accepts optional Fail reason ${JSON.stringify(reason)} and preserves audit payload`, async () => {
    const h = workspaceHarness(reason);
    await h.decision(false);
    assert.equal(h.saved(), 1);
    assert.equal(h.requests.length, 1);
    assert.equal(h.requests[0].method, 'DELETE');
    assert.equal(h.requests[0].body.reason, reason);
    assert.equal(h.requests[0].body.reviewer, 'reviewer');
    assert.equal(h.requests[0].body.reviewer_decision, 'fail');
    assert.equal(h.confirmations.length, 1);
    assert.equal(h.state.decisionPending, false);
  });
}

test('canceling capture reason prompt does not delete or confirm', async () => {
  const h = captureHarness(null);
  await h.decision(false);
  assert.equal(h.requests.length, 0);
  assert.equal(h.confirmations.length, 0);
});
test('canceling capture deletion confirmation does not delete', async () => {
  const h = captureHarness('', false);
  await h.decision(false);
  assert.equal(h.requests.length, 0);
});
test('workspace still requires human review confirmation', async () => {
  const h = workspaceHarness('', {checked: false});
  await assert.rejects(h.decision(false), /请先回放/);
  assert.equal(h.requests.length, 0);
  assert.equal(h.saved(), 0);
});
test('canceling workspace deletion confirmation does not save or delete', async () => {
  const h = workspaceHarness('', {confirmed: false});
  await h.decision(false);
  assert.equal(h.requests.length, 0);
  assert.equal(h.saved(), 0);
});
test('workspace concurrent save prevents decision', async () => {
  const h = workspaceHarness('');
  h.state.reviewSaving = true;
  await h.decision(false);
  assert.equal(h.requests.length, 0);
  assert.equal(h.saved(), 0);
});
test('workspace stale review generation prevents deletion', async () => {
  const h = workspaceHarness('', {stale: true});
  await h.decision(false);
  assert.equal(h.requests.length, 0);
  assert.equal(h.state.decisionPending, false);
});
test('workspace failed annotation save prevents deletion and unlocks decision', async () => {
  const h = workspaceHarness('', {saveError: true});
  await assert.rejects(h.decision(false), /annotation save failed/);
  assert.equal(h.requests.length, 0);
  assert.equal(h.state.decisionPending, false);
});
