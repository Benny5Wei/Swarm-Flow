// Preset-only spawn UI: no simulator, flights, or network required.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const test = require('node:test');
const root = process.env.SPAWN_TEST_ROOT || path.resolve(__dirname, '../..');
const source = fs.readFileSync(path.join(root, 'frontend/app.js'), 'utf8');
const tools = fs.readFileSync(path.join(root, 'frontend/collection-tools.js'), 'utf8');
const html = fs.readFileSync(path.join(root, 'frontend/index.html'), 'utf8');
const layout = JSON.parse(fs.readFileSync(path.join(root, 'config/environments/citysample_landmark_hub_v1.json'), 'utf8'));
const catalog = JSON.parse(fs.readFileSync(path.join(root, 'config/landmarks/citysample.json'), 'utf8'));
const plain = value => JSON.parse(JSON.stringify(value));
test('airborne circle UI slots match backend normalization for every supported count',()=>{
  const {execFileSync}=require('node:child_process');
  const {ctx}=harness();
  const code="import sys,json;sys.path.insert(0,sys.argv[1]);from airborne_start import normalize_initial;print(json.dumps([normalize_initial({'formation':'circle','center_world_ned_m':[-76,28.5,3],'heading_degrees':68.14715805038445},n)[1] for n in range(3,11)]))";
  const rows=JSON.parse(execFileSync(path.resolve(root,'../../.venv-airsim/bin/python'),['-c',code,path.join(root,'service')],{encoding:'utf8'}));
  for(let n=3;n<=10;n++) {
    const initial={mode:'airborne_formation',formation:'circle',center_world_ned_m:[-76,28.5,3],heading_degrees:68.14715805038445};
    const actual=plain(ctx.airbornePositions('citysample','spawn2',n,initial));
    actual.forEach((p,i)=>{
      assert.equal(p.vehicle_name,rows[n-3][i].vehicle_name);
      for(const k of ['x','y','z'])assert.ok(Math.abs(p[k]-rows[n-3][i][k])<1e-9);
    });
  }
});
class Element {
  constructor(tag='div', value='') {this.tagName=tag.toUpperCase();this._value=String(value);this.children=[];this.events={};this.checked=false;this.validationMessage='';}
  get value() {return this._value;}
  set value(value) {this._value=String(value);}
  get valueAsNumber() {return this.value===''?NaN:Number(this.value);}
  append(...items) {this.children.push(...items);}
  replaceChildren(...items) {this.children=[...items];}
  setCustomValidity(message) {this.validationMessage=message;}
  addEventListener(type,fn) {(this.events[type] ||= []).push(fn);}
  dispatch(type) {for(const fn of this.events[type] || []) fn({target:this});}
}
function harness() {
  const e={};
  for(const id of ['scene','droneCount','spawnPreset','spawnRows','spawnError','safety','planPreview','missionForm','instruction','thirdPersonProfile','obstacleAvoidance','draftStatus','draftWorkflow','missionFields','initialMode','initialFormation','spawnZ','spawnHeading','airborneFields']) e[id]=new Element();
  e.initialMode.value='ground_legacy';e.initialFormation.value='line';e.spawnZ.value=-5;e.spawnHeading.value=0;
  e.scene.value='citysample';e.droneCount.value=3;e.thirdPersonProfile.value='1280×720';e.obstacleAvoidance.checked=true;
  e.instruction.value='一字编队起飞4米，飞到路口蓝色邮箱组前方，悬停3秒，结束任务。';
  e.instruction.defaultValue=e.instruction.value;e.missionForm.reportValidity=()=>!e.spawnPreset.validationMessage;
  const category={F:new Element(),A:new Element()};category.F.value='F';category.A.value='A';
  let checkedCategory='F';
  for(const [id,node] of Object.entries(category)) Object.defineProperty(node,'checked',{get:()=>checkedCategory===id,set:value=>{if(value)checkedCategory=id;}});
  const timers=new Map(),saved=new Map(),toasts=[];let timer=0;
  const state={scenes:[{id:'citysample',spawn_revision:'citysample-junction-targets-20261105'},{id:'soulcity'}],active:null,plan:{old:true},planKey:'stale'};
  const ctx=vm.createContext({state,uiText:v=>v,$:id=>e[id],document:{createElement:tag=>new Element(tag),querySelector:selector=>selector.includes(':checked')?category[checkedCategory]:category[selector.match(/value=([AF])/)[1]]},
    text:(tag,value,cls='')=>Object.assign(new Element(tag),{textContent:value,className:cls}),renderFeeds:()=>{},toast:(...args)=>toasts.push(args),
    setTimeout:fn=>{timers.set(++timer,fn);return timer;},clearTimeout:id=>timers.delete(id),localStorage:{setItem:(k,v)=>saved.set(k,v)},consoleTools:{invalidate() {}}});
  vm.runInContext(fs.readFileSync(path.join(root,'frontend/capture-quality.js'),'utf8').replace(/export /g,''),ctx);
  vm.runInContext(source.slice(source.indexOf('const spawnPresets ='),source.indexOf('let previewPending =')),ctx);
  vm.runInContext(tools.slice(tools.indexOf('const DRAFT='),tools.indexOf('async function reloadTemplates')),ctx);
  vm.runInContext('context={$,state,positions,initialState,renderInitialMode,renderPositions,renderSpawnPresets,matchingSpawnPreset,invalidatePlan,toast}',ctx);
  for(const id of ['droneCount','scene','spawnPreset']) vm.runInContext(source.split('\n').find(l=>l.startsWith(`$('${id}').addEventListener`)),ctx);
  ctx.renderSpawnPresets();ctx.renderPositions(true);
  return {ctx,e,state,saved,toasts,flush(){for(const fn of timers.values())fn();timers.clear();}};
}
test('loading a removed capture quality resets the form and warns without changing the source',()=>{
  for(const resolution of ['2560×1440','3840×2160']){
    const {ctx,e,toasts,flush,saved}=harness(),request=plain(ctx.draft());
    request.capture.third_person_native_resolution=resolution;
    const original=plain(request);e.safety.checked=true;
    ctx.apply(request);flush();
    assert.equal(e.thirdPersonProfile.value,'1280×720');assert.equal(e.safety.checked,false);
    assert.match(toasts.at(-1)[0],/1440p／4K.*720p/);
    assert.deepEqual(request,original);
    const restored=plain(ctx.draft());
    for(const field of ['instruction','drone_count','spawn_preset_id','spawn_positions_ned_m','initial_state'])assert.deepEqual(restored[field],request[field]);
    for(const config of [restored,JSON.parse(saved.get('swarm.capture.draft.v1')).request]){
      assert.equal(config.capture.fpv_native_resolution,'1280×720');assert.equal(config.capture.third_person_native_resolution,'1280×720');
    }
  }
});
test('preset selector replaces manual XYZ fields; City Sample defaults to point 2',()=>{
  const {ctx,e}=harness();
  assert.match(html, /<label[^>]*for="spawnPreset">出生位置<\/label>/);
  assert.match(html, /<option value="spawn1">出生点1<\/option>/);
  assert.match(html, /<option value="spawn2" selected>出生点2<\/option>/);
  assert.doesNotMatch(source+tools+html, /linePreset|querySelector\(['"`]\[name=[xyz]/);
  assert.equal(e.spawnPreset.value,'spawn2');
  assert.deepEqual(plain(ctx.positions()),[-3,0,3].map((dy,i)=>({vehicle_name:`Drone${i+1}`,x:-76,y:28.5+dy,z:4.5})));
  assert.equal(e.spawnRows.children.length,3);
  for(const row of e.spawnRows.children) assert.deepEqual(row.children.map(c=>c.tagName),['SPAN','SPAN','SPAN','SPAN']);
  e.spawnRows.children[0].children[1].textContent='999';
  assert.equal(ctx.payload().spawn_positions_ned_m[0].x,-76,'payload derives from presets, not rendered coordinates');
});
test('point 1 uses original registered profiles, including the six-drone safety shift',()=>{
  const {ctx}=harness();
  assert.deepEqual(plain(ctx.presetPositions('citysample','spawn1',1)),[{vehicle_name:'Drone1',x:-118,y:-6,z:4.5}]);
  for(const n of [2,3,4,5,6]) {
    const id=n===6?'row_6_drones_3m_shifted_minus_y_v2':`row_${n}_drones_3m_v1`;
    assert.deepEqual(plain(ctx.presetPositions('citysample','spawn1',n)),layout.spawn_profiles.find(p=>p.id===id).spawn_positions_ned_m);
  }
  for(const n of [7,8,9,10]) assert.throws(()=>ctx.presetPositions('citysample','spawn1',n),/仅登记1–6/);
});
test('point 2 preserves registered junction positions and supports independent count 1–10',()=>{
  const {ctx}=harness();
  for(let n=1;n<=10;n++) {
    const p=plain(ctx.presetPositions('citysample','spawn2',n));
    assert.equal(p.length,n);
    assert.equal(p.reduce((sum,p)=>sum+p.y,0)/n,28.5);
    assert.ok(p.every(p=>p.x===-76&&p.z===4.5));
    for(let i=1;i<n;i++) assert.equal(p[i].y-p[i-1].y,3);
  }
  const profiles=[];
  function collect(value) {
    if(!value||typeof value!=='object') return;
    if(Array.isArray(value.spawn_positions_ned_m)&&value.spawn_positions_ned_m.every(p=>p.x===-76)) profiles.push(value);
    for(const child of Object.values(value)) collect(child);
  }
  collect(catalog);
  assert.ok(profiles.length>0);
  for(const profile of profiles) assert.deepEqual(plain(ctx.presetPositions('citysample','spawn2',profile.spawn_positions_ned_m.length)),profile.spawn_positions_ned_m);
});
test('tree staggered slots match registration, preserve spawn2 center, and import without changing instruction',()=>{
  const h=harness(),{ctx,e}=h;
  const id='junction_same_center_tree_d3_grid_20261106';
  function find(value) {
    if(!value||typeof value!=='object') return;
    if(value.id===id) return value;
    for(const child of Object.values(value)) {const result=find(child);if(result)return result;}
  }
  const profile=find(catalog);assert.ok(profile);
  const points=plain(ctx.presetPositions('citysample',id,3));
  assert.deepEqual(points,profile.spawn_positions_ned_m);
  assert.deepEqual(['x','y'].map(k=>points.reduce((s,p)=>s+p[k],0)/3),[-76,28.5]);
  for(const n of [1,2,4,5,6,7,8,9,10]) assert.throws(()=>ctx.presetPositions('citysample',id,n),/仅登记3架/);
  const request=plain(ctx.draft());request.spawn_preset_id=id;request.spawn_positions_ned_m=points;
  request.instruction='三角编队起飞，飞到广场圆形树池前方，停止。';
  assert.equal(ctx.matchingSpawnPreset(request),id);ctx.apply(request);h.flush();
  assert.equal(e.spawnPreset.value,id);assert.deepEqual(plain(ctx.draft()),request);
  assert.equal(e.instruction.value,request.instruction);assert.equal(e.safety.checked,false);
  delete request.spawn_preset_id;assert.equal(ctx.matchingSpawnPreset(request),id);
  e.droneCount.value=4;e.spawnPreset.dispatch('change');
  assert.match(e.spawnError.textContent,/仅登记3架/);assert.throws(()=>ctx.payload());
});
test('fixed-count presets do not interrupt matching other presets or malformed imports',()=>{
  const {ctx}=harness();
  const request=plain(ctx.draft());delete request.spawn_preset_id;
  request.spawn_positions_ned_m=plain(ctx.presetPositions('citysample','spawn3',3));
  assert.equal(ctx.matchingSpawnPreset(request),'spawn3');
  for(const n of [1,2,4,5,10]) {
    request.drone_count=n;
    request.spawn_positions_ned_m=plain(ctx.presetPositions('citysample','spawn2',n));
    assert.equal(ctx.matchingSpawnPreset(request),'spawn2');
    request.spawn_positions_ned_m[0].x+=1;
    assert.throws(()=>ctx.matchingSpawnPreset(request),/不匹配已登记出生点/);
  }
});
test('preset/count changes invalidate preview and safety but never rewrite the instruction',()=>{
  const {ctx,e,state}=harness();const instruction=e.instruction.value;
  for(const id of ['spawn1','spawn2']) {
    e.spawnPreset.value=id;e.safety.checked=true;state.plan={};state.planKey='old';e.spawnPreset.dispatch('change');
    assert.equal(state.plan,null);assert.equal(state.planKey,'');assert.equal(e.safety.checked,false);assert.equal(e.instruction.value,instruction);
    for(const n of [1,3,6]) {
      e.droneCount.value=n;e.safety.checked=true;state.plan={};e.droneCount.dispatch('change');
      assert.equal(ctx.positions().length,n);assert.equal(e.safety.checked,false);assert.equal(state.plan,null);assert.equal(e.instruction.value,instruction);
    }
  }
});
test('invalid counts and unsupported old fleets cannot retain a stale preview or submit',()=>{
  const {ctx,e,state}=harness();
  for(const value of ['',0,-1,1.5,11,'not a number']) {
    e.droneCount.value=value;e.safety.checked=true;state.plan={};state.planKey='stale';ctx.renderPositions(true);
    assert.equal(e.spawnRows.children.length,0);assert.equal(state.plan,null);assert.equal(state.planKey,'');assert.equal(e.safety.checked,false);
    assert.match(e.spawnError.textContent,/1–10/);assert.ok(e.spawnPreset.validationMessage);assert.throws(()=>ctx.payload());
  }
  e.droneCount.value=7;e.spawnPreset.value='spawn1';ctx.renderPositions();assert.match(e.spawnError.textContent,/仅登记1–6/);
  e.spawnPreset.value='spawn2';e.spawnPreset.dispatch('change');assert.equal(e.spawnPreset.validationMessage,'');assert.equal(ctx.payload().drone_count,7);
});
test('scene changes use only that scene presets and reset safety',()=>{
  const {ctx,e}=harness();const instruction=e.instruction.value;
  e.scene.value='soulcity';e.safety.checked=true;e.scene.dispatch('change');
  assert.equal(e.spawnPreset.value,'spawn1');assert.deepEqual(e.spawnPreset.children.map(o=>o.value),['spawn1']);
  assert.ok(ctx.positions().every(p=>p.x===0&&p.z===-.3));assert.equal(e.safety.checked,false);
  assert.throws(()=>ctx.presetPositions('soulcity','spawn2',3),/当前场景/);
  e.scene.value='citysample';e.scene.dispatch('change');assert.equal(e.spawnPreset.value,'spawn2');assert.equal(e.instruction.value,instruction);
});
test('draft and configuration restoration round-trip preset, fleet count, and instruction',()=>{
  const h=harness(),{ctx,e}=h;
  for(const scene of ['citysample','soulcity']) {
    const ids=scene==='citysample'?['spawn1','spawn2']:['spawn1'];
    for(const id of ids) for(const n of [1,3,6]) {
      e.scene.value=scene;ctx.renderSpawnPresets(id);e.droneCount.value=n;ctx.renderPositions();
      const original=plain(ctx.draft());assert.equal(original.spawn_preset_id,id);assert.equal(original.drone_count,n);
      e.scene.value='citysample';ctx.renderSpawnPresets();e.droneCount.value=4;e.instruction.value='temporary';
      ctx.apply(original);h.flush();
      assert.equal(e.scene.value,scene);assert.equal(e.spawnPreset.value,id);assert.equal(e.droneCount.valueAsNumber,n);
      assert.equal(e.instruction.value,original.instruction);assert.equal(e.safety.checked,false);
      assert.deepEqual(plain(ctx.draft()),original);
      const record=JSON.parse(h.saved.get('swarm.capture.draft.v1'));
      assert.equal(record.request.spawn_preset_id,id);assert.equal(record.request.safety_confirmed,false);
      assert.equal(record.spawn_revision,scene==='citysample'?'citysample-junction-targets-20261105':undefined);
      delete original.spawn_preset_id;assert.equal(ctx.matchingSpawnPreset(original),id);ctx.apply(original);
    }
  }
});
test('unregistered, nonnumeric, mismatched, or forged imported spawns fail before mutating form',()=>{
  const {ctx,e}=harness();const original=plain(ctx.draft());
  const invalid=[];
  for(const key of ['x','y','z']) {
    const changed=structuredClone(original);changed.spawn_positions_ned_m[0][key]+=0.01;invalid.push(changed);
    const string=structuredClone(original);string.spawn_positions_ned_m[0][key]=String(string.spawn_positions_ned_m[0][key]);invalid.push(string);
  }
  const badId=structuredClone(original);badId.spawn_preset_id='spawn1';invalid.push(badId);
  const badVehicle=structuredClone(original);badVehicle.spawn_positions_ned_m[0].vehicle_name='Drone9';invalid.push(badVehicle);
  const empty=structuredClone(original);empty.spawn_positions_ned_m[0]=null;invalid.push(empty);
  const badCount=structuredClone(original);badCount.drone_count=4;invalid.push(badCount);
  for(const request of invalid) {
    request.instruction='must not replace';e.safety.checked=true;
    assert.throws(()=>ctx.apply(request),/不匹配|配置不完整/);
    assert.deepEqual(plain(ctx.draft()),original);assert.equal(e.safety.checked,true);
  }
});
test('persistence covers selector/count changes and legacy revision safeguard is retained',()=>{
  assert.match(tools, /\$\('missionFields'\)\.addEventListener\('change',persist\)/);
  assert.match(tools, /record\.spawn_revision!==scene\.spawn_revision/);
  assert.match(tools, /旧草稿未自动载入/);
  const locale=fs.readFileSync(path.join(root,'frontend/shared/preferences.js'),'utf8');
  assert.match(locale, /"出生点1": "Spawn point 1"/);assert.match(locale, /"出生点2": "Spawn point 2"/);
});

test('airborne defaults, rotated formation spawns and draft roundtrip preserve source slots',()=>{
  assert.match(html,/value="airborne_formation" selected/);
  const h=harness(),{ctx,e}=h;
  e.initialMode.value='airborne_formation';e.spawnZ.value=-8;e.spawnHeading.value=90;
  e.instruction.value='从纵队变为三角编队。';e.initialFormation.value='column';
  ctx.renderInitialMode();ctx.renderPositions();
  const original=plain(ctx.draft());
  assert.equal(original.initial_state.formation,'column');
  assert.equal(original.initial_state.heading_degrees,90);
  assert.deepEqual(original.spawn_positions_ned_m.map(p=>p.z),[-8,-8,-8]);
  assert.ok(original.spawn_positions_ned_m.every(p=>Math.abs(p.x+76)<1e-6));
  assert.equal(ctx.matchingSpawnPreset(original),'spawn2');
  e.initialMode.value='ground_legacy';e.spawnZ.value=-1;e.spawnHeading.value=0;
  ctx.apply(original);h.flush();
  assert.deepEqual(plain(ctx.draft()),original);
  assert.equal(e.instruction.value,'从纵队变为三角编队。');
  assert.equal(e.droneCount.min,'3');
  for(const n of [3,4,5,6,7,8,9,10]) for(const form of ['line','column','v']) {
    e.droneCount.value=n;e.initialFormation.value=form;ctx.renderPositions();
    const rows=ctx.positions();assert.equal(rows.length,n);
    assert.ok(Math.abs(rows.reduce((s,p)=>s+p.x,0)/n+76)<1e-6);
    assert.ok(Math.abs(rows.reduce((s,p)=>s+p.y,0)/n-28.5)<1e-6);
  }
  e.initialFormation.value='triangle';assert.throws(()=>ctx.positions(),/仅支持 3 架/);
  e.droneCount.value=3;assert.equal(ctx.positions().length,3);
  const forged=structuredClone(original);forged.spawn_positions_ned_m[0].z+=.1;
  assert.throws(()=>ctx.apply(forged),/不匹配/);
});

test('tree low spawn replaces high altitude with registered triangle configuration without changing the mission',()=>{
  const h=harness(),{ctx,e}=h;
  const id='junction_tree_low_air_triangle_20261111';
  e.initialMode.value='airborne_formation';e.initialFormation.value='v';e.spawnZ.value=-10;e.spawnHeading.value=90;
  e.instruction.value='三角编队，飞到广场圆形树池前方，停止。';
  e.spawnPreset.value=id;e.spawnPreset.dispatch('change');
  assert.equal(e.spawnZ.valueAsNumber,3);assert.equal(e.initialFormation.value,'triangle');
  assert.equal(e.instruction.value,'三角编队，飞到广场圆形树池前方，停止。');
  const profile=catalog.landmarks.find(p=>p.landmark_id==='citysample.junction_v1.tree_planter')
    .teacher_metadata.spawn_profile_variants.find(p=>p.id===id);
  const original=plain(ctx.draft());
  for(let i=0;i<3;i++) for(const k of ['x','y','z'])
    assert.ok(Math.abs(original.spawn_positions_ned_m[i][k]-profile.spawn_positions_ned_m[i][k])<1e-6);
  assert.deepEqual(original.initial_state.center_world_ned_m,[-77,28.5,3]);
  assert.equal(ctx.matchingSpawnPreset(original),id);
  e.spawnZ.value=-10;ctx.apply(original);h.flush();
  assert.deepEqual(plain(ctx.draft()),original);assert.equal(e.safety.checked,false);
});

test('preset draft has no inferred research type or picker reference',()=>{
  const h=harness();h.ctx.syncSelectedControls();
  assert.match(h.e.draftWorkflow.textContent,/未绑定/);
  assert.equal(h.ctx.payload().collection_type,undefined);assert.equal(h.ctx.payload().selection_ref,undefined);
});
