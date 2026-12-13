const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const root=path.resolve(__dirname,'../..');
const helpers=fs.readFileSync(path.join(root,'frontend/capture-quality.js'),'utf8').replace(/export /g,'');
const app=fs.readFileSync(path.join(root,'frontend/app.js'),'utf8');
const tools=fs.readFileSync(path.join(root,'frontend/collection-tools.js'),'utf8');
const html=fs.readFileSync(path.join(root,'frontend/index.html'),'utf8');
const resolutions=['640×360','1280×720','1920×1080'];
const removedResolutions=['2560×1440','3840×2160'];
const plain=v=>JSON.parse(JSON.stringify(v));
function harness(){
  const e={thirdPersonProfile:{value:'1280×720',options:resolutions.map(value=>({value})),append(option){this.options.push(option);},addEventListener(type,fn){this.change=fn;}},
    missionForm:{reportValidity:()=>true},scene:{value:'soulcity'},instruction:{value:'保持一字编队悬停3秒。'},
    droneCount:{valueAsNumber:3},spawnPreset:{value:'spawn1'},safety:{checked:true},obstacleAvoidance:{checked:true},draftStatus:{}};
  const state={active:null,plan:{},scenes:[{id:'soulcity',spawn_revision:'fixture-v1'}]},saved=new Map();
  const ctx=vm.createContext({state,saveTimer:null,$:id=>e[id],
    document:{createElement:()=>({}),querySelector:()=>({value:'F'})},
    positions:()=>[1,2,3].map(n=>({vehicle_name:'Drone'+n,x:0,y:n*3,z:-.3})),
    initialState:()=>({mode:'ground_legacy'}),selectionReference:()=>null,
    setTimeout:fn=>{fn();return 1;},clearTimeout:()=>{},localStorage:{setItem:(k,v)=>saved.set(k,v)}});
  vm.runInContext(helpers,ctx);
  vm.runInContext(app.slice(app.indexOf('function payload()'),app.indexOf('function invalidatePlan(')),ctx);
  vm.runInContext(tools.slice(tools.indexOf('function draft()'),tools.indexOf('function apply(')),ctx);
  vm.runInContext("const DRAFT='test-draft';const context={$,state,positions,initialState,selectionReference};",ctx);
  return {e,ctx,state,saved};
}
test('quality selector provides only three native sizes and defaults to 720p',()=>{
  const selector=html.match(/<select id="thirdPersonProfile"[^>]*>([\s\S]*?)<\/select>/)[1];
  assert.deepEqual([...selector.matchAll(/<option value="([^"]+)"/g)].map(m=>m[1]),resolutions);
  assert.match(selector,/<option value="1280×720" selected>/);
  assert.match(html,/采集画质（全部视角）/);
  assert.match(html,/不同时生成多档视频/);
});
for(const value of resolutions)test(`${value} reaches payload, draft, and persisted preferences for all views`,()=>{
  const {e,ctx,saved}=harness();e.thirdPersonProfile.value=value;
  const payload=plain(ctx.payload()),draft=plain(ctx.draft());ctx.persist();
  for(const request of [payload,draft,JSON.parse(saved.get('test-draft')).request]){
    assert.equal(request.capture.fpv_native_resolution,value);
    assert.equal(request.capture.third_person_native_resolution,value);
    assert.equal(request.capture.rgb_hz,5);
    assert.equal(request.instruction,e.instruction.value);
    assert.equal(request.drone_count,3);
  }
  assert.equal(JSON.parse(saved.get('test-draft')).capture_quality_revision,2);
  assert.equal(draft.safety_confirmed,false);
});
test('automatic legacy drafts migrate to 720p without changing semantic or spawn fields',()=>{
  const {ctx}=harness();const request=plain(ctx.draft());request.capture={...request.capture,fpv_native_resolution:'1920×1080',third_person_native_resolution:'3840×2160'};
  const restored=plain(ctx.restoredDraftRequest({request}));
  assert.equal(restored.capture.fpv_native_resolution,'1280×720');assert.equal(restored.capture.third_person_native_resolution,'1280×720');
  for(const key of ['instruction','drone_count','spawn_positions_ned_m','initial_state'])assert.deepEqual(restored[key],request[key]);
  assert.equal(request.capture.third_person_native_resolution,'3840×2160');
});
test('revision 1 and current drafts preserve each supported deliberate quality choice',()=>{
  const {ctx}=harness();
  for(const revision of [1,2])for(const fpv of resolutions)for(const overview of resolutions){
    const request=plain(ctx.draft());Object.assign(request.capture,{fpv_native_resolution:fpv,third_person_native_resolution:overview});
    assert.equal(ctx.restoredDraftRequest({request,capture_quality_revision:revision}),request);
  }
});
test('removed high-resolution drafts fall back to 720p without mutating source records',()=>{
  const {ctx}=harness();
  for(const revision of [1,2])for(const resolution of removedResolutions)for(const field of ['fpv_native_resolution','third_person_native_resolution']){
    const request=plain(ctx.draft());request.capture[field]=resolution;
    const original=plain(request),restored=plain(ctx.restoredDraftRequest({request,capture_quality_revision:revision}));
    assert.deepEqual(restored,{...original,capture:{...original.capture,fpv_native_resolution:'1280×720',third_person_native_resolution:'1280×720'}});
    assert.deepEqual(request,original);
  }
});
test('supported mixed quality imports remain exact and deduplicate the option',()=>{
  const {ctx,e}=harness();const capture={fpv_native_resolution:'640×360',third_person_native_resolution:'1920×1080'};
  assert.equal(ctx.setCaptureQuality(e.thirdPersonProfile,capture),false);ctx.setCaptureQuality(e.thirdPersonProfile,capture);
  assert.equal(e.thirdPersonProfile.options.length,4);assert.deepEqual(plain(ctx.readCaptureQuality(e.thirdPersonProfile)),capture);
  e.thirdPersonProfile.value='1280×720';assert.equal(ctx.payload().capture.fpv_native_resolution,'1280×720');
});
test('high-resolution imports reset to 720p without adding a removed choice',()=>{
  for(const resolution of removedResolutions)for(const capture of [
    {fpv_native_resolution:resolution,third_person_native_resolution:resolution},
    {fpv_native_resolution:'1920×1080',third_person_native_resolution:resolution},
    {fpv_native_resolution:resolution,third_person_native_resolution:'640×360'},
    {third_person_native_resolution:resolution},
  ]){
    const {ctx,e}=harness(),original=plain(capture);
    for(let i=0;i<2;i++)assert.equal(ctx.setCaptureQuality(e.thirdPersonProfile,capture),true);
    assert.equal(e.thirdPersonProfile.value,'1280×720');
    assert.deepEqual(e.thirdPersonProfile.options.map(o=>o.value),resolutions);
    assert.deepEqual(plain(ctx.readCaptureQuality(e.thirdPersonProfile)),{fpv_native_resolution:'1280×720',third_person_native_resolution:'1280×720'});
    assert.deepEqual(capture,original);
  }
});
test('removed choices cannot reach payload or draft even if inserted into the selector',()=>{
  const {ctx,e}=harness();
  for(const resolution of removedResolutions)for(const value of [resolution,`${resolution}|640×360`,`1920×1080|${resolution}`]){
    e.thirdPersonProfile.options.push({value});e.thirdPersonProfile.value=value;
    assert.throws(()=>ctx.payload(),/采集画质/);assert.throws(()=>ctx.draft(),/采集画质/);
  }
});
test('invalid selected or imported sizes fail instead of sending an empty capture size',()=>{
  const {ctx,e}=harness();
  for(const value of ['', '720p','1920x1080','99999×99999','1280×720|','640×360|1280×720|1920×1080']){
    e.thirdPersonProfile.value=value;assert.throws(()=>ctx.payload(),/采集画质/);
  }
  for(const value of [null,true,[],{},'bad'])assert.throws(()=>ctx.qualityFromCapture({fpv_native_resolution:value}),/采集画质/);
});
test('changing quality invalidates preview and refreshes feed labels',()=>{
  const {ctx,e,state}=harness();let invalidated=0,renders=0;
  ctx.invalidatePlan=()=>{invalidated++;state.plan=null;e.safety.checked=false;};ctx.renderFeeds=()=>{renders++;};
  vm.runInContext(app.split('\n').find(l=>l.startsWith("$('thirdPersonProfile').addEventListener")),ctx);
  e.thirdPersonProfile.value='640×360';e.thirdPersonProfile.change();
  assert.equal(invalidated,1);assert.equal(state.plan,null);assert.equal(e.safety.checked,false);assert.equal(renders,1);
});
test('feed labels use active request sizes and do not overwrite a running sample with form settings',()=>{
  const {ctx,e,state}=harness();const cards=[];
  state.cards={};state.objectUrls=new Map();state.etags=new Map();ctx.URL={revokeObjectURL(){}};
  e.overviewCard={replaceChildren(){}};e.fpvGrid={replaceChildren(){},append(){}};
  ctx.streamCard=(name,title,size)=>{cards.push({name,size});return {};};
  vm.runInContext(app.slice(app.indexOf('function renderFeeds('),app.indexOf('function renderLiveMetric(')),ctx);
  ctx.renderFeeds(3,'');assert.ok(cards.every(c=>c.size==='1280×720'));
  state.active={request:{capture:{fpv_native_resolution:'1920×1080',third_person_native_resolution:'3840×2160'}}};
  e.thirdPersonProfile.value='640×360';cards.length=0;ctx.renderFeeds(3,'active');
  assert.equal(cards.find(c=>c.name==='overview').size,'3840×2160');assert.ok(cards.filter(c=>c.name!=='overview').every(c=>c.size==='1920×1080'));
});
