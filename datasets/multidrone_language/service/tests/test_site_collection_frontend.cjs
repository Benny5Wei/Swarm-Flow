// Isolated DOM harness: no server, browser automation, or collection endpoint is contacted.
const test=require('node:test'), assert=require('node:assert/strict'), fs=require('node:fs'),path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'../../frontend/site-collection.js'));
const loaded=import('data:text/javascript;base64,'+source.toString('base64'));
class Element {
  constructor(){this.listeners={};this.children=[];this.value='';this.textContent='';this.disabled=false;this.validity={valid:true};}
  addEventListener(type,fn){this.listeners[type]=fn;}
  replaceChildren(){this.children=[];this.value='';}
  append(option){this.children.push(option);if(this.children.length===1)this.value=option.value;}
  async signal(type='click'){if(!this.disabled)return this.listeners[type]?.();}
}
async function harness(t,canOpenPicker=()=>true){
  const {initSiteCollection}=await loaded, elements=new Map(), $=id=>{
    if(!elements.has(id))elements.set(id,new Element());return elements.get(id);
  };
  const old={document:globalThis.document,confirm:globalThis.confirm,consoleIdentity:globalThis.consoleIdentity};
  t.after(()=>Object.assign(globalThis,old));globalThis.document={createElement:()=>new Element()};
  globalThis.consoleIdentity={role:'operator'};globalThis.confirm=()=>false;
  const ref={id:'SITE_0123456789abcdef',revision:1,sha256:'a'.repeat(64)};
  const site={site_ref:ref,center_world_ned_m:[3,4,-5],heading_degrees:60,landmark_name:'Selected building',target:'FastGeoSurrogateActor_0'};
  const plan={preview_sha256:'b'.repeat(64),theoretical:{M01:20,E01:12},unavailable_counts:{E01:12},skipped:[{reason:'same initial state'}],budget_deferred:17,
    not_open:{E01:'尚无距离带验收'},type3_limit:'仅横纵互换',specs:[{template_id:'SFAT-M01-default',drone_count:3,formation:'column'}]};
  const view={plan,running:false,batch_id:null},calls=[],picker=[],motion={plan:{...plan,scope:'motion_supplement',parent_batch_id:'BATCH_old',site_ref:ref,limit:null,preview_sha256:'c'.repeat(64),not_open:{}}};
  const ui=initSiteCollection({$,api:async uri=>{calls.push(['GET',uri]);return uri==='/api/sites'?{items:[site]}:uri.endsWith('/motion-supplement')?motion:view;},
    post:async(uri,body)=>calls.push(['POST',uri,body]),toast:()=>{},canOpenPicker,startPicker:async o=>picker.push(o)});
  return {ui,$,ref,plan,calls,view,picker,motion};
}
test('refresh is read-only; reports eligible limits and unavailable semantics',async t=>{
  const {ui,$,ref,calls}=await harness(t);await ui.refresh();assert.deepEqual(calls,[['GET','/api/sites'],['GET','/api/sites/'+ref.id]]);
  assert.match($('siteReport').textContent,/Selected building/);assert.match($('siteReport').textContent,/尚无距离带验收/);assert.match($('siteReport').textContent,/same initial state/);
  assert.match($('siteList').children[0].textContent,/^Selected building · SITE_/);assert.match($('siteReport').textContent,/UE Actor：FastGeoSurrogateActor_0/);
  assert.equal($('pauseSite').disabled,true);ui.setAvailable(false);assert.equal($('startSavedSite').disabled,true);ui.setAvailable(true);assert.equal($('startSavedSite').disabled,false);
});
test('picker accepts all or a positive budget above 20, never treats invalid input as all',async t=>{
  const {ui,$,calls,picker}=await harness(t);await ui.refresh();$('siteRegime').value='scale_test';
  const input=$('siteLimit'), opts={mode:'site_auto',size_regime:'scale_test'};
  await $('enterSite').signal();assert.deepEqual(picker,[{...opts,limit:null}]);
  input.value='41';input.valueAsNumber=41;await $('enterSite').signal();assert.deepEqual(picker[1],{...opts,limit:41});
  input.value='1.5';input.valueAsNumber=1.5;await $('enterSite').signal();
  input.value='';input.validity.valid=false;await $('enterSite').signal();assert.equal(picker.length,2);
  await $('startSavedSite').signal();assert.equal(calls.filter(c=>c[0]==='POST').length,0);
});
test('start binds the displayed manifest; viewers can inspect, not operate',async t=>{
  const {ui,$,ref,plan,calls}=await harness(t);await ui.refresh();globalThis.confirm=()=>true;await $('startSavedSite').signal();
  assert.deepEqual(calls.filter(c=>c[0]==='POST'),[['POST','/api/sites/'+ref.id+'/start',{safety_confirmed:true,site_ref:ref,preview_sha256:plan.preview_sha256,resume:false}]]);
  globalThis.consoleIdentity={role:'viewer'};await ui.refresh();assert.equal($('enterSite').disabled,true);assert.equal($('startSavedSite').disabled,true);assert.equal($('refreshSites').disabled,false);
});
test('running batch displays QA and offers boundary pause; paused state requires explicit resume',async t=>{
  const {ui,$,ref,plan,calls,view}=await harness(t);Object.assign(view,{batch_id:'BATCH_demo',running:true,resumable:false,summary:{status:'running',submitted:1,precontrol_geometry_blocked:1,auto_qa_pass_pending_review:1,current_saved:0}});
  await ui.refresh();assert.match($('siteReport').textContent,/接管前几何拒绝 1/);assert.match($('siteSummary').textContent,/运行中 · 已提交 1 \/ 1 · 自动质检通过 1/);assert.equal($('startSavedSite').disabled,true);
  await $('pauseSite').signal();assert.deepEqual(calls.find(c=>c[0]==='POST'),['POST','/api/console/batches/BATCH_demo/pause',{}]);
  view.running=false;view.resumable=true;view.summary.status='halted';await ui.refresh();globalThis.confirm=()=>true;await $('startSavedSite').signal();
  assert.deepEqual(calls.filter(c=>c[0]==='POST').at(-1),['POST','/api/sites/'+ref.id+'/start',{safety_confirmed:true,site_ref:ref,preview_sha256:plan.preview_sha256,resume:true}]);
});
test('overlap in a frozen list shows the reason and disables start even for a prepared batch',async t=>{
  const {ui,$,view}=await harness(t);Object.assign(view,{batch_id:'BATCH_demo',resume_block_reason:'其他点位已提交同案',resumable:false,summary:{status:'prepared',submitted:0,auto_qa_pass_pending_review:0,current_saved:0}});
  await ui.refresh();assert.equal($('startSavedSite').disabled,true);assert.match($('siteReport').textContent,/其他点位已提交同案/);assert.match($('siteSummary').textContent,/其他点位已提交同案/);
});

test('Type 02 counts the displayed ordered list, not theoretical support or an earlier frozen plan',async t=>{
  const {ui,$,plan,view}=await harness(t);view.batch_id='BATCH_historical';await ui.refresh();
  assert.match($('siteReport').textContent,/本批 Type 02：0 条（冻结清单）/);
  view.batch_id=null;plan.type2_limit='E03 需要实例边界';plan.specs.push({template_id:'SFAT-E02-default',drone_count:3,formation:'v'});
  await ui.refresh();assert.match($('siteReport').textContent,/本批 Type 02：1 条 · E03 需要实例边界/);
});

test('M06 clearance skips are separate from successful and saved episodes; historical reports default to zero',async t=>{
  const {ui,$,view}=await harness(t);view.batch_id='BATCH_demo';view.summary={status:'halted',submitted:3,auto_qa_pass_pending_review:1,current_saved:0};
  await ui.refresh();assert.match($('siteReport').textContent,/M06 净空不足安全跳过 0/);
  view.summary.m06_clearance_skipped=2;await ui.refresh();
  assert.match($('siteReport').textContent,/M06 净空不足安全跳过 2 · 自动通过待复核 1 · 人工已保存 0/);
});

test('previewing and leaving motion never starts a child; consent binds the displayed child only',async t=>{
  const {ui,$,ref,calls,view,motion}=await harness(t);await ui.refresh();assert.equal($('previewSiteMotion').disabled,true);
  Object.assign(view,{batch_id:'BATCH_old',summary:{status:'completed_pending_review'}});await ui.refresh();
  globalThis.consoleIdentity={role:'viewer'};await $('previewSiteMotion').signal();assert.equal($('startSavedSite').disabled,true);
  assert.match($('siteReport').textContent,/仅 M03 左\/右、M06、F01 扩距/);assert.match($('siteReport').textContent,/未开放：无/);
  await $('previewSiteMotion').signal();globalThis.consoleIdentity={role:'operator'};await ui.refresh();
  await $('previewSiteMotion').signal();await $('startSavedSite').signal();await ui.refresh();assert.ok(calls.every(c=>c[0]==='GET'));
  globalThis.confirm=()=>true;await $('startSavedSite').signal();
  assert.deepEqual(calls.filter(c=>c[0]==='POST'),[['POST','/api/console/batches/BATCH_old/motion-supplement',{safety_confirmed:true,site_ref:ref,preview_sha256:motion.plan.preview_sha256,resume:false,limit:null}]]);
  await $('previewSiteMotion').signal();assert.equal($('startSavedSite').disabled,true);
});

test('unavailable new picker does not disable previously saved sites or re-enable after refresh',async t=>{
  let available=false;
  const {ui,$,picker}=await harness(t,()=>available);await ui.refresh();
  ui.setAvailable(true);await $('enterSite').signal();
  assert.equal($('enterSite').disabled,true);assert.equal(picker.length,0);
  assert.equal($('startSavedSite').disabled,false);
  available=true;ui.updatePicker();assert.equal($('enterSite').disabled,false);
});
