// Offline behavior checks: no UE process, live API or flight is invoked.
const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const root=path.resolve(__dirname,'../..');
const app=fs.readFileSync(path.join(root,'frontend/app.js'),'utf8');
const tools=fs.readFileSync(path.join(root,'frontend/collection-tools.js'),'utf8');
const picker=fs.readFileSync(path.join(root,'frontend/selection.js'),'utf8').replace(/^import .*;\n/m,'').replace(/export function /g,'function ');
const clone=value=>JSON.parse(JSON.stringify(value));
const ref={id:'SEL_0123456789abcdef',revision:4,sha256:'a'.repeat(64)};
function canonical(){return {scene_id:'citysample',instruction_class:'F',instruction:'Fly in a triangular formation to the position in front of the selected surface region, then stop.',
  drone_count:3,spawn_preset_id:'manual_'+ref.id,selection_ref:clone(ref),
  initial_state:{mode:'airborne_formation',formation:'triangle',heading_degrees:0,center_world_ned_m:[-42,17,1],policy_version:'airborne-start-v1'},
  spawn_positions_ned_m:[[-43,15,1],[-40,17,1],[-43,19,1]].map(([x,y,z],i)=>({vehicle_name:`Drone${i+1}`,x,y,z})),
  safety_confirmed:false,capture:{third_person_native_resolution:'1920×1080',obstacle_avoidance_enabled:true}};}
class Element{
  constructor(){this.children=[];this.events={};this._value='';this.checked=false;this.disabled=false;this.hidden=false;this.dataset={};}
  get value(){return this._value;}set value(v){this._value=String(v);}get valueAsNumber(){return this.value===''?NaN:Number(this.value);}
  append(...items){this.children.push(...items);}replaceChildren(...items){this.children=[...items];}
  setAttribute(k,v){this[k]=v;}setCustomValidity(v){this.validationMessage=v;}
  addEventListener(k,f){(this.events[k]??=[]).push(f);}async fire(k){for(const f of this.events[k]||[])await f({target:this});}
}
function form(){
  const ids=['scene','droneCount','spawnPreset','spawnRows','spawnError','safety','planPreview','missionForm','instruction','thirdPersonProfile','obstacleAvoidance','draftStatus','draftWorkflow','missionFields','initialMode','initialFormation','spawnZ','spawnHeading','airborneFields','selectedGeometryNotice'];
  const e=Object.fromEntries(ids.map(id=>[id,new Element()]));
  Object.entries({scene:'citysample',droneCount:3,spawnPreset:'spawn2',initialMode:'airborne_formation',initialFormation:'triangle',spawnZ:-5,spawnHeading:0,thirdPersonProfile:'1920×1080'}).forEach(([k,v])=>e[k].value=v);
  e.safety.checked=true;e.obstacleAvoidance.checked=true;e.missionForm.reportValidity=()=>true;
  const category={value:'F'},saved=new Map(),calls=[];
  const state={scenes:[{id:'citysample'}],active:null};
  const ctx=vm.createContext({state,uiText:v=>v,$:id=>e[id],document:{querySelector:()=>category,createElement:()=>new Element()},
    text:(tag,value)=>Object.assign(new Element(),{textContent:value}),toast:()=>{},renderFeeds:()=>{},
    setTimeout:()=>1,clearTimeout:()=>{},localStorage:{setItem:(k,v)=>saved.set(k,v)},consoleTools:{invalidate(){},persist(){}},
    api:async url=>{calls.push(url);return {request:canonical(),selection_ref:clone(ref)};}});
  vm.runInContext(picker.slice(0,picker.indexOf('function initSceneSelection')),ctx);
  vm.runInContext(fs.readFileSync(path.join(root,'frontend/capture-quality.js'),'utf8').replace(/export /g,''),ctx);
  vm.runInContext(app.slice(app.indexOf('const spawnPresets ='),app.indexOf('let previewPending =')),ctx);
  vm.runInContext(tools.slice(tools.indexOf('const DRAFT='),tools.indexOf('async function reloadTemplates')),ctx);
  vm.runInContext('context={$,state,positions,initialState,renderInitialMode,renderPositions,renderSpawnPresets,matchingSpawnPreset,invalidatePlan,toast,selectionReference,hydrateSelection,syncSelectedControls}',ctx);
  ctx.renderSpawnPresets();return {ctx,e,state,calls};
}
function libraryItem(overrides={}) {const request=canonical();return {id:ref.id,selection_ref:clone(ref),scene_id:'citysample',spawn_group_id:'spawn_a',target_group_id:'target_a',spawn_center_world_ned_m:request.initial_state.center_world_ned_m,heading_degrees:0,landmark_name:'红色墙面区域',approach_world_ned_m:[-35,17,1],formation:'triangle',drone_count:3,instruction:request.instruction,...overrides};}
function walk(node){return [node,...(node.children||[]).flatMap(walk)];}
function panel(role='operator'){
  const ids=['manualPickerScene','sitePickerScene','pickerSceneHint','siteLandmarkName','applySiteName','siteNameStatus','selectionScene','enterSelection','selectionStatus','selectionPreview','commitSelection','cancelSelection','clearSelection','refreshSelectionLibrary','selectionLibraryStatus','selectionLibrary','previewSelection','selectionRoutePreview','queueStatus','queueStart','queuePause','queueItems'];
  const e=Object.fromEntries(ids.map(id=>[id,new Element()]));e.selectionScene.value='citysample';
  const options=[{value:'citysample',textContent:'City Sample',dataset:{picker:'ready'}},{value:'rural_australia',textContent:'Rural Australia',dataset:{}}];
  Object.defineProperty(e.selectionScene,'selectedOptions',{get:()=>options.filter(o=>o.value===e.selectionScene.value)});
  const calls=[],applied=[],messages=[],saved=new Map(),state={connected:true,scenes:[{id:'citysample',available:true}]};
  let next={id:ref.id,status:'loading',revision:0},items=[];
  const ctx=vm.createContext({consoleIdentity:{role},uiText:v=>v,sessionStorage:{getItem:k=>saved.get(k),setItem:(k,v)=>saved.set(k,v),removeItem:k=>saved.delete(k)},
    setInterval:()=>1,clearInterval:()=>{},document:{createElement:()=>new Element(),createTextNode:text=>({textContent:text})}});
  vm.runInContext(picker,ctx);
  const controller=ctx.initSceneSelection({$:id=>e[id],state,
    api:async path=>{calls.push({path,method:'GET'});return path==='/api/selections'?{items:clone(items)}:path.startsWith('/api/selections/')?{request:canonical(),selection_ref:clone(ref)}:clone(next);},
    post:async(path,body)=>{calls.push({path,body:clone(body)});return clone(next);},
    toast:(...args)=>messages.push(args),refresh:async()=>{},apply:async raw=>applied.push(clone(raw)),clearSelectedConfiguration:()=>{state.selectedRequest=null;}});
  controller.health({any_busy:false});
  const action=kind=>walk(e.selectionLibrary).find(n=>n.dataset?.selectionAction===kind);
  return {ctx,e,calls,applied,messages,state,controller,action,mutations:()=>calls.filter(c=>!c.method),setItems:value=>{items=value;},setResponse:value=>{next=value;}};
}

test('name control binds only to a clicked editable site revision, waits for UE, and never saves',async()=>{
  const h=panel(),id=ref.id,base={id,status:'selecting',mode:'site_auto',revision:3,preview:null};
  const input=h.e.siteLandmarkName,button=h.e.applySiteName;
  h.setResponse(base);h.controller.health({any_busy:true,busy_owner:'selection',selection_id:id});await new Promise(setImmediate);
  assert.equal(input.disabled,true);assert.equal(button.disabled,true);
  const pick={...base,revision:4,preview:{landmark_name:'selected surface region',landmark_actor:'UE_Actor'}};
  h.setResponse(pick);await h.controller.poll();assert.equal(input.disabled,false);assert.equal(input.value,pick.preview.landmark_name);
  input.value='Blue Mailbox';await input.fire('input');await h.controller.poll();assert.equal(input.value,'Blue Mailbox');
  h.setResponse({status:'queued',session_id:id,revision:4,name_en:input.value});await button.fire('click');await button.fire('click');
  assert.equal(button.disabled,true);assert.match(h.e.siteNameStatus.textContent,/等待 UE 回显/);
  assert.deepEqual(h.mutations(),[{path:`/api/selection-sessions/${id}/landmark-name`,body:{revision:4,name_en:'Blue Mailbox'}}]);
  h.setResponse({...pick,revision:5,preview:{...pick.preview,landmark_name:'Blue Mailbox',name_applied_from_revision:4}});
  await h.controller.poll();assert.match(h.e.siteNameStatus.textContent,/UE 已应用名称：Blue Mailbox/);assert.equal(input.disabled,false);
  input.value='old unsent draft';await input.fire('input');h.setResponse({...pick,revision:6});await h.controller.poll();
  assert.equal(input.value,'selected surface region');assert.equal(button.disabled,true);await button.fire('click');
  h.setResponse({...pick,revision:7,preview:{...pick.preview,landmark_name:'mailbox!',landmark_name_error:'地标名称非法'}});await h.controller.poll();
  assert.match(h.e.siteNameStatus.textContent,/UE 草稿无效，不能保存/);input.value='mailbox';await input.fire('input');
  assert.equal(button.disabled,false);assert.match(h.e.siteNameStatus.textContent,/网页草稿尚未应用/);
  h.setResponse({...pick,status:'site_saved'});await h.controller.poll();assert.equal(input.disabled,true);assert.equal(input.value,'');
  assert.equal(h.mutations().length,1);
});
test('viewer sees the picked name without being able to send edits',async()=>{
  const h=panel('viewer'),id=ref.id;h.setResponse({id,mode:'site_auto',status:'selecting',revision:2,preview:{landmark_name:'street clock',landmark_actor:'FastGeo'}});
  h.controller.health({any_busy:true,busy_owner:'selection',selection_id:id});await new Promise(setImmediate);
  assert.equal(h.e.siteLandmarkName.value,'street clock');assert.equal(h.e.siteLandmarkName.disabled,true);
  await h.e.applySiteName.fire('click');assert.equal(h.mutations().length,0);
});
test('enter UE requires only scene selection and never compiles a task or starts collection',async()=>{
  const h=panel();await h.e.enterSelection.fire('click');
  assert.deepEqual(h.mutations(),[{path:'/api/selection-sessions',body:{scene_id:'citysample'}}]);
  assert.equal(h.e.cancelSelection.disabled,false);assert.equal(h.e.commitSelection.disabled,true);
  assert.equal(h.e.enterSelection.disabled,true);assert.equal(h.applied.length,0);
});
test('enqueue a saved variant while selecting, without starting capture',async()=>{
  const h=panel(),item=libraryItem(),q={running:false,message:'',items:[]};
  h.controller.health({any_busy:true,busy_owner:'selection',selection_queue:q});
  h.setItems([item]);await new Promise(setImmediate);await h.controller.reloadLibrary();
  h.setResponse({...q,items:[{...item,id:'q1',phase:'queued',status:'queued',count:3,landmark:item.landmark_name}]});
  assert.equal(h.action('enqueue').disabled,false);await h.action('enqueue').fire('click');
  assert.deepEqual(h.mutations(),[{path:'/api/selection-queue/add',body:{selection_ref:ref}}]);
  assert.equal(h.action('enqueue').disabled,true);assert.equal(h.e.queueStart.disabled,false);
  assert.match(h.e.queueStatus.textContent,/1 项待采集/);
});
test('health attaches restored picker and displays its English preview without loading capture draft',async()=>{
  const h=panel(),id='SEL_2222222222222222';
  const instruction='Fly in a triangular formation to the position in front of the white car, then stop.';
  h.setResponse({id,status:'ready',revision:2,preview:{landmark_name:'white car',instruction,formation:'triangle'}});
  h.controller.health({any_busy:true,busy_owner:'selection',selection_id:id});
  await new Promise(setImmediate);
  assert.ok(h.calls.some(c=>c.path===`/api/selection-sessions/${id}`));
  const nodes=walk(h.e.selectionPreview);
  assert.ok(nodes.some(n=>n.textContent==='white car'&&n.translate==='no'));
  assert.ok(nodes.some(n=>n.textContent===instruction&&n.translate==='no'));
  assert.equal(h.applied.length,0);assert.equal(h.mutations().length,0);
});
test('save retains active session and stores configurations without loading capture draft',async()=>{
  const h=panel();await h.e.enterSelection.fire('click');
  const ready={id:ref.id,status:'ready',revision:4,preview:{landmark_name:'红色墙面区域',drone_count:3,formation:'triangle',center_world_ned_m:[-42,17,1]}};
  h.setResponse(ready);await h.controller.poll();assert.equal(h.e.commitSelection.disabled,false);
  h.setItems([libraryItem()]);
  h.setResponse({session:ready,saved:{id:ref.id,status:'selected',revision:4,request:canonical(),selection_ref:ref}});
  await h.e.commitSelection.fire('click');
  assert.deepEqual(h.mutations()[1],{path:`/api/selection-sessions/${ref.id}/save`,body:{revision:4}});
  assert.equal(h.applied.length,0);assert.equal(h.e.cancelSelection.disabled,false);
  assert.equal(h.e.commitSelection.disabled,true);assert.equal(h.action('load').disabled,true);
  await h.e.commitSelection.fire('click');assert.equal(h.mutations().length,2);
  h.setResponse({...ready,revision:5,preview:{...ready.preview,formation:'v'}});await h.controller.poll();
  assert.equal(h.e.commitSelection.disabled,false);
});
test('ending selection preserves library; explicit load clears safety consent',async()=>{
  const h=panel();await h.e.enterSelection.fire('click');h.setItems([libraryItem()]);
  h.setResponse({id:ref.id,status:'cancelled',revision:4});await h.e.cancelSelection.fire('click');
  assert.equal(h.applied.length,0);assert.equal(h.action('load').disabled,false);
  await h.action('load').fire('click');assert.equal(h.applied.length,1);
  assert.deepEqual(h.applied[0].selection_ref,ref);assert.equal(h.applied[0].safety_confirmed,false);
  assert.equal(h.mutations().length,2);
});
test('trial posts current revision, prevents duplicates and does not submit a formal sample',async()=>{
  const h=panel();await h.e.enterSelection.fire('click');
  assert.equal(h.e.previewSelection.disabled,true);
  await h.e.previewSelection.fire('click');assert.equal(h.mutations().length,1);
  const ready={id:ref.id,status:'ready',revision:4};
  h.setResponse(ready);await h.controller.poll();assert.equal(h.e.previewSelection.disabled,false);
  h.setResponse({...ready,route_preview:{status:'planning',message:'正在检查静态路线'}});
  await h.e.previewSelection.fire('click');
  assert.deepEqual(h.mutations()[1],{path:`/api/selection-sessions/${ref.id}/preview`,body:{revision:4}});
  assert.equal(h.e.previewSelection.disabled,true);assert.equal(h.e.selectionRoutePreview.dataset.status,'planning');
  await h.e.previewSelection.fire('click');assert.equal(h.mutations().length,2);
  h.setResponse({...ready,route_preview:{status:'ready',preview_mode:'lightweight_static_preflight',route_length_m:12.34,startup_status:'pass',route_status:'pass',static_geometry_verified:true,flight_verified:false,video_verified:false}});
  await h.controller.poll();
  assert.match(h.e.selectionRoutePreview.textContent,/计划中心线 12.3 m/);
  assert.match(h.e.selectionRoutePreview.textContent,/实飞与视频未验证/);assert.equal(h.applied.length,0);
  assert.equal(h.e.previewSelection.disabled,false);
});
test('changed selections hide stale route metrics and preview errors are shown explicitly',async()=>{
  const h=panel();await h.e.enterSelection.fire('click');
  h.setResponse({id:ref.id,status:'selecting',revision:5,route_preview:{status:'stale',route_length_m:12.34,turn_count:2}});
  await h.controller.poll();
  assert.equal(h.e.previewSelection.disabled,true);assert.equal(h.e.selectionRoutePreview.dataset.status,'stale');
  assert.match(h.e.selectionRoutePreview.textContent,/旧结果无效/);assert.doesNotMatch(h.e.selectionRoutePreview.textContent,/12.3/);
  h.setResponse({id:ref.id,status:'ready',revision:5,route_preview:{status:'error',message:'通道净空不足'}});
  await h.controller.poll();
  assert.equal(h.e.previewSelection.disabled,false);assert.match(h.e.selectionRoutePreview.textContent,/预检未通过：通道净空不足/);
});
test('a static route with predicted FPV loss shows the affected vehicle',async()=>{
  const h=panel();await h.e.enterSelection.fire('click');
  h.setResponse({id:ref.id,status:'ready',revision:4,route_preview:{status:'ready',
    preview_mode:'lightweight_static_preflight',startup_status:'pass',route_status:'pass',
    static_geometry_verified:true,flight_verified:false,video_verified:false,
    terminal_fpv:{status:'risk',warning:'预计 Drone2 终点锚点出画。'}}});
  await h.controller.poll();
  assert.equal(h.e.selectionRoutePreview.dataset.status,'warning');
  assert.match(h.e.selectionRoutePreview.textContent,/Drone2.*出画/);
  assert.match(h.e.selectionRoutePreview.textContent,/静态路线通过/);
  assert.equal(h.e.commitSelection.disabled,false);
});
test('viewers and foreign jobs cannot request a route preview',async()=>{
  const h=panel();await h.e.enterSelection.fire('click');
  h.setResponse({id:ref.id,status:'ready',revision:4});await h.controller.poll();
  h.controller.health({any_busy:true,busy_owner:'collection'});assert.equal(h.e.previewSelection.disabled,true);
  await h.e.previewSelection.fire('click');assert.equal(h.mutations().length,1);
  const viewer=panel('viewer');await viewer.e.previewSelection.fire('click');
  assert.equal(viewer.e.previewSelection.disabled,true);assert.equal(viewer.mutations().length,0);
});
test('old static ready remains retryable and cannot display success metrics',async()=>{
  const h=panel();await h.e.enterSelection.fire('click');
  h.setResponse({id:ref.id,status:'ready',revision:4,route_preview:{status:'ready',static_geometry_verified:true,
    message:'旧静态路线',route_length_m:12.34,turn_count:2}});
  await h.controller.poll();
  assert.equal(h.e.selectionRoutePreview.dataset.status,'unverified');
  assert.match(h.e.selectionRoutePreview.textContent,/静态路线未验证/);
  assert.match(h.e.selectionRoutePreview.textContent,/不代表不可达/);
  assert.doesNotMatch(h.e.selectionRoutePreview.textContent,/12.3|轨迹已生成/);
  assert.equal(h.e.previewSelection.disabled,false);
  assert.equal(h.e.commitSelection.disabled,false);
  assert.equal(h.applied.length,0);
});
test('library groups shared spawn and target while retaining distinct formation variants',async()=>{
  const h=panel();await new Promise(setImmediate);
  h.setItems([libraryItem(),libraryItem({id:'SEL_1111111111111111',selection_ref:{...ref,id:'SEL_1111111111111111'},formation:'v'}),
    libraryItem({id:'SEL_2222222222222222',selection_ref:{...ref,id:'SEL_2222222222222222'},target_group_id:'target_b',landmark_name:'蓝色墙面'})]);
  await h.controller.reloadLibrary();
  const nodes=walk(h.e.selectionLibrary);
  assert.equal(nodes.filter(n=>n.className==='selection-spawn-group').length,1);
  assert.equal(nodes.filter(n=>n.className==='selection-target-group').length,2);
  assert.equal(nodes.filter(n=>n['aria-label']==='红色墙面区域的编队配置')[0].children.length,2);
  assert.equal(h.applied.length,0);
});
test('lower formation picker survives health polls, busy state changes and unchanged reloads',async()=>{
  const h=panel();await new Promise(setImmediate);
  const items=[libraryItem(),libraryItem({target_group_id:'lower',landmark_name:'Lower'}),
    libraryItem({target_group_id:'lower',landmark_name:'Lower',selection_ref:{...ref,revision:5},formation:'v'})];
  h.setItems(items);await h.controller.reloadLibrary();
  const lower=()=>walk(h.e.selectionLibrary).find(n=>n['aria-label']==='Lower的编队配置');
  const picker=lower(),button=walk(h.e.selectionLibrary).find(n=>n.dataset?.targetGroup==='lower'&&n.dataset.selectionAction==='load');
  h.controller.health({any_busy:false});assert.ok(lower()===picker,'poll detached the open picker');
  picker.value=picker.children[1].value;await picker.fire('change');
  h.controller.health({any_busy:true,busy_owner:'collection'});assert.equal(button.disabled,true);
  await h.controller.reloadLibrary();assert.ok(lower()===picker);assert.equal(lower().value,picker.children[1].value);
  h.controller.health({any_busy:false});assert.equal(button.disabled,false);
  assert.equal(h.applied.length,0);assert.equal(h.mutations().length,0);
  await button.fire('click');assert.ok(h.calls.some(c=>c.path.includes(`/${ref.id}?revision=5&`)));
  h.setItems(items.slice(0,2));await h.controller.reloadLibrary();assert.equal(lower().children.length,1);
  assert.equal(lower().value,lower().children[0].value);
});
test('reuse requests preserve immutable source and explicitly choose spawn or full pair',async()=>{
  for(const [action,reuse] of [['reuse-spawn','spawn'],['reuse-all','all']]){
    const h=panel();await new Promise(setImmediate);h.setItems([libraryItem()]);await h.controller.reloadLibrary();
    await h.action(action).fire('click');
    assert.deepEqual(h.mutations(),[{path:'/api/selection-sessions',body:{scene_id:'citysample',source_selection_ref:ref,reuse}}]);
    assert.equal(h.applied.length,0);
  }
});
test('polling recovers completed records without implicitly loading the capture draft',async()=>{
  const h=panel();await h.e.enterSelection.fire('click');
  h.setItems([libraryItem()]);h.setResponse({id:ref.id,status:'selected',revision:4,request:canonical(),selection_ref:ref});
  await h.controller.poll();assert.equal(h.applied.length,0);assert.equal(h.e.cancelSelection.disabled,true);
  assert.ok(h.action('load'));assert.ok(h.calls.some(c=>c.path==='/api/selections'));
});
test('polling a native UE save refreshes library and disables a duplicate save without loading draft',async()=>{
  const h=panel();await h.e.enterSelection.fire('click');
  const ready={id:ref.id,status:'ready',revision:4};h.setResponse(ready);await h.controller.poll();
  h.setItems([libraryItem()]);h.setResponse({...ready,saved_configurations:{'4':ref},last_saved_selection_ref:ref});
  await h.controller.poll();
  assert.match(h.e.selectionLibraryStatus.textContent,/已保存 1 个/);assert.equal(h.e.commitSelection.disabled,true);
  await h.e.commitSelection.fire('click');assert.equal(h.mutations().length,1);assert.equal(h.applied.length,0);
  assert.equal(h.e.cancelSelection.disabled,false);
});
test('foreign jobs and viewers cannot open, save or reuse configurations',async()=>{
  const h=panel();h.controller.health({any_busy:true,busy_owner:'collection'});await h.e.enterSelection.fire('click');
  assert.equal(h.mutations().length,0);assert.equal(h.e.enterSelection.disabled,true);
  h.controller.health({any_busy:false});await h.e.enterSelection.fire('click');
  h.setResponse({id:ref.id,status:'ready',revision:4});await h.controller.poll();
  h.setResponse({session:{id:ref.id,status:'error',revision:4,message:'地标测量无效'}});await h.e.commitSelection.fire('click');
  assert.equal(h.applied.length,0);
  const viewer=panel('viewer');assert.equal(viewer.e.enterSelection.disabled,true);
  await viewer.e.enterSelection.fire('click');assert.equal(viewer.mutations().length,0);
});
test('server-hydrated dynamic spawn preserves selected geometry, reference, text and draft',async()=>{
  const h=form(),input=canonical();input.instruction='三角编队，飞到红色墙面区域前方，停止。';
  await h.ctx.applyStored(input);
  assert.equal(h.calls[0],`/api/selections/${ref.id}?revision=4&sha256=${ref.sha256}`);
  assert.equal(h.e.spawnPreset.value,input.spawn_preset_id);assert.equal(h.e.safety.checked,false);
  for(const id of ['scene','droneCount','spawnPreset','initialMode','initialFormation','spawnZ','spawnHeading'])assert.equal(h.e[id].disabled,true,id);
  assert.equal(h.ctx.payload().collection_type,'type2');assert.match(h.e.draftWorkflow.textContent,/type2/);
  assert.deepEqual(clone(h.ctx.draft().selection_ref),ref);assert.deepEqual(clone(h.ctx.payload().selection_ref),ref);
  assert.deepEqual(clone(h.ctx.positions()),input.spawn_positions_ned_m);assert.equal(h.e.instruction.value,input.instruction);
  h.e.spawnZ.value=8;assert.throws(()=>h.ctx.payload(),/几何参数已变化/);
});
test('saved high-quality selection imports reset quality without changing bound geometry or reference',async()=>{
  const h=form(),input=canonical();
  input.capture={...input.capture,fpv_native_resolution:'1920×1080',third_person_native_resolution:'3840×2160'};
  const original=clone(input);await h.ctx.applyStored(input);
  assert.equal(h.e.thirdPersonProfile.value,'1280×720');assert.equal(h.e.safety.checked,false);
  const request=clone(h.ctx.payload());
  for(const field of ['instruction','drone_count','selection_ref','spawn_preset_id','spawn_positions_ned_m','initial_state'])assert.deepEqual(request[field],input[field]);
  assert.equal(request.capture.fpv_native_resolution,'1280×720');assert.equal(request.capture.third_person_native_resolution,'1280×720');
  assert.deepEqual(input,original);
});
test('legacy selected draft adopts server English label without changing geometry or custom actions',async()=>{
  const h=form(),input={...canonical(),instruction:'三角编队，飞到红色墙面区域前方，停止。'},english='Fly in a triangular formation to the position in front of the selected surface region, then stop.';
  h.ctx.api=async()=>({request:{...canonical(),instruction:english},selection_ref:clone(ref),original_instruction:input.instruction});
  await h.ctx.applyStored(input);
  assert.equal(h.e.instruction.value,english);
  assert.equal(h.ctx.payload().instruction,english);
  assert.deepEqual(clone(h.ctx.positions()),input.spawn_positions_ned_m);
  assert.deepEqual(clone(h.ctx.payload().selection_ref),ref);
  const custom={...input,instruction:input.instruction+' Return to spawn.'};
  await h.ctx.applyStored(custom);
  assert.equal(h.e.instruction.value,custom.instruction); // Parser must reject, not silently erase it.
});
test('saved Chinese canonical label is English in form, draft and payload without changing reference',async()=>{
  for(const [formation,zh,en] of [['triangle','三角','triangular'],['v','V形','V-shaped'],['circle','圆形','circular']]){
    const h=form(),input=canonical();input.initial_state.formation=formation;
    const slots=formation==='v'?[[2,0],[-1,-3],[-1,3]]:formation==='circle'
      ?[0,1,2].map(i=>[3*Math.cos(2*Math.PI*i/3),3*Math.sin(2*Math.PI*i/3)]):[[-1,-2],[2,0],[-1,2]];
    input.spawn_positions_ned_m=slots.map(([x,y],i)=>({vehicle_name:`Drone${i+1}`,x:-42+x,y:17+y,z:1}));
    input.instruction=`${zh}编队，飞到红色墙面区域前方，停止。`;
    const before=clone(input);
    h.ctx.api=async()=>({request:clone(input),selection_ref:clone(ref)});
    await h.ctx.applyStored(input);
    const expected=`Fly in a ${en} formation to the position in front of the selected surface region, then stop.`;
    assert.equal(h.e.instruction.value,expected);assert.equal(h.ctx.draft().instruction,expected);
    assert.equal(h.ctx.payload().instruction,expected);assert.deepEqual(clone(h.ctx.payload().selection_ref),ref);
    assert.deepEqual(input,before);assert.deepEqual(clone(h.ctx.positions()),input.spawn_positions_ned_m);
    const custom={...input,instruction:input.instruction+'返回出生点。'};
    await h.ctx.applyStored(custom);assert.equal(h.e.instruction.value,custom.instruction);
  }
});
test('English default is the selected surface instruction, bound selection is required',()=>{
  const h=form(),expected=canonical().instruction;
  assert.equal(vm.runInContext("templates.F('airborne_formation','triangle')",h.ctx),expected);
  h.e.instruction.value=expected;
  assert.throws(()=>h.ctx.payload(),/先从选点库载入配置/);
  const html=fs.readFileSync(path.join(root,'frontend/index.html'),'utf8');
  assert.match(html,/<textarea[^>]*lang="en"[^>]*translate="no"[^>]*>Fly in a triangular formation to the position in front of the selected surface region, then stop\.<\/textarea>/);
  const request={...canonical(),selection_ref:undefined,instruction:'保持三角编队，飞到广场圆形树池前方，停止。'};
  assert.equal(h.ctx.restoredInstruction(request),expected.replace('selected surface region','circular tree planter in the plaza'));
  request.instruction+='返回出生点。';assert.equal(h.ctx.restoredInstruction(request),request.instruction);
});
test('selection library previews English and updates it with the selected formation',async()=>{
  const h=panel();await new Promise(setImmediate);
  h.setItems([libraryItem({instruction:'三角编队，飞到红色墙面区域前方，停止。'}),
    libraryItem({id:'SEL_1111111111111111',selection_ref:{...ref,id:'SEL_1111111111111111'},
      formation:'v',instruction:'V形编队，飞到红色墙面区域前方，停止。'})]);
  await h.controller.reloadLibrary();
  const nodes=walk(h.e.selectionLibrary),instruction=nodes.find(n=>n.className==='selection-instruction');
  assert.equal(instruction.textContent,canonical().instruction);assert.equal(instruction.translate,'no');
  const select=nodes.find(n=>n['aria-label']==='红色墙面区域的编队配置');
  select.value=select.children[1].value;await select.fire('change');
  assert.equal(instruction.textContent,canonical().instruction.replace('triangular','V-shaped'));
  assert.equal(h.applied.length,0);
});
test('custom English landmark names keep spaces and remain literal in library labels and instructions',async()=>{
  const h=panel();await new Promise(setImmediate);
  const name='Blue Mailbox Surface',instruction=canonical().instruction.replace('selected surface region',name);
  h.setItems([libraryItem({landmark_name:name,instruction})]);await h.controller.reloadLibrary();
  const nodes=walk(h.e.selectionLibrary),label=nodes.find(n=>n.textContent===name);
  assert.ok(label);assert.equal(label.translate,'no');
  assert.equal(nodes.find(n=>n.className==='selection-instruction').textContent,instruction);
  assert.equal(h.applied.length,0);
});
test('unknown, stale, forged and unbound dynamic configurations cannot restore from browser data',async()=>{
  for(const mutate of [x=>x.selection_ref.sha256='b'.repeat(64),x=>x.initial_state.heading_degrees=90,x=>x.spawn_positions_ned_m[0].x+=.2]){
    const h=form(),input=canonical();mutate(input);await assert.rejects(h.ctx.applyStored(input),/不一致/);assert.equal(h.state.selectedRequest,undefined);
  }
  const h=form(),input=canonical();await assert.rejects(h.ctx.applyStored({...input,selection_ref:{...ref,id:'../foreign'}}),/引用无效/);
  await h.ctx.applyStored(input);delete input.selection_ref;assert.throws(()=>h.ctx.apply(input),/不匹配/);
  h.ctx.clearSelectedConfiguration();assert.equal(h.state.selectedRequest,null);assert.equal(h.e.spawnPreset.value,'spawn2');assert.equal(h.e.droneCount.disabled,false);
});

test('one scene choice gates both picker modes; choosing a candidate never dispatches City Sample',async()=>{
  const h=panel(), health={any_busy:false,site_auto_schema:'swarmflow-site-v1'};
  h.controller.health(health);
  assert.equal(h.controller.canStartSite(),true);
  h.e.selectionScene.value='rural_australia';await h.e.selectionScene.fire('change');
  assert.equal(h.e.enterSelection.disabled,true);assert.equal(h.controller.canStartSite(),false);
  assert.match(h.e.pickerSceneHint.textContent,/尚未接入/);
  assert.match(h.e.manualPickerScene.textContent,/Rural Australia/);
  assert.equal(h.e.manualPickerScene.textContent,h.e.sitePickerScene.textContent);
  await h.e.enterSelection.fire('click');await h.controller.startSite({mode:'site_auto',scene_id:'citysample'});
  assert.deepEqual(h.mutations(),[]);
  h.e.selectionScene.value='citysample';await h.e.selectionScene.fire('change');
  await h.controller.startSite({mode:'site_auto',size_regime:'standard',limit:null});
  assert.deepEqual(h.mutations(),[{path:'/api/selection-sessions',body:{mode:'site_auto',scene_id:'citysample',size_regime:'standard',limit:null}}]);
  assert.equal(h.e.selectionScene.disabled,true);
});
test('missing local project or stale backend blocks a new picker even for a registered map',async()=>{
  const h=panel();
  h.state.scenes[0].available=false;await h.e.selectionScene.fire('change');
  assert.match(h.e.pickerSceneHint.textContent,/工程/);
  await h.e.enterSelection.fire('click');
  h.state.scenes[0].available=true;h.controller.health({any_busy:false,selection_backend_restart_required:true});
  await h.e.enterSelection.fire('click');assert.equal(h.e.enterSelection.disabled,true);
  assert.deepEqual(h.mutations(),[]);
});

test('the page exposes one shared scene selector with City Sample ready and all seven research candidates staged',()=>{
  const html=fs.readFileSync(path.join(root,'frontend/index.html'),'utf8');
  assert.equal(html.match(/id="selectionScene"/g)?.length,1);
  const select=html.match(/<select id="selectionScene"[^>]*>([\s\S]*?)<\/select>/)[1];
  const options=[...select.matchAll(/<option value="([^"]+)"([^>]*)>/g)];
  assert.deepEqual(options.filter(m=>m[2].includes('data-picker="ready"')).map(m=>m[1]),['citysample']);
  assert.deepEqual(options.slice(1).map(m=>m[1]),['rural_australia','dry_bulk_port','mist_harbor','agrarsense','green_valley_farm','modern_warehouse','dark_ruins']);
  assert.equal((html.match(/href="#pickerEnvironment"/g)||[]).length,2);
});

test('site and manual launch controls recover after disconnect; running FIFO only blocks site mode',async()=>{
  const h=panel(),health={any_busy:false,site_auto_schema:'swarmflow-site-v1'};
  h.controller.health(health);assert.equal(h.controller.canStartSite(),true);
  h.state.connected=false;h.controller.disconnected();
  assert.equal(h.e.enterSelection.disabled,true);assert.equal(h.controller.canStartSite(),false);
  h.state.connected=true;h.controller.health({...health,selection_queue:{running:true,items:[]}});
  assert.equal(h.e.enterSelection.disabled,false);assert.equal(h.controller.canStartSite(),false);
  await h.controller.startSite({mode:'site_auto'});assert.deepEqual(h.mutations(),[]);
  h.controller.health(health);assert.equal(h.controller.canStartSite(),true);
});
test('a failed first scene-list fetch can retry on a healthy poll, then reuse the successful result',async()=>{
  let calls=0;const option={value:'citysample'},state={scenes:[]};
  const ctx=vm.createContext({state,$:()=>({options:[option]}),api:async()=>{if(++calls===1)throw Error('offline');return [{id:'citysample',available:true}];}});
  vm.runInContext(app.slice(app.indexOf('let sceneListLoaded='),app.indexOf('let refreshPending=')),ctx);
  await assert.rejects(ctx.loadSceneList(),/offline/);await ctx.loadSceneList();await ctx.loadSceneList();
  assert.equal(option.disabled,false);assert.equal(state.scenes[0].id,'citysample');assert.equal(calls,2);
});
