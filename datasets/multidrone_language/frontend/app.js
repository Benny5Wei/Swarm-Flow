import {readCaptureQuality,qualityFromCapture} from '/capture-quality.js';
import {uiText,raw,help} from '/shared/core.js';
import {initCollectionTools} from '/collection-tools.js';
import {sessionReady} from '/shared/session.js';
import {initSceneSelection,selectedInstruction} from '/selection.js';
// No offline mode or browser-only pseudo samples: server disk state is authoritative.
const $ = id => document.getElementById(id);
const state = {scenes: [], entries: null, active: null, busy: false, anyBusy: false, connected: false, plan: null, planKey: '', cards: {}, currentFeedKey: '', objectUrls: new Map(), etags: new Map(), reviewKey: ''};
const labels = {starting:'正在加载场景', collecting:'正在采集', encoding:'视频封装与质检', pending_review:'待人工复核', saved:'已保存'};
const activeStatuses = new Set(['starting','collecting','encoding','stopping']);

function text(tag, value, cls='') { const e = document.createElement(tag); e.textContent = value; e.className = cls; return e; }
function toast(message, error=false) {const e = text('div', message, `toast ${error?'error':'success'}`); $('toastRegion').append(e); setTimeout(()=>e.remove(),6500);}
async function api(path, options={}) {
  const response = await fetch(path,{...options,headers:{'Content-Type':'application/json',...(options.headers||{})},signal:AbortSignal.timeout(20000)});
  const data = await response.json();
  if(response.status===401){location.assign('/login/?next=%2F');throw new Error('登录已失效');}
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}
const post = (path, body={}) => api(path,{method:'POST',body:JSON.stringify(body)});
// City Sample locations: system/intersection_spawn_20261105/README.md.
// Spawn 1 uses the original registered row profiles, including the six-drone Y shift
// in config/environments/citysample_landmark_hub_v1.json; no invented 7–10-drone profile.
const spawnPresets = {
  citysample: [
    {id:'spawn1',name:'出生点1',origin:[-118,-6,4.5],maxDrones:6,registeredRow:true},
    {id:'spawn2',name:'出生点2',origin:[-76,28.5,4.5],maxDrones:10,default:true},
    {id:'junction_tree_low_air_triangle_20261111',name:'出生点2（树池低空三角）',origin:[-77,28.5,3],minDrones:3,maxDrones:3,
      airborneDefaults:{formation:'triangle',z:3,heading:84.0203177112709}},
    // Registered tree-specific slots; same spawn2 centroid, normal live gates still required.
    {id:'junction_same_center_tree_d3_grid_20261106',name:'出生点2（树池三机错位）',minDrones:3,maxDrones:3,
      fixedPositions:[[-80,26.5,4.5],[-78,30.5,4.5],[-70,28.5,4.5]]},
    {id:'spawn3',name:'出生点3',origin:[170,205,4.5],minDrones:3,maxDrones:3}
  ],
  soulcity: [{id:'spawn1',name:'出生点1',origin:[0,0,-.3],maxDrones:10,default:true}]
};
function presetsForScene(sceneId) {
  const presets=spawnPresets[sceneId] || [];
  const selected=state.selectedRequest;
  return selected?.scene_id===sceneId ? [...presets,{id:selected.spawn_preset_id,name:'UE 手动选点',
    minDrones:selected.drone_count,maxDrones:selected.drone_count,
    fixedPositions:selected.spawn_positions_ned_m.map(p=>[p.x,p.y,p.z])}] : presets;
}
function selectionReference() {
  return state.selectedRequest && $('scene').value===state.selectedRequest.scene_id &&
    $('spawnPreset').value===state.selectedRequest.spawn_preset_id ? {...state.selectedRequest.selection_ref} : null;
}
function sameSelectionReference(a,b) {return a&&b&&a.id===b.id&&a.revision===b.revision&&a.sha256===b.sha256;}
function selectedGeometryMatches(request,selected) {
  const a=request.initial_state,b=selected.initial_state;
  return request.scene_id===selected.scene_id && request.drone_count===selected.drone_count &&
    a?.mode===b?.mode && a?.formation===b?.formation && a?.heading_degrees===b?.heading_degrees &&
    Array.isArray(a?.center_world_ned_m) && a.center_world_ned_m.length===3 &&
    a.center_world_ned_m.every((v,i)=>Number.isFinite(v)&&Math.abs(v-b.center_world_ned_m[i])<=1e-6);
}
function syncSelectedControls() {
  const selected=!!selectionReference();
  $('draftWorkflow').textContent=uiText(selected?'type2 · 已载入选点配置':'预设配置 · 未绑定研究任务');
  for(const id of ['scene','droneCount','spawnPreset','initialMode','initialFormation','spawnZ','spawnHeading']) {
    const node=$(id);
    if(node)node.disabled=selected || ['initialFormation','spawnZ','spawnHeading'].includes(id)&&$('initialMode').value!=='airborne_formation';
  }
  const notice=$('selectedGeometryNotice');if(notice)notice.hidden=!selected;
}
async function hydrateSelection(request) {
  if(!request?.selection_ref)return request;
  const ref=request.selection_ref;
  if(typeof ref.id!=='string'||!/^SEL_[0-9a-f]{16}$/.test(ref.id)||!Number.isInteger(ref.revision)||
    ref.revision<1||typeof ref.sha256!=='string'||! /^[0-9a-f]{64}$/.test(ref.sha256))throw new Error('选点配置引用无效');
  const data=await api(`/api/selections/${encodeURIComponent(ref.id)}?revision=${ref.revision}&sha256=${ref.sha256}`);
  const canonical=data.request;
  if(!canonical||!sameSelectionReference(ref,data.selection_ref)||
    !selectedGeometryMatches(request,canonical)||!Array.isArray(canonical.spawn_positions_ned_m)||
    canonical.spawn_positions_ned_m.length!==canonical.drone_count||!Array.isArray(request.spawn_positions_ned_m)||
    request.spawn_positions_ned_m.length!==canonical.drone_count||
    request.spawn_positions_ned_m.some((p,i)=>p?.vehicle_name!==canonical.spawn_positions_ned_m[i].vehicle_name||
      ['x','y','z'].some(k=>!Number.isFinite(p?.[k])||Math.abs(p[k]-canonical.spawn_positions_ned_m[i][k])>1e-6)))throw new Error('已选配置与服务器记录不一致，请重新载入');
  state.selectedRequest=JSON.parse(JSON.stringify({...canonical,selection_ref:data.selection_ref,
    spawn_preset_id:canonical.spawn_preset_id||`manual_${ref.id}`}));
  // Migrate only the exact server-bound saved label. Custom instructions,
  // including extra actions, remain intact for the compiler to accept/reject.
  const instruction=request.instruction===data.original_instruction||request.instruction===canonical.instruction
    ?selectedInstruction(canonical.instruction,canonical.initial_state.formation):request.instruction;
  return {...request,instruction,
    selection_ref:{...ref},spawn_preset_id:state.selectedRequest.spawn_preset_id};
}
function clearSelectedConfiguration() {
  state.selectedRequest=null;renderSpawnPresets();renderInitialMode();syncSelectedControls();renderPositions(true);
  globalThis.consoleTools?.persist();
}
function applySpawnDefaults() {
  const preset=presetsForScene($('scene').value).find(p=>p.id===$('spawnPreset').value);
  if($('initialMode').value==='airborne_formation' && preset?.airborneDefaults) {
    $('initialFormation').value=preset.airborneDefaults.formation;
    $('spawnZ').value=preset.airborneDefaults.z;
    $('spawnHeading').value=preset.airborneDefaults.heading;
  }
}
function presetPositions(sceneId,presetId,count) {
  const preset=presetsForScene(sceneId).find(p=>p.id===presetId);
  if(!preset) throw new Error('请选择当前场景的出生点');
  if(!Number.isInteger(count)||count<1||count>10) throw new Error('数量必须为 1–10 的整数');
  if(preset.minDrones===preset.maxDrones && count!==preset.minDrones) throw new Error(`${preset.name}目前仅登记${preset.minDrones}架无人机；请选择${preset.minDrones}架。`);
  if(count>preset.maxDrones) throw new Error(`${preset.name}仅登记1–${preset.maxDrones}架无人机；请减少数量或选择其他出生点。`);
  if(preset.fixedPositions) return preset.fixedPositions.map(([x,y,z],i)=>({vehicle_name:`Drone${i+1}`,x,y,z}));
  const [x,y,z]=preset.origin;
  return Array.from({length:count},(_,i)=>({vehicle_name:`Drone${i+1}`,x,
    y:preset.registeredRow?(count===6?-9:y)+i*3:y+(i-(count-1)/2)*3,z}));
}
function renderSpawnPresets(selectedId) {
  const options=presetsForScene($('scene').value);
  const selected=selectedId || options.find(p=>p.default)?.id || options[0]?.id;
  $('spawnPreset').replaceChildren();
  for(const preset of options) {
    const option=text('option',preset.name);option.value=preset.id;$('spawnPreset').append(option);
  }
  $('spawnPreset').value=selected || '';
}
function airbornePositions(sceneId,presetId,count,initial) {
  const base=presetPositions(sceneId,presetId,count);
  if(count<3) throw new Error('空中编队采集要求 3–10 架无人机');
  const center=initial.center_world_ned_m;
  const anchor=[0,1].map(k=>base.reduce((sum,p)=>sum+p[k===0?'x':'y'],0)/count);
  if(!Array.isArray(center)||center.length!==3||!center.every(Number.isFinite)||
    anchor.some((v,k)=>Math.abs(v-center[k])>1e-6)) throw new Error('空中质心水平坐标不匹配所选出生区域');
  const yaw=initial.heading_degrees;
  if(!Number.isFinite(yaw)||yaw < -180||yaw > 180) throw new Error('编队朝向须为 −180 到 180 度');
  const form=initial.formation==='lateral_line'?'line':initial.formation;
  let slots;
  if(form==='triangle') {
    if(count!==3) throw new Error('三角模板目前仅支持 3 架');
    slots=[[-1,-2],[2,0],[-1,2]];
  } else if(form==='circle') {
    const radius=Math.max(3,3/(2*Math.sin(Math.PI/count)));
    slots=Array.from({length:count},(_,i)=>[radius*Math.cos(2*Math.PI*i/count),radius*Math.sin(2*Math.PI*i/count)]);
  } else if(form==='line'||form==='column') {
    slots=Array.from({length:count},(_,i)=>form==='line'?[0,(i-(count-1)/2)*3]:[(i-(count-1)/2)*3,0]);
  } else if(form==='v') {
    slots=count%2?[[0,0]]:[];
    for(let row=1;row<=Math.floor(count/2);row++) {
      const depth=count%2?3*row:3*(row-1);slots.push([-depth,-3*row],[-depth,3*row]);
    }
    const mean=[0,1].map(k=>slots.reduce((sum,p)=>sum+p[k],0)/count);
    slots=slots.map(p=>p.map((v,k)=>v-mean[k]));
  } else throw new Error('未知初始队形');
  const co=Math.cos(yaw*Math.PI/180),si=Math.sin(yaw*Math.PI/180);
  return slots.map(([x,y],i)=>({vehicle_name:`Drone${i+1}`,x:center[0]+co*x-si*y,y:center[1]+si*x+co*y,z:center[2]}));
}
function initialState() {
  if(selectionReference()) {
    const expected=state.selectedRequest;
    if($('droneCount').valueAsNumber!==expected.drone_count||$('initialMode').value!==expected.initial_state.mode||
      $('initialFormation').value!==expected.initial_state.formation||$('spawnZ').valueAsNumber!==expected.initial_state.center_world_ned_m[2]||
      $('spawnHeading').valueAsNumber!==expected.initial_state.heading_degrees)throw new Error('已选配置的几何参数已变化，请重新进入 UE 选点');
    return JSON.parse(JSON.stringify(expected.initial_state));
  }
  if($('initialMode').value==='ground_legacy') return {mode:'ground_legacy'};
  const base=presetPositions($('scene').value,$('spawnPreset').value,$('droneCount').valueAsNumber);
  return {mode:'airborne_formation',formation:$('initialFormation').value,
    center_world_ned_m:[base.reduce((s,p)=>s+p.x,0)/base.length,base.reduce((s,p)=>s+p.y,0)/base.length,$('spawnZ').valueAsNumber],
    heading_degrees:$('spawnHeading').valueAsNumber};
}
function renderInitialMode() {
  const airborne=$('initialMode').value==='airborne_formation';
  $('airborneFields').hidden=!airborne;
  $('droneCount').min=airborne?'3':'1';
  for(const id of ['initialFormation','spawnZ','spawnHeading'])$(id).disabled=!airborne;
  syncSelectedControls();
}
function matchingSpawnPreset(request) {
  if(request.selection_ref && (!state.selectedRequest||
    !sameSelectionReference(request.selection_ref,state.selectedRequest.selection_ref)||
    !selectedGeometryMatches(request,state.selectedRequest)))throw new Error('请先从服务器载入已选配置');
  const candidates=presetsForScene(request.scene_id);
  for(const preset of candidates) {
    if(preset.id===state.selectedRequest?.spawn_preset_id && !request.selection_ref)continue;
    if(request.spawn_preset_id && request.spawn_preset_id!==preset.id) continue;
    if(request.drone_count<(preset.minDrones||1)||request.drone_count>preset.maxDrones) continue;
    let expected;
    try {expected=request.initial_state?.mode==='airborne_formation'
      ?airbornePositions(request.scene_id,preset.id,request.drone_count,request.initial_state)
      :presetPositions(request.scene_id,preset.id,request.drone_count);} catch {continue;}
    if(Array.isArray(request.spawn_positions_ned_m) && expected.length===request.spawn_positions_ned_m.length &&
      expected.every((p,i)=>{const actual=request.spawn_positions_ned_m[i];return actual?.vehicle_name===p.vehicle_name &&
        ['x','y','z'].every(k=>Number.isFinite(actual[k])&&Math.abs(actual[k]-p[k])<=1e-6);})) return preset.id;
  }
  throw new Error('配置中的出生位置不匹配已登记出生点；未载入，请选择已登记出生点。');
}
function positions() {const initial=initialState();return initial.mode==='airborne_formation'
  ?airbornePositions($('scene').value,$('spawnPreset').value,$('droneCount').valueAsNumber,initial)
  :presetPositions($('scene').value,$('spawnPreset').value,$('droneCount').valueAsNumber);}
function renderPositions(reset=false) {
  invalidatePlan();
  $('spawnRows').replaceChildren();
  let points;
  try {points=positions();} catch(error) {
    $('spawnError').textContent=error.message;
    $('spawnPreset').setCustomValidity(error.message);
    return;
  }
  $('spawnError').textContent='';$('spawnPreset').setCustomValidity('');
  for(const p of points) {
    const row=text('div','','spawn-row');row.append(text('span',p.vehicle_name));
    for(const k of ['x','y','z']) row.append(text('span',String(p[k]),'spawn-coordinate'));
    $('spawnRows').append(row);
  }
  if(!state.active) renderFeeds(points.length,'');
}
function payload() {
  if(!$('missionForm').reportValidity()) throw new Error('请补齐参数并确认安全条件');
  const n=$('droneCount').valueAsNumber,p=positions();
  if(p.length!==n || p.some(row=>['x','y','z'].some(k=>!Number.isFinite(row[k])))) throw new Error('请选择当前场景的出生点');
  const selection_ref=selectionReference();
  if(!selection_ref&&/\bselected surface region\b/i.test($('instruction').value))
    throw new Error('请先从选点库载入配置；selected surface region 不能在未绑定选点时执行');
  return {...(selection_ref?{collection_type:'type2'}:{}),scene_id:$('scene').value,instruction_class:document.querySelector('input[name=category]:checked').value,instruction:$('instruction').value.trim(),drone_count:n,spawn_preset_id:$('spawnPreset').value,initial_state:initialState(),spawn_positions_ned_m:p,...(selection_ref?{selection_ref}:{}),safety_confirmed:$('safety').checked,capture:{...readCaptureQuality($('thirdPersonProfile')),rgb_hz:5,sampling_policy:'simulation_grid_5hz_v1',retain_raw_frames:false,review_required:true,obstacle_avoidance_enabled:$('obstacleAvoidance').checked}};
}
function invalidatePlan(event) {state.plan=null;state.planKey='';if(event?.target?.id!=='safety')$('safety').checked=false;$('planPreview').textContent='待解析计划';globalThis.consoleTools?.invalidate();}
let previewPending = false;
async function preview() {
  if(previewPending) throw new Error('正在解析计划，请稍候。');
  previewPending = true;
  $('planButton').disabled = true;
  try {
    const raw=payload();const key=JSON.stringify(raw);
    if(state.planKey===key&&state.plan) return raw;
    $('planPreview').textContent='正在解析执行计划…';
    const plan=await post('/api/plan',raw);
    if(JSON.stringify(payload())!==key) throw new Error('解析期间参数已变化，请重新预览。');
    state.plan=plan;state.planKey=key;
    const list=document.createElement('ol');
    if(plan.initialization?.mode==='airborne_formation') list.append(text('li','初态：空中编队已就位；通过验证后开始记录'));
    for(const phase of plan.phases) list.append(text('li',phase.name));
    $('planPreview').replaceChildren(list);
    for(const message of plan.warnings) $('planPreview').append(text('p',message,'field-hint'));
    // Read-only server resolution: no landmark controls, local coordinates or form mutations.
    const resolution=plan.instruction_resolution;
    if(resolution?.schema==='known-map-landmark-instruction-v1') {
      const reference=resolution.goal_reference==='formation_centroid_xy'?'队伍质心':resolution.goal_reference==='single_vehicle'?'单机':resolution.goal_reference;
      $('planPreview').append(text('p',`地标：${resolution.landmark_name_en||resolution.destination_phrase_zh}（${resolution.landmark_id}）`,'field-hint'));
      $('planPreview').append(text('p',`目标位置：NED XY (${resolution.goal_world_ned_xy_m.join(', ')}) m · 参考：${reference}`,'field-hint'));
      $('planPreview').append(text('p',plan.initialization?.mode==='airborne_formation'
        ?`机数：${resolution.drone_count} · 编队：${resolution.formation||'未指定'} · 空中已出生；目标观察高度由实测地面及相机位置解析`
        :`机数：${resolution.drone_count} · 编队：${resolution.formation||'未指定'} · 起飞高度：${resolution.takeoff_height_m} m（相对运行时地面，非绝对 Z）`,'field-hint'));
      const geometry=resolution.landmark_geometry_3d;
      if(geometry?.middle_world_ned_m) {
        $('planPreview').append(text('p',`地标三维中部：NED (${geometry.middle_world_ned_m.join(', ')}) m · ${geometry.status==='registered_surface_vertical_section'?'可见碰撞截面中部':'实测模型包围盒中部'} · 不等同地面离地高度`,'field-hint'));
      } else if(geometry?.status==='pending_measurement') {
        $('planPreview').append(text('p','此地标缺少可靠三维尺寸，当前不能按中部高度自动生成采集任务。','field-hint'));
      }
      if(resolution.automatic_altitude?.mode==='registered_middle_world_altitude') {
        $('planPreview').append(text('p','终点相机高度将在解锁前依据地标中部、实测相机安装偏移和全机实时地面解析；不满足安全高度或路径约束则拒绝解锁。','field-hint'));
      }
      $('planPreview').append(text('p','已登记坐标解析，不是 RGB 识别；预览不代表已到达、任务成功或安全验证通过。','field-hint'));
    }
    if(resolution)$('planPreview').append(text('p',`服务端拆解：${resolution.numeric_instruction}`,'field-hint'));
    if(plan.instruction_resolution?.target_framing)$('planPreview').append(text('p','接近和悬停时逐机转向已登记地标锚点，前视相机俯仰补偿；避障优先，不使用视觉识别。锚点为登记点，不保证无遮挡。','field-hint'));
    globalThis.consoleTools?.plan(plan);
    return raw;
  } catch(error) {
    state.plan=null;state.planKey='';
    $('planPreview').textContent=`计划未生成：${error.message}`;
    throw error;
  } finally {
    previewPending=false;
    $('planButton').disabled=false;
  }
}
function setTab(selected) {
  for(const id of ['collection','review']) {
    const show=id===selected;
    $(`${id}Panel`).classList.toggle('is-active',show);$(`${id}Panel`).hidden=!show;
  }
  if(selected==='review') renderReviews(true);
}
function streamCard(name,title,resolution) {
  const card=text('article','',name==='overview'?'':'fpv-card');
  const toolbar=text('div','','feed-toolbar');toolbar.append(text('strong',title));
  const metric=text('span',`${resolution} · 等待画面`,'feed-meta');toolbar.append(metric);
  const frame=text('button','','video-frame monitor-button');frame.type='button';frame.setAttribute('aria-label',`查看 ${title} 原尺寸图像`);
  const image=document.createElement('img');image.alt=title;
  const placeholder=text('div','','feed-placeholder');placeholder.append(text('strong','等待采集画面'));
  frame.append(image,placeholder);card.append(toolbar,frame);
  frame.addEventListener('click',()=>{if(!image.src)return;$('largeImage').src=image.src;$('imageTitle').textContent=`${title} · ${image.naturalWidth} × ${image.naturalHeight}`;$('imageDialog').showModal();});
  state.cards[name]={image,frame,metric,resolution};return card;
}
function renderFeeds(n,id) {
  const quality=state.active?qualityFromCapture(state.active.request.capture):readCaptureQuality($('thirdPersonProfile'));
  const resolution=quality.third_person_native_resolution,fpv=quality.fpv_native_resolution;
  const key=`${id}-${n}-${resolution}-${fpv}`;
  if(key===state.currentFeedKey)return;
  state.currentFeedKey=key;state.cards={};
  for(const url of state.objectUrls.values())URL.revokeObjectURL(url);
  state.objectUrls.clear();state.etags.clear();
  $('overviewCard').replaceChildren(streamCard('overview','第三视角 · 全机群自适应跟随',resolution));
  $('fpvGrid').replaceChildren();
  for(let i=1;i<=n;i++)$('fpvGrid').append(streamCard(`Drone${i}`,`Drone${i} · 第一视角`,fpv));
}
function renderLiveMetric(card) {
  if(!card.live)return;
  const now=performance.now(), live=card.live;
  // Count decoded, displayed new frames, not HTTP responses/304s or simulation ticks.
  card.displays=(card.displays||[]).filter(t=>now-t<5000);
  const elapsed=Math.min(5000,now-card.previewStarted);
  const fps=elapsed>=1000?card.displays.length/(elapsed/1000):null;
  const age=live.age+now-live.received;
  card.metric.textContent=`${live.width}×${live.height} · 预览 ${fps===null?'测量中':fps.toFixed(1)+' FPS'} · 墙钟采集 ${live.wall.toFixed(2)} FPS · 仿真采样 ${live.sim.toFixed(1)} FPS · 帧龄 ${(age/1000).toFixed(1)}s`;
  card.metric.classList.toggle('low-fps',age>5000);
}
async function pollImages() {
  const mission=state.active;
  if(!$('collectionPanel').hidden && mission && ['collecting','encoding'].includes(mission.status)) {
    // Each channel is independent: a slow 4K response cannot hold up all FPVs.
    for(const [name,card] of Object.entries(state.cards)) {
      renderLiveMetric(card);
      if(card.loading)continue;
      card.loading=true;
      card.previewStarted??=performance.now();
      (async()=>{
        let url;
        try {
          const sent=performance.now();
          const response=await fetch(`/api/live/${mission.id}/${name}`,{headers:state.etags.has(name)?{'If-None-Match':state.etags.get(name)}:{},signal:AbortSignal.timeout(12000)});
          if(response.status===304||!response.ok)return;
          const blob=await response.blob();
          url=URL.createObjectURL(blob);
          const decoded=new Image();decoded.src=url;await decoded.decode();
          if(state.active?.id!==mission.id||state.cards[name]!==card)return;
          const previous=state.objectUrls.get(name);
          card.image.src=url;card.frame.classList.add('has-feed');
          state.objectUrls.set(name,url);url=null;
          if(previous)URL.revokeObjectURL(previous);
          state.etags.set(name,response.headers.get('ETag'));
          const now=performance.now();
          card.displays??=[];card.displays.push(now);
          card.live={width:response.headers.get('X-Native-Width'),height:response.headers.get('X-Native-Height'),
            sim:Number(response.headers.get('X-Simulation-FPS')),wall:Number(response.headers.get('X-Wall-Capture-FPS')),
            age:Number(response.headers.get('X-Frame-Age-MS'))+now-sent,received:now};
          renderLiveMetric(card);
        }catch{} // Keep last frame; its growing age and declining preview FPS remain visible.
        finally{if(url)URL.revokeObjectURL(url);card.loading=false;}
      })();
    }
  }
  setTimeout(pollImages,33);
}
let sceneListLoaded=false;
async function loadSceneList(){
  if(sceneListLoaded)return;
  const scenes=await api('/api/scenes');
  if(!Array.isArray(scenes))throw new Error('场景列表无效');
  state.scenes=scenes;
  for(const option of $('scene').options)option.disabled=!scenes.some(s=>s.id===option.value&&s.available);
  sceneListLoaded=true;
}
let refreshPending=false;
async function refresh() {
  if(refreshPending)return;
  refreshPending=true;
  try {
    const [health,entries]=await Promise.all([api('/api/health'),api('/api/collections')]);
    if(!sceneListLoaded)await loadSceneList().catch(()=>{}); // Retry after an initial connection failure.
    globalThis.ConsolePreferences?.markDataRoot?.(health.data_root);
    state.connected=true;state.busy=health.collection_busy??health.busy;state.anyBusy=health.any_busy??health.busy;state.entries=entries;
    const previous=state.active;
    state.active=entries.find(m=>m.id===health.active_id)||null;
    $('connectionText').textContent='采集服务已连接';$('connectionDot').className='status-dot';
    $('sceneStatus').textContent=`${health.scene.scene_id||'UE'} · ${health.scene.status}`;$('diskStatus').textContent=`可用 ${health.free_disk_gb} GB`;
    const canOperate=!window.consoleIdentity||['admin','operator'].includes(window.consoleIdentity.role);
    $('missionFields').disabled=state.anyBusy||!canOperate;
    syncSelectedControls();
    globalThis.sceneSelection?.health(health);
    $('stopMission').hidden=!canOperate;
    $('stopMission').disabled=!state.busy||(state.active&&!['starting','collecting'].includes(state.active.status));
    $('stopMission').textContent=state.busy&&!state.active?'取消场景加载':'停止采集';
    const m=state.active;
    globalThis.consoleTools?.current(health,m);
    $('formState').textContent=m?(labels[m.status]||m.status):'草稿';
    $('runtimeStatus').dataset.owner=health.busy_owner||'';
    help($('runtimeStatus'),m?.message||health.error||health.scene.message||'');
    $('runtimeStatus').textContent=m?`${labels[m.status]||m.message}${m.phase?' · '+m.phase:''}${m.quality?.error?' · '+m.quality.error:''}`:(health.error||health.scene.message);
    $('captureProgress').textContent=m?.frames?`${m.frames} 帧/路 · ${Number(m.simulation_elapsed_s||0).toFixed(2)} 仿真秒`:'';
    if(m) renderFeeds(m.request.drone_count,m.id);
    if(previous && previous.status!=='pending_review'&&m?.status==='pending_review')toast('采集完成，待人工复核',!m.quality?.pass);
    if(health.any_busy&&health.busy_owner&&!['collection','scene'].includes(health.busy_owner))$('runtimeStatus').textContent=`${health.busy_owner} 占用控制台${health.batch_id?' · '+health.batch_id:''}`;
    renderReviews();
  }catch(e) {
    state.connected=false;globalThis.sceneSelection?.disconnected();$('connectionDot').className='status-dot error';$('connectionText').textContent='服务连接失败';
    if(state.entries===null)$('reviewList').textContent='复核队列读取失败，等待重试';
    $('runtimeStatus').textContent=`连接失败：${e.message}`;
    $('startMission').disabled=true;
  }
  finally{refreshPending=false;}
  if(state.connected)$('startMission').disabled=state.anyBusy||!!window.consoleIdentity&&!['admin','operator'].includes(window.consoleIdentity.role);
}
function artifact(id,path){return `/api/artifacts/${id}/${path}`;}
function renderReviews(force=false) {
  // A direct /#review visit renders before the navigation badge is mounted
  // and before the first collection response. Neither means an empty queue.
  if(state.entries===null){$('reviewList').textContent='正在读取复核队列…';return;}
  // Archived samples remain available in the workspace, not in the review inbox.
  const list=state.entries.filter(m=>m.status==='pending_review');
  const badge=$('reviewCount');if(badge)badge.textContent=list.length;
  const key=JSON.stringify(list.map(m=>[m.id,m.status]));
  if(!force&&state.reviewKey===key)return;
  state.reviewKey=key;$('reviewList').replaceChildren();
  if(!list.length){$('reviewList').append(text('div','暂无待复核样本','empty-review'));return;}
  for(const m of list) {
    const card=text('article','','sample-card');
    const header=text('div','','sample-header');header.append(text('strong',`${m.id} · ${labels[m.status]}`),text('span',`${[m.collection_type,m.task_id,m.capture_workflow].filter(Boolean).join(" · ") || "未标记"} / ${m.request.scene_id} / ${m.request.drone_count} 架`,'field-hint'));
    card.append(header,raw(text('p',m.request.instruction,'sample-instruction')));
    const workspace=text('a','同步复核','workspace-review-link');workspace.href=`/workspace/?sample=${m.id}#data`;card.append(workspace);
    const quality=m.quality||{};
    const compact=m.release_format==='multidrone-episode-v1';
    card.append(text('p',quality.pass?'自动质检通过':`自动质检失败：${quality.error||JSON.stringify(quality.checks||{})}` ,quality.pass?'quality-pass':'quality-fail'));
    if(Object.values(quality.final_landing||{}).some(v=>v.raw_landed_state_disagrees))card.append(help(text('p','接地证据待核查','field-hint'),'AirSim landed_state 与接地证据不一致。原值已保留，请结合轨迹、碰撞、上锁和持续静止情况复核。'));
    const videos=text('div','','review-videos');
    for(const name of ['overview',...Array.from({length:m.request.drone_count},(_,i)=>`Drone${i+1}`)]) {
      const item=text('div','','review-video');const metrics=quality.streams?.[name];
      item.append(text('h3',`${name==='overview'?'第三视角':name} ${metrics?`${metrics.width}×${metrics.height} / ${metrics.source_simulation_fps.toFixed(1)} 仿真 FPS`:''}`));
      const video=document.createElement('video');video.controls=true;video.preload='none';video.src=artifact(m.id,compact?`video/${name}.mp4`:`video/${name}/video.mp4`);video.setAttribute('aria-label',`${name} 复核视频`);
      video.addEventListener('error',()=>{if(!item.querySelector('.video-error'))item.append(text('p','暂无可播放视频','video-error'));});
      item.append(video);videos.append(item);
    }
    const loadVideos=text('button','载入本样本回放','load-videos');
    loadVideos.addEventListener('click',()=>{for(const v of videos.querySelectorAll('video')){v.preload='metadata';v.load();}loadVideos.disabled=true;});
    card.append(loadVideos,videos);
    const links=text('div','','artifact-links');
    const files=compact?[['episode.json','episode.json']]:[['质检报告','quality_report.json'],['指令参数','instruction.json'],['轨迹 CSV','trajectory/all_drones.csv'],['预览计划','config/execution-plan.json'],['实际执行计划','config/resolved-execution-plan.json'],['控制动作','actions.jsonl']];
    for(const [label,path] of files) {const a=text('a',label);a.href=artifact(m.id,path);a.target='_blank';a.rel='noopener';links.append(a);}
    card.append(links,text('p',`实际目录：${m.path}`,'field-hint'));
    if(m.status==='pending_review'&&(!window.consoleIdentity||['admin','reviewer'].includes(window.consoleIdentity.role))) {
      const actions=text('div','','sample-actions');
      const fail=text('button','Fail 并丢弃','discard-button'),pass=text('button','Pass 并保存','approve-button');pass.disabled=!quality.pass;
      const reviewed=document.createElement('label');reviewed.className='safety-label';const check=document.createElement('input');check.type='checkbox';reviewed.append(check,text('span','我已回放视频，核对指令、轨迹和画质'));
      pass.disabled=true;check.addEventListener('change',()=>pass.disabled=!(check.checked&&quality.pass));
      const decision=async approved=>{
        if(fail.disabled||(approved&&(!check.checked||!quality.pass)))return;
        const notes=approved?'':prompt(uiText('Fail 原因（可留空）'),'');
        if(notes===null)return;
        const review={reviewer:window.consoleIdentity?.username||'local',notes,reason:approved?'':notes};
        if(!approved&&!confirm(uiText('确认 Fail 并删除此暂存样本的视频和轨迹？失败审计记录会保留，正式样本不受影响。')))return;
        fail.disabled=true;pass.disabled=true;
        try {
          const result=await (approved?post(`/api/staged/${m.id}/approve`,{...review,reviewer_decision:'pass',retain_raw_frames:false}):api(`/api/staged/${m.id}`,{method:'DELETE',body:JSON.stringify(review)}));
          toast(result.index_status==='repair_required'?'样本已归档，数据集索引待修复；无需重复审批。':approved?'数据已实际归档到 runs/':'暂存数据已实际删除，审计记录保留');
          await refresh();
        }
        catch(e){toast(e.message,true);fail.disabled=false;pass.disabled=!(check.checked&&quality.pass);}
      };
      fail.addEventListener('click',()=>decision(false));pass.addEventListener('click',()=>decision(true));
      actions.append(reviewed,fail,pass);card.append(actions);
    }
    $('reviewList').append(card);
  }
}


async function submit(sceneOnly=false) {
  if(!state.connected)throw new Error('采集服务未连接');
  // Require explicit plan preview before launch, including changed parameters.
  const raw=payload();
  if(state.planKey!==JSON.stringify(raw)||!state.plan){await preview();toast('计划已生成。请核对后再次点击启动。');return;}
  $('missionFields').disabled=true;
  try {const submission=state.plan.instruction_resolution?{...raw,landmark_resolution_sha256:state.plan.instruction_resolution.resolution_sha256}:raw;await post(sceneOnly?'/api/scene/start':'/api/collections',submission);toast(sceneOnly?'正在启动所选 UE 场景':'采集任务已创建');await refresh();}
  catch(e){$('missionFields').disabled=false;throw e;}
}
function handle(fn){return async e=>{e?.preventDefault();try{await fn(e);}catch(error){toast(error.message,true);}};}
$('missionForm').addEventListener('submit',handle(()=>submit()));
$('prepareScene').addEventListener('click',handle(()=>submit(true)));
$('planButton').addEventListener('click',handle(preview));
$('stopMission').addEventListener('click',handle(async()=>{
  if(!state.busy)return;
  if(!confirm(uiText(state.active?'停止任务并冻结仿真？中断样本将不能 Pass 为成功任务。':'取消当前场景加载？')))return;
  await post(state.active?`/api/collections/${state.active.id}/stop`:'/api/scene/stop');await refresh();
}));
$('droneCount').addEventListener('change',()=>{renderPositions(true);$('safety').checked=false;toast('出生点已重排，请重新检查');});
$('spawnPreset').addEventListener('change',()=>{applySpawnDefaults();renderPositions(true);toast('出生点已切换，请重新检查');});
for(const id of ['initialFormation','spawnZ','spawnHeading'])$(id).addEventListener('change',()=>{if(id==='initialFormation')globalThis.consoleTools?.mode();renderPositions(true);});
$('initialMode').addEventListener('change',()=>{renderInitialMode();globalThis.consoleTools?.mode();renderPositions(true);});
$('scene').addEventListener('change',()=>{renderSpawnPresets();renderPositions(true);$('safety').checked=false;});
$('missionFields').addEventListener('input',invalidatePlan);
$('thirdPersonProfile').addEventListener('change',()=>{invalidatePlan();if(!state.active)renderFeeds($('droneCount').valueAsNumber,'');});
function syncPage(){
  setTab(location.hash==='#review'?'review':'collection');
  const target=document.getElementById(location.hash.slice(1));
  if(!target?.closest('.control-sidebar'))return;
  for(let node=target;node;node=node.parentElement)if(node.tagName==='DETAILS')node.open=true;
  target.scrollIntoView({block:'start'});
}
window.addEventListener('hashchange',syncPage);syncPage();
$('refreshReview').addEventListener('click',handle(async()=>{state.reviewKey='';await refresh();}));
$('closeImage').addEventListener('click',()=>$('imageDialog').close());
async function init(){await sessionReady;try{await loadSceneList();}catch(e){toast('采集服务未连接',true);}renderSpawnPresets();renderInitialMode();renderPositions(true);await initCollectionTools({$,state,positions,initialState,renderInitialMode,renderPositions,renderSpawnPresets,matchingSpawnPreset,invalidatePlan,toast,selectionReference,hydrateSelection,syncSelectedControls});let siteUi,siteLoad=null;
  function siteHealth(h){
    const available=h.site_auto_schema==='swarmflow-site-v1'&&h.selection_backend_restart_required===false;
    siteUi?.setAvailable(available);
    const warning=$('siteUnavailable');warning.hidden=available;
    if(!available){$('enterSite').disabled=true;$('startSavedSite').disabled=true;$('refreshSites').disabled=true;warning.textContent='按点位模式需加载新版服务；不会自动重启或启动采集。';return;}
    if(!siteLoad){siteLoad=import('/site-collection.js').then(({initSiteCollection})=>{
      siteUi=initSiteCollection({$,api,post,toast,canOpenPicker:()=>globalThis.sceneSelection.canStartSite(),startPicker:opts=>globalThis.sceneSelection.startSite(opts)});return siteUi.refresh();
    }).catch(e=>{siteLoad=null;$('siteSummary').textContent=e.message;});}
  }
  globalThis.sceneSelection=initSceneSelection({$,state,api,post,toast,refresh,clearSelectedConfiguration,updateSitePicker:()=>siteUi?.updatePicker(),siteSaved:()=>siteUi?.refresh(),siteHealth,apply:async request=>{await globalThis.consoleTools.apply(request);$('manualConfig').open=true;$('manualConfig').scrollIntoView({block:'start'});}});await refresh();setInterval(refresh,1800);pollImages();}
init();
