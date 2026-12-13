// Native UE owns picking. Saved configurations are separate from the capture draft.
import {uiText} from '/shared/core.js';

const ACTIVE=new Set(['loading','selecting','ready','validating','committing','cancelling']);
const SESSION_KEY='swarm.capture.selection.session.v1';
const FORMATIONS={triangle:'三角',v:'V 字',circle:'圆形',line:'横队',lateral_line:'横队',column:'纵队'};
const labels={loading:'正在打开 UE 选点窗口',selecting:'请在 UE 窗口完成选点',ready:'选点已准备好，可保存当前配置',
  validating:'正在检查选点',committing:'正在保存选点配置',cancelling:'正在关闭选点环境',selected:'选点配置已保存',cancelled:'选点已结束，已保存配置仍在选点库中',error:'选点未完成'};
const referenceKey=ref=>ref?`${ref.id}:${ref.revision}:${ref.sha256}`:'';
const coordinateText=value=>Array.isArray(value)?value.map(n=>Number.isFinite(n)?Number(n.toFixed(3)):String(n)).join(', '):'—';

// Only call with a server-confirmed selected configuration, never arbitrary
// user prose. The selected surface is bound by selection_ref, not this label.
export function selectedInstruction(source,formation) {
  if(typeof source!=='string')return source;
  const match=/^(?:保持)?(三角|V形|V字|V型|圆形|环形)编队，(?:飞到|前往|飞向)([^，,。；;\n]+)前方，停止。?$/.exec(source);
  const kinds={'三角':'triangle','V形':'v','V字':'v','V型':'v','圆形':'circle','环形':'circle'};
  if(!match||kinds[match[1]]!==formation)return source;
  return `Fly in a ${{triangle:'triangular',v:'V-shaped',circle:'circular'}[formation]} formation to the position in front of the selected surface region, then stop.`;
}

export function initSceneSelection(context) {
  const {$,state,api,post,toast,refresh,apply,clearSelectedConfiguration}=context;
  let session=null,requestPending=false,pollPending=false,disposed=false,lastHealth=null;
  let library=[],libraryPending=false,libraryLoaded=false,libraryError='',lastSavedKey='';
  const choices=new Map(),librarySelects=[],libraryButtons=[];
  let queue=null,queueRenderKey='';
  const addButtons=[];
  const nameInput=$('siteLandmarkName'),applyName=$('applySiteName'),nameStatus=$('siteNameStatus');
  let nameVersion='',queuedNameVersion='';
  const currentSaved=()=>!!session?.saved_configurations?.[String(session.revision)]||lastSavedKey===`${session?.id}:${session?.revision}`;
  const allowed=()=>!globalThis.consoleIdentity||['admin','operator'].includes(globalThis.consoleIdentity.role);
  const element=(tag,text='',className='')=>{const node=document.createElement(tag);node.textContent=text;node.className=className;return node;};
  const sceneSelect=$('selectionScene');
  const selectedScene=()=>sceneSelect.selectedOptions[0];
  // The mission form can launch other projects; that does not register a native picker.
  const sceneReady=()=>selectedScene()?.dataset.picker==='ready' &&
    state.scenes.some(scene=>scene.id===sceneSelect.value && scene.available);
  const pickerFree=()=>!requestPending && state.connected && allowed() && !ACTIVE.has(session?.status) &&
    !!lastHealth && !lastHealth.any_busy && !lastHealth.selection_backend_restart_required && sceneReady();
  function requirePickerScene(){
    if(!lastHealth||!state.connected)throw new Error('采集服务未连接');
    if(!sceneReady())throw new Error('所选场景未接入选点或工程不可用，不会启动 UE。');
    if(lastHealth?.selection_backend_restart_required)throw new Error('选点服务需要重启。');
    return sceneSelect.value;
  }
  function renderScene(){
    const option=selectedScene(), ready=sceneReady();
    const caption=[option?.textContent, ready?'':option?.dataset.picker==='ready'?'工程不可用':'待接入'].filter(Boolean).join(' · ');
    for(const id of ['manualPickerScene','sitePickerScene'])if($(id).textContent!==caption)$(id).textContent=caption;
    const hint=ready?'用于下方两个新建选点入口；已保存的点位和队列仍属于原场景。':
      option?.dataset.picker==='ready'?'当前服务未提供此工程，请检查场景安装后刷新。':
      '候选场景尚未接入。请先导入 UE 工程、登记关卡并验证选点插件；当前不能启动此场景。';
    if($('pickerSceneHint').textContent!==hint)$('pickerSceneHint').textContent=hint;
  }
  sceneSelect.addEventListener('change',render);
  function remember(id) {try{if(id)sessionStorage.setItem(SESSION_KEY,id);else sessionStorage.removeItem(SESSION_KEY);}catch{}}
  function updateLibraryState() {
    $('refreshSelectionLibrary').disabled=libraryPending||!state.connected;
    $('selectionLibraryStatus').textContent=libraryError?`选点库读取失败：${libraryError}`:
      libraryPending?'正在读取选点库…':libraryLoaded?`已保存 ${library.length} 个编队配置`:'连接后读取已保存配置';
    const busy=requestPending||!state.connected||!allowed()||ACTIVE.has(session?.status)||!!lastHealth?.any_busy;
    for(const select of librarySelects)if(select.disabled!==requestPending)select.disabled=requestPending;
    for(const button of libraryButtons)if(button.disabled!==busy)button.disabled=busy;
    for(const [button,current] of addButtons){
      const added=queue?.items.some(i=>['queued','dispatching','submitted'].includes(i.phase)&&referenceKey(i.selection_ref)===referenceKey(current().selection_ref));
      button.disabled=added||!queue||requestPending||!allowed()||!state.connected;
      button.textContent=added?'已在队列中':'加入采集队列';
    }
  }
  async function editQueue(op,body={}) {
    queue=await post(`/api/selection-queue/${op}`,body);render();
  }
  function renderQueue(){
    const disabled=!queue||requestPending||!allowed()||!state.connected;
    const rows=queue?.items||[],waiting=rows.filter(i=>i.phase==='queued');
    $('queueStart').disabled=disabled||queue.running||!waiting.length;
    $('queuePause').disabled=disabled||!queue.running;
    $('queueStatus').textContent=queue?`${queue.message||(queue.running?'等待派发':'未启动')} · ${waiting.length} 项待采集`:'队列服务未连接';
    const key=JSON.stringify([rows,disabled]);if(key===queueRenderKey)return;queueRenderKey=key;
    const host=$('queueItems');host.replaceChildren();
    const statuses={queued:'待采集',dispatching:'正在提交',starting:'场景加载中',collecting:'采集中',encoding:'视频封装中',stopping:'停止中',pending_review:'待人工复核',saved:'已归档',qa_failed:'质检未通过',discarded:'已丢弃',failed:'启动失败'};
    for(const i of rows){
      const li=element('li');li.append(element('strong',`${i.landmark} · ${FORMATIONS[i.formation]||i.formation} · ${i.count} 架`),
        element('p',`出生中心：${coordinateText(i.spawn)}`,'field-hint'),
        element('p',[statuses[i.status]||i.status,i.message,i.episode].filter(Boolean).join(' · '),'field-hint'));
      if(i.phase==='queued'){
        const controls=element('div','','selection-actions');
        for(const [op,label,help,edge] of [['up','↑','上移',i===waiting[0]],['down','↓','下移',i===waiting.at(-1)],['remove','移出','移出队列',false]]){
          const b=element('button',label,'secondary-button');b.type='button';b.title=help;b.setAttribute('aria-label',help+'：'+i.landmark);
          b.disabled=disabled||edge;b.addEventListener('click',()=>action(()=>editQueue(op,{id:i.id})));controls.append(b);
        }li.append(controls);
      }host.append(li);
    }
  }
  // Replacing a native select during a health poll dismisses its open menu.
  function rebuildLibrary() {
    const host=$('selectionLibrary');host.replaceChildren();
    librarySelects.length=0;libraryButtons.length=0;addButtons.length=0;
    const groups=new Map();
    for(const item of library) {
      const key=item.spawn_group_id||item.id;
      if(!groups.has(key))groups.set(key,[]);
      groups.get(key).push(item);
    }
    if(libraryLoaded&&!library.length)host.append(element('p','尚未保存选点。先进入 UE，选好后点击“保存当前配置”。','selection-library-empty'));
    let spawnIndex=0;
    for(const items of groups.values()) {
      const group=element('section','','selection-spawn-group'),first=items[0];
      group.append(element('h5',`出生点 ${++spawnIndex} · ${first.scene_id==='citysample'?'City Sample':first.scene_id||'场景'}`),
        element('p',`中心 XYZ：${coordinateText(first.spawn_center_world_ned_m)}；朝向 ${Number.isFinite(first.heading_degrees)?Number(first.heading_degrees.toFixed(2)):'—'}°`,'field-hint'));
      const targets=new Map();
      for(const item of items) {
        const key=item.target_group_id||item.id;
        if(!targets.has(key))targets.set(key,[]);
        targets.get(key).push(item);
      }
      for(const [key,variants] of targets) {
        const target=element('div','','selection-target-group'),selected=variants.find(v=>referenceKey(v.selection_ref)===choices.get(key))||variants[0];
        const select=element('select');select.setAttribute('aria-label',`${selected.landmark_name||'地标'}的编队配置`);
        for(const variant of variants) {
          const option=element('option',`${FORMATIONS[variant.formation]||variant.formation} · ${variant.drone_count} 架`);
          option.value=referenceKey(variant.selection_ref);select.append(option);
        }
        select.value=referenceKey(selected.selection_ref);librarySelects.push(select);
        const current=()=>variants.find(v=>referenceKey(v.selection_ref)===select.value)||selected;
        const instruction=element('p','','selection-instruction');instruction.setAttribute('translate','no');
        const updateInstruction=()=>{const item=current();instruction.textContent=selectedInstruction(item.instruction,item.formation)||'';};
        updateInstruction();
        select.addEventListener('change',()=>{choices.set(key,select.value);updateInstruction();updateLibraryState();});
        const landmarkName=element('strong',selected.landmark_name||'选中地标');landmarkName.setAttribute('translate','no');
        target.append(landmarkName,
          element('p',`到达位置 XY：${coordinateText(selected.approach_world_ned_m?.slice(0,2))} · 接近朝向：${selected.approach_heading_degrees == null ? '未指定' : selected.approach_heading_degrees.toFixed(1)+'°'}`,'field-hint'),select,instruction);
        const row=element('div','','selection-actions');
        const add=element('button','加入采集队列','secondary-button');add.type='button';add.dataset.selectionAction='enqueue';
        add.addEventListener('click',()=>action(()=>editQueue('add',{selection_ref:current().selection_ref})));addButtons.push([add,current]);row.append(add);
        for(const [label,kind,fn] of [
          ['载入采集表单','load',()=>loadLibraryItem(current())],
          ['沿用出生点选新地标','reuse-spawn',()=>reuseSelection(current(),'spawn')],
          ['沿用此组调整编队','reuse-all',()=>reuseSelection(current(),'all')]
        ]) {
          const button=element('button',label,'secondary-button');button.type='button';libraryButtons.push(button);
          button.dataset.selectionAction=kind;button.dataset.targetGroup=key;
          button.addEventListener('click',()=>action(fn));row.append(button);
        }
        target.append(row);group.append(target);
      }
      host.append(group);
    }
  }
  function renderSiteName(){
    const live=session?.mode==='site_auto'&&ACTIVE.has(session.status),target=live&&session.preview;
    const key=target?`${session.id}:${session.revision}`:'';
    // A poll of the same revision must not erase typing; a new pick must not inherit it.
    if(key!==nameVersion){nameVersion=key;queuedNameVersion='';nameInput.value=target?.landmark_name??'';}
    const waiting=!!key&&queuedNameVersion===key;
    nameInput.disabled=!key||session?.status!=='selecting'||requestPending||waiting||!state.connected||!allowed()||lastHealth?.selection_backend_restart_required===true;
    applyName.disabled=nameInput.disabled||!nameInput.value.trim()||nameInput.value===target?.landmark_name;
    const acknowledged=target&&target.name_applied_from_revision===session.revision-1;
    const caption=target?.landmark_name_error?'UE 草稿无效，不能保存':acknowledged?'UE 已应用名称':'UE 当前名称';
    const draftNote=waiting?' · 已发送，等待 UE 回显。':!nameInput.disabled&&nameInput.value!==target?.landmark_name?' · 网页草稿尚未应用；重新选点会清除草稿。':'';
    const status=target?`${caption}：${target.landmark_name||'（待填写）'} · Actor：${target.landmark_actor}${target.landmark_name_error?' · '+target.landmark_name_error:''}${draftNote}`:
      '在 UE 中点击一个静态地标后，可在这里或在 UE 内按 F2 设置名称。';
    if(nameStatus.textContent!==status)nameStatus.textContent=status;
  }
  nameInput.addEventListener('input',renderSiteName);
  applyName.addEventListener('click',()=>{
    if(applyName.disabled)return;
    const {id,revision}=session,key=nameVersion,name_en=nameInput.value;
    return action(async()=>{
      const receipt=await post(`/api/selection-sessions/${id}/landmark-name`,{revision,name_en});
      if(receipt.status!=='queued'||receipt.session_id!==id||receipt.revision!==revision)throw new Error('未收到当前版本的改名回执，请核对 UE');
      queuedNameVersion=key;toast('地标名称已发送，以 UE 回显为准；未保存或开始采集');
    });
  });
  function render() {
    renderSiteName();
    const active=ACTIVE.has(session?.status),foreignBusy=!!lastHealth?.any_busy&&lastHealth.busy_owner!=='selection';
    const disabled=requestPending||!state.connected||!allowed();
    sceneSelect.disabled=requestPending||active||!!lastHealth?.any_busy;
    renderScene();
    $('enterSelection').disabled=!pickerFree();
    context.updateSitePicker?.();
    $('commitSelection').disabled=session?.mode==='site_auto'||disabled||foreignBusy||session?.status!=='ready'||currentSaved();
    const route=session?.route_preview;
    $('previewSelection').disabled=session?.mode==='site_auto'||disabled||foreignBusy||session?.status!=='ready'||route?.status==='planning';
    const light=route?.preview_mode==='lightweight_static_preflight';
    const staticPassed=light&&route.status==='ready'&&route.startup_status==='pass'&&route.route_status==='pass'
        &&route.static_geometry_verified===true&&route.flight_verified===false&&route.video_verified===false;
    const routeStatus=$('selectionRoutePreview');
    routeStatus.dataset.status=route?.status==='ready'&&!staticPassed?'unverified':route?.status||'none';
    if(staticPassed) {
      const length=Number.isFinite(route.route_length_m)?`（计划中心线 ${route.route_length_m.toFixed(1)} m）`:'';
      const z=Number.isFinite(route.goal_world_ned_m?.[2])?`，终点 NED Z ${route.goal_world_ned_m[2].toFixed(2)} m`:'';
      const warning=route.terminal_fpv?.status==='risk' ? route.terminal_fpv.warning : '';
      if(warning)routeStatus.dataset.status='warning';
      routeStatus.textContent=`${warning||''}启动条件通过。静态路线通过${length}${z}。实飞与视频未验证。`;
    }else if(route?.status==='planning') {
      routeStatus.textContent=route.message||'正在预检当前场景（不飞、不录）…';
    }else if(route?.status==='error')routeStatus.textContent=`预检未通过：${route.message||'请检查选点后重试'}`;
    else if(route?.status==='stale')routeStatus.textContent='选点或编队已变化，旧结果无效，请重新预检。';
    else if(route?.status==='unverified'||route?.status==='ready'){
      const startup=light&&route.startup_status==='pass'?'启动条件通过；':'';
      routeStatus.textContent=`${startup}${light&&route.message?route.message:'静态路线未验证；不代表不可达。'} 实飞与视频未验证。`;
    }else routeStatus.textContent='完成选点检查后，可预检首视角与静态线路（不飞、不录）。';
    $('cancelSelection').disabled=disabled||foreignBusy||!active||session?.status==='cancelling';
    $('clearSelection').hidden=!state.selectedRequest;
    $('clearSelection').disabled=disabled||active||!!lastHealth?.any_busy;
    const node=$('selectionStatus');
    node.textContent=session?(session.message||labels[session.status]||session.status):'尚未进入选点环境';
    node.dataset.status=session?.status||'idle';
    const preview=$('selectionPreview');preview.replaceChildren();
    const value=session?.mode==='site_auto'?null:session?.preview;
    preview.hidden=!value;
    if(value) {
      preview.append(element('strong','当前待保存配置'));
      const fields=[['地标',value.landmark_name],['指令',value.instruction],['目标范围',value.landmark_origin],['机数',value.drone_count],
        ['队形',FORMATIONS[value.formation]||value.formation],
        ['出生中心（NED / m）',value.center_world_ned_m],['出生朝向（度）',value.heading_degrees],['接近朝向（度）',value.approach_heading_degrees],
        ['到达位置 XY（NED / m；高度另行解析）',value.approach_world_ned_m?.slice(0,2)]];
      for(const [label,content] of fields)if(content!==undefined&&content!==null) {
        const row=element('p'),name=element('span',label),detail=element('span');detail.setAttribute('translate','no');
        detail.textContent=Array.isArray(content)?coordinateText(content):String(content);
        row.append(name,document.createTextNode('：'),detail);preview.append(row);
      }
    }
    updateLibraryState();
    renderQueue();
  }
  async function loadLibrary() {
    if(disposed||libraryPending||!state.connected)return;
    libraryPending=true;libraryError='';render();
    try {
      const value=await api('/api/selections');
      if(!Array.isArray(value?.items))throw new Error('选点库响应无效');
      if(!libraryLoaded||JSON.stringify(value.items)!==JSON.stringify(library)) {
        library=value.items;libraryLoaded=true;rebuildLibrary();
      }
    }catch(error){libraryError=error.message;}
    finally{libraryPending=false;render();}
  }
  async function loadLibraryItem(item) {
    if(ACTIVE.has(session?.status)||lastHealth?.any_busy)throw new Error('请先结束选点，再载入采集表单');
    const ref=item.selection_ref;
    if(!ref)throw new Error('保存配置缺少引用，请刷新选点库');
    const value=await api(`/api/selections/${encodeURIComponent(ref.id)}?revision=${ref.revision}&sha256=${ref.sha256}`);
    if(!value?.request||referenceKey(value.selection_ref)!==referenceKey(ref))throw new Error('保存配置的引用不一致，请刷新选点库');
    await apply({...value.request,selection_ref:value.selection_ref,safety_confirmed:false});
    toast('已载入采集表单；请核对配置、解析计划后单独开始采集');
  }
  async function reuseSelection(item,reuse) {
    if(ACTIVE.has(session?.status)||lastHealth?.any_busy)throw new Error('请先结束当前选点，再打开已保存配置');
    const scene_id=requirePickerScene();
    if(item.scene_id!==scene_id)throw new Error('请先切换到这条已保存配置的原场景。');
    accept(await post('/api/selection-sessions',{scene_id,source_selection_ref:item.selection_ref,reuse}));
    toast(reuse==='spawn'?'正在打开 UE，沿用出生点选择另一个地标':'正在打开 UE，沿用此组位置调整编队后重新检查保存');
  }
  function accept(value) {
    if(!value||typeof value.id!=='string'||!/^SEL_[0-9a-f]{16}$/.test(value.id)||typeof value.status!=='string')throw new Error('选点会话响应无效');
    if(ACTIVE.has(value.status)&&value.scene_id)sceneSelect.value=value.scene_id;
    session=value;remember(ACTIVE.has(value.status)?value.id:null);render();
  }
  async function action(fn) {
    if(requestPending||!allowed()||!state.connected)return;
    requestPending=true;render();
    try {await fn();await refresh();}
    catch(error){toast(error.message,true);}
    finally{requestPending=false;render();}
  }
  $('enterSelection').addEventListener('click',()=>action(async()=>{
    if(lastHealth?.any_busy||ACTIVE.has(session?.status))throw new Error('控制台正在使用中，请等待当前任务结束');
    accept(await post('/api/selection-sessions',{scene_id:requirePickerScene()}));
    toast('UE 选点窗口正在打开，请在该窗口选择位置');
  }));
  $('commitSelection').addEventListener('click',()=>action(async()=>{
    if(session?.status!=='ready')throw new Error('请先在 UE 中完成选点并检查');
    const key=`${session.id}:${session.revision}`;
    if(currentSaved())return;
    const value=await post(`/api/selection-sessions/${session.id}/save`,{revision:session.revision});
    if(!value.saved?.selection_ref)throw new Error('服务器尚未提供保存配置，请刷新选点库核查');
    accept(value.session);lastSavedKey=key;
    await loadLibrary();
    toast('当前配置已保存。可继续选择其他地标或切换编队，不会开始采集');
  }));
  $('previewSelection').addEventListener('click',()=>action(async()=>{
    if(session?.status!=='ready')throw new Error('请先在 UE 中完成选点并检查');
    if(session.route_preview?.status==='planning')return;
    if(lastHealth?.any_busy&&lastHealth.busy_owner!=='selection')throw new Error('控制台正在使用中，请等待当前任务结束');
    accept(await post(`/api/selection-sessions/${session.id}/preview`,{revision:session.revision}));
  }));
  $('cancelSelection').addEventListener('click',()=>action(async()=>{
    if(!ACTIVE.has(session?.status))return;
    accept(await post(`/api/selection-sessions/${session.id}/cancel`,{}));
    await loadLibrary();
  }));
  $('clearSelection').addEventListener('click',()=>action(async()=>{
    if(lastHealth?.any_busy)throw new Error('控制台正在使用中，请等待当前任务结束');
    clearSelectedConfiguration();render();
    toast('已清除当前表单的选点配置，保存记录仍可重新载入');
  }));
  $('refreshSelectionLibrary').addEventListener('click',loadLibrary);
  $('queueStart').addEventListener('click',()=>action(async()=>{
    if(globalThis.confirm('确认按队列顺序自动采集？运行中追加的配置也会采集；选点窗口打开时将等待。'))await editQueue('start',{safety_confirmed:true});
  }));
  $('queuePause').addEventListener('click',()=>action(()=>editQueue('pause')));
  async function poll() {
    if(disposed||pollPending||requestPending||!session?.id||!ACTIVE.has(session.status))return;
    pollPending=true;
    try {
      const id=session.id,value=await api(`/api/selection-sessions/${id}`);
      if(session?.id===id&&!requestPending) {
        const savedChanged=referenceKey(session.last_saved_selection_ref)!==referenceKey(value.last_saved_selection_ref);
        accept(value);
        // Recover saved records after a lost response without importing a draft.
        if(value.status==='site_saved')context.siteSaved?.();
        if(savedChanged||value.status==='selected'||value.status==='cancelled')await loadLibrary();
      }
    }catch(error){$('selectionStatus').textContent=uiText(`选点状态读取失败：${error.message}`);}
    finally{pollPending=false;}
  }
  try {
    const saved=sessionStorage.getItem(SESSION_KEY);
    if(saved&&/^SEL_[0-9a-f]{16}$/.test(saved))session={id:saved,status:'loading',message:'正在恢复选点会话'};
  }catch{}
  render();poll();
  const timer=setInterval(poll,1500);
  return {canStartSite:()=>pickerFree() && lastHealth?.site_auto_schema==='swarmflow-site-v1' && !queue?.running,startSite:opts=>action(async()=>{
      if(lastHealth?.any_busy||ACTIVE.has(session?.status))throw new Error('控制台正在使用中');
      if(queue?.running)throw new Error('请先暂停选点队列，再开始点位组');
      if(lastHealth?.site_auto_schema!=='swarmflow-site-v1')throw new Error('点位模式不可用');
      accept(await post('/api/selection-sessions',{...opts,scene_id:requirePickerScene()}));toast('已打开点位组模式，请在 UE 中记录初态并点击地标');
    }),health(value){lastHealth=value;queue=value.selection_queue||null;
      // Follow the server's restored picker, not a cancelled pre-restart tab ID.
      // This only attaches the status panel; it never loads a capture draft.
      if(value.busy_owner==='selection'&&/^SEL_[0-9a-f]{16}$/.test(value.selection_id||'')&&session?.id!==value.selection_id){
        session={id:value.selection_id,status:'loading',message:'正在连接当前选点窗口'};remember(session.id);void poll();
      }
      render();context.siteHealth?.(value);if(!libraryLoaded&&!libraryPending&&!libraryError&&state.connected)void loadLibrary();},
    disconnected(){lastHealth=null;render();},dispose(){disposed=true;clearInterval(timer);},poll,reloadLibrary:loadLibrary};
}
