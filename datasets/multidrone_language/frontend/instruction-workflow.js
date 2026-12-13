// One instruction input and /api/plan. Server dispatches; never a semantic-to-flight fallback.
import {download} from '/shared/core.js';
export const UI_SCHEMA = 'capture-visual-instruction-ui-v1';
const statuses = {decomposed_preview:'已生成有条件拆解（不可执行）', needs_clarification:'需要澄清', target_not_visible:'目标不可见', contract_conflict:'F/A 合同冲突', unsupported:'当前不支持', model_unavailable:'模型不可用', invalid_model_output:'模型输出未通过校验'};
const sequenceStatuses = {seed_blocked:'初始指代未解或超出单目标范围，未启动关联', association_candidate:'跨帧关联候选（身份未验证）', association_stopped:'关联证据不足，已停止', static_observation:'静态/重复观察，不计动态关联验证'};
const taskContractSchemas = new Set(['rgb-visual-semantic-task-contract-v1','rgb-visual-semantic-task-contract-v2']);
const forbiddenContractKeys = new Set(['waypoint','waypoints','world_position','world_position_ned_m','target_world_ned_m','flight_command','flight_commands','velocity','position_target','route_targets','phases','depth_m','takeoff','land']);
const canonical = value => JSON.stringify(value, function(key, item) {
  return item && !Array.isArray(item) && typeof item === 'object' ? Object.fromEntries(Object.keys(item).sort().map(k=>[k,item[k]])) : item;
});
const number = (value, name, low, high) => {
  if(value === '' || value === null || value === undefined || !Number.isFinite(Number(value)) || Number(value)<low || Number(value)>high) throw new Error(`${name} 需显式填写 ${low}–${high} 范围的数字`);
  return Number(value);
};
function assertNonExecutableTree(value) {
  const claims=new Set(['execution_authorized','grounding_verified','feasibility_verified','research_accepted',
    'independently_verified','target_identity_verified','online_tracking_verified','geometry_available']);
  const walk=node=>{
    if(Array.isArray(node)){node.forEach(walk);return;}
    if(!node||typeof node!=='object')return;
    for(const [key,child] of Object.entries(node)) {
      if(forbiddenContractKeys.has(key)||(key==='control_output'&&child!==false)||
        (claims.has(key)&&child!==false)||(['task_success','metric_geometry'].includes(key)&&child!==null))
        throw new Error('响应包含嵌套控制字段或未经验证的提权，拒绝展示/导出');
      walk(child);
    }
  };
  walk(value);
}
const aggregatePreviewStatus = values => ['unsupported','contract_conflict','needs_clarification','target_not_visible'].find(s=>values.includes(s))||'decomposed_preview';
function orderedStepStatus(step, request) {
  const i=step.intent;
  if(i.action==='unsupported'||i.target_relation==='other'||i.formation_requirement==='change_requested'||step.grounding_status==='unsupported')return 'unsupported';
  if(request.instruction_class==='A'&&i.formation_requirement!=='unconstrained')return 'contract_conflict';
  if(!request.reference_view||(request.instruction_class==='F'&&!request.formation_contract)||!request.continuation||
      (i.target_relation!=='none'&&i.relation_frame!=='reference_image')||step.grounding_status==='ambiguous')return 'needs_clarification';
  return step.grounding_status==='not_visible'?'target_not_visible':'decomposed_preview';
}
function assertLinearNodes(nodes, ids, invalid) {
  if(!Array.isArray(nodes)||nodes.length!==ids.length||nodes.some((n,i)=>n.id!==ids[i]||
      n.state!=='blocked_pending_evidence'||canonical(n.depends_on)!==canonical(i?[ids[i-1]]:[])))invalid();
}
function assertSafeTaskContract(contract, request) {
  const invalid=()=>{throw new Error('响应缺少绑定当前请求的不可执行视觉合同，拒绝展示/导出');};
  if(!contract || !taskContractSchemas.has(contract.schema) || typeof contract.contract_status!=='string' ||
      !Object.hasOwn(contract,'target_phrase') || !Object.hasOwn(contract,'target_category') ||
      !Object.hasOwn(contract,'target') || contract.instruction!==request.instruction ||
      contract.instruction_class!==request.instruction_class || canonical(contract.fleet)!==canonical(request.fleet) ||
      canonical(contract.reference_view)!==canonical(request.reference_view) ||
      canonical(contract.formation_contract)!==canonical(request.formation_contract) ||
      contract.continuation!==request.continuation || !Array.isArray(contract.semantic_steps) ||
      !contract.semantic_steps.length || !Array.isArray(contract.blocked_predicates) ||
      !Array.isArray(contract.failure_conditions) || contract.metric_geometry!==null ||
      contract.execution_authorized!==false || contract.grounding_verified!==false ||
      contract.feasibility_verified!==false || contract.research_accepted!==false ||
      contract.task_success!==null) invalid();
  const walk=value=>{
    if(Array.isArray(value)){value.forEach(walk);return;}
    if(!value || typeof value!=='object') return;
    for(const [key,child] of Object.entries(value)) {
      if(forbiddenContractKeys.has(key) || (key==='control_output' && child!==false)) invalid();
      walk(child);
    }
  };
  walk(contract);
  if(contract.semantic_steps.some(step=>!step || step.state!=='blocked_pending_evidence' || step.control_output!==false)) invalid();
  if(contract.schema==='rgb-visual-semantic-task-contract-v2') {
    const steps=contract.instruction_steps;
    if(!Array.isArray(steps)||steps.length<1||steps.length>3||steps.some((step,i)=>
      !step||step.index!==i+1||typeof step.source_text!=='string'||!step.source_text||
      !['decomposed_preview','needs_clarification','target_not_visible','unsupported','contract_conflict'].includes(step.status)||
      !['grounded','ambiguous','not_visible','unsupported'].includes(step.grounding_status)||
      !step.intent||typeof step.intent.target_phrase!=='string'||!step.source_text.includes(step.intent.target_phrase)||
      !Array.isArray(step.issues)||!Array.isArray(step.blocked_predicates))) invalid();
    if(steps.map(step=>step.source_text).join('')!==request.instruction||
       canonical(contract.target)!==canonical(steps[0].target)) invalid();
    for(const step of steps) {
      const target=step.target;
      if((step.grounding_status==='grounded')!==!!target) invalid();
      if(target && (target.identity_scope!=='single_observation_only'||target.independently_verified!==false||
        !request.fleet.includes(target.vehicle_name)||!/^c[1-9][0-9]*$/.test(target.observation_id||'')||
        !Array.isArray(target.bbox_xyxy)||target.bbox_xyxy.length!==4||
        target.bbox_xyxy.some(n=>typeof n!=='number'||!Number.isFinite(n)||n<0||n>1)||
        target.bbox_xyxy[0]>=target.bbox_xyxy[2]||target.bbox_xyxy[1]>=target.bbox_xyxy[3])) invalid();
      const intent=step.intent;
      if(intent.route_side==='unspecified') {
        if(intent.route_phrase!==null||intent.route_frame!=='unspecified') invalid();
      } else if(intent.action!=='bypass'||typeof intent.route_phrase!=='string'||
        !step.source_text.replace(intent.target_phrase,'\0').includes(intent.route_phrase)||intent.route_frame!=='reference_heading') invalid();
      if(step.status!==orderedStepStatus(step,request)||!step.blocked_predicates.length||
        step.issues.some(x=>typeof x!=='string'||!x)||step.blocked_predicates.some(x=>typeof x!=='string'||!x)||
        (step.status==='decomposed_preview')!==(step.issues.length===0))invalid();
      if(target&&request.reference_view&&target.vehicle_name!==request.reference_view.vehicle_name)invalid();
    }
    for(const key of Object.keys(steps[0].intent))if(key!=='formation_requirement'&&canonical(contract[key])!==canonical(steps[0].intent[key]))invalid();
    if(contract.source_preview_status!==aggregatePreviewStatus(steps.map(s=>s.status)))invalid();
    const base=['confirm_target','check_contract','establish_feasibility','perform_visual_action','verify_completion'];
    const ids=steps.length===1?[...base,'continue']:steps.flatMap(s=>base.map(id=>`step_${s.index}_${id}`)).concat('continue');
    assertLinearNodes(contract.semantic_steps,ids,invalid);
  } else if(Object.hasOwn(contract,'instruction_steps')) invalid();
}
function assertOrderedPreview(result, request) {
  const invalid=()=>{throw new Error('逐步目标、合同、原文覆盖或有序任务图不一致，拒绝展示/导出');};
  const c=result.task_contract, proposal=result.proposal, steps=proposal?.steps;
  if(c.schema!=='rgb-visual-semantic-task-contract-v2') {if(steps)invalid();return;}
  const contracts=c.instruction_steps;
  if(!Array.isArray(steps)||steps.length!==contracts.length||!Array.isArray(result.step_results)||
      result.step_results.length!==steps.length||c.source_preview_status!==result.status)invalid();
  const contractStatus={decomposed_preview:'ready_for_independent_gates',needs_clarification:'blocked_pending_clarification',target_not_visible:'blocked_target_not_visible'};
  if(c.contract_status!==(contractStatus[result.status]||'blocked_contract_or_model'))invalid();
  const normalizedTarget=candidate=>candidate?{observation_id:candidate.id,vehicle_name:candidate.vehicle_name,
    bbox_xyxy:candidate.bbox_xyxy,description:candidate.description,identity_scope:'single_observation_only',independently_verified:false}:null;
  steps.forEach((s,i)=>{
    const t=contracts[i], diagnostic=result.step_results[i];
    if(s.index!==i+1||s.source_text!==t.source_text||canonical(s.intent)!==canonical(t.intent)||
       s.status!==t.grounding_status||!Array.isArray(s.candidates)||s.candidates.length>16||!Array.isArray(s.ambiguities)||
       canonical(diagnostic)!==canonical({index:s.index,source_text:s.source_text,status:t.status,issues:t.issues}))invalid();
    const matches=s.candidates.filter(x=>x.matches_target===true), selected=s.candidates.find(x=>x.id===s.selected_candidate_id)||null;
    if(s.status==='grounded' ? matches.length!==1||selected!==matches[0]||s.ambiguities.length!==0 : s.selected_candidate_id!==null)invalid();
    if(canonical(normalizedTarget(selected))!==canonical(t.target))invalid();
  });
  for(const k of ['intent','candidates','selected_candidate_id'])if(canonical(proposal[k])!==canonical(steps[0][k]))invalid();
  const aggregate=['unsupported','not_visible','ambiguous'].find(s=>steps.some(x=>x.status===s))||'grounded';
  if(proposal.status!==aggregate||canonical(proposal.ambiguities)!==canonical(steps.flatMap(s=>s.ambiguities.map(x=>`第 ${s.index} 步：${x}`))))invalid();
  if(result.status!=='decomposed_preview'){if(result.graph!==null)invalid();return;}
  const graph=result.graph;
  if(!graph||graph.schema!=='guarded-visual-subtask-graph-v2'||graph.metric_geometry!==null||
      graph.composition!==(steps.length===1?'single':'sequential')||
      !Array.isArray(graph.instruction_steps)||graph.instruction_steps.length!==steps.length)invalid();
  const bindings=graph.instruction_steps;
  bindings.forEach((binding,i)=>{
    if(binding.index!==steps[i].index||binding.source_text!==steps[i].source_text||
      canonical(binding.intent)!==canonical(steps[i].intent)||
      canonical(normalizedTarget(binding.target_binding))!==canonical(contracts[i].target))invalid();
  });
  if(canonical(graph.target_binding)!==canonical(bindings[0].target_binding))invalid();
  const base=s=>['confirm_target','check_contract','establish_feasibility',`perform_${s.intent.action}`,'verify_completion'];
  const ids=steps.length===1?[...base(steps[0]),'continue']:steps.flatMap(s=>base(s).map(id=>`step_${s.index}_${id}`)).concat('continue');
  assertLinearNodes(graph.nodes,ids,invalid);
}
export function evidenceImageURL(recordId, vehicle) {
  if(!/^VIS?_[0-9a-f]{16}$/.test(recordId||'') || !/^Drone(?:[1-9]|10)$/.test(vehicle||'')) return null;
  return `/api/visual-instructions/records/${recordId}/rgb/${vehicle}.png`;
}
export function buildVisualRequest({instruction, category, count, ui}) {
  if(!instruction?.trim() || instruction.trim().length>500) throw new Error('请在上方同一指令框填写 1–500 字指令');
  if(!Number.isInteger(count)||count<1||count>10||!['F','A'].includes(category)) throw new Error('请核对机群数量与 F/A 类别');
  if(!ui || ui.schema!==UI_SCHEMA || ui.mode!=='visual') throw new Error('视觉上下文格式不正确');
  const fleet=Array.from({length:count},(_,i)=>`Drone${i+1}`);
  if(ui.reference && !fleet.includes(ui.reference)) throw new Error('参照机不在当前完整机群中');
  let source;
  if(ui.source==='live') source={type:'live_scene_rgb'};
  else if(ui.source==='replay') {
    if(!/^UI_[0-9a-f]{16}$/.test(ui.episode||'')) throw new Error('请填写已登记的回放样本 ID');
    const frame=number(ui.frame,'回放帧号',0,18000);
    if(!Number.isInteger(frame)) throw new Error('回放帧号必须是整数');
    source={type:'fpv_video',frame_index:frame};
  } else throw new Error('请选择明确的 RGB 来源');
  if(!['','hold_after_clearance','await_next_instruction'].includes(ui.continuation)) throw new Error('后续行为无效');
  let form=null;
  if(category==='F' && ui.declareFormation) {
    const yaw=number(ui.yaw,'任务参考朝向（弧度）',-Math.PI,Math.PI), tolerance=number(ui.tolerance,'槽位误差上限（米）',.001,10);
    const offsets=Object.fromEntries(fleet.map(name=>[name,['x','y','z'].map((axis,k)=>number(ui.slots?.[name]?.[k],`${name}.${axis}`,-100,100))]));
    if(new Set(Object.values(offsets).map(v=>JSON.stringify(v))).size!==count) throw new Error('具名角色不能占同一槽位');
    if([0,1,2].some(k=>Math.abs(Object.values(offsets).reduce((s,v)=>s+v[k],0))>1e-6)) throw new Error('F 槽位偏移必须以编队质心为原点（各轴偏移之和为 0）');
    form={frame:'mission_yaw_at_instruction',mission_yaw_rad:yaw,offsets_m:offsets,max_error_m:tolerance,scope:'entire_maneuver',deformation:'forbidden'};
  }
  return {schema:'rgb-grounded-instruction-request-v1',instruction:instruction.trim(),instruction_class:category,fleet,
    reference_view:ui.reference?{vehicle_name:ui.reference,camera_name:'0'}:null,formation_contract:form,
    continuation:ui.continuation||null,source};
}
export function assertSafePreview(result, request) {
  assertNonExecutableTree(result);
  if(result?.schema!=='rgb-grounded-instruction-preview-v1' || !Object.hasOwn(statuses,result.status) ||
      ['execution_authorized','grounding_verified','feasibility_verified','research_accepted'].some(k=>result[k]!==false) || result.task_success!==null ||
      canonical(result.request)!==canonical(request) || (result.graph && (result.graph.execution_authorized!==false ||
        !Array.isArray(result.graph.nodes) || result.graph.nodes.some(n=>n.state!=='blocked_pending_evidence') ||
        result.graph.execution_authorized!==false || result.graph.nodes.some(n=>n.control_output===true)))) throw new Error('响应不是绑定当前请求的不可执行预览，拒绝展示/导出');
  assertSafeTaskContract(result.task_contract,request);
  if(result.status==='decomposed_preview' && !result.graph) throw new Error('响应缺少有条件任务图');
  if(result.status!=='decomposed_preview' && result.graph)throw new Error('被阻断的指令不能携带部分成功任务图');
  assertOrderedPreview(result,request);
}
export function buildSequenceRequest(request, ui) {
  if(request.source.type!=='fpv_video' || !/^UI_[0-9a-f]{16}$/.test(ui.episode||'')) throw new Error('多帧诊断仅支持明确的历史 FPV 样本');
  const text=(ui.nextFrames||'').trim();
  if(!/^\d+(?:\s*[,，]\s*\d+)*$/.test(text)) throw new Error('请显式填写后续帧号，用逗号分隔，不含起始帧');
  const indices=[request.source.frame_index,...text.split(/[,，]/).map(x=>Number(x.trim()))];
  if(indices.length<2 || indices.length>8 || indices.some(i=>!Number.isInteger(i)||i<0||i>18000) ||
      indices.some((v,i)=>i>0&&(v<=indices[i-1]||v-indices[i-1]>15)) || indices.at(-1)-indices[0]>60) throw new Error('需总计 2–8 帧，严格递增、间隔 ≤15、总跨度 ≤60');
  return {episode_id:ui.episode,request,frame_indices:indices};
}
export function assertSafeSequence(result, raw) {
  assertNonExecutableTree(result);
  const invalid=()=>{throw new Error('序列响应不是绑定当前请求的未验证候选，拒绝展示/导出');};
  if(result?.schema!=='rgb-instruction-sequence-preview-v1' || !Object.hasOwn(sequenceStatuses,result.status) ||
      canonical(result.sequence_request)!==canonical(raw) || result.task_success!==null ||
      ['execution_authorized','grounding_verified','feasibility_verified','research_accepted','target_identity_verified','online_tracking_verified','geometry_available'].some(k=>result[k]!==false) ||
      result.initial_relation_only!==true) invalid();
  assertSafePreview(result.seed_preview,raw.request);
  if((result.seed_preview.proposal?.steps?.length||0)>1&&
    (result.status!=='seed_blocked'||result.stop_reason!=='ordered_multi_target_tracking_not_supported'))invalid();
  const frames=result.processed_frame_indices;
  if(!Array.isArray(frames)||frames.length<1||frames.length>raw.frame_indices.length||frames.some((v,i)=>v!==raw.frame_indices[i]) || !Array.isArray(result.steps) || result.steps.length!==frames.length-1) invalid();
  for(const [i,step] of result.steps.entries()) {
    if(step.frame_index!==frames[i+1]||step.target_identity_verified!==false||!['association_candidate','stopped'].includes(step.status) || step.hypothesis_id!==result.hypothesis_id) invalid();
    if(step.status==='association_candidate') {
      const b=step.bbox_xyxy;
      if(!Array.isArray(b)||b.length!==4||b.some(n=>typeof n!=='number'||!Number.isFinite(n)||n<0||n>1)||b[0]>=b[2]||b[1]>=b[3]) invalid();
    } else if(i!==result.steps.length-1) invalid();
  }
  if(result.status==='association_candidate'&&(frames.length!==raw.frame_indices.length||result.steps.some(s=>s.status!=='association_candidate'))) invalid();
  if(result.status==='seed_blocked'&&(frames.length!==1||result.steps.length!==0))invalid();
}
export function decodeVisualResponse(rawText, request, sequenceRequest=null) {
  if(typeof rawText!=='string')throw new Error('缺少原始 JSON 证据文本，拒绝展示/导出');
  const result=JSON.parse(rawText);
  if(sequenceRequest)assertSafeSequence(result,sequenceRequest);else assertSafePreview(result,request);
  return result;
}
export function assertSafeClarification(result, raw) {
  const request={scene_id:raw.scene_id,instruction_class:raw.instruction_class,instruction:raw.instruction.trim(),drone_count:raw.drone_count};
  const fields=new Set(['visual_context.source','visual_context.reference_view','visual_context.formation_contract','visual_context.continuation']);
  if(result?.schema!=='instruction-plan-clarification-v1'||result.route!=='visual_semantic'||result.status!=='needs_clarification'||
      canonical(result.request)!==canonical(request)||!Array.isArray(result.required_fields)||!result.required_fields.length||
      result.required_fields.some(k=>!fields.has(k))||!Array.isArray(result.issues)||result.issues.some(x=>typeof x!=='string')||
      ['execution_authorized','grounding_verified','feasibility_verified','research_accepted','model_invoked','observation_captured'].some(k=>result[k]!==false)||
      result.task_success!==null||result.metric_geometry!==null||'phases' in result||'graph' in result) {
    throw new Error('响应不是绑定当前指令的安全澄清，拒绝展示或执行');
  }
}
export function visualPlanContext(request, episode) {
  return {schema:'rgb-instruction-context-v1',reference_view:request.reference_view,formation_contract:request.formation_contract,
    continuation:request.continuation,source:request.source,...(request.source.type==='fpv_video'?{episode_id:episode}:{})};
}
export function semanticSummary(result) {
  const steps=result.task_contract?.instruction_steps;
  if(steps?.length)return steps.map(s=>`第 ${s.index} 步「${s.source_text}」：${s.intent.action} → ${s.intent.target_phrase}（${s.intent.target_category}）；目标关系 ${s.intent.target_relation}，绕行侧 ${s.intent.route_side}；${statuses[s.status]||s.status}`).join('\n')+
    '\n步骤按原文排序；候选编号仅在各自步骤内有效。目标在左边不等于从左边绕行。';
  const intent=result.proposal?.intent, c=result.task_contract;
  return `动作：${c?.action??intent?.action??'未绑定'}；目标：${c?.target_phrase??intent?.target_phrase??'未绑定'}（${c?.target_category??intent?.target_category??'未绑定'}）；目标关系：${c?.target_relation??intent?.target_relation??'未绑定'}；绕行方向：${c?.route_side??intent?.route_side??'未绑定'}。目标在左边不等于从左边绕行。`;
}
export function candidateOverlays(result) {
  const p=result.proposal;
  if(!p)return [];
  const steps=p.steps||[{index:1,...p}];
  return steps.flatMap(step=>(step.candidates||[]).map(candidate=>({...candidate,step_index:step.index,
    label:`第 ${step.index} 步 / ${candidate.id}`,target_phrase:step.intent.target_phrase})));
}
export function initInstructionWorkflow({$, state, api, invalidatePlan}) {
  let pending=false, planPending=false, epoch=0, latest=null, health=null, liveIdentity=null, visualRoute=false, contextOpened=false, boundInput=null, multipleTargets=false;
  const category=()=>document.querySelector('input[name=category]:checked').value;
  const active=()=>visualRoute;
  const inputKey=()=>canonical([$('instruction').value,category(),$('droneCount').valueAsNumber,$('scene').value]);
  const el=(tag,value)=>{const n=document.createElement(tag);n.textContent=value;return n;};
  const slots=()=>Object.fromEntries([...$('semanticSlots').children].map(row=>[row.dataset.vehicle,[...row.querySelectorAll('input')].map(i=>i.value)]));
  function context() {return {schema:UI_SCHEMA,mode:'visual',source:$('semanticSource').value,episode:$('semanticEpisode').value.trim(),frame:$('semanticFrame').value,nextFrames:$('semanticNextFrames').value,
    reference:$('semanticReference').value,continuation:$('semanticContinuation').value,declareFormation:$('semanticDeclareF').checked,yaw:$('semanticYaw').value,tolerance:$('semanticTolerance').value,slots:slots()};}
  function renderFleet() {
    const n=$('droneCount').valueAsNumber, old=slots(), ref=$('semanticReference').value;
    $('semanticReference').replaceChildren(Object.assign(el('option','未指定（需澄清）'),{value:''}));$('semanticSlots').replaceChildren();
    if(!Number.isInteger(n)||n<1||n>10) return;
    for(let i=1;i<=n;i++) {
      const name=`Drone${i}`, option=el('option',`${name} · 机载相机 0`);option.value=name;$('semanticReference').append(option);
      const row=el('div','');row.className='spawn-row';row.dataset.vehicle=name;row.append(el('span',name));
      ['x','y','z'].forEach((axis,k)=>{const input=document.createElement('input');input.type='number';input.step='any';input.min='-100';input.max='100';input.value=old[name]?.[k]??'';input.setAttribute('aria-label',`${name} F槽位 ${axis}`);row.append(input);});
      $('semanticSlots').append(row);
    }
    $('semanticReference').value=ref;
  }
  function sync() {
    const visual=active(), canOperate=!window.consoleIdentity||['admin','operator'].includes(window.consoleIdentity.role);
    $('semanticControls').hidden=!contextOpened;$('semanticControls').disabled=!contextOpened;
    $('scriptCaptureFields').disabled=visual;$('scriptCaptureFields').hidden=visual;
    $('semanticReplay').hidden=$('semanticSource').value!=='replay';
    $('semanticSequenceButton').disabled=!visual||$('semanticSource').value!=='replay'||pending||planPending||!state.connected||!!state.anyBusy||multipleTargets;
    $('semanticSequenceButton').title=multipleTargets?'当前关联器只支持单目标，不能用第一步跟踪替代整条多动作验证':'';
    $('semanticFormation').hidden=category()!=='F';$('semanticFormationValues').disabled=!$('semanticDeclareF').checked||category()!=='F';
    $('semanticResult').hidden=!contextOpened;
    // Read-only users may edit and preview, but never operate a scene/collection.
    $('missionFields').disabled=!!state.anyBusy&&!visual&&!pending&&!planPending;
    $('startMission').disabled=visual||pending||planPending||!state.connected||state.anyBusy||!canOperate;
    $('prepareScene').disabled=$('startMission').disabled;
    $('planButton').textContent='解析计划';
    $('planButton').disabled=pending||planPending||!state.connected||!!state.anyBusy;
    $('semanticDownload').disabled=!latest||pending;
    $('semanticSourceStatus').textContent=$('semanticSource').value==='live'
      ? `实际来源：本服务当前场景 ${health?.scene?.scene_id||'无'} / ${health?.scene?.status||'未知'}，${health?.scene?.drone_count??'?'} 架；并非左侧场景选择框。须已暂停、完整机群一致；本入口不启动/切换场景、不飞行。`
      : '只读回放所填样本与帧号的全部机载 RGB；不使用第三视角。视频帧不是原生同步采集包。';
  }
  function invalidate() {
    if(boundInput!==inputKey())visualRoute=false;
    boundInput=inputKey();
    epoch++;latest=null;multipleTargets=false;$('semanticEvidence').replaceChildren();$('semanticDetails').hidden=true;$('semanticSequenceDetails').hidden=true;$('semanticDownload').disabled=true;
    $('semanticMessage').textContent='待解析。修改指令、来源或合同后，旧结果失效；不默认参照机、编队或后续行为。';
    if(active())$('planPreview').textContent='待解析 RGB 视觉指令（不是飞行计划）';
    sync();
  }
  function requestData() {return buildVisualRequest({instruction:$('instruction').value,category:category(),count:$('droneCount').valueAsNumber,ui:context()});}
  function clarify(result, raw) {
    assertSafeClarification(result,raw);contextOpened=true;visualRoute=true;boundInput=inputKey();sync();
    $('semanticMessage').textContent=result.issues.join(' ');$('planPreview').textContent=result.message+' '+result.issues.join(' ');
  }
  function readyContext() {return !!($('semanticReference').value&&$('semanticContinuation').value&&
    (category()!=='F'||$('semanticDeclareF').checked)&&($('semanticSource').value!=='replay'||($('semanticEpisode').value&&$('semanticFrame').value!=='')));}
  async function preview(sequence=false, planRaw=null) {
    if(!active())throw new Error('请先使用原解析按钮确认本条指令需要的上下文');
    if(pending)throw new Error('视觉拆解正在运行，请勿重复提交');
    if(!state.connected||state.anyBusy)throw new Error('服务未连接或被其他作业占用');
    if($('semanticSource').value==='live' && window.consoleIdentity&&!['admin','operator'].includes(window.consoleIdentity.role))throw new Error('实时取帧需要 operator/admin；读取权限可用回放');
    invalidate();const version=epoch, request=requestData(), ui=context(), key=canonical({request,ui,scene:$('scene').value});
    const sequenceRequest=sequence?buildSequenceRequest(request,ui):null;
    pending=true;sync();$('semanticMessage').textContent='正在读取机载 RGB 并运行本地模型；不会执行飞行，请等待。';
    try {
      const body=sequence?sequenceRequest:{...planRaw,visual_context:visualPlanContext(request,ui.episode)};
      const responseText=await api(sequence?'/api/visual-instructions/sequence-preview':'/api/plan',{method:'POST',body:JSON.stringify(body),signal:AbortSignal.timeout(300000)},true);
      if(epoch!==version||!active()||key!==canonical({request:requestData(),ui:context(),scene:$('scene').value})) throw new Error('推理期间参数/场景已变化，结果已丢弃，请重新解析');
      const response=decodeVisualResponse(responseText,request,sequenceRequest);
      // Parse only for rendering/guards; never reserialize nanosecond timestamps.
      latest=responseText;const result=sequence?response.seed_preview:response;
      multipleTargets=(result.proposal?.steps?.length||0)>1;
      const message=sequence?sequenceStatuses[response.status]:statuses[result.status];
      $('semanticMessage').textContent=message;$('planPreview').textContent=message;
      $('semanticSequenceDetails').hidden=!sequence;
      if(sequence) {
        $('semanticSequenceSummary').textContent=`已处理帧：${response.processed_frame_indices.join(' → ')}；${response.stop_reason||'未触发停止条件'}。身份仍未验证；不逐帧重新按“左侧”换目标，不自动恢复，不执行飞行。`;
        $('semanticSequenceSteps').replaceChildren(...response.steps.map(step=>el('li',`帧 ${step.frame_index}：${step.status}；${step.reason||'仅局部特征关联候选'}；身份未验证`)));
      }
      $('semanticIssues').replaceChildren(...(result.issues||[]).map(issue=>el('li',issue)));
      const contract=result.task_contract;
      $('semanticIntent').textContent=semanticSummary(result);
      const semanticNodes=contract?.semantic_steps||result.graph?.nodes||[];
      $('semanticNodes').replaceChildren(...semanticNodes.map(node=>el('li',`${node.description||node.id}｜前置证据：${(node.requires||[]).join('、')}｜${node.state}`)));
      const f=result.formation_verification;
      $('semanticContractStatus').textContent=`语义合同：${contract.contract_status}；F 状态：${contract.formation_status}；execution_authorized=false；grounding_verified=false；feasibility_verified=false；research_accepted=false；阻断谓词：${contract.blocked_predicates.join('、')}。${f?`当前快照：${f.status}；${(f.issues||[]).join('；')}。`:''} 不证明飞行安全或任务成功。`;
      renderEvidence(response,result);
      $('semanticRaw').textContent=responseText;$('semanticDetails').hidden=false;
    } catch(error) {if(epoch===version){latest=null;$('semanticDetails').hidden=true;$('semanticMessage').textContent=error.message;$('planPreview').textContent='视觉预览未生成：'+error.message;}throw error;}
    finally {pending=false;sync();}
  }
  function renderEvidence(response, result) {
    const host=$('semanticEvidence');host.replaceChildren();
    const id=response.diagnostic_record_id||result.diagnostic_record_id;
    if(!id){host.append(el('p','这条历史预览未保存可显示的输入图；请重新解析以绑定 RGB 证据。'));return;}
    host.append(el('p',`本次输入 · ${id}。仅框选参照图中的候选；其余相机不宣称已完成跨机目标关联。候选框不等于已核实目标或航点。`));
    const grid=el('div','');grid.className='semantic-evidence-grid';host.append(grid);
    for(const name of result.request.fleet) {
      const src=evidenceImageURL(id,name);if(!src)continue;
      const figure=el('figure',''),view=el('div',''),image=el('img','');view.className='semantic-evidence-image';
      image.alt=`${name} 相机0的本次 RGB 输入`;image.src=src;
      image.addEventListener('error',()=>{view.replaceChildren(el('p','RGB 证据读取或完整性校验失败；不能用其他帧替代。'));});
      view.append(image);figure.append(view);
      for(const candidate of candidateOverlays(result)) {
        const b=candidate.bbox_xyxy;
        if(candidate.vehicle_name!==name||!Array.isArray(b)||b.length!==4||b.some(n=>typeof n!=='number'||!Number.isFinite(n)||n<0||n>1)||b[0]>=b[2]||b[1]>=b[3])continue;
        const box=el('div','');box.className='semantic-candidate-box';
        box.dataset.step=String(candidate.step_index);
        box.style.left=`${b[0]*100}%`;box.style.top=`${b[1]*100}%`;
        box.style.width=`${(b[2]-b[0])*100}%`;box.style.height=`${(b[3]-b[1])*100}%`;
        const label=el('span',candidate.label);label.className='semantic-candidate-label';box.append(label);
        box.title=`${candidate.label} · ${candidate.target_phrase} · 未独立验证`;view.append(box);
      }
      figure.append(el('figcaption',`${name} / camera 0${result.request.reference_view?.vehicle_name===name?' · 指令参照图':''} · ${result.request.source.type==='live_scene_rgb'?'原生 RGB 快照':'历史 RGB 回放，非在线推理'}`));grid.append(figure);
    }
  }
  function restoreDraft(request) {
    const data=request.visual_instruction_ui;
    if(data && (data.schema!==UI_SCHEMA||data.mode!=='visual'))throw new Error('视觉草稿 schema 不受支持');
    contextOpened=!!data;visualRoute=false;boundInput=null;
    $('semanticSource').value=data?.source||'live';$('semanticEpisode').value=data?.episode||'';$('semanticFrame').value=data?.frame??'';$('semanticNextFrames').value=data?.nextFrames??'';
    $('semanticContinuation').value=data?.continuation||'';$('semanticDeclareF').checked=data?.declareFormation===true;
    $('semanticYaw').value=data?.yaw??'';$('semanticTolerance').value=data?.tolerance??'';
    renderFleet();$('semanticReference').value=data?.reference||'';
    for(const row of $('semanticSlots').children)[...row.querySelectorAll('input')].forEach((input,k)=>{input.value=data?.slots?.[row.dataset.vehicle]?.[k]??'';});
    boundInput=inputKey();visualRoute=!!data;invalidatePlan();
  }
  $('droneCount').addEventListener('change',renderFleet);
  $('semanticSequenceButton').addEventListener('click',()=>{preview(true).catch(e=>{$('semanticMessage').textContent=e.message;});});
  $('semanticDownload').addEventListener('click',()=>{if(latest&&!pending)download(latest,'visual-instruction-diagnostic.json');});
  renderFleet();sync();
  api('/api/visual-instructions/status').then(s=>{$('semanticModel').textContent=`本地模型 ${s.model_id}；权重${s.weights_present?'文件存在（推理时仍校验哈希）':'不完整'}。图像不上传。`;}).catch(e=>{$('semanticModel').textContent='模型状态不可用：'+e.message;});
  return {active,preview,invalidate,sync,restoreDraft,clarify,readyContext,
    setPlanPending(value){planPending=value;sync();},
    acceptScript(){visualRoute=false;contextOpened=false;invalidate();sync();},
    exportDraft:()=>contextOpened?{visual_instruction_ui:context()}:{},
    update(value){const identity=JSON.stringify([value.scene?.status,value.scene?.pid,value.scene?.settings]);if(liveIdentity!==null && identity!==liveIdentity && active() && $('semanticSource').value==='live')invalidatePlan();liveIdentity=identity;health=value;sync();}};
}
