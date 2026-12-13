import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const code=fs.readFileSync(new URL('../../frontend/instruction-workflow.js',import.meta.url),'utf8').replace(/^import .*;\n/m,'').replaceAll('export ','');
const c={};vm.runInNewContext(code+'\nglobalThis.test={buildVisualRequest,assertSafePreview,UI_SCHEMA,buildSequenceRequest,assertSafeSequence,evidenceImageURL,decodeVisualResponse,assertSafeClarification,visualPlanContext};',c);
const {buildVisualRequest,assertSafePreview,UI_SCHEMA}=c.test;
const ui={schema:UI_SCHEMA,mode:'visual',source:'live',episode:'',frame:'',reference:'',continuation:'',declareFormation:false,yaw:'',tolerance:'',slots:{}};
const input={instruction:'编队绕过左侧房屋',category:'F',count:3,ui};
const r=buildVisualRequest(input);
for(const k of ['reference_view','formation_contract','continuation'])assert.equal(r[k],null);
assert.equal(r.source.type,'live_scene_rgb');
assert.throws(()=>buildVisualRequest({...input,ui:{...ui,declareFormation:true}}),/显式填写/);
const declared={...ui,declareFormation:true,yaw:'0',tolerance:'0.2',slots:{Drone1:['0','-3','0'],Drone2:['0','0','0'],Drone3:['0','3','0']}};
assert.equal(buildVisualRequest({...input,ui:declared}).formation_contract.max_error_m,.2);
assert.equal(buildVisualRequest({...input,category:'A',ui:declared}).formation_contract,null);
assert.throws(()=>buildVisualRequest({...input,count:2.5}));
assert.throws(()=>buildVisualRequest({...input,ui:{...ui,reference:'Drone99'}}));
assert.throws(()=>buildVisualRequest({...input,ui:{...ui,source:'replay',episode:'UI_0123456789abcdef',frame:''}}));
assert.throws(()=>buildVisualRequest({...input,ui:{...ui,source:'replay',episode:'../../bad',frame:'0'}}));
assert.equal(buildVisualRequest({...input,ui:{...ui,source:'replay',episode:'UI_0123456789abcdef',frame:'0'}}).source.frame_index,0);
assert.throws(()=>buildVisualRequest({...input,ui:{...declared,yaw:'Infinity'}}));
assert.throws(()=>buildVisualRequest({...input,ui:{...declared,slots:{...declared.slots,Drone3:['0','0','0']}}}),/同一槽位/);
const result={schema:'rgb-grounded-instruction-preview-v1',status:'decomposed_preview',request:r,execution_authorized:false,grounding_verified:false,feasibility_verified:false,research_accepted:false,task_success:null,
  task_contract:{schema:'rgb-visual-semantic-task-contract-v1',version:'test',source_preview_status:'decomposed_preview',contract_status:'ready_for_independent_gates',instruction:r.instruction,instruction_class:r.instruction_class,fleet:r.fleet,reference_view:r.reference_view,action:'bypass',target_phrase:'左侧房屋',target_category:'building',target:null,target_relation:'left',relation_frame:'reference_image',route_side:'unspecified',route_frame:'unspecified',route_phrase:null,formation_status:'missing',formation_contract:null,continuation:null,semantic_steps:[{id:'confirm_target',description:'确认目标',requires:['rgb_target_confirmation'],state:'blocked_pending_evidence',control_output:false}],blocked_predicates:[],failure_conditions:[],metric_geometry:null,execution_authorized:false,grounding_verified:false,feasibility_verified:false,task_success:null,research_accepted:false},
  graph:{execution_authorized:false,nodes:[{state:'blocked_pending_evidence'}]}};
assertSafePreview(result,r);
for(const k of ['execution_authorized','grounding_verified','feasibility_verified','research_accepted','task_success'])assert.throws(()=>assertSafePreview({...result,[k]:true},r));
assert.throws(()=>assertSafePreview({...result,request:{...r,instruction:'其他'}},r));
assert.throws(()=>assertSafePreview({...result,graph:{execution_authorized:false,nodes:[{state:'ready'}]}},r));
console.log('PASS: explicit context, no invented formation/reference, F/A separation, bounded replay selection, fail-closed preview binding and graph guards');
const {buildSequenceRequest,assertSafeSequence,evidenceImageURL}=c.test;
const replayUi={...ui,source:'replay',episode:'UI_0123456789abcdef',frame:'0',nextFrames:'5,10,15'};
const replay=buildVisualRequest({...input,ui:replayUi});
const sequence=buildSequenceRequest(replay,replayUi);
assert.equal(JSON.stringify(sequence.frame_indices),'[0,5,10,15]');
for(const text of ['',',1','0','-1','1.5','16','5,5','5,3','15,30,45,60,61','1,2,3,4,5,6,7,8'])assert.throws(()=>buildSequenceRequest(replay,{...replayUi,nextFrames:text}));
assert.throws(()=>buildSequenceRequest(r,replayUi));
const sequenceResult={schema:'rgb-instruction-sequence-preview-v1',status:'association_candidate',sequence_request:sequence,
  seed_preview:{...result,request:replay},execution_authorized:false,grounding_verified:false,feasibility_verified:false,research_accepted:false,
  target_identity_verified:false,online_tracking_verified:false,geometry_available:false,task_success:null,initial_relation_only:true,
  processed_frame_indices:[0,5,10,15],hypothesis_id:'synthetic',steps:[5,10,15].map(frame_index=>({frame_index,status:'association_candidate',
    hypothesis_id:'synthetic',target_identity_verified:false,bbox_xyxy:[.1,.1,.5,.8]}))};
assertSafeSequence(sequenceResult,sequence);
for(const key of ['execution_authorized','grounding_verified','feasibility_verified','research_accepted','target_identity_verified','online_tracking_verified','geometry_available','task_success'])assert.throws(()=>assertSafeSequence({...sequenceResult,[key]:true},sequence));
assert.throws(()=>assertSafeSequence({...sequenceResult,sequence_request:{...sequence,episode_id:'UI_ffffffffffffffff'}},sequence));
assert.throws(()=>assertSafeSequence({...sequenceResult,processed_frame_indices:[0,5]},sequence));
assert.throws(()=>assertSafeSequence({...sequenceResult,steps:sequenceResult.steps.map(s=>({...s,target_identity_verified:true}))},sequence));
assert.throws(()=>assertSafeSequence({...sequenceResult,steps:sequenceResult.steps.map(s=>({...s,bbox_xyxy:[0,0,NaN,1]}))},sequence));
console.log('PASS: explicit bounded sequence, fixed source/context, guarded seed graph and unverified identity, invalid/unsafe response refusal');

// Evidence URLs are same-origin allowlisted record/vehicle paths, never model URLs.
assert.equal(c.test.evidenceImageURL('VI_0123456789abcdef','Drone1'),'/api/visual-instructions/records/VI_0123456789abcdef/rgb/Drone1.png');
assert.equal(c.test.evidenceImageURL('../VI_0123456789abcdef','Drone1'),null);
assert.equal(c.test.evidenceImageURL('VI_0123456789abcdef','overview'),null);
console.log('PASS: same-origin bounded image evidence URLs');

// Preserve HTTP JSON for exports; JSON.parse is only for display and safety checks.
const wire=JSON.stringify({...result,simulation_timestamp_ns:'EXACT_NS_TOKEN'}).replace('"EXACT_NS_TOKEN"','1793288507341870592');
const decoded=c.test.decodeVisualResponse(wire,r);
assert.equal(decoded.status,'decomposed_preview');
assert(wire.includes('1793288507341870592'));
assert(!JSON.stringify(decoded).includes('1793288507341870592'),'fixture must exercise JS precision loss');
assert.throws(()=>c.test.decodeVisualResponse(result,r));
assert.throws(()=>c.test.decodeVisualResponse('{invalid',r));
assert.throws(()=>c.test.decodeVisualResponse(JSON.stringify({...result,execution_authorized:true}),r));
assert.equal(c.test.decodeVisualResponse(JSON.stringify(sequenceResult),sequence.request,sequence).status,'association_candidate');
assert.match(code,/latest=responseText/);
assert.match(code,/semanticRaw'\)\.textContent=responseText/);
console.log('PASS: raw JSON retained for display/export; parsed values still pass request and nonexecution gates');

// Automatic dispatch preflight is also nonexecuting and bound to common input.
const common={scene_id:'citysample',instruction_class:'F',instruction:'编队绕过左侧房屋',drone_count:3};
const clarify={schema:'instruction-plan-clarification-v1',route:'visual_semantic',status:'needs_clarification',request:common,
  required_fields:['visual_context.reference_view'],issues:['请指定参照图'],execution_authorized:false,
  grounding_verified:false,feasibility_verified:false,research_accepted:false,model_invoked:false,observation_captured:false,
  task_success:null,metric_geometry:null};
c.test.assertSafeClarification(clarify,common);
for(const k of ['execution_authorized','model_invoked','observation_captured','grounding_verified','feasibility_verified','research_accepted'])assert.throws(()=>c.test.assertSafeClarification({...clarify,[k]:true},common));
assert.throws(()=>c.test.assertSafeClarification({...clarify,phases:[]},common));
assert.throws(()=>c.test.assertSafeClarification({...clarify,request:{...common,instruction:'别的指令'}},common));
assert.throws(()=>c.test.assertSafeClarification({...clarify,required_fields:['flight']},common));
const ctx=c.test.visualPlanContext(replay,'UI_0123456789abcdef');
assert.equal(ctx.episode_id,'UI_0123456789abcdef');assert.equal(ctx.source.frame_index,0);
assert.equal(c.test.visualPlanContext(r,'UI_0123456789abcdef').episode_id,undefined);
assert(!fs.readFileSync(new URL('../../frontend/index.html',import.meta.url),'utf8').includes('id="instructionMode"'));
console.log('PASS: automatic /api/plan clarification binding, no execution, explicit replay context and no mode selector');
