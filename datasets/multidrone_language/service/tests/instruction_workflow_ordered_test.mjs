// Synthetic backend -> UI compatibility/security tests, not perception accuracy.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
const root=fileURLToPath(new URL('../../',import.meta.url));
const python=process.env.VISUAL_TEST_PYTHON||'python3';
const fixture=JSON.parse(execFileSync(python,['-c',`
import json
from test_visual_instruction_ordered import ordered_case
from test_visual_instruction import observation, FixtureBackend
from visual_instruction_stages import combine_steps
from visual_instruction import decompose
out=[]
for mode, count, blocked in [('F',2,None),('A',3,None),('F',2,'not_visible'),('F',2,'ambiguous'),('A',2,'formation')]:
    r,p=ordered_case(mode,count)
    if blocked in ('not_visible','ambiguous'):
        p['steps'][1].update(status=blocked,candidates=[],selected_candidate_id=None,ambiguities=['synthetic blocker'])
    if blocked=='formation': p['steps'][1]['intent']['formation_requirement']='maintain_current'
    out.append(decompose(r,observation(),FixtureBackend(combine_steps(p['steps']))))
print(json.dumps(out,ensure_ascii=False))
`],{cwd:root,encoding:'utf8',env:{...process.env,PYTHONDONTWRITEBYTECODE:'1',PYTHONPATH:`${root}/service:${root}/service/tests`}}));
const code=fs.readFileSync(new URL('../../frontend/instruction-workflow.js',import.meta.url),'utf8').replace(/^import .*;\n/m,'').replaceAll('export ','');
const c={};vm.runInNewContext(code+'\nglobalThis.test={assertSafePreview,semanticSummary,candidateOverlays,assertSafeSequence,decodeVisualResponse};',c);
const {assertSafePreview,semanticSummary,candidateOverlays,assertSafeSequence}=c.test;
for(const result of fixture)assertSafePreview(result,result.request);
const result=fixture[0], request=result.request;
assert.equal(fixture[2].status,'target_not_visible');assert.equal(fixture[3].status,'needs_clarification');assert.equal(fixture[4].status,'contract_conflict');
assert.match(semanticSummary(result),/第 1 步.*绕过左侧房屋/);
assert.match(semanticSummary(result),/第 2 步.*观察车辆/);
assert.match(semanticSummary(fixture[2]),/目标不可见/);
const overlays=candidateOverlays(result);
assert.equal(overlays.length,2);assert.equal(overlays[0].id,'c1');assert.equal(overlays[1].id,'c1');
assert.notEqual(overlays[0].label,overlays[1].label);assert.notDeepEqual(overlays[0].bbox_xyxy,overlays[1].bbox_xyxy);
const mutations=[
  r=>r.task_contract.instruction_steps.pop(),
  r=>r.proposal.steps.reverse(),
  r=>r.task_contract.instruction_steps[1].source_text='观察房屋',
  r=>r.task_contract.instruction_steps[1].target=r.task_contract.instruction_steps[0].target,
  r=>r.task_contract.instruction_steps[1].status='target_not_visible',
  r=>r.step_results[1].status='needs_clarification',
  r=>r.task_contract.semantic_steps[5].depends_on=[],
  r=>r.graph.nodes[5].depends_on=[],
  r=>r.graph.instruction_steps[1].target_binding=r.graph.instruction_steps[0].target_binding,
  r=>r.graph.instruction_steps[1].extra={execution_authorized:true},
  r=>r.graph.nodes[0].extra={feasibility_verified:true},
  r=>r.task_contract.instruction_steps[1].target.independently_verified=true,
  r=>r.task_contract.instruction_steps[1].extra={waypoints:[]},
  r=>r.task_contract.instruction_steps[1].extra={control_output:{move:'left'}},
  r=>r.proposal.steps[1].extra={research_accepted:true},
  r=>r.task_contract.contract_status='flight_ready',
  r=>r.task_contract.schema='rgb-visual-semantic-task-contract-v1',
  r=>r.proposal.steps[1].candidates.push({...r.proposal.steps[1].candidates[0],id:'c2'}),
  r=>r.proposal.ambiguities=['lost second step'],
];
for(const [i,mutate] of mutations.entries()){
  const changed=structuredClone(result);mutate(changed);
  assert.throws(()=>assertSafePreview(changed,request),undefined,`mutation ${i} must be rejected`);
}
const partial=structuredClone(fixture[2]);partial.graph=result.graph;
assert.throws(()=>assertSafePreview(partial,partial.request));
const raw={episode_id:'UI_0123456789abcdef',request,frame_indices:[0,5]};
const seq={schema:'rgb-instruction-sequence-preview-v1',status:'seed_blocked',sequence_request:raw,seed_preview:result,
  stop_reason:'ordered_multi_target_tracking_not_supported',processed_frame_indices:[0],steps:[],initial_relation_only:true,
  execution_authorized:false,grounding_verified:false,feasibility_verified:false,research_accepted:false,target_identity_verified:false,
  online_tracking_verified:false,geometry_available:false,task_success:null};
assertSafeSequence(seq,raw);
assert.throws(()=>assertSafeSequence({...seq,status:'association_candidate'},raw));
assert.throws(()=>assertSafeSequence({...seq,processed_frame_indices:[0,5]},raw));
console.log(`PASS: ${fixture.length} real backend synthetic responses accepted; ordered display/step-scoped candidates; ${mutations.length} tampering cases rejected; blocked later steps and no partial multi-target tracking`);
