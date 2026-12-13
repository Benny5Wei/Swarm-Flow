// Offline regressions: server-owned landmark resolution, unchanged collection contracts.
const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const root=path.resolve(__dirname,'../..');
const source=fs.readFileSync(path.join(root,'frontend/app.js'),'utf8');
const clone=value=>JSON.parse(JSON.stringify(value));
const instruction='3架无人机三角编队起飞4米，飞向长椅，悬停3秒，返回出生点，然后落地。';
function request(){return {scene_id:'citysample',instruction_class:'F',instruction,drone_count:3,spawn_positions_ned_m:[0,3,6].map((y,i)=>({vehicle_name:`Drone${i+1}`,x:-118,y,z:4.5})),safety_confirmed:true,capture:{fpv_native_resolution:'1920×1080',third_person_native_resolution:'1920×1080',min_fps:30,retain_raw_frames:false,review_required:true,obstacle_avoidance_enabled:true}};}
function plan(){return {phases:[{name:'起飞'},{name:'前往地标'},{name:'返回落地'}],warnings:['保留服务端路径警告'],instruction_resolution:{schema:'known-map-landmark-instruction-v1',destination_phrase_zh:'长椅',landmark_id:'citysample.bench.test',goal_world_ned_xy_m:[12.25,-34.5],goal_reference:'formation_centroid_xy',drone_count:3,formation:'三角',takeoff_height_m:4,numeric_instruction:'服务端数值指令（仅执行用）',resolution_sha256:'a'.repeat(64),target_framing:{enabled:true},arrival_verified:false}};}
function mount(response=plan()){
  class Element{
    constructor(tag='div'){this.tag=tag;this.children=[];this.value='';this.checked=false;this.disabled=false;this._text='';}
    get textContent(){return this._text+this.children.map(c=>c.textContent).join('\n');}
    set textContent(value){this._text=String(value);this.children=[];}
    set innerHTML(value){throw new Error('Preview must use textContent, not HTML');}
    append(...items){this.children.push(...items);}
    replaceChildren(...items){this._text='';this.children=[...items];}
  }
  const elements=Object.fromEntries(['planPreview','planButton','safety','missionFields','instruction'].map(id=>[id,new Element()]));
  elements.safety.checked=true;elements.instruction.value=instruction;
  const raw=request(),calls=[],toasts=[],plans=[];
  const state={plan:null,planKey:'',connected:true};
  const context={state,$:id=>elements[id],payload:()=>raw,document:{createElement:tag=>new Element(tag)},
    text:(tag,value,cls='')=>{const e=new Element(tag);e.textContent=value;e.className=cls;return e;},
    post:async (url,body)=>{calls.push({url,body:clone(body)});return url==='/api/plan'?response:{id:'offline-test'};},
    toast:message=>toasts.push(message),refresh:async()=>{},consoleTools:{plan:p=>plans.push(p),invalidate:()=>{}}};
  vm.createContext(context);
  vm.runInContext(source.slice(source.indexOf('function invalidatePlan('),source.indexOf('function setTab('))+'\n'+source.slice(source.indexOf('async function submit('),source.indexOf('function handle(')),context);
  return {context,elements,raw,calls,toasts,plans,state};
}

test('retired landmark panel and RGB task inputs cannot be mounted by the collection page',()=>{
  const html=fs.readFileSync(path.join(root,'frontend/index.html'),'utf8');
  assert.doesNotMatch(source+html,/landmarkHub|landmarkTarget|landmarkFormation|landmarkTask|nativePreset|visualEnabled|visualTaskSpec|纯 RGB 静态标记视觉|静态 RGB 观察任务/);
  assert.doesNotMatch(fs.readFileSync(path.join(root,'frontend/styles.css'),'utf8'),/\.landmark-hub/);
  assert.equal(fs.existsSync(path.join(root,'frontend/landmark-hub.source.js')),false);
});

test('preview displays backend landmark, coordinates, formation and phases without rewriting the form',async()=>{
  const h=mount(),before=clone(h.raw);await h.context.preview();
  const content=h.elements.planPreview.textContent;
  for(const value of ['长椅','citysample.bench.test','NED XY (12.25, -34.5)','队伍质心','机数：3','编队：三角','相对运行时地面，非绝对 Z','服务端数值指令（仅执行用）','保留服务端路径警告','不是 RGB 识别','预览不代表已到达','不保证无遮挡'])assert.ok(content.includes(value),value);
  assert.deepEqual(h.elements.planPreview.children[0].children.map(e=>e.textContent),['起飞','前往地标','返回落地']);
  assert.deepEqual(h.raw,before);assert.equal(h.elements.instruction.value,instruction);assert.equal(h.elements.safety.checked,true);
  assert.deepEqual(h.calls,[{url:'/api/plan',body:before}]);assert.equal(h.plans.length,1);
  assert.equal(h.elements.planButton.disabled,false);
  await h.context.preview();assert.equal(h.calls.length,1); // Existing cache behavior.
});

test('single-vehicle A preview does not invent a formation or absolute height',async()=>{
  const response=plan();Object.assign(response.instruction_resolution,{goal_reference:'single_vehicle',drone_count:1,formation:null});
  const h=mount(response);h.raw.instruction_class='A';h.raw.drone_count=1;await h.context.preview();
  assert.match(h.elements.planPreview.textContent,/参考：单机/);
  assert.match(h.elements.planPreview.textContent,/机数：1 · 编队：未指定/);
  assert.equal(h.raw.instruction_class,'A');
});

test('backend text is displayed literally, not parsed as markup',async()=>{
  const response=plan();response.instruction_resolution.destination_phrase_zh='<img src=x onerror=alert(1)>';
  const h=mount(response);await h.context.preview();
  assert.ok(h.elements.planPreview.textContent.includes('<img src=x onerror=alert(1)>'));
});

test('normal submission preserves original instruction and adds only the server fingerprint',async()=>{
  const h=mount();await h.context.preview();const before=clone(h.raw);await h.context.submit();
  assert.deepEqual(h.calls[1],{url:'/api/collections',body:{...before,landmark_resolution_sha256:'a'.repeat(64)}});
  assert.deepEqual(h.raw,before);assert.equal(h.elements.missionFields.disabled,true);
});

test('scene preparation retains its existing endpoint and fingerprint',async()=>{
  const h=mount();await h.context.preview();await h.context.submit(true);
  assert.equal(h.calls[1].url,'/api/scene/start');assert.equal(h.calls[1].body.landmark_resolution_sha256,'a'.repeat(64));
  assert.equal(h.calls[1].body.instruction,instruction);
});

test('numeric plans keep existing preview and submit payload without landmark fields',async()=>{
  const h=mount({phases:[{name:'普通数值航段'}],warnings:['原有警告']});await h.context.preview();await h.context.submit();
  assert.equal(h.elements.planPreview.textContent,'普通数值航段\n原有警告');
  assert.deepEqual(h.calls[1],{url:'/api/collections',body:clone(h.raw)});
});

test('first submit only previews; invalidation removes coordinates, fingerprint and safety confirmation',async()=>{
  const h=mount();await h.context.submit();assert.deepEqual(h.calls.map(c=>c.url),['/api/plan']);
  h.context.invalidatePlan({target:{id:'instruction'}});
  assert.equal(h.state.plan,null);assert.equal(h.state.planKey,'');assert.equal(h.elements.safety.checked,false);
  assert.equal(h.elements.planPreview.textContent,'待解析计划');
  await h.context.submit();assert.deepEqual(h.calls.map(c=>c.url),['/api/plan','/api/plan']);
});

test('stale responses and duplicate previews cannot populate a usable plan',async()=>{
  const h=mount();let resolve;h.context.post=()=>new Promise(done=>{resolve=done;});
  const pending=h.context.preview();await assert.rejects(h.context.preview(),/正在解析计划/);
  h.raw.instruction+='参数已改变';resolve(plan());await assert.rejects(pending,/参数已变化/);
  assert.equal(h.state.plan,null);assert.equal(h.state.planKey,'');assert.equal(h.elements.planButton.disabled,false);
  assert.doesNotMatch(h.elements.planPreview.textContent,/NED XY|citysample.bench/);
});

test('failed parsing clears prior landmark preview and never submits collection',async()=>{
  const h=mount();await h.context.preview();h.raw.instruction='未知地标';
  h.context.post=async()=>{throw new Error('地标未登记');};await assert.rejects(h.context.submit(),/地标未登记/);
  assert.equal(h.state.plan,null);assert.equal(h.state.planKey,'');assert.equal(h.elements.planPreview.textContent,'计划未生成：地标未登记');
  assert.equal(h.elements.missionFields.disabled,false);assert.equal(h.elements.planButton.disabled,false);
  assert.equal(h.calls.filter(c=>c.url==='/api/collections').length,0);
});

test('collection failure retains the existing field-unlock behavior',async()=>{
  const h=mount();await h.context.preview();h.context.post=async()=>{throw new Error('采集忙');};
  await assert.rejects(h.context.submit(),/采集忙/);assert.equal(h.elements.missionFields.disabled,false);
});
