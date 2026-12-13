import {$,api,el,button,guard,notice} from '/shared/core.js';

const labels={duration_s:'保持时间（s）',distance_m:'移动距离（m）',height_change_m:'高度变化（m）',spacing_m:'目标邻接间距（m）'};
const formations={column:'纵队',lateral_line:'横队',v:'V字',triangle:'三角',circle:'圆环',line:'横队',grid:'正方点阵',diamond:'菱形'};
export function pilotEditor(onPrepared){
  let items=[], shapes={}, points=[], draft=[], submitting=false, loadGeneration=0;
  const current=()=>items.find(i=>i.template_id===$('pilotTemplate').value);
  const spawn=()=>points.find(p=>p.scene_id===$('batchScene').value && p.id===$('pilotSpawn').value);
  const parameterValues=()=>Object.fromEntries([...$('pilotParameter').querySelectorAll('input')].map(n=>[n.dataset.key,n.valueAsNumber]));
  function describe(){
    const t=current(), p=spawn(), f=$('pilotFormation').value, n=$('pilotCount').valueAsNumber;
    $('pilotOrigin').textContent=p?`出生中心 NED（m）：${p.spawn_center_world_ned_m.join(', ')}；朝向 ${p.heading_degrees}°。原快照：${p.drone_count} 架${formations[p.formation]||p.formation}。本次各机槽位与航线须重新核验。`:'未选择出生点';
    const params=parameterValues();
    $('pilotInstruction').textContent=t?`${t.task_id} · ${n||'—'} 架 · ${formations[f]} → ${formations[t.target_formation||f]}：`+
      t.instruction.replace(/\{(\w+)\}/g,(_,k)=>Number.isFinite(params[k])?params[k]:'…'):'';
    $('pilotCompletion').textContent=t?'完成判据：'+t.completion:'';
    const slots=shapes[f]?.slots[n];
    $('pilotSlots').textContent=slots?['相对群体中心，初始群体系（前、右、下），单位 m',...slots.map((xyz,i)=>`Drone${i+1}   ${xyz.map(v=>Number(v.toFixed(3))).join(', ')}`)].join('\n'):'该机数无可用槽位';
    $('addPilot').disabled=submitting||!p||!t||!slots;
  }
  function showPoints(previous=''){
    const seen=new Set(),rows=points.filter(p=>p.scene_id===$('batchScene').value&&!seen.has(p.spawn_group_id)&&seen.add(p.spawn_group_id));
    options('pilotSpawn',[[ '',rows.length?'请选择已保存的出生点':'此场景暂无已保存的出生点'],...rows.map(p=>[p.id,`${p.landmark_name} · (${p.spawn_center_world_ned_m.map(v=>v.toFixed(2)).join(', ')}) · ${p.heading_degrees}°`])]);
    if(rows.some(r=>r.id===previous))$('pilotSpawn').value=previous;
    else if(rows.length===1)$('pilotSpawn').value=rows[0].id;
    describe();
  }
  async function reloadPoints(){const generation=++loadGeneration,previous=$('pilotSpawn').value;
    points=[];showPoints();const data=await api('/api/selections');if(generation!==loadGeneration)return;
    points=data.items;showPoints(previous);
  }
  function options(id,rows){
    $(id).replaceChildren(...rows.map(([v,text])=>{const o=el('option',text);o.value=v;return o;}));
  }
  function parameters(){
    const t=current(), box=$('pilotParameter');box.replaceChildren();
    for(const [k,[min,max]] of Object.entries(t?.parameters||{})){
      const input=document.createElement('input');Object.assign(input,{type:'number',min,max,step:'any',required:true,value:min});
      input.dataset.key=k;box.append(document.createTextNode(labels[k]),input);
    }
    updateFormations();
  }
  function allowedSizes(f){return Object.keys(shapes[f]?.slots||{}).map(Number).filter(n=>$('pilotRegime').value==='scale_test'?n>=7:n<=6);}
  function updateFormations(){const previous=$('pilotFormation').value, fs=(current()?.formations||[]).filter(f=>allowedSizes(f).length);
    options('pilotFormation',fs.map(v=>[v,formations[v]]));if(fs.includes(previous))$('pilotFormation').value=previous;counts();}
  function counts(){const sizes=allowedSizes($('pilotFormation').value),n=$('pilotCount');
    if(sizes.length){n.min=Math.min(...sizes);n.max=Math.max(...sizes);if(!sizes.includes(n.valueAsNumber))n.value=n.min;}
    describe();}
  function templates(){
    options('pilotTemplate',items.filter(t=>t.collection_type===$('pilotType').value).map(t=>[t.template_id,`${t.task_id} · ${t.instruction}`]));parameters();
  }
  function render(){
    $('pilotDraft').replaceChildren(...draft.map((s,i)=>{const li=el('li',`${s.template_id} · ${s.scene_id} · ${s.drone_count} 架 · ${formations[s.formation]} · ${Object.values(s.parameters).join(', ')} · NED (${s.center_world_ned_m.join(', ')}) · ${s.heading_degrees}° `);
      const remove=button('移除',()=>{draft.splice(i,1);render();});remove.disabled=submitting;li.append(remove);return li;}));
    $('prepareBatch').disabled=submitting||!draft.length;
    describe();
  }
  $('pilotType').addEventListener('change',templates);$('pilotTemplate').addEventListener('change',parameters);
  $('batchScene').addEventListener('change',()=>showPoints());$('pilotSpawn').addEventListener('change',describe);
  $('pilotFormation').addEventListener('change',counts);$('pilotCount').addEventListener('input',describe);$('pilotParameter').addEventListener('input',describe);
  $('pilotRegime').addEventListener('change',updateFormations);
  $('reloadPilotSpawns').addEventListener('click',guard(reloadPoints));
  $('batchForm').addEventListener('submit',guard(e=>{e.preventDefault();const p=spawn();if(submitting||!current()||!p)return;
    if(!allowedSizes($('pilotFormation').value).includes($('pilotCount').valueAsNumber))
      throw new Error('请选择该队形和规模分组支持的机数');
    if(draft.length>=400)throw new Error('每批最多 400 项');
    draft.push({case_id:'pilot_'+crypto.randomUUID(),template_id:current().template_id,parameters:parameterValues(),scene_id:p.scene_id,
      drone_count:$('pilotCount').valueAsNumber,size_regime:$('pilotRegime').value,formation:$('pilotFormation').value,heading_degrees:p.heading_degrees,
      center_world_ned_m:[...p.spawn_center_world_ned_m],spawn_ref:{...p.selection_ref}});render();}));
  $('prepareBatch').addEventListener('click',guard(async()=>{if(!draft.length||submitting)return;submitting=true;render();
    try{const data=await api('/api/console/batches',{name:$('batchName').value||'新批次',pilot_specs:draft});draft=[];
      await onPrepared(data.id);notice('清单已准备，尚未开始采集。');}finally{submitting=false;render();}}));
  return async()=>{if(!items.length){const result=await api('/api/console/catalog');
    if(result.profile_id!=='swarmflow_atomic_v1'||!result.formation_info)throw new Error('服务端未加载新版自动采集目录，请更新服务后重试');
    shapes=result.formation_info;items=result.items;templates();}await reloadPoints();};
}
