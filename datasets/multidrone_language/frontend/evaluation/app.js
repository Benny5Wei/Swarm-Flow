import {uiText,raw,help} from '/shared/core.js';
import {chartColor,chartPalette} from '/shared/spatial.js';
// Audit-only client. Never supplies observations, target truth or replay to policies.
const $ = id => document.getElementById(id);
const roleNames = {teacher:'教师', learned:'学习策略', baseline:'传统基线'};
const statuses = {queued:'待运行',running:'闭环运行中',completed:'已结束',failed:'失败',timeout:'超时',cancelled:'已取消',interrupted:'服务中断'};
const stageNames = {raw:'原始生成',energy:'能量修正',safe:'安全层处理',executed:'实际执行'};
const colors = {raw:'#9862b8',energy:'#c77716',safe:'#087f83',executed:'#172832'};
const drones = ['#2860a3','#c45353','#33916e','#8b60ad','#b27b21','#387f92','#6d7a32','#b65d91','#5b6f8d','#92562d'];
const state = {batches:[],capabilities:null,batch:null,detail:null,selected:null,generation:0,refreshing:false,playing:false,animation:0,videos:[]};
function element(tag,value='',cls=''){const el=document.createElement(tag);el.textContent=value;el.className=cls;return el;}
let noticeVersion=0;
function notify(message){const version=++noticeVersion;$('message').textContent=message;setTimeout(()=>{if(noticeVersion===version)$('message').textContent='';},8000);}
async function api(path,body){const response=await fetch(`/api/evaluation/${path}`,{method:body===undefined?'GET':'POST',headers:{'Content-Type':'application/json'},...(body===undefined?{}:{body:JSON.stringify(body)}),signal:AbortSignal.timeout(20000)});const data=await response.json();if(response.status===401){location.assign('/login/?next=%2Fevaluation%2F');throw new Error('请先登录');}if(!response.ok)throw new Error(data.error||`HTTP ${response.status}`);return data;}
function action(fn){return async()=>{try{await fn();}catch(e){notify(e.message);}};}
export function centroid(positions){const points=Object.values(positions);return points.length?[0,1,2].map(k=>points.reduce((sum,p)=>sum+p[k],0)/points.length):null;}
export function formationAt(testCase,time){return testCase.class==='F'?testCase.audit.formation_windows.find(w=>w.start_s<=time&&time<w.end_s):null;}
export function summarize(attempts,role){const rows=attempts.filter(a=>a.role===role),finished=rows.filter(a=>!['queued','running'].includes(a.status)),success=finished.filter(a=>a.scores?.success===true).length;return {scheduled:rows.length,finished:finished.length,success,failures:finished.length-success,rate:finished.length?success/finished.length:null};}
export function executionSamples(detail){return [...(detail.initial?[detail.initial]:[]),...detail.steps.filter(s=>s.executed).map(s=>s.executed)];}
function verdict(value,na=false){return na?['不适用','muted']:value===true?['通过','pass']:value===false?['未通过','fail']:['未知／证据不足','unknown'];}
function number(value){return typeof value==='number'&&Number.isFinite(value)?value.toFixed(3):'未知';}
function stopPlayback(){state.playing=false;cancelAnimationFrame(state.animation);$('play').textContent='播放轨迹';for(const v of state.videos)v.pause();}
function clearAudit(){globalThis.evaluationTools?.clear();stopPlayback();state.generation++;state.detail=null;state.selected=null;state.videos=[];$('videos').replaceChildren();$('audit').hidden=true;}
function filtered(){return (state.batch?.attempts||[]).filter(a=>(!$('caseFilter').value||a.case_id===$('caseFilter').value)&&(!$('suiteFilter').value||a.suite_id===$('suiteFilter').value));}
function fillSelect(id,options,first){const select=$(id),value=select.value;select.replaceChildren();if(first){const option=element('option',first);option.value='';select.append(option);}for(const [key,label] of options){const option=raw(element('option',label));option.value=key;select.append(option);}if([...select.options].some(o=>o.value===value))select.value=value;}
function renderBatch(reset=false){
  state.batch=state.batches.find(b=>b.id===$('batch').value)||null;
  if(reset)clearAudit();
  const batch=state.batch;
  $('fingerprint').textContent=batch?`冻结 SHA-256 ${batch.sha256} · ${batch.frozen_at} · ${batch.definition.cases.length} 个用例 · 评分器 ${batch.scorer_version}`:'暂无冻结批次';
  fillSelect('caseFilter',(batch?.definition.cases||[]).map(c=>[c.id,`${c.class} · ${c.id}`]),'全部 F / A 用例');
  fillSelect('suiteFilter',[...new Set((batch?.attempts||[]).map(a=>a.suite_id))].map(id=>[id,id]),'全部轮次（所有尝试）');
  $('start').disabled=!batch||!state.capabilities?.configured||state.capabilities?.busy||!!state.capabilities?.console_busy||!!window.consoleIdentity&&!['admin','operator'].includes(window.consoleIdentity.role);
  renderResults();
}
function renderResults(){
  const rows=filtered();$('results').replaceChildren();$('summary').replaceChildren();
  for(const role of Object.keys(roleNames)){const s=summarize(rows,role),card=element('div');card.append(element('span',roleNames[role]),element('b',s.rate===null?'尚无终态结果':`${(s.rate*100).toFixed(1)}% 全量成功率`),element('span',`成功 ${s.success} / 终态 ${s.finished} · 失败或证据不足 ${s.failures} · 待完成 ${s.scheduled-s.finished}`,'muted'));$('summary').append(card);}
  for(const a of rows){const row=element('tr');row.classList.toggle('selected',state.selected===a.id);row.append(element('td',`${a.class} · ${a.case_id}`),element('td',roleNames[a.role]||a.role),element('td',statuses[a.status]||a.status));const s=a.scores||{};for(const [value,na] of [[s.target_correct,false],[s.task_completed,false],[s.f_formation_compliant,a.class!=='F'],[a.class==='A'&&typeof s.a_template_required==='boolean'?s.a_template_required===false:null,a.class!=='A'],[s.safe,false]]){const [label,cls]=verdict(value,na);row.append(element('td',label,cls));}const cell=element('td'),button=element('button','查看回放');button.addEventListener('click',action(()=>openAttempt(a.id)));cell.append(button);row.append(cell);$('results').append(row);}
  $('empty').hidden=rows.length>0;
}
async function refresh(){if(state.refreshing)return;state.refreshing=true;try{const [caps,batches,health]=await Promise.all([api('capabilities'),api('batches'),fetch('/api/health').then(r=>r.json())]);caps.console_busy=health.any_busy;state.capabilities=caps;state.batches=batches;const old=$('batch').value;fillSelect('batch',batches.map(b=>[b.id,b.definition.name]));help($('capabilities'),caps.reason||'三策略使用相同冻结条件独立闭环执行。').textContent=caps.configured?`适配器已配置 · ${caps.adapter.pipeline_id} · ${caps.busy?'运行中':'空闲'}`:'未配置评测适配器';$('stop').disabled=!caps.busy;globalThis.evaluationTools?.update(batches);renderBatch(old!==$('batch').value);}catch(e){$('capabilities').textContent=`测评服务不可用：${e.message}`;$('start').disabled=true;$('stop').disabled=true;throw e;}finally{state.refreshing=false;}}
async function openAttempt(id){
  stopPlayback();const generation=++state.generation,batchId=state.batch?.id;if(!batchId)return;
  const detail=await api(`attempts/${batchId}/${id}`);if(generation!==state.generation||state.batch?.id!==batchId)return;
  state.detail=detail;state.selected=id;$('audit').hidden=false;
  const a=detail.attempt;$('auditTitle').textContent=`${detail.case.class} · ${a.case_id} / ${roleNames[a.role]}`;$('instruction').textContent=detail.case.instruction;
  const duration=detail.steps.at(-1)?.t_s||0;$('time').max=duration;$('time').value=0;
  $('slotsLegend').hidden=detail.case.class!=='F';$('truth').textContent=JSON.stringify(detail.case.audit,null,2);
  globalThis.evaluationTools?.audit(detail);
  renderScores(detail);renderVideos(detail,batchId);renderResults();draw();$('audit').scrollIntoView({behavior:'smooth',block:'start'});
}
function renderScores(detail){
  const s=detail.scores,c=detail.case,a=detail.attempt;$('scoreCards').replaceChildren();
  const values=[['目标是否认对',s.target_correct,false],['任务是否完成',s.task_completed,false],['F 指令队形是否合规',s.f_formation_compliant,c.class!=='F'],['A 不要求贴近模板',c.class==='A'?s.a_template_required===false:null,c.class!=='A'],['是否安全',s.safe,false]];
  for(const [label,value,na] of values){const row=element('div','','score-row'),[v,cls]=verdict(value,na);row.append(element('span',label),element('strong',v,cls));$('scoreCards').append(row);}
  $('differences').replaceChildren();for(const [pair,d] of Object.entries(s.trajectory_differences)){const [a,b]=pair.split('_to_'),row=element('div','','delta-row');row.append(element('strong',`${stageNames[a]} → ${stageNames[b]}`),element('span',`RMSE ${number(d.rmse_m)} · 最大 ${number(d.max_m)} m · ${d.count} 个机／时刻对`));$('differences').append(row);}
  $('evidence').replaceChildren(element('p',`目标误差 ${number(s.goal_error_m)} m · shape 最大误差 ${number(s.max_shape_error_m)} m · 最小机间距 ${number(s.min_separation_m)} m · 障碍净距 ${number(s.min_clearance_m)} m`,'muted'),element('p',`终态：${statuses[a.status]||a.status} · ${s.evidence_samples} 条独立执行证据 · ${s.version}`,'muted'));
  if(a.error||a.close_error)$('evidence').append(element('p',`${a.error||''} ${a.close_error||''}`,'error'));
  if(['running','queued'].includes(a.status))$('evidence').append(help(element('p','执行中快照','muted'),'任务结束后重新打开回放，可读取完整执行记录。'));
}
function renderVideos(detail,batchId){
  state.videos=[];$('videos').replaceChildren();
  for(const name of ['overview',...detail.case.vehicles]){const card=element('div','',name==='overview'?'overview':''),path=`video/${name}/video.mp4`;card.append(element('h4',`${name==='overview'?'第三视角':name+' · FPV'} · 仅回放`));
    if(!(detail.attempt.videos||[]).includes(path)){card.append(element('p','暂无可用录像','muted'));}else{const video=document.createElement('video');video.controls=true;video.preload='metadata';video.muted=true;video.playsInline=true;video.src=`/api/evaluation/artifacts/${batchId}/${detail.attempt.id}/${path}`;video.setAttribute('aria-label',`${name} 测评回放`);video.addEventListener('error',()=>{if(!card.querySelector('.error'))card.append(element('p','录像无法解码','error'));});video.addEventListener('loadedmetadata',()=>syncVideos(Number($('time').value)));video.addEventListener('play',()=>{if(!state.playing){stopPlayback();startPlayback(video.currentTime);}});video.addEventListener('seeking',()=>{if(!state.playing&&Math.abs(video.currentTime-Number($('time').value))>.2){$('time').value=video.currentTime;draw();syncVideos(video.currentTime,video);}});card.append(video);state.videos.push(video);}
    $('videos').append(card);
  }
}
function syncVideos(time,except=null){for(const video of state.videos){if(video===except||!Number.isFinite(video.duration))continue;const t=Math.min(time,Math.max(0,video.duration-.01));if(Math.abs(video.currentTime-t)>.2)video.currentTime=t;}}
function startPlayback(from=null){if(!state.detail)return;stopPlayback();const end=Number($('time').max);if(!end)return;let start=from??Number($('time').value);if(start>=end)start=0;state.playing=true;$('play').textContent='暂停';syncVideos(start);for(const v of state.videos)v.play().catch(()=>{});const began=performance.now();function tick(now){if(!state.playing)return;const t=Math.min(end,start+(now-began)/1000);$('time').value=t;draw();syncVideos(t);if(t>=end){stopPlayback();return;}state.animation=requestAnimationFrame(tick);}state.animation=requestAnimationFrame(tick);}
function svg(tag,attributes={},label){const node=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [key,value] of Object.entries(attributes))node.setAttribute(key,value);if(label!==undefined)node.textContent=label;return node;}
function draw(){
  const detail=state.detail;if(!detail)return;const time=Number($('time').value),canvas=$('projection');globalThis.evaluationTools?.time(time);$('timeLabel').textContent=`${time.toFixed(2)} s`;canvas.replaceChildren();
  const samples=executionSamples(detail),visible=samples.filter(s=>s.t_s<=time+1e-6),current=visible.at(-1),step=detail.steps.find(s=>s.t_s>=time)||detail.steps.at(-1),truth=detail.case.audit,allPoints=[];
  for(const sample of samples)allPoints.push(...Object.values(sample.positions));for(const s of detail.steps)for(const stage of ['raw','energy','safe'])for(const p of s[stage]||[])allPoints.push(...Object.values(p.positions));
  if($('showTruth').checked){allPoints.push(truth.goal_ned_m);for(const obstacle of truth.global_map?.obstacles||[])allPoints.push(obstacle.min_ned_m,obstacle.max_ned_m);}
  // Include all F-slot windows in fixed bounds, so toggling time never crops slots.
  if(detail.case.class==='F')for(const sample of samples){const root=centroid(sample.positions),window=formationAt(detail.case,sample.t_s);if(window)allPoints.push(...Object.values(window.slots).map(offset=>offset.map((v,k)=>v+root[k])));}
  if(!allPoints.length){canvas.append(svg('text',{x:30,y:60},'暂无轨迹证据'));return;}
  let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity;for(const p of allPoints){minX=Math.min(minX,p[0]);maxX=Math.max(maxX,p[0]);minY=Math.min(minY,p[1]);maxY=Math.max(maxY,p[1]);}
  const spanX=Math.max(8,maxX-minX),spanY=Math.max(8,maxY-minY),scale=Math.min(780/spanX,420/spanY),midX=(minX+maxX)/2,midY=(minY+maxY)/2;
  const point=p=>[450+(p[0]-midX)*scale,270-(p[1]-midY)*scale];
  const line=(points,color,width=1.8,dash=null)=>{if(points.length<2)return;const attrs={points:points.map(point).map(p=>p.join(',')).join(' '),fill:'none',stroke:color,'stroke-width':width};if(dash)attrs['stroke-dasharray']=dash;canvas.append(svg('polyline',attrs));};
  for(let i=0;i<9;i++){canvas.append(svg('line',{x1:60+i*97.5,y1:60,x2:60+i*97.5,y2:480,stroke:chartColor('--canvas-grid','#e5ebef')}));}for(let i=0;i<7;i++)canvas.append(svg('line',{x1:60,y1:60+i*70,x2:840,y2:60+i*70,stroke:chartColor('--canvas-grid','#e5ebef')}));
  canvas.append(svg('text',{x:20,y:25},'水平投影 · NED X / Y（m）'),svg('text',{x:690,y:522},`水平跨度 ${(780/scale).toFixed(1)} m · X →`),svg('text',{x:12,y:270},'Y ↑'));
  if($('showTruth').checked){for(const o of truth.global_map?.obstacles||[]){const a=point(o.min_ned_m),b=point(o.max_ned_m);canvas.append(svg('rect',{x:Math.min(a[0],b[0]),y:Math.min(a[1],b[1]),width:Math.abs(a[0]-b[0]),height:Math.abs(a[1]-b[1]),fill:chartColor('--canvas-obstacle','#d3d8df'),opacity:.7}));}const p=point(truth.goal_ned_m);canvas.append(svg('circle',{cx:p[0],cy:p[1],r:truth.goal_radius_m*scale,fill:chartColor('--canvas-goal-fill','#17724515'),stroke:chartColor('--canvas-goal','#177245'),'stroke-dasharray':'3 5'}),svg('text',{x:p[0]+8,y:p[1]-8},`审核目标：${truth.target_id}`));}
  for(const [i,name] of detail.case.vehicles.entries())line(visible.map(s=>s.positions[name]),(document.documentElement.dataset.theme==='dark'?chartPalette()[i]:drones[i]),2.2);
  if($('showRoot').checked)line(visible.map(s=>centroid(s.positions)),chartColor('--canvas-ink','#172832'),3.4);
  // Full forecast horizon of the selected replan, never a post-hoc future reference.
  for(const stage of ['raw','energy','safe']){const plan=step?.[stage]||[],color=chartColor('--canvas-'+stage,colors[stage]);for(const name of detail.case.vehicles)line(plan.map(p=>p.positions[name]),color,1.6,'7 5');if($('showRoot').checked)line(plan.map(p=>centroid(p.positions)),color,2.8,'7 5');}
  if(current){const root=centroid(current.positions),rp=point(root);canvas.append(svg('circle',{cx:rp[0],cy:rp[1],r:5,fill:chartColor('--canvas-ink','#172832')}));for(const [i,name] of detail.case.vehicles.entries()){const p=point(current.positions[name]);if($('showShape').checked)line([root,current.positions[name]],(document.documentElement.dataset.theme==='dark'?chartPalette()[i]:drones[i]),1);canvas.append(svg('circle',{cx:p[0],cy:p[1],r:5,fill:(document.documentElement.dataset.theme==='dark'?chartPalette()[i]:drones[i])}),svg('text',{x:p[0]+8,y:p[1]-8},name));}
    const window=formationAt(detail.case,time);if(window)for(const [name,offset] of Object.entries(window.slots)){const p=point(offset.map((v,k)=>v+root[k]));canvas.append(svg('path',{d:`M ${p[0]} ${p[1]-7} l 7 7 -7 7 -7 -7 Z`,fill:'none',stroke:chartColor('--canvas-slot','#8b60ad'),'stroke-width':2}),svg('text',{x:p[0]+10,y:p[1]+15},`${name} 指令槽位`));}}
  help($('auditTitle'),`实线为已执行轨迹；虚线为 ${step?(step.t_s-state.batch.definition.protocol.dt_s).toFixed(2):'—'} s 重规划时保存的完整预测。root 是质心的时间连线，shape 是各机相对质心的偏移。${detail.case.class==='A'?'A 类不画预设队形、不计算模板贴合度。':'F 类按冻结的时间窗口显示带机名的指令槽位；窗口外不施加槽位约束。'}`);
}
async function init(){
  const {sessionReady}=await import('/shared/session.js');await sessionReady;
  const {initEvaluationTools}=await import('/evaluation/tools.js');globalThis.evaluationTools=await initEvaluationTools();
  $('batch').addEventListener('change',()=>renderBatch(true));for(const id of ['caseFilter','suiteFilter'])$(id).addEventListener('change',renderResults);
  $('refresh').addEventListener('click',action(refresh));$('freeze').addEventListener('click',action(async()=>{const data=JSON.parse($('definition').value);if(!confirm(uiText('冻结用例、观测协议及评分阈值？冻结后不可覆盖，只能另建批次。')))return;const batch=await api('batches',data);await refresh();$('batch').value=batch.id;renderBatch(true);notify('批次已冻结；未执行任何飞行。');}));
  $('caseFile').addEventListener('change',action(async()=>{const file=$('caseFile').files[0];if(!file)return;if(file.size>900000)throw new Error('用例文件不得超过 900 KB');$('definition').value=await file.text();}));
  $('start').addEventListener('click',action(async()=>{if(!state.batch)return;if(!confirm(uiText('确认场景和机载传感器适配器已检查，可在相同冻结条件下依次运行全部三种策略？所有失败也会计入结果。')))return;$('start').disabled=true;try{await api('start',{batch_id:state.batch.id,safety_confirmed:true});notify('完整测评轮次已建立；所有尝试已先行登记。');}finally{await refresh();}}));
  $('stop').addEventListener('click',action(async()=>{if(!confirm(uiText('安全停止测评？本次未完成及待运行尝试仍将保留为取消结果。')))return;await api('stop',{});await refresh();}));
  $('time').addEventListener('input',()=>{stopPlayback();draw();syncVideos(Number($('time').value));});for(const id of ['showRoot','showShape','showTruth'])$(id).addEventListener('change',draw);
  $('play').addEventListener('click',()=>state.playing?stopPlayback():startPlayback());window.addEventListener('pagehide',stopPlayback);
  await action(refresh)();setInterval(()=>{if(!document.hidden)action(refresh)();},4000);
}
if(typeof document!=='undefined')init();

if(typeof document!=='undefined')document.addEventListener('console-preferences',()=>{colors.executed=chartColor('--canvas-ink','#172832');draw();});
