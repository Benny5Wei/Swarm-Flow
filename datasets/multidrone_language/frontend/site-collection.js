// Browser is a view/controller only. The native picker and server retain ownership.
export function initSiteCollection({$,api,post,toast,startPicker,canOpenPicker}) {
  const select=$('siteList'), report=$('siteReport'), start=$('startSavedSite');
  const toggle=$('previewSiteMotion'), summary=$('siteSummary');
  let sites=[], view=null, seq=0, pending=false, enabled=true, motionParent=null;
  const supplementPath=()=>`/api/console/batches/${motionParent}/motion-supplement`;
  const current=()=>sites.find(s=>s.site_ref.id===select.value);
  const mayOperate=()=>!globalThis.consoleIdentity||['admin','operator'].includes(globalThis.consoleIdentity.role);
  function updatePicker(){ $('enterSite').disabled=pending||!enabled||!mayOperate()||!canOpenPicker(); }
  function buttons(){
    select.disabled=pending||!enabled;
    updatePicker();
    $('refreshSites').disabled=pending||!enabled;
    toggle.disabled=pending||!enabled||(!motionParent&&(!view?.batch_id||view?.summary?.status!=='completed_pending_review'));
    toggle.textContent=motionParent?'返回原批次':'预览缺项补采';
    start.disabled=pending||!enabled||!mayOperate()||!view?.plan.specs.length||view.running||!!view.resume_block_reason||!!view.batch_id&&!view.resumable&&view.summary?.status!=='prepared';
    $('pauseSite').disabled=pending||!enabled||!mayOperate()||!view?.running;
    start.textContent=view?.resumable?'确认续跑未开始项':motionParent?'确认开始缺项补采':'开始所选点位组';
  }
  async function detail(){
    const token=++seq, site=current(); view=null; buttons();
    if(!site){summary.textContent=report.textContent='尚无已保存点位组';return;}
    summary.textContent='正在读取点位计划…';
    const value=await api(motionParent?supplementPath():`/api/sites/${site.site_ref.id}`);
    if(token!==seq)return;
    if(motionParent&&(value.plan.scope!=='motion_supplement'||value.plan.parent_batch_id!==motionParent||value.plan.site_ref.sha256!==site.site_ref.sha256))throw Error('补采清单与原点位不符；未派发');
    view=value; const p=value.plan,s=value.summary;
    const status=value.running?'运行中':({prepared:'待启动',halted:'已停止',completed_pending_review:'已结束（待复核）'}[s?.status]||s?.status||'未启动');
    summary.textContent=[motionParent?'缺项补采':null,status,s?`已提交 ${s.submitted??0} / ${p.specs.length}`:`计划 ${p.specs.length} 条`,
      s?`自动质检通过 ${s.auto_qa_pass_pending_review??0}`:null,value.runtime_error,s?.stop_reason,value.resume_block_reason].filter(Boolean).join(' · ');
    const sum=obj=>Object.values(obj).reduce((a,b)=>a+b,0);
    report.textContent=[`出生 ${site.center_world_ned_m.join(', ')} · 朝向 ${site.heading_degrees}° · 地标 ${site.landmark_name??site.target}`,
      site.landmark_name!=null?`UE Actor：${site.target}`:'',
      motionParent?`缺项补采 · 原批次 ${motionParent} · 仅 M03 左/右、M06、F01 扩距`:'',
      p.limit==null?'尝试范围 · 全部可用组合':`尝试范围 · 最多 ${p.limit} 条`,
      `理论候选 ${sum(p.theoretical)} · 未接入 ${sum(p.unavailable_counts)} · 离线跳过/去重 ${p.skipped.length} · 预算外 ${p.budget_deferred} · 本批 ${p.specs.length}`,
      `本批 Type 02：${p.specs.filter(r=>/^SFAT-E0[123]-/.test(r.template_id)).length} 条${value.batch_id?'（冻结清单）':''}${p.type2_limit?' · '+p.type2_limit:''}`,
      `未开放：${Object.entries(p.not_open).map(([id,why])=>`${id}（${why}）`).join('、')||'无'}；${p.type3_limit}`,
      ...[...new Set(p.skipped.map(r=>r.reason))].map(r=>'跳过：'+r),
      ...(s?[`批次 ${value.batch_id} · ${s.status} · 提交 ${s.submitted} · 接管前几何拒绝 ${s.precontrol_geometry_blocked||0} · 初始化几何拒绝 ${s.initialization_geometry_blocked||0} · 初始视野拒绝 ${s.initial_view_rejections||0} · M06 净空不足安全跳过 ${s.m06_clearance_skipped||0} · 自动通过待复核 ${s.auto_qa_pass_pending_review} · 人工已保存 ${s.current_saved}（非研究录取数）`,value.runtime_error||s.stop_reason||'']:['尚未启动仿真；该清单未证明路线可行。']),
      value.resume_block_reason||'', ...p.specs.map((r,i)=>`${i+1}. ${r.template_id} · ${r.drone_count} 架 ${r.formation}`)].filter(Boolean).join('\n');buttons();
  }
  async function refresh(){
    view=null;buttons();
    const old=select.value, data=await api('/api/sites'); sites=data.items; select.replaceChildren();
    for(const site of sites){const o=document.createElement('option');o.value=site.site_ref.id;o.textContent=`${site.landmark_name??site.target} · ${site.site_ref.id}`;select.append(o);}
    if(sites.some(s=>s.site_ref.id===old))select.value=old;
    if(select.value!==old)motionParent=null;
    await detail();
  }
  const guarded=fn=>async()=>{if(pending)return;pending=true;buttons();try{await fn();}catch(e){summary.textContent=report.textContent=e.message;toast(e.message,true);}finally{pending=false;buttons();}};
  $('enterSite').addEventListener('click',guarded(()=>{
    const input=$('siteLimit'), limit=input.value===''?null:input.valueAsNumber;
    if(!input.validity.valid || (limit!==null && (!Number.isSafeInteger(limit) || limit<1)))
      throw Error('尝试次数请留空或填写正整数');
    if(!canOpenPicker())return;
    return startPicker({mode:'site_auto',size_regime:$('siteRegime').value,limit});
  }));
  $('refreshSites').addEventListener('click',guarded(refresh));
  select.addEventListener('change',guarded(async()=>{motionParent=null;await detail();}));
  toggle.addEventListener('click',guarded(async()=>{motionParent=motionParent?null:view.batch_id;await detail();}));
  start.addEventListener('click',guarded(async()=>{const ref=current()?.site_ref;
    if(!ref||!view||!mayOperate()||!globalThis.confirm(`确认在本机 UE 执行 ${ref.id} 的${motionParent?'缺项补采':'点位采集'}（清单 ${view.plan.specs.length} 条）？`))return;
    await post(motionParent?supplementPath():`/api/sites/${ref.id}/start`,{safety_confirmed:true,site_ref:ref,preview_sha256:view.plan.preview_sha256,resume:view.resumable===true,...(motionParent?{limit:view.plan.limit}:{})});await detail();}));
  $('pauseSite').addEventListener('click',guarded(async()=>{if(!view?.running)return;await post(`/api/console/batches/${view.batch_id}/pause`,{});await detail();}));
  buttons();
  return {refresh:guarded(refresh), updatePicker, setAvailable:value=>{enabled=value;buttons();}};
}
