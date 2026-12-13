import {raw,help} from '/shared/core.js';
import {$,el,button,link,api,download,notice,guard,pretty} from '/shared/core.js';

export function initDataTools(selectedIds){
  const root=el('section','','card');root.id='archiveTools';root.append(help(el('h3','归档下载'),'每个样本为 episode.json 和视频，不含内部复核记录。选择 1–10 个已人工 Pass 的样本，单包不超过 4 GiB；ZIP 保留一小时。'));
  const row=el('div','','row'),label=el('label'),videos=document.createElement('input');videos.id='archiveVideos';videos.type='checkbox';videos.checked=true;label.append(videos,document.createTextNode(' 包含 MP4'));
  const status=el('div');status.id='archiveStatus';status.setAttribute('aria-live','polite');let current=null,refreshing=false;
  function render(record){status.replaceChildren();const progress=el('progress');progress.max=record.total_bytes||1;progress.value=record.completed_bytes||0;progress.setAttribute('aria-label','归档打包进度');status.append(el('p',`${record.id} · ${record.status} · ${record.completed_files}/${record.file_count} 文件`),progress);
    if(record.status==='ready'){status.append(link('下载 ZIP',record.download_url,true));create.disabled=false;}
    else if(record.status==='failed'){status.append(el('p',record.error,'notice error'));create.disabled=false;}
    else create.disabled=true;
  }
  const create=button('打包所选已归档样本',async()=>{const ids=selectedIds();if(!ids.length)throw new Error('请先勾选要打包的已归档样本');create.disabled=true;try{current=await api('/api/console/exports',{ids,include_video:videos.checked});render(current);}catch(error){create.disabled=false;throw error;}});create.id='exportZip';row.append(label,create);root.append(row,status);$('dataPanel').append(root);
  setInterval(async()=>{if(document.hidden||refreshing||!current||!['preparing','running'].includes(current.status))return;refreshing=true;try{current=await api(`/api/console/exports/${current.id}`);render(current);}catch(error){status.textContent=error.message;create.disabled=false;current=null;}finally{refreshing=false;}},2000);

  const history=el('details','','card');history.id='reviewHistory';history.append(help(el('summary','审核历史'),'保留已提交的 Pass / Fail 决策；删除媒体或修改批注不会改变历史记录。'));
  const form=el('form','','row spaced'),qLabel=el('label','检索'),query=document.createElement('input');query.type='search';query.id='auditSearch';qLabel.append(query);
  const dLabel=el('label','判定'),decision=el('select');decision.id='auditDecision';for(const [value,text]of [['','全部'],['pass','Pass'],['fail','Fail']]){const option=el('option',text);option.value=value;decision.append(option);}dLabel.append(decision);
  const submit=el('button','应用筛选');submit.type='submit';form.append(qLabel,dLabel,submit);history.append(form);
  const entries=el('div');entries.id='reviewHistoryRows';const paging=el('div','','row spaced'),pageLabel=el('span');pageLabel.id='auditPage';let page=1,generation=0,result=null;
  async function load(){const request=++generation;const data=await api('/api/console/reviews?'+new URLSearchParams({q:query.value,decision:decision.value,page,page_size:20}));if(request!==generation)return;result=data;entries.replaceChildren();
    for(const record of data.items){const block=el('details','','spaced');const heading=el('summary');heading.append(raw(el('span',`${record.decision.toUpperCase()} · ${record.id} · `)),record.reviewer||record.actor?raw(el('span',record.reviewer||record.actor)):el('span','旧版未记录身份'));block.append(heading,el('p',record.reviewed_at||record.discarded_at),record.reason?raw(el('p',record.reason)):el('p','未提供判定原因'),raw(el('p',record.notes||'')));const evidence=el('details');evidence.append(el('summary','完整决策与 QA 证据'),el('pre',pretty(record)));block.append(evidence);if(record.media_retained)block.append(link('打开已归档样本回放',`/workspace/?sample=${record.id}`));else block.append(el('p','媒体已按人工 Fail 删除；不能恢复或回放。','muted'));entries.append(block);}
    if(!data.items.length)entries.append(el('p','没有符合筛选的人工决策。','empty'));pageLabel.textContent=`第 ${page} 页 · 共 ${data.total} 条`;previous.disabled=page<=1;next.disabled=page*20>=data.total;
  }
  const previous=button('上一页',async()=>{page--;await load();}),next=button('下一页',async()=>{page++;await load();});paging.append(previous,pageLabel,next,button('导出本页审核日志',()=>{if(result)download(result,'human-review-history-page.json');}));history.append(entries,paging);$('dataPanel').append(history);
  form.addEventListener('submit',guard(async event=>{event.preventDefault();page=1;await load();}));history.addEventListener('toggle',()=>{if(history.open)load().catch(error=>notice(error.message,true));});
  return {refresh:()=>history.open?load():Promise.resolve()};
}

// Use the same staged-only, revision-checked Fail API as individual review.
export function initDiscardTools(onDiscarded,refresh){
  const dialog=$('discardDialog'),verified=$('discardVerified'),reason=$('discardReason');
  const cancel=$('cancelDiscard'),submit=$('confirmDiscard'),progress=$('discardProgress');
  const allowed=()=>['admin','reviewer'].includes(window.consoleIdentity?.role);
  let targets=[],busy=false;
  function controls(){cancel.disabled=reason.disabled=verified.disabled=busy;submit.disabled=busy||!verified.checked||!targets.length||!allowed();}
  function open(rows){
    if(dialog.open||busy||!allowed())return;
    targets=rows.filter(m=>m.status==='pending_review').map(m=>({...m}));
    if(!targets.length)return;
    $('discardList').replaceChildren(...targets.map(m=>el('li',m.id)));
    $('discardSummary').textContent=`待丢弃 ${targets.length} 项；跳过非待复核样本 ${rows.length-targets.length} 项。`;
    verified.checked=false;reason.value='';progress.textContent='';controls();dialog.showModal();
  }
  verified.addEventListener('change',controls);
  cancel.addEventListener('click',()=>{if(!busy)dialog.close();});
  dialog.addEventListener('cancel',event=>{if(busy)event.preventDefault();});
  submit.addEventListener('click',guard(async()=>{
    if(!dialog.open||busy||!allowed()||!verified.checked||!targets.length)return;
    const list=targets,why=reason.value.trim();busy=true;controls();let done=0,failure='';
    try{
      for(const m of list){
        progress.textContent=`正在丢弃 ${done+1} / ${list.length}`;
        try{
          await api(`/api/staged/${encodeURIComponent(m.id)}`,{revision:m.revision,notes:m.notes,reason:why||m.reason||'',reviewer_decision:'fail'},{method:'DELETE'});
        }catch(error){failure=`${m.id}：${error.message}`;break;}
        done++;onDiscarded(m.id);
      }
    }finally{busy=false;targets=[];dialog.close();controls();}
    notice(failure?`已确认丢弃 ${done} 项，处理已停止。请刷新核对：${failure}`:`已丢弃 ${done} 项，Fail 审核记录已保留。`,!!failure);
    await refresh();
  }));
  return {open,allowed};
}
