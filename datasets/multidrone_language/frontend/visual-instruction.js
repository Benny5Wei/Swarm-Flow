import {api, download, el, readFile} from '/shared/core.js';
const $ = id => document.getElementById(id);
let latest = null;
const statusNames = {decomposed_preview:'已生成有条件拆解（未验证识别/可行性）', needs_clarification:'需要澄清', target_not_visible:'当前画面目标不可见', unsupported:'超出首版支持范围', contract_conflict:'F/A 合同冲突', invalid_model_output:'模型输出校验失败', model_unavailable:'模型不可用'};
$('requestJson').value = JSON.stringify({schema:'rgb-grounded-instruction-request-v1', instruction:'编队绕过左侧房屋', instruction_class:'F',fleet:['Drone1','Drone2','Drone3'],reference_view:null,formation_contract:null,continuation:null,source:{type:'fpv_video',frame_index:300}},null,2);
function updateSourceMode() {
  const live=$('sourceMode').value==='live';
  $('episodeId').disabled=live;$('episodeId').required=!live;
}
$('sourceMode').addEventListener('change',()=>{
  updateSourceMode();
  try {const request=JSON.parse($('requestJson').value);request.source=$('sourceMode').value==='live'?{type:'live_scene_rgb'}:{type:'fpv_video',frame_index:300};$('requestJson').value=JSON.stringify(request,null,2);}
  catch(e){$('message').textContent='请先修正请求JSON，再选择来源。';}
});
$('requestFile').addEventListener('change',async () => {
  try {const imported=await readFile($('requestFile'),65536);$('requestJson').value=JSON.stringify(imported,null,2);$('sourceMode').value=imported.source?.type==='live_scene_rgb'?'live':'replay';updateSourceMode();$('message').textContent='已导入请求；尚未运行。';}
  catch(e){$('message').textContent=e.message;}
});
$('decomposeForm').addEventListener('submit', async event => {
  event.preventDefault(); if ($('previewButton').disabled) return;
  latest=null;$('saveResult').disabled=true;$('resultPanel').hidden=true;$('previewButton').disabled=true;
  $('message').textContent='只读加载所选机载RGB并运行本地模型。首次推理需加载权重；不会启动飞行。';
  try {
    const request=JSON.parse($('requestJson').value);
    const live=$('sourceMode').value==='live';
    const result=await api(live?'/api/visual-instructions/live-decompose':'/api/visual-instructions/decompose',live?{request}:{episode_id:$('episodeId').value.trim(),request},{signal:AbortSignal.timeout(300000)});
    if(result.execution_authorized!==false) throw new Error('响应没有明确禁止执行；拒绝展示为合格预览');
    latest=result;$('resultTitle').textContent=statusNames[result.status]||result.status;
    $('issues').replaceChildren(...(result.issues||[]).map(x=>el('li',x)));
    $('intent').textContent=JSON.stringify(result.proposal?.intent||null,null,2);
    $('nodes').replaceChildren(...(result.graph?.nodes||[]).map(n=>el('li',`${n.description}；前置证据：${n.requires.join('、')}；状态：${n.state}`)));
    $('rawResult').textContent=JSON.stringify(result,null,2);$('resultPanel').hidden=false;$('saveResult').disabled=false;
    $('message').textContent='预览结束。未执行飞行、未验证任务成功、未自动入库。';
  } catch(e) {$('message').textContent=e.message;}
  finally {$('previewButton').disabled=false;}
});
$('saveResult').addEventListener('click',()=>{if(latest)download(latest,'visual-instruction-diagnostic.json');});
api('/api/visual-instructions/status').then(s=>{$('modelStatus').textContent=`本地模型：${s.model_id}；权重文件${s.weights_present?'已存在':'不完整'}。存在不等于就绪，每次推理仍校验固定权重哈希；不上传图像。`;}).catch(e=>{$('modelStatus').textContent=`模型接口暂不可用：${e.message}。若主服务未重载，新路由尚未部署。`;});
