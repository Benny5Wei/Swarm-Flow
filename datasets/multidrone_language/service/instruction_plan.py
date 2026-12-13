"""Automatic /api/plan dispatch, with no semantic-to-flight fallback.

Recognize ONLY the original compiler's complete lexical grammar as a script.
Everything else needs semantic interpretation (which may refuse unsupported
language), not an object-name allowlist or a keyword such as 左/右. All actual
script validity checks remain in compile_plan. Missing RGB context is an
inline clarification without taking images or invoking a model.
"""
import copy
import re
from planner import InputError, finite, reject_semantic_payload, script_lex
from visual_instruction import REQUEST_SCHEMA, normalize_request as normalize_visual

SCHEMA = 'instruction-plan-clarification-v1'
CONTEXT_SCHEMA = 'rgb-instruction-context-v1'
COMMON = ('scene_id', 'instruction_class', 'instruction', 'drone_count')
REQUIRED_CONTEXT = {'schema', 'source', 'reference_view', 'formation_contract', 'continuation'}
CONTEXT_LABELS = {
    'visual_context.source': '请明确机载 RGB 来源：当前自有暂停场景，或历史样本及帧号。',
    'visual_context.reference_view': '请指定指令时刻的参照机载视图；不默认世界左或任选相机。',
    'visual_context.formation_contract': 'F 类请声明完整具名槽位、参考朝向和误差上限；不从出生点推断。',
    'visual_context.continuation': '请明确完成后的保持/等待行为；不自动加起飞或降落。',
}

def common_request(raw):
    if not isinstance(raw, dict):
        raise InputError('请求必须为 JSON 对象')
    # Reuse the execution compiler's reserved-field gate, without demanding
    # spawn coordinates or safety confirmation for a nonexecuting clarification.
    forbidden_probe = {k:v for k,v in raw.items() if k != 'visual_context'}
    reject_semantic_payload(forbidden_probe)
    scene, category, text = (raw.get(k) for k in COMMON[:3])
    if scene not in ('citysample', 'soulcity'):
        raise InputError('请选择 City Sample 或 Soul City')
    if category not in ('F', 'A'):
        raise InputError('指令类别必须为 F 或 A')
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 500:
        raise InputError('指令长度必须为 1–500 字')
    n=finite(raw.get('drone_count'),'无人机数量',1,10)
    if n != int(n):
        raise InputError('无人机数量必须为整数')
    normalized,_,_=script_lex(text)
    if any(int(x)!=int(n) for x in re.findall(r'(\d+)架',normalized)):
        raise InputError('指令中的飞机数量与节点设置不一致')
    return dict(zip(COMMON,(scene,category,text.strip(),int(n))))

def clarification(common, missing):
    return {'schema':SCHEMA, 'route':'visual_semantic', 'status':'needs_clarification',
        'request':common, 'required_fields':missing,
        'issues':[CONTEXT_LABELS[k] for k in missing],
        'routing_reason':'instruction_not_fully_in_legacy_grammar',
        'message':'此指令需要语义解释。请在原页面补充视觉上下文后，再点击同一个解析按钮；不支持的语义会明确拒绝。',
        'execution_authorized':False,'grounding_verified':False,'feasibility_verified':False,
        'task_success':None,'research_accepted':False,'metric_geometry':None,
        'model_invoked':False,'observation_captured':False}

def resolve_plan_request(raw):
    common=common_request(raw)
    # Registered map navigation is deterministic; never invoke RGB/model routing.
    from map_landmark_instruction import is_landmark_instruction, LandmarkInstructionError
    try:
        known_map = is_landmark_instruction(common['instruction'])
    except LandmarkInstructionError as exc:
        raise InputError(str(exc)) from exc
    if known_map:
        if 'visual_context' in raw:
            raise InputError('已知地标坐标导航不能混入视觉上下文')
        return 'script', copy.deepcopy(raw)
    _,_,residual=script_lex(common['instruction'])
    script={k:copy.deepcopy(v) for k,v in raw.items() if k != 'visual_context'}
    # Preserve the historical explicit marker-observation API, not a fallback
    # for visual language. Its independent validator requires exact templates.
    if not residual or 'visual_task' in raw:
        return 'script',script
    context=raw.get('visual_context')
    if context is None:
        missing=['visual_context.source','visual_context.reference_view']
        if common['instruction_class']=='F':missing.append('visual_context.formation_contract')
        return 'clarify',clarification(common,missing+['visual_context.continuation'])
    if (not isinstance(context,dict) or set(context)-REQUIRED_CONTEXT-{'episode_id'} or
            REQUIRED_CONTEXT-set(context) or context['schema']!=CONTEXT_SCHEMA):
        raise InputError('visual_context 必须是明确的 rgb-instruction-context-v1；不接受模型结果、路径或执行标记')
    request=normalize_visual({'schema':REQUEST_SCHEMA,'instruction':common['instruction'],
        'instruction_class':common['instruction_class'],'fleet':[f'Drone{i+1}' for i in range(common['drone_count'])],
        **{k:copy.deepcopy(context[k]) for k in REQUIRED_CONTEXT-{'schema'}}})
    source=request['source']['type']
    if source=='live_scene_rgb' and 'episode_id' in context:
        raise InputError('实时 RGB 上下文不能混入回放样本')
    if source=='fpv_video' and (not isinstance(context.get('episode_id'),str) or not re.fullmatch(r'UI_[0-9a-f]{16}',context['episode_id'])):
        raise InputError('回放需要已登记的 episode_id，不接受文件路径')
    missing=[f'visual_context.{k}' for k in ('reference_view','formation_contract','continuation')
        if request[k] is None and (k!='formation_contract' or common['instruction_class']=='F')]
    if missing:return 'clarify',clarification(common,missing)
    value={'request':request}
    if source=='fpv_video':value['episode_id']=context['episode_id']
    return 'visual',value
