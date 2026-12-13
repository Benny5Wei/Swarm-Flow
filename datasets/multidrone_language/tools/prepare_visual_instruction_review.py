#!/usr/bin/env python3
"""Prepare a BLIND human-review pack from hashed live diagnostic records.

No labels are generated, no acceptance thresholds are invented and no model
prediction is included in reviewer/. This is NOT independent acceptance itself.
Every source and derivative remains in the development partition.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
DATA=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(DATA/'service'))
from visual_instruction import canonical_hash, normalize_request


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,data):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def prepare(records,output):
    output=Path(output)
    if output.exists():raise ValueError('输出目录必须不存在；禁止覆盖旧评审包')
    for record in records:
        root=Path(record).resolve()
        if root.is_relative_to(output.resolve()) or output.resolve().is_relative_to(root):raise ValueError('输出不能位于输入记录内或包含输入记录')
    if len({Path(record).resolve() for record in records})!=len(records):raise ValueError('记录不得重复计数')
    checked=[]
    for record in records:
        root=Path(record)
        if root.is_symlink():raise ValueError('拒绝符号链接记录')
        index=json.loads((root/'evidence-index.json').read_text())
        for rel,digest in index['files_sha256'].items():
            p=root/rel
            if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()) or not p.is_file() or sha(p)!=digest:raise ValueError('证据哈希/路径异常: '+rel)
        result=json.loads((root/'result.json').read_text());request=normalize_request(result['request'])
        required={'result.json','request.json','input-evidence.json'}|{n+'.input.png' for n in request['fleet']}
        if not required<=set(index['files_sha256']):raise ValueError('索引缺少必需的原始观测')
        evidence=json.loads((root/'input-evidence.json').read_text())
        if evidence!=result['observation'] or request!=json.loads((root/'request.json').read_text()):raise ValueError('结果与记录的请求/观测不一致')
        if result['execution_authorized'] is not False or result['research_accepted'] is not False:raise ValueError('此工具只包装不可执行开发诊断')
        for name in request['fleet']:
            if sha(root/(name+'.input.png'))!=evidence['frames'][name]['png_sha256']:raise ValueError('RGB 帧哈希未绑定')
        checked.append((root,result,request,evidence))
    output.mkdir(parents=True,exist_ok=False)
    manifest=[];reviews=[]
    for i,(root,result,request,evidence) in enumerate(checked,1):
        case=f'case-{i:03d}';public={k:request[k] for k in ('instruction','instruction_class','fleet','reference_view','formation_contract','continuation')}
        destination=output/'reviewer'/case;destination.mkdir(parents=True)
        write(destination/'public-context.json',public)
        for name in request['fleet']:shutil.copy2(root/(name+'.input.png'),destination/(name+'.png'))
        manifest.append({'case_id':case,'diagnostic_record_id':root.name,'source_record_path':str(root.resolve()),
                         'source_evidence_index_sha256':sha(root/'evidence-index.json'),
                         'source_request_sha256':canonical_hash(request),'scene_family':evidence['scene_id'],
                         'asset_family':'not_independently_inventoried','split':'development',
                         'split_group':evidence['scene_id']+':all-assets-all-paraphrases-all-counterfactuals',
                         'independent_label_status':'pending','grounding_accuracy':None})
        # Evaluator-only records; keep outside reviewer/ to blind annotation.
        write(output/'evaluator'/case/'prediction.json',result)
        reviews.append({'case_id':case,'annotator_id':None,'annotation_time_utc':None,
                        'prediction_seen':None,'solvability':None,'target_boxes_normalized':None,
                        'expected_action':None,'expected_target_phrase':None,'expected_target_relation':None,
                        'expected_route_side':None,'expected_formation_requirement':None,
                        'required_clarifications':None,'rationale':None})
    write(output/'evaluator/manifest.json',{'schema':'visual-semantic-blind-pack-v1','cases':manifest,'research_accepted':False})
    write(output/'reviewer/annotations-template.json',{'schema':'independent-visual-semantic-labels-v1','annotations':reviews})
    write(output/'acceptance-readiness.json',{'status':'pending_independent_review','research_accepted':False,'flight_success':None,
        'independent_annotations':0,'required_distinct_human_reviewers':2,'adjudication_required':True,
        'approved_thresholds':None,'held_out_scene_coverage':False,
        'blocking_reasons':['当前全部样本是 development，不是未见测试集','尚无两位独立人工盲标及分歧裁决',
                            '尚无预先批准的定位/澄清/语义指标阈值','资产族未独立盘点；同场景全部样本必须同组']} )
    (output/'reviewer/README.md').write_text('''# 独立盲标待办（不是已验收数据）\n\n仅将本 reviewer 目录分发给两位未参与实现/模型调参的人工标注者；不要分发同级 evaluator 目录。先各自独立标注，再交由第三方裁决分歧。不得把 coding agent 或模型输出当独立人工真值。\n\n图像来自真实已暂停机载 RGB。相对方位以 public-context 的显式参照机为准；未指定时应提出澄清。不要推断目标世界位置/距离。目标在左侧与从左绕行必须分别标注；缺失 F 合同/后续行为需要列入 required_clarifications。\n\nsolvability 从 grounded / ambiguous / not_visible / needs_context / unsupported 中选。框只围可见部分，填 vehicle_name 与 [x1,y1,x2,y2]（0–1）；不可见/缺上下文则不要编造框。每项必须填签名标识、UTC 时间、是否见过预测、理由；标注结果分别另存，模板不得伪造已完成。\n\n所有图像、改写和反事实同属 development；不要跨训练/验证/测试随机拆分。该包即使完成独立标注也不自动成为研究测试集。\n''')
    (output/'ACCEPTANCE.md').write_text('''# 独立验收规则\n\n1. 先校验 evidence-index；任何输入/预测/标注/协议/权重变化均失效。\n2. 盲标隔离：实现者及模型不得填写独立标签；两位独立人工分别标注，分歧须裁决，任何 prediction_seen=true 的标签不能冒充盲标。当前模板全部为空。\n3. 正式测试必须另外冻结 scene/asset-family 分组及未见场景；同源帧、邻帧、改写、F/A 对及反事实必须同组。当前所有 case 仅 development。\n4. 指标分别报告目标可解性、grounding 框/实例、动作/关系/绕行方向/F-A 槽位、澄清正确率与错误硬选率。不可见/歧义不得靠放宽状态集合算成功。\n5. 所有 schema 无效、模型失败、超时、错误硬选都进入分母；不能仅统计生成了图的样本。\n6. 工程检查：目标关系与绕行方向独立；缺参照/合同不默认；F 角色不换位；未被验证的图不可执行。工程检查不能替代真实语义质量。\n7. 阈值须在查看测试预测前由独立批准人冻结；当前 approved_thresholds=null，严禁自行补数宣称通过。\n8. 即使语义验收通过，也不代表局部几何、全队动力学、全程安全/F合规、视觉闭环飞行已通过。\n\n当前结论只能是 pending_independent_review / research_accepted=false。\n''')
    write(output/'evidence-index.json',{'files_sha256':{p.relative_to(output).as_posix():sha(p) for p in sorted(output.rglob('*')) if p.is_file()},'research_accepted':False})
    return manifest

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--record',action='append',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    print(json.dumps({'cases':len(prepare(args.record,args.output)),'status':'pending_independent_review','research_accepted':False}))
