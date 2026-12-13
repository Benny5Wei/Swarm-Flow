"""Independent visual-task scoring from measured audit traces, not plan flags.

No detector/policy/teacher objects enter this module. F and A executions must
supply separate traces. This scorer does not replace the legacy centroid scorer.
"""
import math
import numpy as np
from visual_tasks import VisualTaskError, _finite


def score_visual_trace(trace,contract):
    required={'class','vehicles','target_world_ned_m','min_distance_m','max_distance_m','hold_s',
              'min_pair_separation_m','min_view_angle_deg','max_sample_gap_s'}
    if contract.get('class')=='F':required|={'offsets_ned_m','max_offset_error_m'}
    if set(contract)!=required or contract.get('class') not in ('F','A'):raise VisualTaskError('invalid frozen scoring contract')
    names=contract['vehicles']
    if not names or len(names)!=len(set(names)):raise VisualTaskError('invalid scoring fleet')
    target=np.asarray(contract['target_world_ned_m'],dtype=float)
    if target.shape!=(3,) or not np.isfinite(target).all():raise VisualTaskError('invalid audit target')
    for key in ('min_distance_m','max_distance_m','hold_s','min_pair_separation_m','min_view_angle_deg','max_sample_gap_s'):
        if _finite(contract[key],key)<0:raise VisualTaskError('negative scoring threshold')
    if contract['max_distance_m']<=contract['min_distance_m'] or contract['hold_s']<=0 or contract['max_sample_gap_s']<=0 or contract['min_view_angle_deg']>180:raise VisualTaskError('invalid scoring limits')
    if contract['class']=='F':
        if set(contract['offsets_ned_m'])!=set(names):raise VisualTaskError('missing F offsets')
        if _finite(contract['max_offset_error_m'],'max_offset_error_m')<0:raise VisualTaskError('invalid offset tolerance')
        for p in contract['offsets_ned_m'].values():
            if np.asarray(p).shape!=(3,) or not np.isfinite(p).all():raise VisualTaskError('invalid F offsets')
    start=previous=None;longest=0.;failures=set();safety_failed=False
    for sample in trace:
        timestamp=_finite(sample['t_s'],'t_s')
        if timestamp<0 or (previous is not None and timestamp<=previous):raise VisualTaskError('non-increasing audit time')
        if set(sample['vehicles'])!=set(names):raise VisualTaskError('missing measured vehicle')
        gap=previous is not None and timestamp-previous>contract['max_sample_gap_s']
        current=[];positions={};good=not gap
        if gap:current.append('audit_gap')
        for n in names:
            item=sample['vehicles'][n]
            p=np.asarray(item['position_world_ned_m'],dtype=float)
            if p.shape!=(3,) or not np.isfinite(p).all():raise VisualTaskError('invalid measured position')
            if any(type(item.get(k)) is not bool for k in ('target_visible','target_identity_correct','collision')):raise VisualTaskError('audit booleans must be measured and explicit')
            positions[n]=p;d=float(np.linalg.norm(p-target))
            if not item['target_visible'] or not item['target_identity_correct']:current.append('visibility_or_identity')
            if not contract['min_distance_m']<=d<=contract['max_distance_m']:current.append('observation_distance')
            if item['collision']:current.append('collision');safety_failed=True
        for i,a in enumerate(names):
            for b in names[i+1:]:
                if np.linalg.norm(positions[a]-positions[b])<contract['min_pair_separation_m']:
                    current.append('unsafe_separation');safety_failed=True
        angles=[]
        for i,a in enumerate(names):
            for b in names[i+1:]:
                u,v=positions[a]-target,positions[b]-target;den=np.linalg.norm(u)*np.linalg.norm(v)
                if den:angles.append(math.degrees(math.acos(float(np.clip(np.dot(u,v)/den,-1,1)))))
        if contract['min_view_angle_deg']>0 and (not angles or min(angles)<contract['min_view_angle_deg']):current.append('complementary_view')
        if contract['class']=='F':
            root=np.mean(list(positions.values()),axis=0)
            offsets=contract['offsets_ned_m'];offset_mean=np.mean(list(offsets.values()),axis=0)
            if any(np.linalg.norm(positions[n]-root-(np.array(offsets[n])-offset_mean))>contract['max_offset_error_m'] for n in names):current.append('F_contract')
        good=good and not current;failures.update(current)
        if good:
            if start is None:start=timestamp
            longest=max(longest,timestamp-start)
        else:start=None
        previous=timestamp
    if previous is None:failures.add('empty_trace')
    passed=not safety_failed and longest>=contract['hold_s']
    return {'pass':passed,'longest_continuous_valid_observation_s':longest,'safety_failed':safety_failed,
            'failure_reasons_seen':sorted(failures),'class':contract['class'],
            'scope':'measured_visual_contract_only_not_complete_flight_acceptance'}
