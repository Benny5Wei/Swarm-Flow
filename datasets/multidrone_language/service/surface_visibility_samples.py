"""Deterministic, identity-matched samples from the registered surface survey.

These samples describe a measured local surface, never a full mesh silhouette.
Fresh camera-to-surface traces remain mandatory for every vehicle.
"""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _registered_source(root, geometry):
    root = Path(root).resolve()
    source = (root / geometry.get('source_evidence', '')).resolve()
    if not source.is_relative_to(root / 'system') or not source.is_file():
        raise ValueError('表面可见性缺少已登记测量证据')
    return source.read_bytes(), str(source.relative_to(root))


def _registered_record(data, landmark_id):
    document = json.loads(data)
    if not isinstance(document, dict) or not isinstance(document.get('landmarks'), list):
        raise ValueError('已登记表面测量文档格式无效')
    records = [r for r in document['landmarks']
               if isinstance(r, dict) and r.get('landmark_id') == landmark_id]
    if len(records) != 1:
        raise ValueError('已登记表面测量缺少唯一地标记录')
    return records[0]


def freeze_registered_survey(record, root=ROOT):
    """Retain the original survey bytes, including all profiles and sections."""
    meta = record['teacher_metadata']
    geometry = meta.get('geometry_3d') or {}
    data, evidence_path = _registered_source(root, geometry)
    survey = {'schema': 'frozen-registered-surface-survey-v1',
              'landmark_id': record['landmark_id'], 'source_evidence': evidence_path,
              'source_sha256': hashlib.sha256(data).hexdigest(),
              'source_content_utf8': data.decode('utf-8')}
    # Validate the original registration and distinct measured points now, while
    # the operator can still correct a selection. Never substitute click samples.
    measured_samples({'source': 'frozen_manual_scene_selection',
                      'landmark_id': record['landmark_id'], 'landmark_geometry_3d': geometry,
                      'native_surface_registration': meta['native_surface_registration'],
                      'selection_surface_survey': survey})
    return survey


def measured_samples(resolution):
    geometry = resolution.get('landmark_geometry_3d') or {}
    survey = resolution.get('selection_surface_survey')
    manual_samples = False
    if survey is None and resolution.get('source') == 'frozen_manual_scene_selection':
        raise ValueError('冻结选点缺少原始表面测量，请重新选点并保存')
    if survey is not None:
        if (resolution.get('source') != 'frozen_manual_scene_selection'
                or not isinstance(survey, dict)
                or survey.get('landmark_id') != resolution['landmark_id']):
            raise ValueError('选点表面测量身份不一致')
        if survey.get('schema') == 'manual-selection-surface-survey-v1':
            manual_samples = True
            record = survey
            data = json.dumps(survey, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
        elif survey.get('schema') == 'frozen-registered-surface-survey-v1':
            content = survey.get('source_content_utf8')
            if not isinstance(content, str):
                raise ValueError('冻结表面测量缺少原始文档')
            data = content.encode('utf-8')
            if (hashlib.sha256(data).hexdigest() != survey.get('source_sha256')
                    or survey.get('source_evidence') != geometry.get('source_evidence')):
                raise ValueError('冻结表面测量来源或校验码不一致')
            record = _registered_record(data, resolution['landmark_id'])
        else:
            raise ValueError('选点表面测量格式无效')
        evidence_path = survey['source_evidence']
    else:
        data, evidence_path = _registered_source(ROOT, geometry)
        record = _registered_record(data, resolution['landmark_id'])
    registration = resolution['native_surface_registration']

    def same(hit):
        return (hit.get('blocking_hit') is True
                and hit.get('component_path') == registration['component_path']
                and hit.get('hit_item') == registration['hit_item'])

    if record is None or not same(record.get('reference_trace', {})):
        raise ValueError('表面采样测量与登记实例不一致')
    if math.dist(record['reference_trace']['impact_world_ned_m'], registration['impact_world_ned_m']) > .05:
        raise ValueError('表面采样测量锚点改变')
    if manual_samples and (not isinstance(record.get('samples'), list)
                           or any(not same(hit) for hit in record['samples'])):
        raise ValueError('选点表面采样必须逐点命中登记实例')
    points = [registration['impact_world_ned_m']]
    if manual_samples:
        points.extend(hit['impact_world_ned_m'] for hit in record['samples'])
    else:
        for profile in record.get('profiles', []):
            points.extend(profile['hits_world_ned_m'])
    for section in record.get('vertical_sections', []):
        points.extend(hit['impact_world_ned_m'] for key in ('from_above', 'from_below')
                      if same(hit := section.get(key, {})))
    if any(len(p) != 3 or not all(type(x) in (float, int) and math.isfinite(x) for x in p) for p in points):
        raise ValueError('表面采样坐标无效')
    # Cover the measured section without choosing points according to whether
    # a particular camera happens to see them. Repeated anchors cannot count.
    selected = [points[0]]
    while len(selected) < 9:
        point = max(points, key=lambda p: min(math.dist(p, q) for q in selected))
        if min(math.dist(point, q) for q in selected) < .03:
            raise ValueError('已登记表面缺少9个相互独立的测量点')
        selected.append(point)
    return {'points_world_ned_m': selected, 'source_evidence': evidence_path,
            'source_sha256': hashlib.sha256(data).hexdigest(),
            'scope': 'nine_distinct_measured_local_surface_points_not_full_object_area'}
