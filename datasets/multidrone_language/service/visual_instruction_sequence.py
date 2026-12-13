"""Causal, same-camera RGB association hypotheses, NOT a verified object tracker.

Only the seed RGB is sent to the language model. No reselection, reinitialization,
world coordinates, target truth, depth, flight commands, or acceptance thresholds.
"""
import copy
import csv
import hashlib
import math
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np
from visual_instruction import InstructionError, canonical_hash, decompose, fields, normalize_request
from visual_instruction_inputs import MAX_SKEW_NS, _check_image, _json, safe_file
from visual_rgb import sha256

SCHEMA = 'rgb-instruction-sequence-preview-v1'
# Frozen BEFORE real sequence inference. Engineering rejection limits, not research thresholds.
PARAMETERS = {
    'version': 'rgb-lk-affine-causal-20261029-v1', 'opencv_version': '4.11.0',
    'max_frames': 8, 'max_step_frames': 15, 'max_span_frames': 60,
    'max_step_ns': 1_000_000_000, 'max_span_ns': 3_000_000_000,
    'max_corners': 200, 'quality_level': .01, 'min_distance_px': 7,
    'mask_inset_fraction': .05, 'min_seed_features': 24, 'min_inliers': 12,
    'lk_window': 21, 'lk_levels': 3, 'lk_iterations': 30, 'lk_epsilon': .01,
    'max_fb_error_px': 1.5, 'ransac_error_px': 3., 'ransac_iterations': 2000,
    'ransac_confidence': .99, 'ransac_refine_iterations': 10, 'rng_seed': 0,
    'min_inlier_fraction': .65, 'min_hull_box_fraction': .12,
    'min_scale': .85, 'max_scale': 1.18, 'max_rotation_deg': 12.,
    'max_translation_image_fraction': .2, 'min_median_motion_px': .5,
    'min_box_side_px': 24, 'opencv_threads': 1,
}
GUARDS = dict(execution_authorized=False, grounding_verified=False,
              feasibility_verified=False, target_identity_verified=False,
              task_success=None, research_accepted=False)


def normalize_sequence(raw):
    fields(raw, {'episode_id', 'request', 'frame_indices'}, 'sequence preview')
    import re
    if not isinstance(raw['episode_id'], str) or not re.fullmatch(r'UI_[0-9a-f]{16}', raw['episode_id']):
        raise InstructionError('序列需要已登记的样本 ID，不接受路径')
    request = normalize_request(raw['request'])
    indices = raw['frame_indices']
    if request['source']['type'] != 'fpv_video':
        raise InstructionError('多帧诊断仅接受历史 FPV 回放；不偷偷运行/推进仿真')
    if (not isinstance(indices, list) or not 2 <= len(indices) <= PARAMETERS['max_frames'] or
            any(type(i) is not int or not 0 <= i <= 18000 for i in indices) or
            indices[0] != request['source']['frame_index'] or
            any(not 0 < b-a <= PARAMETERS['max_step_frames'] for a, b in zip(indices, indices[1:])) or
            indices[-1]-indices[0] > PARAMETERS['max_span_frames']):
        raise InstructionError('需 2–8 个严格递增帧号；首帧与回放帧相同、间隔 ≤15、总跨度 ≤60')
    return {'episode_id': raw['episode_id'], 'request': request, 'frame_indices': list(indices)}


def _stat(path):
    s = path.stat()
    return (s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


@contextmanager
def replay_sequence(episode, raw):
    """One forward decoder per onboard camera; future RGB is yielded only on demand.

    File hashes bind an immutable replay, not target truth or native RGB certification.
    Even when association stops early, every bound file is rechecked before returning.
    """
    import av
    raw = normalize_sequence(raw)
    request, indices = raw['request'], raw['frame_indices']
    root = Path(episode).absolute()
    if root.is_symlink() or not root.is_dir():
        raise InstructionError('episode 必须是实际采集目录')
    relatives = ['manifest.json', 'config/airsim-settings.json'] + [
        f'video/{n}/{f}' for n in request['fleet'] for f in ('video.mp4', 'timestamps.csv')]
    paths = {r: safe_file(root, r) for r in relatives}
    stats = {r: _stat(p) for r, p in paths.items()}
    hashes = {r: sha256(p) for r, p in paths.items()}
    manifest = _json(root, 'manifest.json')
    settings = _json(root, 'config/airsim-settings.json')
    if (manifest.get('id') != raw['episode_id'] or manifest.get('status') not in
            ('pending_review', 'saved', 'accepted', 'approved', 'rejected', 'failed') or
            manifest.get('request', {}).get('drone_count') != len(request['fleet'])):
        raise InstructionError('序列必须绑定已结束样本及完整机群')
    if set(settings.get('Vehicles', {})) != set(request['fleet']):
        raise InstructionError('相机配置未覆盖完整机群')
    rows = {}
    for name in request['fleet']:
        camera = settings['Vehicles'][name].get('Cameras', {}).get('0', {})
        if camera.get('External') or camera.get('ExternalLocal'):
            raise InstructionError('外置相机不得作为机载视图')
        rows[name] = {}
        path = paths[f'video/{name}/timestamps.csv']
        if path.stat().st_size > 8_000_000:
            raise InstructionError('时间索引过大')
        previous = -1
        with path.open(newline='') as f:
            for i, row in enumerate(csv.DictReader(f)):
                try:
                    stamp = int(row['simulation_timestamp_ns'])
                    if int(row['frame']) != i or stamp <= previous:
                        raise ValueError('nonmonotonic index')
                    previous = stamp
                    if i in indices:
                        rows[name][i] = row
                    if i == indices[-1]:
                        break
                except (ValueError, KeyError) as exc:
                    raise InstructionError('FPV 索引帧号/时间戳损坏') from exc
        if set(rows[name]) != set(indices):
            raise InstructionError('所选帧不在采集索引中')
    binding = {'episode_id': raw['episode_id'], 'files_sha256': hashes, 'fleet': request['fleet']}
    with ExitStack() as stack:
        decoders = {}
        for name in request['fleet']:
            container = stack.enter_context(av.open(str(paths[f'video/{name}/video.mp4'])))
            if len(container.streams.video) != 1:
                raise InstructionError('需要单一机载视频流')
            stream = container.streams.video[0]
            if not 16 <= stream.width <= 4096 or not 16 <= stream.height <= 2160:
                raise InstructionError('视频尺寸超出入口限制')
            decoders[name] = iter(container.decode(stream))

        def observations():
            previous_index = -1
            for index in indices:
                images, frames = {}, {}
                for name, decoder in decoders.items():
                    try:
                        for _ in range(index-previous_index):
                            frame = next(decoder)
                    except StopIteration as exc:
                        raise InstructionError('无法解码对应机载帧') from exc
                    if frame.pts is None:
                        raise InstructionError('视频缺少 PTS')
                    image = frame.to_image().convert('RGB')
                    _check_image(image)
                    images[name] = image
                    frames[name] = {
                        'camera_name': '0', 'camera_binding': 'collector_fpv_camera_0',
                        'video_path': f'video/{name}/video.mp4',
                        'video_sha256': hashes[f'video/{name}/video.mp4'],
                        'timestamp_index_sha256': hashes[f'video/{name}/timestamps.csv'],
                        'frame_index': index, 'pts': frame.pts, 'time_base': str(frame.time_base),
                        'simulation_timestamp_ns': int(rows[name][index]['simulation_timestamp_ns']),
                        'recorded_source_image_sha256': rows[name][index]['image_sha256'],
                        'recorded_hash_matches_decoded_rgb': None,
                        'rgb_sha256': hashlib.sha256(image.tobytes()).hexdigest(),
                        'width': image.width, 'height': image.height,
                    }
                previous_index = index
                stamps = [f['simulation_timestamp_ns'] for f in frames.values()]
                if max(stamps)-min(stamps) > MAX_SKEW_NS:
                    raise InstructionError('各机时戳差超出入口限值')
                yield {'images': images, 'evidence': {
                    'source_kind': 'historical_lossy_fpv_video_replay', 'frames': frames,
                    'source_binding_sha256': canonical_hash(binding), 'source_binding': binding,
                    'camera_settings_sha256': hashes['config/airsim-settings.json'],
                    'manifest_sha256': hashes['manifest.json'], 'source_read_only': True,
                    'observation_modality': 'RGB', 'geometry_available': False,
                    'artifact_integrity_audited': False, 'native_sync_certified': False,
                    'fleet_timestamp_spread_ns': max(stamps)-min(stamps),
                    'warning': '历史有损解码 RGB；仅作因果关联开发诊断，不是原生同步认证',
                }}
        iterator = observations()
        try:
            yield iterator
        finally:
            iterator.close()
            for rel, path in paths.items():
                if safe_file(root, rel) != path or _stat(path) != stats[rel] or sha256(path) != hashes[rel]:
                    raise InstructionError('源文件在序列诊断期间发生变化；拒绝结果')


def _cv():
    try:
        import cv2
    except ImportError as exc:
        raise InstructionError('缺少冻结的 OpenCV 依赖；不会使用替代关联结果') from exc
    if cv2.__version__ != PARAMETERS['opencv_version']:
        raise InstructionError('光流依赖版本不匹配；不得静默更换冻结实现')
    cv2.setNumThreads(PARAMETERS['opencv_threads'])
    return cv2


def _coverage(points, corners, cv):
    area = float(np.prod(np.maximum(np.ptp(corners, axis=0), 1.)))
    return float(cv.contourArea(cv.convexHull(points.astype(np.float32)))) / area


class RGBHypothesis:
    """Sparse feature continuity inside an unverified VLM box; NOT semantic identity."""
    def __init__(self, image, bbox):
        self.cv = _cv()
        self.gray = self.cv.cvtColor(np.asarray(image), self.cv.COLOR_RGB2GRAY)
        self.size = image.size
        w, h = self.size
        x1, y1, x2, y2 = np.asarray(bbox, dtype=np.float32)*[w, h, w, h]
        self.corners = np.asarray([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], dtype=np.float32)
        self.reason = None
        if min(x2-x1, y2-y1) < PARAMETERS['min_box_side_px']:
            self.reason = 'seed_box_too_small'
        mask = np.zeros_like(self.gray)
        inset = PARAMETERS['mask_inset_fraction']
        dx, dy = (x2-x1)*inset, (y2-y1)*inset
        mask[math.ceil(y1+dy):math.floor(y2-dy), math.ceil(x1+dx):math.floor(x2-dx)] = 255
        self.points = self.cv.goodFeaturesToTrack(self.gray, PARAMETERS['max_corners'],
            PARAMETERS['quality_level'], PARAMETERS['min_distance_px'], mask=mask)
        count = 0 if self.points is None else len(self.points)
        self.metrics = {'seed_features': count}
        if count < PARAMETERS['min_seed_features']:
            self.reason = self.reason or 'seed_insufficient_features'
        elif _coverage(self.points.reshape(-1,2), self.corners, self.cv) < PARAMETERS['min_hull_box_fraction']:
            self.reason = self.reason or 'seed_insufficient_spatial_support'

    def advance(self, image):
        if self.reason:
            return {'status': 'stopped', 'reason': self.reason, 'metrics': self.metrics}
        if image.size != self.size:
            raise InstructionError('同相机图像尺寸改变')
        cv, p = self.cv, PARAMETERS
        current = cv.cvtColor(np.asarray(image), cv.COLOR_RGB2GRAY)
        options = dict(winSize=(p['lk_window'],)*2, maxLevel=p['lk_levels'],
            criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, p['lk_iterations'], p['lk_epsilon']))
        forward, sf, _ = cv.calcOpticalFlowPyrLK(self.gray, current, self.points, None, **options)
        def stop(reason, metrics):
            self.reason = reason
            return {'status': 'stopped', 'reason': reason, 'metrics': metrics}
        if forward is None or not np.isfinite(forward).all():
            return stop('optical_flow_unavailable', {})
        backward, sb, _ = cv.calcOpticalFlowPyrLK(current, self.gray, forward, None, **options)
        if backward is None or not np.isfinite(backward).all():
            return stop('backward_flow_unavailable', {})
        old, new = self.points.reshape(-1,2), forward.reshape(-1,2)
        error = np.linalg.norm(old-backward.reshape(-1,2), axis=1)
        w, h = self.size
        valid = (sf.ravel()==1)&(sb.ravel()==1)&(error<=p['max_fb_error_px'])
        valid &= (new[:,0]>=0)&(new[:,0]<w)&(new[:,1]>=0)&(new[:,1]<h)
        metrics = {'input_features': len(old), 'consistent_features': int(valid.sum())}
        if valid.sum() < p['min_inliers']:
            return stop('insufficient_consistent_features', metrics)
        old, new = old[valid], new[valid]
        cv.setRNGSeed(p['rng_seed'])
        affine, mask = cv.estimateAffinePartial2D(old, new, method=cv.RANSAC,
            ransacReprojThreshold=p['ransac_error_px'], maxIters=p['ransac_iterations'],
            confidence=p['ransac_confidence'], refineIters=p['ransac_refine_iterations'])
        if affine is None or mask is None or not np.isfinite(affine).all():
            return stop('no_robust_transform', metrics)
        mask = mask.ravel().astype(bool)
        metrics.update(inliers=int(mask.sum()), inlier_fraction=float(mask.mean()))
        if mask.sum() < p['min_inliers'] or mask.mean() < p['min_inlier_fraction']:
            return stop('insufficient_robust_support', metrics)
        corners = cv.transform(self.corners[None], affine)[0]
        coverage = min(_coverage(old[mask],self.corners,cv), _coverage(new[mask],corners,cv))
        scale = float(np.linalg.norm(affine[:,0]))
        rotation = math.degrees(math.atan2(affine[1,0],affine[0,0]))
        translation = float(np.linalg.norm(affine[:,2]))
        motion = float(np.median(np.linalg.norm(new[mask]-old[mask],axis=1)))
        metrics.update(spatial_support=coverage, scale=scale, rotation_deg=rotation,
            translation_px=translation, median_motion_px=motion, affine_2x3=affine.tolist())
        if coverage < p['min_hull_box_fraction']:
            return stop('insufficient_spatial_support', metrics)
        if not p['min_scale'] <= scale <= p['max_scale'] or abs(rotation) > p['max_rotation_deg'] or translation > max(w,h)*p['max_translation_image_fraction']:
            return stop('transform_outside_engineering_limits', metrics)
        if not np.isfinite(corners).all() or (corners<0).any() or (corners[:,0]>=w).any() or (corners[:,1]>=h).any():
            return stop('target_leaves_view', metrics)
        if motion < p['min_median_motion_px']:
            return stop('insufficient_motion_evidence', metrics)
        self.gray, self.corners, self.points = current, corners, new[mask].reshape(-1,1,2)
        bounds = [*corners.min(axis=0), *corners.max(axis=0)]
        return {'status': 'association_candidate', 'reason': None, 'metrics': metrics,
            'bbox_xyxy': (np.asarray(bounds)/[w,h,w,h]).tolist(),
            'quad_xy': (corners/[w,h]).tolist(), 'target_identity_verified': False}


def _validate_step(previous, current, seed, request):
    if current['evidence'].get('source_binding_sha256') != seed['evidence'].get('source_binding_sha256'):
        raise InstructionError('序列来源指纹改变，禁止跨样本关联')
    for name in request['fleet']:
        before, now = previous['evidence']['frames'][name], current['evidence']['frames'][name]
        for key in ('camera_name', 'video_sha256', 'timestamp_index_sha256', 'width', 'height'):
            if now[key] != before[key]:
                raise InstructionError('序列相机/视频/尺寸绑定改变')
        dt = now['simulation_timestamp_ns']-before['simulation_timestamp_ns']
        span = now['simulation_timestamp_ns']-seed['evidence']['frames'][name]['simulation_timestamp_ns']
        if not 0 < dt <= PARAMETERS['max_step_ns'] or not 0 < span <= PARAMETERS['max_span_ns']:
            raise InstructionError('序列时间倒退、重复或跨度过大')
        if now['pts']*Fraction(now['time_base']) <= before['pts']*Fraction(before['time_base']):
            raise InstructionError('视频呈现时戳未严格递增')


def sequence_preview(raw, observations, backend, on_observation=None):
    """Consumes only seed + observed prefix; a stopped hypothesis never restarts."""
    raw = normalize_sequence(raw)
    request = raw['request']
    iterator = iter(observations)
    def take(index):
        try:
            observation = next(iterator)
        except StopIteration as exc:
            raise InstructionError('序列观察缺失') from exc
        if set(observation['images']) != set(request['fleet']) or set(observation['evidence']['frames']) != set(request['fleet']):
            raise InstructionError('序列观察必须包含完整机群')
        for name, im in observation['images'].items():
            _check_image(im)
            f = observation['evidence']['frames'][name]
            if f['frame_index'] != index or f['rgb_sha256'] != hashlib.sha256(im.tobytes()).hexdigest():
                raise InstructionError('帧号或 RGB 像素哈希改变')
        if on_observation:
            on_observation(index, observation)
        return observation
    seed = take(raw['frame_indices'][0])
    seed_result = decompose(request, seed, backend)
    result = {'schema': SCHEMA, **GUARDS, 'sequence_request': raw,
        'sequence_request_sha256': canonical_hash(raw), 'seed_preview': seed_result,
        'status': 'seed_blocked', 'parameters': copy.deepcopy(PARAMETERS),
        'parameters_sha256': canonical_hash(PARAMETERS), 'steps': [],
        'processed_frame_indices': [raw['frame_indices'][0]], 'initial_relation_only': True,
        'online_tracking_verified': False, 'geometry_available': False,
        'warning': '二维局部特征连续性不是语义身份或全楼轮廓；可能跟到背景/遮挡物，需独立核验。不允许飞行。'}
    if seed_result['status'] != 'decomposed_preview':
        result['stop_reason'] = 'seed_' + seed_result['status']
        return result
    if len((seed_result.get('proposal') or {}).get('steps', [])) > 1:
        result['stop_reason'] = 'ordered_multi_target_tracking_not_supported'
        result['warning'] = '多动作目标分别绑定；当前关联器只支持单目标。未读取后续帧、未把第一步关联当作整条指令验证。'
        return result
    target = seed_result['graph']['target_binding']
    name = target['vehicle_name']
    result['hypothesis_id'] = canonical_hash({'request': raw, 'seed_rgb': seed['evidence']['frames'][name]['rgb_sha256'], 'candidate': target['id']})
    result['reference_view'] = {'vehicle_name': name, 'camera_name': seed['evidence']['frames'][name]['camera_name']}
    tracker = RGBHypothesis(seed['images'][name], target['bbox_xyxy'])
    result['seed_metrics'] = tracker.metrics
    if tracker.reason:
        result.update(status='association_stopped', stop_reason=tracker.reason)
        return result
    previous = seed
    for index in raw['frame_indices'][1:]:
        current = take(index)
        _validate_step(previous, current, seed, request)
        result['processed_frame_indices'].append(index)
        before, now = previous['evidence']['frames'][name], current['evidence']['frames'][name]
        if before['rgb_sha256'] == now['rgb_sha256']:
            step = {'status': 'stopped', 'reason': 'repeated_rgb_observation', 'metrics': {}}
        else:
            step = tracker.advance(current['images'][name])
        step.update(frame_index=index, simulation_timestamp_ns=now['simulation_timestamp_ns'],
            previous_rgb_sha256=before['rgb_sha256'], rgb_sha256=now['rgb_sha256'],
            hypothesis_id=result['hypothesis_id'], target_identity_verified=False)
        result['steps'].append(step)
        if step['status'] != 'association_candidate':
            status = 'static_observation' if step['reason'] in ('repeated_rgb_observation','insufficient_motion_evidence') else 'association_stopped'
            result.update(status=status, stop_reason=step['reason'])
            return result
        previous = current
    result.update(status='association_candidate', stop_reason=None)
    return result
