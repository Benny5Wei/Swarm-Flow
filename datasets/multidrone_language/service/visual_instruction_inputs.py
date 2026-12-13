"""Read-only adapter from existing onboard collection artifacts to RGB VLM input.

Never reads depth, overview, trajectory endpoints, obstacle maps or target truth.
Video replay is explicitly lossy/diagnostic, not an indexed native RGB collection.
"""
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image
from visual_instruction import InstructionError, canonical_hash, normalize_request
from visual_rgb import audit_rgb_artifacts, sha256

MAX_SKEW_NS = 50_000_000  # Engineering ingress limit, not a research/sync certification.


def safe_file(root, relative):
    root = Path(root).absolute()
    rel = Path(relative)
    if root.is_symlink() or rel.is_absolute() or '..' in rel.parts:
        raise InstructionError('拒绝符号链接和目录越界')
    p = root
    for part in rel.parts:
        p = p / part
        if p.is_symlink():
            raise InstructionError('采集证据不允许符号链接')
    if not p.is_file() or not p.resolve().is_relative_to(root.resolve()):
        raise InstructionError('找不到有效采集文件: ' + str(rel))
    return p


def _json(root, relative):
    p = safe_file(root, relative)
    if p.stat().st_size > 2_000_000:
        raise InstructionError('采集索引过大')
    return json.loads(p.read_text())


def _check_image(image):
    if image.mode != 'RGB' or not 16 <= image.width <= 4096 or not 16 <= image.height <= 2160:
        raise InstructionError('需要有界的原生 RGB 图像，不允许深度/调色板/灰度输入')


def _packet(root, request):
    # Existing indexed-image/source audit is retained; no bypass through unindexed paths.
    audit = audit_rgb_artifacts(root)
    if audit.get('pass') is not True:
        raise InstructionError('既有 RGB 包未通过采集证据审计: ' + json.dumps(audit, ensure_ascii=False)[:1000])
    cid = request['source']['capture_id']
    relative = f'policy/rgb/{cid}/packet.json'
    packet_path = safe_file(root, relative)
    packet = _json(root, relative)
    if set(packet['vehicles']) != set(request['fleet']):
        raise InstructionError('请求机群与采集包不一致，禁止挑掉飞机')
    images, frames = {}, {}
    for name in request['fleet']:
        item = packet['vehicles'][name]
        if item['rgb_path'] != f'{name}/rgb.png' or item['camera_name'] != '0':
            raise InstructionError('不是受支持的机载相机原图路径')
        path = safe_file(root, f'policy/rgb/{cid}/{name}/rgb.png')
        with Image.open(path) as original:
            _check_image(original)
            im = original.copy()
        pixel_hash = hashlib.sha256(im.tobytes()).hexdigest()
        if sha256(path) != item['rgb_sha256'] or pixel_hash != item['packed_rgb_sha256']:
            raise InstructionError('原始 RGB 字节/文件哈希不匹配')
        if type(item['timestamp_ns']) is not int or type(item['state_timestamp_ns']) is not int or abs(item['timestamp_ns']-item['state_timestamp_ns']) > MAX_SKEW_NS:
            raise InstructionError('RGB 与状态时戳超出入口限值')
        images[name] = im
        frames[name] = {'camera_name': item['camera_name'], 'image_path': str(path.relative_to(root)),
                        'image_sha256': item['rgb_sha256'], 'rgb_sha256': pixel_hash,
                        'width': im.width, 'height': im.height, 'simulation_timestamp_ns': item['timestamp_ns']}
    return images, frames, {'source_kind': 'indexed_rgb_packet', 'packet_sha256': sha256(packet_path),
                            'capture_id': cid, 'runtime_binding_sha256': canonical_hash(packet['source_identity']),
                            'artifact_integrity_audited': True, 'native_sync_certified': False}


def _video(root, request):
    import av  # Only the collection environment decodes; model worker is not given simulator/episode paths.
    manifest = _json(root, 'manifest.json')
    if manifest.get('status') not in ('pending_review', 'saved', 'accepted', 'approved', 'rejected', 'failed'):
        raise InstructionError('仅可读取已结束 episode，不读取仍在采集的录像')
    if manifest.get('request', {}).get('drone_count') != len(request['fleet']):
        raise InstructionError('请求机群与原采集机群不一致')
    settings = _json(root, 'config/airsim-settings.json')
    if set(settings.get('Vehicles', {})) != set(request['fleet']):
        raise InstructionError('相机配置未覆盖完整机群')
    frames, images = {}, {}
    frame_index = request['source']['frame_index']
    for name in request['fleet']:
        video_rel = f'video/{name}/video.mp4'
        path = safe_file(root, video_rel)
        stat = path.stat()
        digest = sha256(path)
        index_path = safe_file(root, f'video/{name}/timestamps.csv')
        with index_path.open(newline='') as f:
            chosen, previous = None, -1
            for i, row in enumerate(csv.DictReader(f)):
                if int(row['frame']) != i or int(row['simulation_timestamp_ns']) <= previous:
                    raise InstructionError('FPV 索引帧号/时间戳损坏')
                previous = int(row['simulation_timestamp_ns'])
                if i == frame_index:
                    chosen = row
                    break
        if chosen is None:
            raise InstructionError('所选帧不在原采集时间戳索引中')
        image = None
        with av.open(str(path)) as container:
            if len(container.streams.video) != 1:
                raise InstructionError('需要单一机载视频流')
            stream = container.streams.video[0]
            if not 16 <= stream.width <= 4096 or not 16 <= stream.height <= 2160:
                raise InstructionError('视频尺寸超出入口限制')
            for i, frame in enumerate(container.decode(stream)):
                if i == frame_index:
                    image = frame.to_image().convert('RGB')
                    pts, time_base = frame.pts, str(frame.time_base)
                    break
        if image is None or pts is None:
            raise InstructionError('无法解码对应机载录像帧')
        after = path.stat()
        if (stat.st_size, stat.st_mtime_ns, stat.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise InstructionError('采集录像在读取过程中发生变化')
        _check_image(image)
        camera = settings['Vehicles'][name].get('Cameras', {}).get('0', {})
        if camera.get('External') or camera.get('ExternalLocal'):
            raise InstructionError('相机 0 被配置为外部视角，拒绝使用')
        images[name] = image
        frames[name] = {'camera_name': '0', 'camera_binding': 'collector_fpv_camera_0',
                        'video_path': video_rel, 'video_sha256': digest,
                        'timestamp_index_sha256': sha256(index_path), 'frame_index': frame_index,
                        'pts': pts, 'time_base': time_base,
                        'simulation_timestamp_ns': int(chosen['simulation_timestamp_ns']),
                        'recorded_source_image_sha256': chosen['image_sha256'],
                        'recorded_hash_matches_decoded_rgb': None,
                        'rgb_sha256': hashlib.sha256(image.tobytes()).hexdigest(),
                        'width': image.width, 'height': image.height}
    return images, frames, {'source_kind': 'historical_lossy_fpv_video_replay',
                            'manifest_sha256': sha256(safe_file(root, 'manifest.json')),
                            'camera_settings_sha256': sha256(safe_file(root, 'config/airsim-settings.json')),
                            'artifact_integrity_audited': False, 'native_sync_certified': False,
                            'warning': '解码帧非原始采集像素；原像素哈希不作为有损解码校验；只作语义诊断'}


def load_observation(episode, raw_request):
    request = normalize_request(raw_request)
    if request['source']['type'] == 'live_scene_rgb':
        raise InstructionError('实时来源必须走自有场景接口，不能伪装成离线文件')
    root = Path(episode).absolute()
    if root.is_symlink() or not root.is_dir():
        raise InstructionError('episode 必须是实际采集目录')
    loader = _packet if request['source']['type'] == 'rgb_packet' else _video
    images, frames, evidence = loader(root, request)
    stamps = [f['simulation_timestamp_ns'] for f in frames.values()]
    if max(stamps)-min(stamps) > MAX_SKEW_NS:
        raise InstructionError('各机图像时间差超出入口限值，不合并成同时观测')
    evidence.update(frames=frames, fleet_timestamp_spread_ns=max(stamps)-min(stamps),
                    ingress_max_skew_ns=MAX_SKEW_NS, observation_modality='RGB',
                    source_read_only=True, geometry_available=False)
    return {'images': images, 'evidence': evidence}
