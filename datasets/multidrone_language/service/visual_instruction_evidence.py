"""Frozen RGB preview records and allowlisted, integrity-checked image reads.

This is display evidence only, never a detector, task approval or flight adapter.
No arbitrary file paths are accepted by the HTTP-facing reader.
"""
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import uuid

from PIL import Image
from visual_instruction import InstructionError
from visual_instruction_inputs import safe_file
from visual_rgb import sha256, write_json

SOURCES = ('server.py', 'planner.py', 'visual_instruction.py',
           'visual_instruction_inputs.py',
           'visual_instruction_stages.py', 'visual_instruction_live.py',
           'visual_instruction_sequence.py', 'visual_formation_state.py',
           'visual_task_contract.py', 'visual_instruction_evidence.py', 'requirements.txt')


def freeze_preview(directory):
    directory = Path(directory)
    frozen = directory / 'implementation'
    frozen.mkdir(exist_ok=True)
    for name in SOURCES:
        shutil.copy2(Path(__file__).with_name(name), frozen / name)
    write_json(directory / 'evidence-index.json', {
        'files_sha256': {p.relative_to(directory).as_posix(): sha256(p)
                        for p in sorted(directory.rglob('*'))
                        if p.is_file() and p != directory / 'evidence-index.json'},
        'research_accepted': False, 'flight_executed': False})


def persist_preview(root, request, observation, result, *, directory=None):
    if directory is None:
        directory = Path(root) / 'system/visual_instructions' / ('VI_' + uuid.uuid4().hex[:16])
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / 'request.json', request)
        write_json(directory / 'input-evidence.json', observation['evidence'])
        for name, image in observation['images'].items():
            image.save(directory / (name + '.input.png'), format='PNG')
    directory = Path(directory)
    result['diagnostic_record_id'] = directory.name
    write_json(directory / 'result.json', result)
    freeze_preview(directory)
    return result


def record_rgb(root, ident, vehicle):
    """Return bytes from one indexed onboard image, not a general artifact server."""
    if not isinstance(ident, str) or not re.fullmatch(r'VI[S]?_[0-9a-f]{16}', ident):
        raise InstructionError('无效视觉记录 ID')
    if not isinstance(vehicle, str) or not re.fullmatch(r'Drone(?:[1-9]|10)', vehicle):
        raise InstructionError('仅允许具名机载 RGB，不提供 overview/depth')
    base = Path(root)
    # Check all parents as well as the individual file (safe_file rejects symlinks).
    relative = Path('system/visual_instructions') / ident
    index_path = safe_file(base, relative / 'evidence-index.json')
    if index_path.stat().st_size > 2_000_000:
        raise InstructionError('视觉证据索引过大')
    index = json.loads(index_path.read_text())

    def verified(name, limit):
        path = safe_file(base, relative / name)
        if path.stat().st_size > limit:
            raise InstructionError('视觉证据文件过大')
        data = path.read_bytes()
        expected = index.get('files_sha256', {}).get(name)
        if not expected or hashlib.sha256(data).hexdigest() != expected:
            raise InstructionError('视觉证据哈希不符，拒绝显示')
        return data

    result = json.loads(verified('result.json', 4_000_000))
    if result.get('schema') == 'rgb-instruction-sequence-preview-v1':
        frame = result['sequence_request']['frame_indices'][0]
        if type(frame) is not int or not 0 <= frame <= 18000:
            raise InstructionError('无效序列起始帧')
        name = f'frames/{frame:08d}/{vehicle}.png'
        preview = result['seed_preview']
    elif result.get('schema') == 'rgb-grounded-instruction-preview-v1':
        name = vehicle + '.input.png'
        preview = result
    else:
        raise InstructionError('不是视觉预览证据')
    if preview.get('execution_authorized') is not False or vehicle not in preview.get('request', {}).get('fleet', []):
        raise InstructionError('图像不属于该预览的完整机群')
    evidence = preview.get('observation', {}).get('frames', {}).get(vehicle, {})
    if evidence.get('camera_name') != '0':
        raise InstructionError('仅显示已绑定的机载相机 0')
    data = verified(name, 30_000_000)
    with Image.open(io.BytesIO(data)) as image:
        if image.format != 'PNG' or image.width * image.height > 8_500_000:
            raise InstructionError('无效 RGB PNG')
        digest = hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
        if digest != evidence.get('rgb_sha256'):
            raise InstructionError('显示图像与模型 RGB 输入指纹不一致')
    return data
