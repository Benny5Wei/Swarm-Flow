"""Explicit, dependency-free opt-in contract for collection-time vision."""
import math

PROFILE = 'swarmflow_rgb_visual_v1'


def validate_visual_config(value):
    keys = {'mode', 'detector', 'target_id', 'instruction',
            'sample_every_n_packets', 'min_confidence'}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError('visual 必须显式配置 mode、detector、target_id、instruction、sample_every_n_packets、min_confidence')
    if value['mode'] != 'shadow_only' or value['detector'] != 'aruco-native':
        raise ValueError('采集视觉当前仅支持 shadow_only / aruco-native；不允许控制输出')
    if type(value['target_id']) is not int or not 0 <= value['target_id'] < 1000:
        raise ValueError('ArUco target_id 必须是 0–999 的整数')
    if type(value['sample_every_n_packets']) is not int or not 1 <= value['sample_every_n_packets'] <= 10000:
        raise ValueError('sample_every_n_packets 必须是 1–10000 的整数')
    text = value['instruction']
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 500:
        raise ValueError('视觉 instruction 必须是 1–500 字的公开检测说明')
    for key in ('min_confidence',):
        v = value[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 < v <= 1:
            raise ValueError(f'{key} 必须在 (0, 1] 内；这些是诊断参数，不是验收阈值')
    return {**value, 'instruction': text.strip()}
