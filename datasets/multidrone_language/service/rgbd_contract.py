"""Dependency-free research capture contract; thresholds must be explicit."""
import math

PROFILE = 'swarmflow_rgbd_visual_v1'

def validate_config(config):
    keys = {'depth_min_m', 'depth_max_m', 'max_timestamp_spread_ns'}
    if not isinstance(config, dict) or set(config) != keys:
        raise ValueError('rgbd 必须显式配置 depth_min_m、depth_max_m、max_timestamp_spread_ns；不自动编造校准阈值')
    for key in ('depth_min_m', 'depth_max_m'):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'{key} 必须为有限数字')
    if not 0 <= config['depth_min_m'] < config['depth_max_m']:
        raise ValueError('深度有效范围必须满足 0 <= min < max')
    if type(config['max_timestamp_spread_ns']) is not int or config['max_timestamp_spread_ns'] < 0:
        raise ValueError('max_timestamp_spread_ns 必须为非负整数')
    return dict(config)

