"""UE level registry shared by validation, launch and the console."""
from pathlib import Path

PROJECTS = Path(__file__).resolve().parents[1] / 'system/releases/collection-v12-20261020/projects'
SCENES = {
    'citysample': {'id': 'citysample', 'name': 'City Sample', 'project': str(PROJECTS / 'CitySample/CitySample.uproject'), 'map': '/Game/Map/Big_City_LVL', 'default_spawn': [-76.0,28.5,4.5], 'spawn_revision': 'citysample-junction-targets-20261105', 'default_yaw_degrees': 90.0, 'visible_targets': ['路口蓝色邮箱组','路口圆柱广告牌','广场圆形树池'], 'ambient_traffic_enabled': False, 'ambient_crowd_enabled': False, 'parked_vehicles_enabled': True, 'default_height_m': 20},
    'soulcity': {'id': 'soulcity', 'name': 'Soul City', 'project': str(PROJECTS / 'Blocks/Blocks.uproject'), 'map': '/Game/SoulCity/Maps/LV_Soul_Slum', 'default_spawn': [0,0,-.3], 'default_height_m': 3},
}

FIELD_SCENES = {
    'canyon': ('红岩峡谷', '干涸河道、层状峭壁和可穿行的天然石拱'),
    'coast': ('海岸风场', '海陆交界、红白灯塔和静态风机群'),
    'forest': ('林间瞭望塔', '林冠遮挡、曲折小径和木结构瞭望塔'),
}
for key, (name, description) in FIELD_SCENES.items():
    SCENES[key] = dict(id=key, name=name, description=description, project=SCENES['soulcity']['project'],
                       map='/Game/SwarmFlow/Field/'+key.title(), default_spawn=[0,0,0], default_height_m=5, exposure=-.45,
                       field_preview=True)


def available(scene):
    project = Path(scene['project'])
    if not project.is_file():
        return False
    if 'map' not in scene:  # Historical project-only entries in offline batch fixtures.
        return True
    level = project.parent / 'Content' / (scene['map'].removeprefix('/Game/') + '.umap')
    try:
        return level.is_file() and level.stat().st_size > 0
    except OSError:
        return False


def preview_request(key):
    if not isinstance(key, str) or key not in FIELD_SCENES:
        raise ValueError('未知的野外场景')
    x, y, z = SCENES[key]['default_spawn']
    return dict(scene_id=key, drone_count=3, capture={},
                spawn_positions_ned_m=[dict(vehicle_name=f'Drone{i+1}', x=x, y=y+dy, z=z)
                                       for i,dy in enumerate((-3,0,3))])
