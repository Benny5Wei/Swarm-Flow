"""UE scene registry shared by planning, launch and the console."""
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[3]
PROJECTS = Path(__file__).resolve().parents[1] / 'system/releases/collection-v12-20261020/projects'
UNREALZOO_PACKAGE = ROOT / 'downloads/unrealzoo'
UNREALZOO_BINARY = (UNREALZOO_PACKAGE / 'UnrealZoo_UE5_7_Linux_v3.1.5/'
                    'UnrealZoo_UE5_7/Binaries/Linux/UnrealZoo_UE5_7')
UNREALZOO_GYM = ROOT / 'atom_skill/local/third_party/unrealzoo-gym'
UNREALZOO_RUNTIME_PYTHON = ROOT / '.venv-airsim/bin/python'
UNREALZOO_RUNTIME_PACKAGES = UNREALZOO_PACKAGE / 'runtime-packages'
SCENES = {
    'citysample': {'id': 'citysample', 'name': 'City Sample', 'project': str(PROJECTS / 'CitySample/CitySample.uproject'), 'map': '/Game/Map/Big_City_LVL', 'default_spawn': [-76.0,28.5,4.5], 'spawn_revision': 'citysample-junction-targets-20261105', 'default_yaw_degrees': 90.0, 'visible_targets': ['路口蓝色邮箱组','路口圆柱广告牌','广场圆形树池'], 'ambient_traffic_enabled': False, 'ambient_crowd_enabled': False, 'parked_vehicles_enabled': True, 'default_height_m': 20},
    'soulcity': {'id': 'soulcity', 'name': 'Soul City', 'project': str(PROJECTS / 'Blocks/Blocks.uproject'), 'map': '/Game/SoulCity/Maps/LV_Soul_Slum', 'default_spawn': [0,0,-.3], 'default_height_m': 3},
}

FIELD_SCENES = {
    'canyon': ('红岩峡谷', '干涸河道、层状峭壁和可穿行的天然石拱'),
    'coast': ('海岸风场', '海陆交界、红白灯塔和静态风机群'),
    'forest': ('林间瞭望塔', '林冠遮挡、曲折小径和木结构瞭望塔'),
}
# Surveyed in UE world coordinates (cm, +Z up). Each view is XYZ, pitch, yaw,
# horizontal FOV in degrees. Drone XYZ is the pawn origin, not a ground target.
UNREALZOO_SCENES = {
    'cargo_port': dict(
        name='夜间货港', map='ContainerYard_Night', preview_group='工业与场馆',
        description='红色岸桥横跨装卸车道。三机分别查看岸桥、彩色集装箱垛和靠泊的蓝色货轮。',
        overview=[4100, -7000, 5730, -26, 135, 78],
        stations=[['红色岸桥', -3650, -3820, 1220, -8, 90, 75],
                  ['集装箱垛', 1170, -5700, 2190, -21, 124, 78],
                  ['蓝色货轮', 670, 5960, 2750, -20, -158, 74]]),
    'industrial_plant': dict(
        name='管廊厂区', map='Map_ChemicalPlant_1', preview_group='工业与场馆',
        description='管线在不同高度穿过厂房和塔架。三机分别查看编号厂房、屋顶风扇和跨路管廊。',
        overview=[-5100, -9800, -5800, -23, 42, 78],
        stations=[['03 号厂房', -1550, -1250, -9810, -10, -30, 75],
                  ['屋顶风扇阵列', 3260, 4000, -8440, -28, -35, 75],
                  ['跨路管廊', 470, -1180, -10300, -15, 79, 78]]),
    'stadium': dict(
        name='灯光球场', map='Stadium', preview_group='工业与场馆',
        description='红色看台围绕条纹草坪。三机分别查看球门、中圈和角球区，用场线区分对称位置。',
        overview=[-8000, -5100, 5290, -29, 32, 78],
        stations=[['球门', 1200, -2770, 880, -13, -110, 75],
                  ['中圈', -3350, 240, 1250, -21, -4, 73],
                  ['角球区', 1090, 4430, 810, -13, 25, 72]]),
    'pyramid': dict(
        name='沙海神庙', map='Pyramid', preview_group='地形与遗迹',
        description='金字塔前的方尖碑在沙地上投下长影。三机分别查看神庙入口、方尖碑和棕榈树旁的石墙。',
        overview=[-5300, -15100, 7200, -10, 55, 76],
        stations=[['神庙入口', 7010, -6600, 2650, -10, 90, 74],
                  ['方尖碑', 1140, -2330, 2260, -9, 23, 76],
                  ['棕榈树与石墙', 11300, -7200, 1930, -15, 150, 77]]),
    'ridge_ruins': dict(
        name='云岭遗迹', map='AncientRuins', preview_group='地形与遗迹',
        description='石砌遗迹沿狭长山脊延伸。三机从不同方向查看石拱门、残墙和断柱间的石道。',
        overview=[-14700, 5250, -18100, -23, -29, 75],
        stations=[['山顶石拱门', -7300, 920, -20880, -9, 1, 73],
                  ['山脊残墙', -6350, -2270, -20100, -23, 124, 75],
                  ['断柱与石道', -9830, 3750, -20200, -18, -99, 75]]),
    'arctic': dict(
        name='极地冰湾', map='Arctic', preview_group='地形与遗迹',
        description='雪山、海面和浮冰构成低光环境。三机分别查看浮冰带、积雪山脊和临海岩岸。',
        overview=[5100, -23200, 7840, -15, 76, 82],
        stations=[['浮冰带', 5360, -12300, 5440, -17, -4, 75],
                  ['积雪山脊', 7580, -17200, 5100, -16, 87, 78],
                  ['临海岩岸', 1500, -3600, 3660, -22, -112, 75]]),
    'farmstead': dict(
        name='河湾农舍', map='StonePineForest', preview_group='乡村',
        description='红顶农舍和木栅栏分布在河湾两岸。三机分别查看近岸农舍、河道和对岸坡地。',
        overview=[42500, 49800, 4900, -19, -39, 74],
        stations=[['红顶农舍', 49800, 48700, 2760, -13, -60, 77],
                  ['河湾', 44800, 43300, 2750, -15, -79, 77],
                  ['对岸农舍', 44000, 39600, 3450, -11, -121, 77]]),
    'snow_village': dict(
        name='冰湖雪村', map='PostSoviet_Village', preview_group='乡村',
        description='沿湖村道串联木桥、谷仓和木屋。三机分别查看桥面、路旁建筑和烟囱下的院落。',
        overview=[-159500, -125600, 7900, -21, 56, 76],
        stations=[['冰湖木桥', -157500, -122700, 6080, -19, 86, 76],
                  ['路旁谷仓', -156300, -118200, 6000, -15, -19, 77],
                  ['烟囱木屋', -154200, -116200, 5690, -18, 137, 76]]),
    'fishing_village': dict(
        name='水上渔村', map='Cabin_Lake', preview_group='乡村',
        description='木栈桥跨过浅水区，连接多组高脚屋。三机分别查看临水木屋、栈桥入口和停船处。',
        overview=[6800, 6400, 3100, -19, -145, 75],
        stations=[['高脚屋', 5500, 4400, 1240, -14, -137, 78],
                  ['栈桥入口', 2900, 5300, 1060, -13, -92, 78],
                  ['停船处', -1400, 4800, 1290, -17, -123, 78]]),
}
for key, (name, description) in FIELD_SCENES.items():
    SCENES[key] = dict(id=key, name=name, description=description, project=SCENES['soulcity']['project'],
                       map='/Game/SwarmFlow/Field/'+key.title(), default_spawn=[0,0,0], default_height_m=5, exposure=-.45,
                       backend='airsim', collection_supported=True, field_preview=True, preview_group='AirSim 野外')
for key, layout in UNREALZOO_SCENES.items():
    SCENES[key] = dict(
        id=key, **layout, backend='unrealzoo', field_preview=True,
        collection_supported=False, binary=str(UNREALZOO_BINARY),
        runtime_python=str(UNREALZOO_RUNTIME_PYTHON), runtime_packages=str(UNREALZOO_RUNTIME_PACKAGES),
        gym_package=str(UNREALZOO_GYM),
        gym_setting=str(UNREALZOO_GYM / 'gym_unrealcv/envs/setting/Track' / (layout['map'] + '.json')),
    )
PREVIEW_SCENES = set(FIELD_SCENES) | set(UNREALZOO_SCENES)


def available(scene):
    if scene.get('backend') == 'unrealzoo':
        binary = Path(scene['binary'])
        python = Path(scene['runtime_python'])
        runtime_packages = Path(scene['runtime_packages'])
        gym_package = Path(scene['gym_package'])
        setting = Path(scene['gym_setting'])
        try:
            if not (binary.is_file() and os.access(binary, os.X_OK) and python.is_file()
                    and (runtime_packages / 'gym').is_dir() and (runtime_packages / 'unrealcv').is_dir()
                    and gym_package.is_dir() and setting.is_file()):
                return False
            config = json.loads(setting.read_text(encoding='utf-8'))
            return (isinstance(config, dict) and config.get('env_map') == scene.get('map')
                    and isinstance(config.get('agents'), dict) and isinstance(config['agents'].get('drone'), dict))
        except (OSError, ValueError, TypeError):
            return False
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
    if not isinstance(key, str) or key not in PREVIEW_SCENES:
        raise ValueError('未知的野外场景')
    scene = SCENES[key]
    if scene.get('backend') == 'unrealzoo':
        return dict(scene_id=key, drone_count=3, capture={}, spawn_positions_ned_m=[])
    x, y, z = scene['default_spawn']
    return dict(scene_id=key, drone_count=3, capture={},
                spawn_positions_ned_m=[dict(vehicle_name=f'Drone{i+1}', x=x, y=y+dy, z=z)
                                       for i,dy in enumerate((-3,0,3))])
