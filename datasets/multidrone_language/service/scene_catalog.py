"""UE scene registry shared by planning, launch and the console."""
from pathlib import Path
import json
import math
import re

ROOT = Path(__file__).resolve().parents[3]
PROJECTS = Path(__file__).resolve().parents[1] / 'system/releases/collection-v12-20261020/projects'
BINDINGS = Path(__file__).resolve().parents[1] / 'system/console/airsim-scenes'
SCENES = {
    'citysample': dict(
        id='citysample', name='City Sample', field_preview=True, preview_group='城市',
        description='高楼围绕多车道路口。沿街可见蓝色邮箱、圆柱广告牌和广场树池，适合多机协同观察城市地标。',
        project=str(PROJECTS / 'CitySample/CitySample.uproject'), map='/Game/Map/Big_City_LVL',
        default_spawn=[-76.0,28.5,4.5], spawn_revision='citysample-junction-targets-20261105',
        default_yaw_degrees=90.0, visible_targets=['路口蓝色邮箱组','路口圆柱广告牌','广场圆形树池'],
        ambient_traffic_enabled=False, ambient_crowd_enabled=False, parked_vehicles_enabled=True,
        default_height_m=20),
    'soulcity': dict(
        id='soulcity', name='Soul City', field_preview=True, preview_group='城市',
        description='雨夜的临海街区，霓虹招牌照亮狭窄的巷道。从屋顶可见交错的管道、电缆和雨水中的倒影。',
        project=str(PROJECTS / 'Blocks/Blocks.uproject'), map='/Game/SoulCity/Maps/LV_Soul_Slum',
        default_spawn=[0,0,-.3], default_height_m=3,
        preview_spawn=[65,-9,-2.1]),  # The default alley is too narrow for three abreast.
}

FIELD_SCENES = {
    'canyon': ('红岩峡谷', '干涸河道、层状峭壁和可穿行的天然石拱'),
    'coast': ('海岸风场', '海风农场位于海陆交界处，设有红白灯塔和静态风机群。'),
    'forest': ('林间瞭望塔', '林冠遮挡、曲折小径和木结构瞭望塔'),
}
# Historical reference only, never pass these coordinates to AirSim.
# Surveyed in UE world coordinates (cm, +Z up). Each view is XYZ, pitch, yaw,
# horizontal FOV in degrees. Drone XYZ is the pawn origin, not a ground target.
UNREALZOO_SCENES = {
    'cargo_port': dict(
        name='夜间货港', map='ContainerYard_Night', preview_group='工业与场馆',
        description='红色岸桥横跨装卸车道。岸边可见彩色集装箱垛和靠泊的蓝色货轮。',
        overview=[4100, -7000, 5730, -26, 135, 78],
        stations=[['红色岸桥', -3650, -3820, 1220, -8, 90, 75],
                  ['集装箱垛', 1170, -5700, 2190, -21, 124, 78],
                  ['蓝色货轮', 670, 5960, 2750, -20, -158, 74]]),
    'industrial_plant': dict(
        name='管廊厂区', map='Map_ChemicalPlant_1', preview_group='工业与场馆',
        description='管线在不同高度穿过厂房和塔架。可见编号厂房、屋顶风扇和跨路管廊。',
        overview=[-5100, -9800, -5800, -23, 42, 78],
        stations=[['03 号厂房', -1550, -1250, -9810, -10, -30, 75],
                  ['屋顶风扇阵列', 3260, 4000, -8440, -28, -35, 75],
                  ['跨路管廊', 470, -1180, -10300, -15, 79, 78]]),
    'stadium': dict(
        name='灯光球场', map='Stadium', preview_group='工业与场馆',
        description='红色看台围绕条纹草坪。可通过球门、中圈和角球区的场线区分对称位置。',
        overview=[-8000, -5100, 5290, -29, 32, 78],
        stations=[['球门', 1200, -2770, 880, -13, -110, 75],
                  ['中圈', -3350, 240, 1250, -21, -4, 73],
                  ['角球区', 1090, 4430, 810, -13, 25, 72]]),
    'pyramid': dict(
        name='沙海神庙', map='Pyramid', preview_group='地形与遗迹',
        description='金字塔前的方尖碑在沙地上投下长影。可见神庙入口、方尖碑和棕榈树旁的石墙。',
        overview=[-5300, -15100, 7200, -10, 55, 76],
        stations=[['神庙入口', 7010, -6600, 2650, -10, 90, 74],
                  ['方尖碑', 1140, -2330, 2260, -9, 23, 76],
                  ['棕榈树与石墙', 11300, -7200, 1930, -15, 150, 77]]),
    'ridge_ruins': dict(
        name='云岭遗迹', map='AncientRuins', preview_group='地形与遗迹',
        description='石砌遗迹沿狭长山脊延伸。沿途可见石拱门、残墙和断柱间的石道。',
        overview=[-14700, 5250, -18100, -23, -29, 75],
        stations=[['山顶石拱门', -7300, 920, -20880, -9, 1, 73],
                  ['山脊残墙', -6350, -2270, -20100, -23, 124, 75],
                  ['断柱与石道', -9830, 3750, -20200, -18, -99, 75]]),
    'arctic': dict(
        name='极地冰湾', map='Arctic', preview_group='地形与遗迹',
        description='雪山、海面和浮冰构成低光环境。可见浮冰带、积雪山脊和临海岩岸。',
        overview=[5100, -23200, 7840, -15, 76, 82],
        stations=[['浮冰带', 5360, -12300, 5440, -17, -4, 75],
                  ['积雪山脊', 7580, -17200, 5100, -16, 87, 78],
                  ['临海岩岸', 1500, -3600, 3660, -22, -112, 75]]),
    'farmstead': dict(
        name='河湾农舍', map='StonePineForest', preview_group='乡村',
        description='红顶农舍和木栅栏分布在河湾两岸。可见近岸农舍、河道和对岸坡地。',
        overview=[42500, 49800, 4900, -19, -39, 74],
        stations=[['红顶农舍', 49800, 48700, 2760, -13, -60, 77],
                  ['河湾', 44800, 43300, 2750, -15, -79, 77],
                  ['对岸农舍', 44000, 39600, 3450, -11, -121, 77]]),
    'snow_village': dict(
        name='冰湖雪村', map='PostSoviet_Village', preview_group='乡村',
        description='沿湖村道串联木桥、谷仓和木屋。可见桥面、路旁建筑和烟囱下的院落。',
        overview=[-159500, -125600, 7900, -21, 56, 76],
        stations=[['冰湖木桥', -157500, -122700, 6080, -19, 86, 76],
                  ['路旁谷仓', -156300, -118200, 6000, -15, -19, 77],
                  ['烟囱木屋', -154200, -116200, 5690, -18, 137, 76]]),
    'fishing_village': dict(
        name='水上渔村', map='Cabin_Lake', preview_group='乡村',
        description='木栈桥跨过浅水区，连接多组高脚屋。可见临水木屋、栈桥入口和停船处。',
        overview=[6800, 6400, 3100, -19, -145, 75],
        stations=[['高脚屋', 5500, 4400, 1240, -14, -137, 78],
                  ['栈桥入口', 2900, 5300, 1060, -13, -92, 78],
                  ['停船处', -1400, 4800, 1290, -17, -123, 78]]),
}
for key, (name, description) in FIELD_SCENES.items():
    SCENES[key] = dict(id=key, name=name, description=description, project=SCENES['soulcity']['project'],
                       map='/Game/SwarmFlow/Field/'+key.title(), default_spawn=[0,0,0], default_height_m=5, exposure=-.45,
                       field_preview=True, preview_group='野外')


def airsim_binding(key, directory=BINDINGS):
    """Bind a source level to a local, editable UE project and surveyed AirSim NED poses."""
    source = UNREALZOO_SCENES[key]['map']
    path = directory / (key + '.json')
    try:
        config = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(config, dict) or set(config) - {'project', 'map', 'preview_spawn', 'preview_view'}:
            raise ValueError('配置字段不正确')
        project = Path(config.get('project', SCENES['soulcity']['project']))
        level = config['map']
        if not project.is_absolute() or project.suffix != '.uproject':
            raise ValueError('需要 .uproject 绝对路径')
        if not re.fullmatch(r'/Game/(?:[\w-]+/)*' + re.escape(source), level):
            raise ValueError(f'关卡路径必须为 /Game/…/{source}')
        spawn, view = config['preview_spawn'], config['preview_view']
        for row, size in ((spawn, 3), (view, 5)):
            if (not isinstance(row, list) or len(row) != size or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in row)
                    or any(abs(v) > 10000 for v in row[:3])):
                raise ValueError('需要实测 AirSim NED 停机位和全景机位')
        if not -90 <= view[3] <= 90 or not -180 <= view[4] <= 180:
            raise ValueError('全景机位角度无效')
        return dict(project=str(project), map=level, default_spawn=spawn, preview_view=view)
    except FileNotFoundError:
        return dict(binding_error=f'缺少 AirSim 工程与机位配置：{path.name}')
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        return dict(binding_error=f'AirSim 配置 {path.name} 无效：{exc}')


for key, layout in UNREALZOO_SCENES.items():
    # Retain the original level name on unbound cards, not a fictitious /Game path.
    SCENES[key] = dict(id=key, name=layout['name'], map=layout['map'], source_map=layout['map'],
                       description=layout['description'], preview_group=layout['preview_group'],
                       field_preview=True, default_height_m=5)
    SCENES[key].update(airsim_binding(key))
FROZEN_SCENES = frozenset({'canyon', 'coast', 'forest'})
for key, scene in SCENES.items():
    scene.update(backend='airsim', frozen=key in FROZEN_SCENES,
                 collection_supported=key not in FROZEN_SCENES and 'binding_error' not in scene,
                 site_selection_supported=key not in FROZEN_SCENES, site_batch_supported=key == 'citysample')
PREVIEW_SCENES = {key for key, scene in SCENES.items() if scene.get('field_preview')}


class FrozenSceneError(ValueError):
    """A frozen scene was selected without an explicit, matching user request."""


def require_scene_enabled(key, user_requested_scene=None):
    """A preset, saved case or default scene_id is not an explicit user choice."""
    if key in FROZEN_SCENES and user_requested_scene != key:
        raise FrozenSceneError(f'{SCENES[key]["name"]} ({key}) 已冻结，仅限用户本次明确指定该场景时使用')


def require_site_scene(key):
    if not isinstance(key, str) or key not in SCENES:
        raise ValueError('请选择已登记的仿真场景')
    require_scene_enabled(key)
    scene = SCENES[key]
    if scene['backend'] != 'airsim' or not scene['site_selection_supported']:
        raise ValueError('该场景不支持 AirSim 点位组选点')
    return scene


def installed(scene):
    if scene.get('backend', 'airsim') != 'airsim' or scene.get('binding_error'):
        return False
    project = Path(scene['project'])
    if not project.is_file():
        return False
    if 'map' not in scene:  # Historical project-only entries in offline batch fixtures.
        return True
    level = project.parent / 'Content' / (scene['map'].removeprefix('/Game/') + '.umap')
    try:
        if not level.is_file() or not level.stat().st_size:
            return False
        if scene.get('source_map'):
            plugins = json.loads(project.read_text(encoding='utf-8'))['Plugins']
            enabled = {p['Name'] for p in plugins if p.get('Enabled') is True}
            return ({'AirSim', 'ManualSceneSelection', 'PythonScriptPlugin'} <= enabled and
                    (project.parent / 'Plugins/AirSim/Binaries/Linux/libUnrealEditor-AirSim.so').is_file())
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def scene_entry(scene):
    """Keep installation separate from eligibility, including for older batch clients."""
    present = installed(scene)
    ready = present and not scene.get('frozen')
    picker = ready and scene.get('site_selection_supported', False)
    if picker:
        from selection_plugin import verify_plugin
        try:
            verify_plugin(Path(scene['project']).parent / 'Plugins/ManualSceneSelection')
        except ValueError:
            picker = False
    return dict(scene, installed=present, available=ready, site_selection_available=picker,
                collection_supported=ready and scene.get('collection_supported', True))


def available(scene):
    return scene_entry(scene)['available']


def preview_request(key, *, user_requested_scene=None):
    if not isinstance(key, str) or key not in PREVIEW_SCENES:
        raise ValueError('未登记该场景的相机预设')
    require_scene_enabled(key, user_requested_scene)
    scene = SCENES[key]
    req = dict(scene_id=key, drone_count=3, capture={}, spawn_positions_ned_m=[])
    if scene['frozen']:
        req['user_requested_scene'] = user_requested_scene
    if scene.get('binding_error'):
        raise ValueError(scene['binding_error'])
    x, y, z = scene.get('preview_spawn') or scene['default_spawn']
    req['spawn_positions_ned_m'] = [dict(vehicle_name=f'Drone{i+1}', x=x, y=y+dy, z=z)
                                    for i,dy in enumerate((-3,0,3))]
    return req
