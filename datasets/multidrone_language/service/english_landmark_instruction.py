"""English arrival labels; execution still uses the existing landmark contract.

Only this complete grammar is translated. Never strip trailing actions, infer
coordinates from prose, or translate/mutate frozen selection evidence.
"""
import re

LANGUAGE_SCHEMA = 'english-landmark-names-with-spaces-v1'

FORMATIONS = {'triangle': 'triangular', 'v': 'V-shaped', 'circle': 'circular',
              'line': 'line', 'lateral_line': 'line', 'column': 'column'}
FORMATION_ZH = {'triangular': '三角', 'v-shaped': 'V形', 'circular': '圆形',
                'line': '一字', 'column': '纵队'}
LANDMARK_NAMES = {
    'citysample.arch_entrance_001': 'large archway',
    'citysample.landmark_hub_v1.newsstand': 'domed newsstand',
    'citysample.landmark_hub_v1.bench': 'freestanding gray bench in the open area',
    'citysample.landmark_hub_v1.mailbox': 'mailbox',
    'citysample.landmark_hub_v1.bus_shelter': 'bus shelter',
    'citysample.native_sfd_long_001': 'long SFD building',
    'citysample.native_clocktower_001': 'street clock at the retired observation point',
    'citysample.native_tower_chc_001': 'city tower',
    'citysample.native_sfe_tower_001': 'SFE tower at the retired western observation point',
    'citysample.native_sfe_tower_open_002': 'SFE tower at the open observation point',
    'citysample.native_parked_van_001': 'roadside parked van',
    'citysample.native_pedestrian_001': 'roadside pedestrian',
    'citysample.landmark_hub_v1.static_van': 'stationary van in the open area',
    'citysample.junction_v1.mailboxes': 'blue mailbox group at the intersection',
    'citysample.junction_v1.advert_column': 'cylindrical advertising column at the intersection',
    'citysample.junction_v1.tree_planter': 'circular tree planter in the plaza',
    'citysample.crossroads3.red_post': 'red post at the new intersection',
    'citysample.crossroads3.street_clock': 'plaza street clock at the new intersection',
    'citysample.crossroads3.stepped_planter': 'stepped tree planter at the new intersection',
    'citysample.crossroads3.arched_window': 'warm-lit arched window at the new intersection',
}
SELECTED_SURFACE = 'selected surface region'
ARRIVAL = re.compile(
    r'Fly in a (?P<formation>triangular|V-shaped|circular|line|column) formation '
    r'to the position in front of the (?P<destination>[^,.;\n]+), then stop\.?',
    re.IGNORECASE)


def landmark_name(record):
    if 'name_en' in record:
        return normalize_landmark_name(record['name_en'])
    if record.get('selection_origin') == 'new_measured_local_surface':
        return SELECTED_SURFACE
    return LANDMARK_NAMES[record['landmark_id']]


def normalize_landmark_name(value):
    """Picker names allow ordinary spaces, but not command delimiters/control text."""
    if not isinstance(value, str):
        raise ValueError('地标名称须为英文文本')
    name = value.strip(' ')
    if (not 1 <= len(name) <= 60 or not re.fullmatch(r"[A-Za-z0-9 ()'\-]+", name)
            or not re.search(r'[A-Za-z]', name)):
        raise ValueError('地标名称须为1–60个英文字符，可含空格、数字、连字符、撇号和括号；不能含换行或指令分隔符')
    return name


def arrival_instruction(formation, record):
    return (f'Fly in a {FORMATIONS[formation]} formation to the position in front of '
            f'the {landmark_name(record)}, then stop.')


def internal_instruction(text, records, *, selected=False):
    """Return strict internal Chinese syntax, retaining the caller's raw label."""
    match = ARRIVAL.fullmatch(text.strip())
    if match is None:
        return None
    destination = match['destination'].casefold()
    candidates = []
    for record in records:
        name = (normalize_landmark_name(record['name_en']) if 'name_en' in record
                else LANDMARK_NAMES.get(record['landmark_id']))
        if ((name and destination == name.casefold()) or
                (selected and destination == SELECTED_SURFACE)):
            candidates.append(record)
    if len(candidates) != 1:
        raise ValueError('英文地标名称未知或有歧义；selected surface region 必须绑定唯一选点快照')
    return (f'{FORMATION_ZH[match["formation"].casefold()]}编队，'
            f'飞到{candidates[0]["name_zh"]}前方，停止。')
