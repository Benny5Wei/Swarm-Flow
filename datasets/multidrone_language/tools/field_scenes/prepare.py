"""Cache only pinned CC0 texture files and reuse the installed ArchVis oak."""
import hashlib
import json
import os
from pathlib import Path
from shutil import copytree
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]
WORK = DATA / 'system/field_scenes'
PROJECT = DATA / 'system/releases/collection-v12-20261020/projects/Blocks'
OAK = Path('ArchVis/SampleScene/Tree')
TEXTURES = {
    'forest': {'aerial_grass_rock', 'forest_floor', 'seaside_rock', 'wood_planks'},
    'coast': {'aerial_beach_01', 'grass_ground', 'seaside_rock'},
    'canyon': {'cliff_side', 'red_sand', 'rock_face'},
}


def prepare_oak():
    dest = PROJECT / 'Content' / OAK
    if not dest.exists():
        source = DATA.parents[1] / 'UE5/Templates/TemplateResources/Standard/ArchVis/Content/SampleScene/Tree'
        if not (source / 'HillTree_02.uasset').is_file():
            raise SystemExit(f'缺少 UE 5.8 ArchVis 模板，请安装模板资源后重试。预期位置 {source}')
        copytree(source, dest)
    if not (dest / 'HillTree_02.uasset').is_file():
        raise SystemExit(f'已有目录不含 HillTree_02，未覆盖 {dest}')


def prepare(scenes):
    if not (PROJECT / 'Blocks.uproject').is_file():
        raise SystemExit(f'请先还原 Blocks 工程到 {PROJECT}')
    if 'forest' in scenes:
        prepare_oak()
    directory = WORK / 'textures'
    directory.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((HERE / 'textures.json').read_text())
    for key in sorted(set().union(*(TEXTURES[scene] for scene in scenes))):
        item = manifest[key]
        for name, digest in item['files'].items():
            file = directory / name
            if file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == digest:
                continue
            url = f'https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/{key}/{name}'
            print('下载', name, flush=True)
            with urlopen(url, timeout=45) as response:
                raw = response.read(8 * 1024**2)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f'纹理校验失败，未导入 {name}')
            file.write_bytes(raw)


if __name__ == '__main__':
    prepare(os.environ.get('FIELD_MAPS','forest,canyon,coast').split(','))
