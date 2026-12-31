"""Handle one browser event or read the last frame of the active UE picker."""

from io import BytesIO
from pathlib import Path
import re
import time

from PIL import Image


def validate_event(event):
    if set(event) == {'key'}:
        key = event['key']
        if isinstance(key, str) and re.fullmatch(r'[a-z0-9]|F2|Return|BackSpace|space|Left|Right|Up|Down', key):
            return
    elif set(event) == {'x', 'y'}:
        if all(type(v) in (int, float) and 0 <= v < 1 for v in event.values()):
            return
    elif set(event) == {'dx', 'dy'}:
        if all(type(v) in (int, float) and abs(v) <= 2000 for v in event.values()):
            return
    raise ValueError('无效选点操作')


def interact(directory: Path, event):
    from runtime import dump

    if event is not None:
        validate_event(event)
        command = directory / 'input.json'
        if command.exists():
            raise ValueError('上一条指令仍在处理')
        dump(command, event)
        return

    (directory / 'refresh').touch()
    frame = directory / 'frame.png'
    deadline = time.monotonic() + 4
    while not frame.is_file():
        if time.monotonic() >= deadline:
            raise ValueError('UE 选点画面尚未就绪')
        time.sleep(0.05)
    with Image.open(frame) as image:
        image.thumbnail((1440, 810))
        result = BytesIO()
        image.convert('RGB').save(result, 'JPEG', quality=84)
        return result.getvalue()


def wait_for_input(directory: Path):
    """Acknowledge consumption without holding the session manager lock."""
    deadline = time.monotonic() + 2
    while (directory / 'input.json').exists():
        if time.monotonic() >= deadline:
            raise ValueError('等待 UE 响应超时，请检查选点画面')
        time.sleep(0.02)
