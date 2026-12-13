"""Apply/read back the RGB render policy through the owned UE Python bridge."""
import json
from pathlib import Path
import time
import uuid


def configure_capture_rendering(client, directory, map_path, camera_count, *, verify_only=False):
    if not client.simIsPause():
        raise RuntimeError('RGB render configuration requires paused simulation')
    directory = Path(directory)/'config/capture-rendering'/('verify' if verify_only else 'apply')
    directory.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex
    response = directory/(nonce+'.json')
    request_path = directory/'request.json'
    request = {'nonce': nonce, 'result_path': str(response.resolve()),
               'world_path': map_path+'.'+map_path.rsplit('/',1)[-1],
               'minimum_cameras': camera_count, 'verify_only': verify_only}
    request_path.write_text(json.dumps(request))
    template = Path(__file__).with_name('capture_rendering_ue.py').read_text()
    script = directory/'apply.py'
    script.write_text(template.replace('REQUEST_PATH = None', 'REQUEST_PATH = '+repr(str(request_path.resolve())), 1))
    if not client.simRunConsoleCommand('py '+str(script.resolve())):
        raise RuntimeError('UE refused RGB render configuration; PythonScriptPlugin is required')
    deadline = time.monotonic()+30
    while not response.exists():
        if time.monotonic() >= deadline:
            raise RuntimeError('RGB render configuration timed out; verify PythonScriptPlugin is enabled')
        time.sleep(.1)
    result = json.loads(response.read_text())
    if result.get('nonce') != nonce or result.get('pass') is not True:
        raise RuntimeError('RGB on-demand rendering verification failed: '+str(result.get('error', result)))
    result['evidence'] = str(response)
    return result
