"""Configure only AirSim RGB sensor captures; keep temporal rendering history."""
REQUEST_PATH = None
FLAGS = {'capture_every_frame': False, 'capture_on_movement': False,
         'always_persist_rendering_state': True}


def apply_policy(unreal, world, minimum_cameras, verify_only=False):
    camera_class = unreal.load_class(None, '/Script/AirSim.PIPCamera')
    if camera_class is None:
        raise RuntimeError('AirSim PIPCamera class unavailable')
    cameras = unreal.GameplayStatics.get_all_actors_of_class(world, camera_class)
    selected = []
    for camera in cameras:
        components = [c for c in camera.get_components_by_class(unreal.SceneCaptureComponent2D)
                      if c.get_name() == 'SceneCaptureComponent']
        if len(components) != 1:
            raise RuntimeError('AirSim RGB component missing or ambiguous: '+camera.get_name())
        selected.append((camera, components[0]))
    if len(selected) < minimum_cameras:
        raise RuntimeError('Incomplete AirSim RGB camera inventory')
    rows = []
    for camera, component in selected:
        identity = (camera.get_path_name(), component.get_path_name())
        before = {k:bool(getattr(component, k)) for k in FLAGS}
        if not verify_only:
            for key, value in FLAGS.items():
                # Runtime BlueprintReadWrite assignment does not invoke editor
                # reconstruction. set_editor_property can destroy/recreate the
                # camera's child actor and invalidate AirSim's cached pointers.
                setattr(component, key, value)
        after = {k:bool(getattr(component, k)) for k in FLAGS}
        if (camera.get_path_name(), component.get_path_name()) != identity:
            raise RuntimeError('RGB policy changed camera/component identity')
        if after != FLAGS:
            raise RuntimeError('AirSim camera still renders automatically: '+camera.get_name())
        rows.append({'actor': camera.get_path_name(), 'component': component.get_path_name(),
                     'before': before, 'after': after})
    return {'pass': True, 'mode': 'on_demand_scene_capture', 'cameras': rows,
            'verify_only': verify_only, 'scope': 'AirSim RGB SceneCaptureComponent only; main viewport is not disabled'}


def run(request_path):
    import json
    from pathlib import Path
    import traceback
    import unreal
    request = json.loads(Path(request_path).read_text())
    result = {'nonce': request['nonce'], 'pass': False}
    try:
        world = unreal.find_object(None, request['world_path'])
        if world is None:
            raise RuntimeError('Collection world unavailable')
        result.update(apply_policy(unreal, world, request['minimum_cameras'], request['verify_only']))
    except Exception:
        result['error'] = traceback.format_exc()
    path = Path(request['result_path'])
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    temporary.replace(path)


if REQUEST_PATH is not None:
    run(REQUEST_PATH)
