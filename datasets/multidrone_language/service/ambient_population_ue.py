"""Verify startup scales and keep moving spawners disabled without despawning.

The native plugin disables moving spawners before BeginPlay. This late check is
defense in depth; ambient_population.py also measures actual Mass entities.
"""
REQUEST_PATH = None

CROWD = '/Game/AI/AgentConfig/BP_MassCrowdSpawner.BP_MassCrowdSpawner_C'
TRAFFIC = '/Game/AI/Traffic/Spawners/BP_MassTrafficVehicleSpawner.BP_MassTrafficVehicleSpawner_C'
TRAILERS = '/Game/AI/Traffic/Spawners/BP_MassTrafficTrailerSpawner.BP_MassTrafficTrailerSpawner_C'
PARKED = '/Game/AI/Traffic/Spawners/BP_MassTrafficParkedVehicleSpawner.BP_MassTrafficParkedVehicleSpawner_C'


def apply_policy(unreal, world):
    variables = {
        key: unreal.SystemLibrary.get_console_variable_float_value(key)
        for key in ('ai.mass.scalability.SpawnDensityMultiplier',
                    'MassTraffic.NumTrafficVehiclesScale', 'MassTraffic.NumParkedVehiclesScale')
    }
    if variables != {'ai.mass.scalability.SpawnDensityMultiplier': 1.0,
                     'MassTraffic.NumTrafficVehiclesScale': 0.0,
                     'MassTraffic.NumParkedVehiclesScale': 1.0}:
        raise RuntimeError('CitySample population startup settings do not preserve parked vehicles: ' + str(variables))
    spawners = list(unreal.GameplayStatics.get_all_actors_of_class(world, unreal.MassSpawner))
    classes = {actor.get_class().get_path_name() for actor in spawners}
    if not {CROWD, TRAFFIC, PARKED}.issubset(classes):
        raise RuntimeError('Expected CitySample crowd/traffic/parked spawners are missing')
    rows = []
    for actor in spawners:
        kind = actor.get_class().get_path_name()
        before = actor.get_spawning_count_scale()
        disabled = kind in (CROWD, TRAFFIC, TRAILERS)
        if disabled:
            # Never force-despawn while CitySample is still streaming packages.
            # MassSpawner despawn unregisters Chaos particles and has raced the
            # physics solver during startup. The native startup policy prevents
            # initial spawns; this only prevents later requests from this actor.
            actor.scale_spawning_count(0.0)
        after = actor.get_spawning_count_scale()
        if disabled and after != 0.0:
            raise RuntimeError('Population spawner did not disable: ' + actor.get_name())
        if kind == PARKED and (after != before or after <= 0.0):
            raise RuntimeError('Parked vehicle spawner was altered or disabled')
        rows.append({'name': actor.get_name(), 'class': kind, 'configured_count': actor.get_count(),
                     'scale_before': before, 'scale_after': after,
                     'action': 'disable_future_spawns' if disabled else 'preserve'})
    return {'pass': True, 'cvars': variables, 'spawners': rows,
            'moving_traffic_enabled': False, 'pedestrians_enabled': False,
            'parked_vehicles_preserved': True, 'static_map_meshes_modified': False}


def run(request_path):
    import json
    from pathlib import Path
    import traceback
    import unreal
    request = json.loads(Path(request_path).read_text())
    result = {'nonce': request['nonce'], 'pass': False}
    try:
        world = unreal.find_object(None, '/Game/Map/Big_City_LVL.Big_City_LVL')
        if world is None:
            raise RuntimeError('CitySample world unavailable')
        result.update(apply_policy(unreal, world))
    except Exception:
        result['error'] = traceback.format_exc()
    path = Path(request['result_path'])
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    temporary.replace(path)


if REQUEST_PATH is not None:
    run(REQUEST_PATH)
