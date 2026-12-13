"""Read-only verification of a surveyed native mesh surface, including FastGeo."""
REQUEST_PATH = None


def compare_hit(registration, observed):
    import math
    expected = registration['impact_world_ned_m']
    actual = observed.get('impact_world_ned_m')
    valid = isinstance(actual, list) and len(actual) == 3 and all(type(v) in (int, float) and math.isfinite(v) for v in actual)
    error = math.dist(expected, actual) if valid else None
    identity = (observed.get('component_path') == registration['component_path'] and
                observed.get('hit_item') == registration['hit_item'])
    return {'pass': bool(observed.get('blocking_hit') and valid and identity and error <= .05),
            'surface_error_m': error, 'identity_matches': identity, 'observed': observed,
            'tolerance_m': .05, 'visual_processing_enabled': False, 'flight_executed': False}


def optical_only_floors(actors, primitive_type):
    # Standalone UE script: keep this narrow allowlist aligned with the other
    # geometry probe. Never use it for physics or ignore a general hidden actor.
    name = 'StaticMeshActor_UAID_70208409E68335F700_2069270985'
    path = '/Game/Map/Big_City_LVL.Big_City_LVL:PersistentLevel.' + name
    for actor in actors:
        if actor.get_name() != name or actor.get_path_name() != path:
            continue
        main = actor.static_mesh_component
        if main is None or main.get_editor_property('visible'):
            continue
        components = list(actor.get_components_by_class(primitive_type))
        # AirSim adds a segmentation render proxy under the main mesh after
        # map load. It is not independent scene geometry (even if its inherited
        # collision properties say BlockAll). Other primitives are not exempt.
        if main in components and all(c == main or (
                c.get_class().get_path_name() == '/Script/AirSim.AnnotationComponent'
                and c.get_name().startswith('InstanceSegmentation_')
                and c.get_attach_parent() == main) for c in components):
            yield actor


def run(request_path):
    import json
    from pathlib import Path
    import traceback
    import unreal
    request = json.loads(Path(request_path).read_text())
    result = {'nonce': request['nonce'], 'pass': False}
    try:
        world = unreal.find_object(None, '/Game/Map/Big_City_LVL.Big_City_LVL')
        actors = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.Actor)
        optical_only = list(optical_only_floors(actors, unreal.PrimitiveComponent))
        result['optical_only_ignored_actors'] = [a.get_path_name() for a in optical_only]
        pawn = next(a for a in actors if a.get_name() == 'Drone1')
        location = pawn.get_actor_location()
        p = request['pawn_world_ned_m']
        origin = [location.x-100*p[0], location.y-100*p[1], location.z+100*p[2]]
        def ue(point):
            return unreal.Vector(origin[0]+100*point[0], origin[1]+100*point[1], origin[2]-100*point[2])
        registration = request['registration']
        hit = unreal.SystemLibrary.line_trace_single(world, ue(registration['trace_start_world_ned_m']),
                ue(registration['trace_end_world_ned_m']), unreal.TraceTypeQuery.ECC_VISIBILITY,
                True, optical_only + [a for a in actors if a.get_name().startswith('Drone')], unreal.DrawDebugTrace.NONE)
        data = hit.to_dict() if hit else {}
        observed = {'blocking_hit': bool(data.get('blocking_hit'))}
        if observed['blocking_hit']:
            p = data['impact_point']
            observed.update(impact_world_ned_m=[(p.x-origin[0])/100, (p.y-origin[1])/100, (origin[2]-p.z)/100],
                            component_path=data['hit_component'].get_path_name(), hit_item=data['hit_item'])
        result.update(compare_hit(registration, observed))
    except Exception:
        result['error'] = traceback.format_exc()
    out = Path(request['result_path'])
    temporary = out.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    temporary.replace(out)


if REQUEST_PATH is not None:
    run(REQUEST_PATH)
