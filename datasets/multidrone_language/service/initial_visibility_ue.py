"""Data-only UE Python query. No actor edits, vehicle commands, or vision models."""
REQUEST_PATH = None


def surface_trace_endpoint(start, point):
    """Cross a registered surface by 1 cm to avoid floating-point endpoint misses.

    The assessor still requires the first hit to match the original instance and
    original anchor within 5 cm. This does not alter the registered target.
    """
    import math
    distance = math.dist(start, point)
    if not math.isfinite(distance) or distance <= .01:
        raise ValueError('Surface trace requires a finite nonzero sight line')
    return [point[k] + (point[k] - start[k]) * .01 / distance for k in range(3)]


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
    import math
    import traceback
    from pathlib import Path
    import unreal
    request = json.loads(Path(request_path).read_text())
    out = Path(request['result_path'])
    result = {'nonce': request['nonce'], 'resolution_sha256': request['resolution_sha256'],
              'vehicles': {}, 'trace_channel': 'Visibility', 'only_own_vehicle_ignored': True}
    try:
        world = unreal.find_object(None, '/Game/Map/Big_City_LVL.Big_City_LVL')
        if world is None: raise RuntimeError('CitySample world unavailable')
        actors = unreal.GameplayStatics.get_all_actors_of_class(world, unreal.Actor)
        optical_only = list(optical_only_floors(actors, unreal.PrimitiveComponent))
        result['optical_only_ignored_actors'] = [a.get_path_name() for a in optical_only]
        byname = {a.get_name(): a for a in actors}
        names = sorted(request['cameras'])
        # Calibrate UE cm <-> world NED from the actual aircraft, independently of target.
        first = byname[names[0]].get_actor_location()
        first_ned = request['cameras'][names[0]]['body_world_ned_m']
        origin = [first.x-first_ned[0]*100, first.y-first_ned[1]*100, first.z+first_ned[2]*100]
        def ned(v): return [(v.x-origin[0])/100, (v.y-origin[1])/100, (origin[2]-v.z)/100]
        def vec(p): return unreal.Vector(origin[0]+p[0]*100, origin[1]+p[1]*100, origin[2]-p[2]*100)
        result['origin_ue_cm'] = origin
        surface_target = request.get('target_geometry_mode') == 'surface'
        if surface_target:
            registration = request.get('native_surface_registration') or {}
            target_point = registration['impact_world_ned_m']
            result['target'] = {'name': request['target_actor_name'], 'geometry_mode': 'surface',
                                'component_path': registration['component_path'],
                                'hit_item': registration['hit_item'],
                                'impact_world_ned_m': target_point, 'hidden': False}
        else:
            target = byname[request['target_actor_name']]
            center_ue, extent_ue = target.get_actor_bounds(False)
            center, extent = ned(center_ue), [extent_ue.x/100, extent_ue.y/100, extent_ue.z/100]
            target_point = center
            result['target'] = {'name': target.get_name(), 'actor_world_ned_m': ned(target.get_actor_location()),
                                'bounds_center_world_ned_m': center, 'bounds_extent_m': extent,
                                'hidden': bool(target.get_editor_property('hidden'))}
        for name in names:
            camera = request['cameras'][name]
            start = camera['position_world_ned_m']
            if surface_target:
                sample_points = request['surface_sample_points_world_ned_m']
                if len(sample_points) != 9 or len({tuple(p) for p in sample_points}) != 9:
                    raise ValueError('Surface visibility requires nine distinct measured points')
            else:
                dx,dy = center[0]-start[0],center[1]-start[1]
                norm = math.hypot(dx,dy)
                if norm < .1: raise RuntimeError('Camera too close to target bounds')
                right = [-dy/norm,dx/norm,0.]
                half_width = abs(right[0])*extent[0]+abs(right[1])*extent[1]
                sample_points = [[center[k]+right[k]*half_width*x+(z*extent[2] if k==2 else 0.) for k in range(3)]
                                 for z in (-.5,0.,.5) for x in (-.5,0.,.5)]
            row = {'body_registration_error_m': math.dist(ned(byname[name].get_actor_location()), camera['body_world_ned_m']), 'rays': []}
            for point in sample_points:
                endpoint = surface_trace_endpoint(start, point) if surface_target else point
                ray = {'index': len(row['rays']), 'sample_world_ned_m': point,
                       'trace_end_world_ned_m': endpoint, 'traces': []}
                for complex_trace in (False, True):
                    query = unreal.TraceTypeQuery.ECC_VISIBILITY if surface_target else unreal.TraceTypeQuery.TRACE_TYPE_QUERY1
                    # The fixed optical mount lies inside the conservative simple
                    # collision hull, but outside the rendered body mesh. Check all
                    # world geometry in both modes; include own body in the exact
                    # mesh trace so a backward view cannot be falsely certified.
                    ignored = [] if complex_trace else [byname[name]]
                    ignored.extend(optical_only)
                    hit = unreal.SystemLibrary.line_trace_single(world, vec(start), vec(endpoint),
                        query, complex_trace, ignored, unreal.DrawDebugTrace.NONE, False)
                    h = hit.to_dict() if hit else {}
                    actor = h.get('hit_actor')
                    # UE Python may expose WeakObjectPtr as an Actor; never parse a substring as identity.
                    actor_name = actor.get_name() if actor is not None and hasattr(actor, 'get_name') else None
                    impact = h.get('impact_point')
                    component = h.get('hit_component')
                    ray['traces'].append({'complex': complex_trace, 'blocking_hit': bool(h.get('blocking_hit')),
                        'actor_name': actor_name, 'actor_repr': str(actor),
                        'component_path': component.get_path_name() if component is not None and hasattr(component, 'get_path_name') else None,
                        'hit_item': h.get('hit_item'),
                        'start_penetrating': bool(h.get('initial_overlap', h.get('start_penetrating', False))),
                        'impact_world_ned_m': ned(impact) if impact else None})
                row['rays'].append(ray)
            result['vehicles'][name] = row
    except Exception:
        result['error'] = traceback.format_exc()
    temporary = out.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(out)


if REQUEST_PATH is not None:
    run(REQUEST_PATH)
