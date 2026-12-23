"""Executed inside a paused UE field level. No controller or scene writes."""
import json
import math
from pathlib import Path
import traceback

import unreal as ue

REQUEST = None


def inspect(req):
    world = ue.find_object(None, req['map'] + '.' + req['map'].rsplit('/', 1)[1])
    meshes = ue.GameplayStatics.get_all_actors_of_class(world, ue.StaticMeshActor)
    target, = [a for a in meshes if a.get_actor_label() == req['label']]
    bodies = {a.get_name(): a for a in ue.GameplayStatics.get_all_actors_of_class(world, ue.Pawn)
              if a.get_name() in req['positions']}
    # As in initial_visibility_ue, calibrate cm->NED from the live pawn and
    # cross-check the other two aircraft and the independent surveyed landmark.
    a = bodies['Drone1'].get_actor_location()
    x, y, z = req['positions']['Drone1']
    origin = [a.x - 100*x, a.y - 100*y, a.z + 100*z]

    def ned(v):
        return [(v.x - origin[0])/100, (v.y - origin[1])/100, (origin[2] - v.z)/100]

    def vector(p):
        return ue.Vector(origin[0] + 100*p[0], origin[1] + 100*p[1], origin[2] - 100*p[2])

    def trace(start, end, radius):
        hit = ue.SystemLibrary.sphere_trace_single(world, vector(start), vector(end), radius*100,
                ue.TraceTypeQuery.ECC_VISIBILITY, False, list(bodies.values()), ue.DrawDebugTrace.NONE, False)
        if hit:
            actor = hit.to_dict()['hit_actor']
            return actor.get_actor_label() or actor.get_name() if actor else 'unknown'
        return None

    pivot = ned(target.get_actor_location())
    result = dict(world=world.get_path_name(), origin_ue_cm=origin,
                  landmark=dict(label=target.get_actor_label(), actor=target.get_name(), world_ned_m=pivot),
                  pawn_errors_m={n: math.dist(ned(bodies[n].get_actor_location()), p)
                                 for n, p in req['positions'].items()},
                  ground_hit=trace([6, 0, -5], [6, 0, 5], .1),
                  target_hit=trace([*pivot[:2], -85], [*pivot[:2], 5], .3),
                  radius_m=req['radius_m'], segments=0, hits=[])
    for name, path in req['paths'].items():
        for index, (a, b) in enumerate(zip(path, path[1:])):
            hit = trace(a, b, req['radius_m'])
            result['segments'] += 1
            if hit:
                result['hits'].append(dict(agent=name, segment=index, actor=hit))
    return result


if REQUEST:
    request = json.loads(Path(REQUEST).read_text())
    out = Path(request['result'])
    try:
        answer = inspect(request)
    except Exception:
        answer = {'error': traceback.format_exc()}
    temp = out.with_suffix('.tmp')
    temp.write_text(json.dumps(answer, allow_nan=False))
    temp.replace(out)
