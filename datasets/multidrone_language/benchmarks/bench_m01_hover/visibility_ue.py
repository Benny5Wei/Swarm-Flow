"""Read target identity, mesh bounds, and optical visibility rays inside the active Unreal game."""
import json
from pathlib import Path
import traceback

import unreal as ue

_scene = None


def vec(v):
    return [v.x, v.y, v.z]


def observe(request):
    global _scene
    if _scene is None:
        world = ue.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
        actors = ue.GameplayStatics.get_all_actors_of_class(world, ue.StaticMeshActor)
        car, = [a for a in actors if a.get_actor_label() == request["label"]]
        pawns = ue.GameplayStatics.get_all_actors_of_class(world, ue.Pawn)
        own = {p.get_name(): p for p in pawns if p.get_name() in request["agents"]}
        if set(own) != set(request["agents"]):
            raise RuntimeError(f"Incomplete live drone actors: {sorted(own)} vs {sorted(request['agents'])}")
        _scene = world, car, own
    world, car, own = _scene
    mesh = car.static_mesh_component
    box = mesh.static_mesh.get_bounding_box()
    result = {
        "target": {
            "label": car.get_actor_label(),
            "actor": car.get_name(),
            "pivot_ue_cm": vec(car.get_actor_location()),
            "yaw_deg": car.get_actor_rotation().yaw,
            "mesh": mesh.static_mesh.get_name(),
            "material": mesh.get_material(mesh.get_material_index("veh_carPaint")).get_name(),
            "local_bounds_cm": [vec(box.min), vec(box.max)],
        },
        "agents": {},
    }
    for name, row in request["agents"].items():
        origin = ue.Vector(*row["camera_ue_cm"])
        hits = []
        for endpoint in request["anchors_ue_cm"]:
            hit = ue.SystemLibrary.line_trace_single(
                world,
                origin,
                ue.Vector(*endpoint),
                ue.TraceTypeQuery.ECC_VISIBILITY,
                True,
                [own[name]],
                ue.DrawDebugTrace.NONE,
                False,
            )
            actor = hit.to_dict()["hit_actor"] if hit else None
            hits.append(actor.get_actor_label() if actor else None)
        result["agents"][name] = {
            "body_ue_cm": vec(own[name].get_actor_location()),
            "hits": hits,
        }
    return result


def run(request_path):
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    try:
        answer = observe(request)
    except Exception:
        answer = {"error": traceback.format_exc()}
    answer["stamp"] = request["stamp"]
    path = Path(request["response"])
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(answer, allow_nan=False), encoding="utf-8")
    temp.replace(path)
