"""Read target landmark bounds and multi-landmark optical visibility rays inside the active Unreal game."""
import json
from pathlib import Path
import traceback

import unreal as ue

_scene = None


def vec(v):
    return [float(v.x), float(v.y), float(v.z)]


def observe(request):
    global _scene
    if _scene is None:
        world = ue.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
        actors = ue.GameplayStatics.get_all_actors_of_class(world, ue.StaticMeshActor)
        wanted = set(request["landmark_labels"].values())
        landmarks = {a.get_actor_label(): a for a in actors if a.get_actor_label() in wanted}
        if set(landmarks) != wanted:
            raise RuntimeError(f"Missing landmarks in live scene: {sorted(wanted - set(landmarks))}")
        pawns = ue.GameplayStatics.get_all_actors_of_class(world, ue.Pawn)
        own = {p.get_name(): p for p in pawns if p.get_name() in request["agents"]}
        if set(own) != set(request["agents"]):
            raise RuntimeError(f"Incomplete live drone actors: {sorted(own)}")
        _scene = world, landmarks, own
    world, landmarks, own = _scene

    targets_info = {}
    for role_id, label in request["landmark_labels"].items():
        actor = landmarks[label]
        p, e = actor.get_actor_bounds(False)
        targets_info[role_id] = {
            "label": label,
            "actor": actor.get_name(),
            "pivot_ue_cm": vec(actor.get_actor_location()),
            "yaw_deg": float(actor.get_actor_rotation().yaw),
            "bounds_origin_ue_cm": vec(p),
            "bounds_extent_ue_cm": vec(e),
        }

    agents_out = {}
    for name, row in request["agents"].items():
        origin = ue.Vector(*row["camera_ue_cm"])
        hits_by_role = {}
        for role_id, endpoints in request["anchors_ue_cm"].items():
            hits = []
            for endpoint in endpoints:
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
            hits_by_role[role_id] = hits
        agents_out[name] = {
            "body_ue_cm": vec(own[name].get_actor_location()),
            "hits_by_role": hits_by_role,
        }
    return {"targets": targets_info, "agents": agents_out}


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
