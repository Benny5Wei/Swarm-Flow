"""Live UE 5.8.3 visibility ray-tracer and turbine actor resolver for Coast.umap (L1-8a)."""
import json
import math
from pathlib import Path
import traceback

import unreal as ue

_scene = None
TURBINE_LABELS = ("Footing", "Mast", "Stripe", "Nacelle", "RotorHub", "Blade")


def _vec(v):
    return [float(v.x), float(v.y), float(v.z)]


def _init_scene(request):
    world = ue.find_object(None, "/Game/SwarmFlow/Field/Coast.Coast")
    actors = ue.GameplayStatics.get_all_actors_of_class(world, ue.StaticMeshActor)
    pawns = ue.GameplayStatics.get_all_actors_of_class(world, ue.Pawn)
    own = {p.get_name(): p for p in pawns if p.get_name() in request["agents"]}
    if set(own) != set(request["agents"]):
        raise RuntimeError(f"Incomplete live drone actors: {sorted(own)} vs {sorted(request['agents'])}")

    turbine_actor_sets = {tid: set() for tid in request["stations"]}
    turbine_masts = {}
    for actor in actors:
        lbl = actor.get_actor_label()
        if lbl not in TURBINE_LABELS:
            continue
        loc = actor.get_actor_location()
        ax_m, ay_m = loc.x / 100.0, loc.y / 100.0
        for tid, spec in request["stations"].items():
            mx, my = spec["mast_xy_m"]
            if math.hypot(ax_m - mx, ay_m - my) <= 6.0:
                turbine_actor_sets[tid].add(actor.get_name())
                if lbl == "Mast":
                    turbine_masts[tid] = {
                        "actor": actor.get_name(),
                        "loc_ue_cm": _vec(loc),
                    }
    for tid in request["stations"]:
        if tid not in turbine_masts or len(turbine_actor_sets[tid]) < 6:
            raise RuntimeError(f"Missing Coast turbine actors for {tid}: {turbine_actor_sets[tid]}")
    return world, own, turbine_actor_sets, turbine_masts


def observe(request):
    global _scene
    if _scene is None:
        _scene = _init_scene(request)
    world, own, turbine_actor_sets, turbine_masts = _scene

    agents_out = {}
    for name, row in request["agents"].items():
        origin = ue.Vector(*row["camera_ue_cm"])
        hits_by_turbine = {}
        for tid, anchors in request["anchors_ue_cm"].items():
            valid_actors = turbine_actor_sets[tid]
            hits = []
            for endpoint in anchors:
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
                hits.append(bool(actor is not None and actor.get_name() in valid_actors))
            hits_by_turbine[tid] = hits
        agents_out[name] = {
            "body_ue_cm": _vec(own[name].get_actor_location()),
            "hits_by_turbine": hits_by_turbine,
        }
    return {"masts": turbine_masts, "agents": agents_out}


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
