"""UE5 live geometry probe for L3-4: verifies overpass blockage of unadapted formation and clear column corridor."""
import json
from pathlib import Path
import traceback

import unreal as ue


def vec(v):
    return [float(v.x), float(v.y), float(v.z)]


def run_probe(request_path):
    req = json.loads(Path(request_path).read_text(encoding="utf-8"))
    try:
        world = ue.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
        if world is None:
            raise RuntimeError("Could not locate /Game/Map/Big_City_LVL.Big_City_LVL")
        pawns = ue.GameplayStatics.get_all_actors_of_class(world, ue.Pawn)
        own = [p for p in pawns if p.get_name() in req["ignore_pawns"]]

        def sphere_trace(a_cm, b_cm, radius_cm):
            hit = ue.SystemLibrary.sphere_trace_single(
                world,
                ue.Vector(*a_cm),
                ue.Vector(*b_cm),
                float(radius_cm),
                ue.TraceTypeQuery.ECC_VISIBILITY,
                True,
                own,
                ue.DrawDebugTrace.NONE,
                False,
            )
            if not hit:
                return None
            d = hit.to_dict()
            act = d.get("hit_actor")
            return {
                "actor": act.get_actor_label() if act else None,
                "impact_ue_cm": vec(d["impact_point"]),
                "distance_m": float(d["distance"]) / 100.0,
            }

        def line_trace(a_cm, b_cm):
            hit = ue.SystemLibrary.line_trace_single(
                world,
                ue.Vector(*a_cm),
                ue.Vector(*b_cm),
                ue.TraceTypeQuery.ECC_VISIBILITY,
                True,
                own,
                ue.DrawDebugTrace.NONE,
                False,
            )
            if not hit:
                return None
            d = hit.to_dict()
            act = d.get("hit_actor")
            return {
                "actor": act.get_actor_label() if act else None,
                "impact_ue_cm": vec(d["impact_point"]),
            }

        ground_samples = []
        for pt in req["ground_probe_ue_cm"]:
            hi = [pt[0], pt[1], pt[2] + 250.0]
            lo = [pt[0], pt[1], pt[2] - 600.0]
            h = line_trace(hi, lo)
            ground_samples.append(h)

        ceiling_samples = []
        for pt in req["ceiling_probe_ue_cm"]:
            lo = [pt[0], pt[1], pt[2]]
            hi = [pt[0], pt[1], pt[2] + 1500.0]
            h = line_trace(lo, hi)
            ceiling_samples.append(h)

        unadapted_sweeps = {}
        for name, seg in req["unadapted_wide_sweeps_ue_cm"].items():
            unadapted_sweeps[name] = sphere_trace(seg[0], seg[1], req["sweep_radius_cm"])

        adapted_sweeps = []
        for idx, seg in enumerate(req["adapted_route_segments_ue_cm"]):
            h = sphere_trace(seg[0], seg[1], req["sweep_radius_cm"])
            adapted_sweeps.append({"segment": idx, "hit": h})

        lateral_wall_samples = {}
        for side, rays in req["lateral_wall_rays_ue_cm"].items():
            hits = []
            for a_cm, b_cm in rays:
                hits.append(line_trace(a_cm, b_cm))
            lateral_wall_samples[side] = hits

        result = {
            "ground_samples": ground_samples,
            "ceiling_samples": ceiling_samples,
            "unadapted_wide_sweeps": unadapted_sweeps,
            "adapted_route_sweeps": adapted_sweeps,
            "lateral_wall_samples": lateral_wall_samples,
            "live_pawns_found": sorted(p.get_name() for p in own),
        }
    except Exception:
        result = {"error": traceback.format_exc()}

    out = Path(req["response"])
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(out)
