"""Read native City Sample facade signage in an owned or already-running scene."""
import argparse
import json
from pathlib import Path
import sys
import time

import cosysairsim as air

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from cofly_l2_6_hold_and_orbit.city_scene import owned_city

CITY_ORIGIN = (-72172.265625, -38796.578125, 599.999755859375)
SURVEY_CENTER = (170.0, 205.0, 4.9)

UE_FACADE_SURVEY = r'''
import json, math, re
from pathlib import Path
import unreal as u

req = json.loads(Path(__REQUEST__).read_text())
world = u.find_object(None, "/Game/Map/Big_City_LVL.Big_City_LVL")
origin = req["origin"]

def ned(v):
    return [(v.x - origin[0])/100.0, (v.y - origin[1])/100.0, (origin[2] - v.z)/100.0]

def ext_m(ext):
    return [ext.x/100.0, ext.y/100.0, ext.z/100.0]

buildings, signs = [], []
sign_pattern = re.compile(r"billboard|marquee|signage|storefront|logo|(?:^|[_./])sign(?:[_./]|\d|$)", re.I)
exclude_sign = re.compile(r"traffic|parking|road|speed|stop[_]|construction", re.I)
for actor in u.GameplayStatics.get_all_actors_of_class(world, u.Actor):
    name = actor.get_name()
    approx = ned(actor.get_actor_location())
    if math.hypot(approx[0] - req["center"][0], approx[1] - req["center"][1]) > req["radius"]:
        continue
    if "bldg" in name.lower():
        mid, ext = actor.get_actor_bounds(False)
        dims = ext_m(ext)
        if min(dims) > 1.5 and math.hypot(*dims[:2]) <= 110.0:
            buildings.append({"name": name, "center": ned(mid), "extent": dims})
    for part in actor.get_components_by_class(u.StaticMeshComponent):
        mesh = part.get_editor_property("static_mesh")
        if mesh is None:
            continue
        asset = mesh.get_name()
        if not sign_pattern.search(asset + "_" + name) or exclude_sign.search(asset):
            continue
        mid, ext, _ = u.SystemLibrary.get_component_bounds(part)
        pt, dims = ned(mid), ext_m(ext)
        if 0.45 <= max(dims) <= 14.0 and dims[2] >= 0.25:
            signs.append({"asset": mesh.get_path_name(), "owner": name, "component": part.get_name(), "center": pt, "extent": dims})

candidates = []
for b in buildings:
    for s in signs:
        delta = [a - v for a, v in zip(s["center"], b["center"])]
        edges = [abs(abs(delta[i]) - b["extent"][i]) for i in range(2)]
        axis = min(range(2), key=edges.__getitem__)
        if (edges[axis] > 4.5 or abs(delta[1-axis]) > b["extent"][1-axis] + 2.0
                or abs(delta[2]) > b["extent"][2] + 1.0):
            continue
        normal = [0.0, 0.0]
        normal[axis] = 1.0 if delta[axis] >= 0 else -1.0
        candidates.append({"building": b, "sign": s, "outward_xy": normal})
candidates.sort(key=lambda row: (math.hypot(*row["building"]["extent"][:2]), -max(row["sign"]["extent"])))
output = Path(req["response"])
temp = output.with_suffix(".tmp")
temp.write_text(json.dumps({"buildings": buildings, "signs": signs, "candidates": candidates}, indent=2))
temp.replace(output)
'''


def survey(client, work, origin, center, radius=230.0):
    response, req, script = (work / name for name in ("facade-survey.json", "facade-request.json", "facade-probe.py"))
    req.write_text(json.dumps({"origin": origin, "center": center, "radius": radius, "response": str(response)}))
    script.write_text(UE_FACADE_SURVEY.replace("__REQUEST__", repr(str(req))))
    if not client.simRunConsoleCommand(f'py "{script}"'):
        raise RuntimeError("Live City Sample rejected the read-only facade survey")
    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline and not response.is_file():
        time.sleep(0.25)
    if not response.is_file():
        raise TimeoutError("Facade survey did not finish; see UE log")
    return json.loads(response.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=41811)
    parser.add_argument("--attach-port", type=int)
    parser.add_argument("--graphics-adapter", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=2400.0)
    parser.add_argument("--origin-ue-cm", type=float, nargs=3, default=CITY_ORIGIN)
    parser.add_argument("--center-ned-m", type=float, nargs=3, default=SURVEY_CENTER)
    args = parser.parse_args()
    if args.attach_port is not None:
        args.work_dir.mkdir(parents=True, exist_ok=False)
        client = air.MultirotorClient(ip="127.0.0.1", port=args.attach_port, timeout_value=300)
        try:
            result = survey(client, args.work_dir, args.origin_ue_cm, args.center_ned_m)
        finally:
            client.client.close()
    else:
        names = ("Drone1", "Drone2")
        x, y, _ = args.center_ned_m
        starts = {"Drone1": [x+120.0, y-4.0, -42.0], "Drone2": [x+120.0, y+4.0, -42.0]}
        with owned_city(args.work_dir, names, starts, 180.0, args.center_ned_m, args.port, args.graphics_adapter,
                        args.startup_timeout) as (client, origin):
            result = survey(client, args.work_dir, origin, args.center_ned_m)
    print(f"Native buildings={len(result['buildings'])} sign meshes={len(result['signs'])} possible mounted signs={len(result['candidates'])}")


if __name__ == "__main__":
    main()
