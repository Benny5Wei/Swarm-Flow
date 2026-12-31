"""Record native object inventory and reference photographs for census tasks."""
import argparse
from pathlib import Path

from native_capture import NativeFleet, owned_scene, write_json


SITES = {
    "pyramid": ("Pyramid", r"column|pillar|StaticMeshActor",
                [([-53,-151,-72], -10,55), ([-12,-18,-48], -35,30), ([61,-24,-47], -45,90)]),
    "snow": ("PostSoviet_Village", r"house|cabin|bridge",
              [([-1595,-1256,-79],-21,56), ([-1575,-1227,-60.8],-16,86), ([-1555,-1200,-74],-68,100)]),
    "fishing": ("Cabin_Lake", r"boat|canoe|ship|dock|pier|cabin",
                 [([-26,-18,-29],-27,43), ([1.8,22,-33],-45,-90), ([14,1,-25],-45,180)]),
    "industrial": ("Map_ChemicalPlant_1", r"roof|cooler|(^|_)fan|chimney|spherical",
                    [([-51,-98,58],-23,42), ([102,-5,76],-55,180), ([-16,-33,96],-40,0)]),
    "cargo": ("ContainerYard_Night", r"container|crane|ship|hull",
               [([41,-70,-57.3],-26,135),([38,50,-90],-65,180),([38,-26,-43],-42,180)]),
    "ice": ("Arctic", r"ice|rock|cliff",
             [([51,-232,-78.4],-15,76),([-12,24,-45],-40,0),([-14,-28,-43],-35,60)]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SITES)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--graphics-adapter", required=True, type=int)
    parser.add_argument("--startup-timeout", type=float, default=240.0)
    args = parser.parse_args()
    map_name, pattern, views = SITES[args.scene]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with owned_scene(map_name, args.work_dir, args.port, args.graphics_adapter, args.startup_timeout) as api:
        fleet = NativeFleet(api)
        actors = fleet.actors(pattern)
        write_json(args.output_dir / "actors.json", actors)
        for idx, (eye, pitch, yaw) in enumerate(views):
            fleet.place_camera(eye,pitch,yaw)
            fleet.client.request("vget /camera/0/lit png",timeout=30)
            for channel in ("lit", "object_mask","depth"):
                fmt = "npy" if channel == "depth" else "png"
                image = fleet.client.request(f"vget /camera/0/{channel} {fmt}",timeout=30)
                (args.output_dir / f"view-{idx}-{channel}.{fmt}").write_bytes(image)


if __name__ == "__main__":
    main()
