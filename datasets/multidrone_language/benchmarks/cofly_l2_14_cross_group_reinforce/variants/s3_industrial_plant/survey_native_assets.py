"""Capture native UnrealZoo landmarks and their map-space positions."""
import argparse
from pathlib import Path
import re

from controller import step_wait
from evaluator import write_json
from run_benchmark import owned_unrealzoo_scene


SCENES = {
    "industrial": ("Map_ChemicalPlant_1", r"tank|sphere|vessel|support|frame|pipe_360",
                   ((-5100, -9800, -5800, -23, 42), (4100, -1800, -8050, -55, 0),
                    (10200, -500, -7600, -55, 180))),
    "cargo": ("ContainerYard_Night", r"container|crate|crane|gantry",
              ((4100, -7000, 5730, -26, 135), (-4500, -100, 8500, -65, 0),
               (3800, 5000, 9000, -65, 180))),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--graphics-adapter", required=True, type=int)
    args = parser.parse_args()

    map_name, pattern, views = SCENES[args.scene]
    if args.work_dir.exists():
        parser.error("--work-dir must be a new path")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with owned_unrealzoo_scene(work_dir=args.work_dir, port=args.port,
                               graphics_adapter=args.graphics_adapter, map_name=map_name) as api:
        client = api.client
        client.request("vset /action/game/pause")
        names = str(client.request("vget /objects")).split()
        selected = [name for name in names if re.search(pattern, name, re.IGNORECASE)]
        locations = client.request([f"vget /object/{name}/location" for name in selected])
        actors = dict(zip(selected, [list(map(float, value.split())) for value in locations], strict=True))
        write_json(args.output_dir / "actors.json", actors)
        client.request("vset /camera/0/fov 86")
        for i, (x, y, z, pitch, yaw) in enumerate(views):
            client.request(f"vset /camera/0/location {x} {y} {z}")
            client.request(f"vset /camera/0/rotation {pitch} {yaw} 0")
            step_wait(client, 2)
            for channel in ("lit", "object_mask"):
                image = client.request(f"vget /camera/0/{channel} png", timeout=30)
                (args.output_dir / f"view-{i}-{channel}.png").write_bytes(image)


if __name__ == "__main__":
    main()
