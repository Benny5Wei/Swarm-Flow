"""UnrealZoo parked tractors and 12 m container trailers."""

FACTORY = "/Game/Old_Factory_01/Geometry"
TRACTORS = {
    "Red": (f"{FACTORY}/Truck/PB_OF_Truck", 420, 139.73, (0.91, 0.94, 1), 0),
    "Yellow": (f"{FACTORY}/Heavy_Forklift/BP_OF_Heavy_Forklift", 550, 49.35, (0.84, 0.72, 1), 180),
}


def spawn_container_trucks(client, spec):
    # Clear only the loose stock in these bays in the spawned, disposable level.
    for actor in spec["yard"]["stored_props"]:
        client.request(f"vset /object/{actor}/destroy")
    lateral_x = spec["site"]["heading_deg"] == 90
    for light, intensity in spec["yard"]["lights"].items():
        client.request(f"vset /light/{light}/intensity {intensity}")

    for side_index, bay in enumerate(spec["bays"], start=-1):
        x, y, down = bay["center_ned_m"]

        def place(part, asset, dx, dy, height, scale=(1, 1, 1), yaw=0):
            if not lateral_x:
                dx, dy, yaw = dy, -dx, yaw - 90
            name = f"{bay['bay_id']}_{part}"
            path = f"{asset}.{asset.rsplit('/', 1)[1]}"
            reply = client.request(
                f"vset /objects/spawn_from_path {path} {name} "
                f"{100*x + dx:.2f} {100*y + dy:.2f} {height - 100*down:.2f}"
            )
            if reply != name:
                raise RuntimeError(f"Failed to spawn {name}: {reply}")
            if scale != (1, 1, 1):
                client.request(f"vset /object/{name}/scale {scale[0]} {scale[1]} {scale[2]}")
            if yaw:
                client.request(f"vset /object/{name}/rotation 0 {yaw} 0")

        # Factory blueprints retain the original mesh pivots, glass, suspension and wheels.
        asset, dy, height, scale, yaw = TRACTORS[bay["cab_color"]]
        # Slight outward articulation shields the cabs from the opposite camera.
        offset = 48 if bay["cab_color"] == "Red" else 68
        place("Cab", asset, side_index * offset, dy, height, scale, yaw - side_index * 11)
        place("Trailer", f"{FACTORY}/Truck/PB_OF_Trailer", 65, -278, 39.19, (1, 0.83, 1))
        place("Cargo", "/Game/ContainerYard/Meshes/SM_Container12m_Open", 0, -130, 149)
        angle = 125 if bay["rear_door_state"] == "Open" else 0
        for side, sign, crate in (("Left", -1, "E"), ("Right", 1, "D")):
            place(side, f"/Game/Hospital/meshes/SM_Firedoor_Door_{side}",
                  sign * 119, -732, 157, (1.33, 1, 1.18), sign * angle)
            place(f"Load{side}", f"/Game/StorageHouse/Meshes/Props/SM_CratePlastic_{crate}_01",
                  sign * 51, -641, 169, (2.4, 2.4, 2.4))
