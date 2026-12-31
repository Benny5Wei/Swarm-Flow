"""Simulator-side loss of lift for UnrealZoo's kinematic drone pawn."""
import io
import math

import numpy as np


GRAVITY_MPS2 = 9.81
PAWN_GROUND_CLEARANCE_M = 0.45


def fall_position(start, elapsed, ground_z):
    x, y, z = start
    return [x, y, min(z + 0.5 * GRAVITY_MPS2 * elapsed**2,
                      ground_z - PAWN_GROUND_CLEARANCE_M)]


def survey_landing_surface(client, position, step):
    """Measure the upper surface underneath the loss point before starting the flight."""
    x,y,z = position
    prior_location = client.request("vget /camera/0/location")
    prior_rotation = client.request("vget /camera/0/rotation")
    try:
        client.request(f"vset /camera/0/location {100*x:.3f} {100*y:.3f} {-100*z+50:.3f}")
        client.request("vset /camera/0/rotation -90 0 0")
        step()
        client.request("vget /camera/0/depth npy",timeout=30)
        raw = client.request("vget /camera/0/depth npy",timeout=30)
        depth = np.load(io.BytesIO(raw)).squeeze()
        h,w = depth.shape
        c = depth[h//2-4:h//2+5,w//2-4:w//2+5]
        if not np.all(np.isfinite(c)) or np.min(c) < 240 or np.max(c)-np.min(c) > 95:
            raise RuntimeError(f"Could not verify a clear native loss-of-lift surface under {position}")
        return z-0.5+float(np.min(c))/100.0
    finally:
        client.request(f"vset /camera/0/location {prior_location}")
        client.request(f"vset /camera/0/rotation {prior_rotation}")


class MotorLoss:
    def __init__(self, client, agent, position, began_s, *, ground_z=None):
        self.client = client
        self.agent = agent
        self.position = position
        self.began_s = began_s
        self.ground_z = self._surface_depth() if ground_z is None else float(ground_z)
        if not math.isfinite(self.ground_z) or self.ground_z - position[2] < 2.0:
            raise RuntimeError(f"{agent} has less than 2 m of fall clearance")
        client.request(f"vbp {agent} set_move 0 0 0 0")

    def _surface_depth(self):
        x, y, z = self.position
        old_location = self.client.request("vget /camera/0/location")
        old_rotation = self.client.request("vget /camera/0/rotation")
        self.client.request(f"vset /camera/0/location {100*x:.3f} {100*y:.3f} {-100*z:.3f}")
        self.client.request("vset /camera/0/rotation -90 0 0")
        try:
            raw = self.client.request("vget /camera/0/depth npy", timeout=30)
            depth = np.load(io.BytesIO(raw)).squeeze()
        finally:
            self.client.request(f"vset /camera/0/location {old_location}")
            self.client.request(f"vset /camera/0/rotation {old_rotation}")
        surface_distance = float(depth[depth.shape[0] // 2, depth.shape[1] // 2]) / 100.0
        if not math.isfinite(surface_distance) or surface_distance <= 0.0:
            raise RuntimeError(f"Invalid terrain depth below {self.agent}: {surface_distance}")
        return z + surface_distance

    def advance(self, elapsed_s):
        x, y, z = fall_position(self.position, elapsed_s - self.began_s, self.ground_z)
        self.client.request(f"vset /object/{self.agent}/location {100*x:.3f} {100*y:.3f} {-100*z:.3f}")


def observed_motor_loss(frames, event):
    agent, idx = event["agent"], event["frame"]
    if event.get("mechanism") != "simulator_power_loss" or not 0 < idx < len(frames):
        return False
    samples = [frame["agents"][agent] for frame in frames[idx:]]
    start = samples[0]["position_world_ned_m"]
    last = samples[-1]["position_world_ned_m"]
    return (
        "camera" in frames[idx - 1]["agents"][agent]
        and all(row.get("camera_lost") is True and "camera" not in row for row in samples)
        and last[2] - start[2] >= 1.5
        and max(row["velocity_world_ned_mps"][2] for row in samples) >= 2.0
        and all(math.dist(row["position_world_ned_m"][:2], start[:2]) <= 0.45 for row in samples)
        and math.hypot(*samples[-1]["velocity_world_ned_mps"]) <= 0.45
    )
