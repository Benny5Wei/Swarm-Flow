"""UnrealZoo velocity tracker for the fleet approach."""
import math

import numpy as np

from cofly_l1_1_arrive.controller import reference_pose
from cofly_l1_1_arrive.evaluator import wrap_deg

HZ = 10
STEP = 1.0 / HZ
STEP_TICKS = 6  # Six 60 Hz physics ticks per observation.


def ned_m_to_ue_cm(position) -> list[float]:
    x, y, z = position
    return [100 * x, 100 * y, -100 * z]


def ue_cm_to_ned_m(position) -> list[float]:
    x, y, z = position
    return [x / 100, y / 100, -z / 100]


def command_drones(client, spec: dict, plan: dict, agents: dict, t_s: float) -> None:
    """Closed-loop feedforward + PD velocity & yaw tracker driving 4 UnrealZoo drones."""
    for name in spec["names"]:
        pos_ue = np.array(agents[name]["position_ue_cm"], dtype=float)
        vel_ned = agents[name]["velocity_world_ned_mps"]
        vel_ue = np.array([vel_ned[0] * 100.0, vel_ned[1] * 100.0, -vel_ned[2] * 100.0], dtype=float)

        tgt_now_ned, desired_yaw = reference_pose(plan, name, t_s + 0.5 * STEP)
        tgt_next_ned, desired_yaw_next = reference_pose(plan, name, t_s + 1.5 * STEP)
        tgt_now = np.array(ned_m_to_ue_cm(tgt_now_ned), dtype=float)
        tgt_next = np.array(ned_m_to_ue_cm(tgt_next_ned), dtype=float)
        ff_ue = (tgt_next - tgt_now) / STEP
        err_ue = tgt_now - pos_ue
        v_cmd_ue = ff_ue + 2.4 * err_ue - 0.18 * vel_ue

        yaw_rad = math.radians(float(agents[name]["yaw_deg"]))
        fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
        rx, ry = -math.sin(yaw_rad), math.cos(yaw_rad)
        v_fwd = v_cmd_ue[0] * fx + v_cmd_ue[1] * fy
        v_lat = v_cmd_ue[0] * rx + v_cmd_ue[1] * ry
        v_z = v_cmd_ue[2]

        norm_fwd = float(np.clip(v_fwd / 950.0, -1.0, 1.0))
        norm_lat = float(np.clip(v_lat / 950.0, -1.0, 1.0))
        norm_z = float(np.clip(v_z / 350.0, -1.0, 1.0))
        ff_yaw = wrap_deg(desired_yaw_next - desired_yaw) / STEP
        yaw_err = wrap_deg(desired_yaw - float(agents[name]["yaw_deg"]))
        norm_yaw = float(np.clip((1.8 * yaw_err + 0.8 * ff_yaw) / 36.0, -0.5, 0.5))
        agents[name]["reference_world_ned_m"] = tgt_now_ned.tolist()
        agents[name]["command_local_axes"] = [norm_fwd, norm_lat, norm_z, norm_yaw]
        client.request(f"vbp {name} set_move {norm_fwd:.4f} {norm_lat:.4f} {norm_z:.4f} {norm_yaw:.4f}")
