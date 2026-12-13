#!/usr/bin/env python3
"""Gate D3: three-aircraft formation flight with obstacle and peer avoidance."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import signal
import sys
import time

import cosysairsim

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from swarmcv.expert.swarm_formation.airsim_control_bridge.live.airsim_actuator import AirSimActuator
from swarmcv.expert.swarm_formation.airsim_control_bridge.live.command_limiter import LiveSafetyLimits, VelocityCommand
from swarmcv.expert.swarm_formation.airsim_control_bridge.live.control_lease import ControlLease
from swarmcv.expert.swarm_formation.airsim_control_bridge.live.flight_recorder import FlightRecorder

VEHICLES = ("ShadowDrone1", "ShadowDrone2", "ShadowDrone3")
ORIGINS = {
    "ShadowDrone1": (0.0, -3.0, 0.0),
    "ShadowDrone2": (0.0, 0.0, 0.0),
    "ShadowDrone3": (0.0, 3.0, 0.0),
}


def dist(a, b):
    return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))


def fixture_clearance(position):
    return math.hypot(position[0]-0.8, position[1]-7.0) - 1.80


def projected_dense_path(path: Path, down: float):
    points=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        row=json.loads(line); east,north,_=map(float,row["position_enu_m"])
        dn,de=north-0.8,east-7.0; radius=math.hypot(dn,de)
        if radius < 2.25:
            scale=2.25/max(radius,1e-9); north,east=0.8+dn*scale,7.0+de*scale
        point=(north,east,down)
        if not points or dist(point,points[-1])>0.01: points.append(point)
    return points


def resample(points, count=70):
    cumulative=[0.0]
    for a,b in zip(points,points[1:]): cumulative.append(cumulative[-1]+dist(a,b))
    result=[]
    for k in range(count):
        target=cumulative[-1]*k/(count-1)
        j=next((j for j in range(1,len(cumulative)) if cumulative[j]>=target),len(cumulative)-1)
        a,b=points[j-1],points[j]; span=cumulative[j]-cumulative[j-1]
        t=0.0 if span<=1e-9 else (target-cumulative[j-1])/span
        result.append(tuple(a[i]+t*(b[i]-a[i]) for i in range(3)))
    return result


def minimum_pair_distance(states):
    values=[]
    for i,left in enumerate(VEHICLES):
        for right in VEHICLES[i+1:]: values.append(dist(states[left].position_world_ned_m,states[right].position_world_ned_m))
    return min(values)


def wait_for_lidar_readiness(client, stop, timeout_s=20.0):
    """Wait for every fresh-instance LiDAR to publish finite body-height returns.

    AirSim opens the RPC port slightly before the first LiDAR scan is available.
    Starting the safety recorder in that window would produce an infinite
    clearance value and fail closed before any control is acquired.
    """
    deadline=time.monotonic()+timeout_s
    latest={}
    while time.monotonic()<deadline:
        if stop["requested"]: raise KeyboardInterrupt("signal requested during sensor readiness")
        ready=True;latest={}
        for vehicle in VEHICLES:
            lidar=client.getLidarData(lidar_name="ShadowLidar",vehicle_name=vehicle)
            points=tuple(float(value) for value in lidar.point_cloud)
            horizontal=[]
            for offset in range(0,len(points)-2,3):
                x,y,z=points[offset:offset+3]
                if all(math.isfinite(v) for v in (x,y,z)) and abs(z)<=0.45:
                    distance=math.hypot(x,y)
                    if distance>1e-3: horizontal.append(distance)
            latest[vehicle]={"lidar_point_count":len(points)//3,"horizontal_return_count":len(horizontal),"minimum_horizontal_clearance_m":min(horizontal) if horizontal else None}
            if not horizontal: ready=False
        if ready:return latest
        time.sleep(0.1)
    raise RuntimeError("timed out waiting for finite ShadowLidar body-height returns: %s"%latest)


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--port",type=int,default=41471)
    p.add_argument("--source-episode",type=Path,default=ROOT/"runs/airsim-shadow-observed-reservations-atomic-handoff-floor03-repeatability-20261017T152200Z/episode-1")
    p.add_argument("--max-flight-s",type=float,default=85.0)
    return p.parse_args()


def main():
    args=parse_args()
    limits=LiveSafetyLimits(max_speed_mps=0.38,max_acceleration_mps2=0.60,min_horizontal_lidar_clearance_m=0.35,min_inter_uav_separation_m=1.65,max_tracking_error_m=1.0)
    stop={"requested":False}
    for signum in (signal.SIGINT,signal.SIGTERM): signal.signal(signum,lambda *_:stop.__setitem__("requested",True))
    summary={
        "gate":"D3","status":"failed","closed_loop":True,"endpoint":f"127.0.0.1:{args.port}",
        "vehicles":list(VEHICLES),"planner":"ZJU-FAST-Lab/Swarm-Formation Gate-C PositionCommand",
        "source_episode":str(args.source_episode.resolve()),"limits":limits.__dict__,
        "supervisor_safety_augmentation":"2.25m radial projection around measured fixture envelope",
    }
    with ControlLease(ROOT/".isolated-airsim-control.lock","Gate D3 three-vehicle formation avoidance"):
        with FlightRecorder(args.output_dir) as recorder:
            client=cosysairsim.MultirotorClient(ip="127.0.0.1",port=args.port,timeout_value=5)
            actuator=AirSimActuator(client,ORIGINS,"ShadowLidar",limits,recorder)
            error=None; minimum_sep=math.inf; minimum_clearance={v:math.inf for v in VEHICLES}; samples=0
            try:
                client.confirmConnection()
                if not client.simListSceneObjects("SwarmCV_Test_Pillar.*"): raise RuntimeError("test pillar absent")
                readiness=wait_for_lidar_readiness(client,stop)
                recorder.record("sensor_readiness",{"vehicles":readiness})
                initial=actuator.snapshots(VEHICLES)
                for _ in range(20):
                    if all(not s.collision for s in initial.values()): break
                    time.sleep(.1); initial=actuator.snapshots(VEHICLES)
                if any(s.collision for s in initial.values()): raise RuntimeError("preflight collision flag did not clear")
                for vehicle in VEHICLES:
                    actuator.acquire_vehicle(vehicle); actuator.takeoff(vehicle)
                starts=actuator.snapshots(VEHICLES)
                paths={}
                for i,vehicle in enumerate(VEHICLES):
                    source=args.source_episode/"shadow"/f"drone_{i}_position_commands.jsonl"
                    paths[vehicle]=resample(projected_dense_path(source,starts[vehicle].position_world_ned_m[2]))
                # Offline check of the synchronized approved references.
                planned_min=min(dist(paths[a][k],paths[b][k]) for i,a in enumerate(VEHICLES) for b in VEHICLES[i+1:] for k in range(len(paths[a])))
                if planned_min < 2.0: raise RuntimeError(f"approved reference separation {planned_min:.3f}m unsafe")
                recorder.record("group_paths_loaded",{"waypoints_per_vehicle":len(paths[VEHICLES[0]]),"approved_reference_minimum_separation_m":planned_min})
                index=0; started=time.monotonic()
                while time.monotonic()-started < args.max_flight_s:
                    if stop["requested"]: raise KeyboardInterrupt("signal requested emergency stop")
                    states=actuator.snapshots(VEHICLES); samples+=1
                    separation=minimum_pair_distance(states); minimum_sep=min(minimum_sep,separation)
                    if separation < limits.min_inter_uav_separation_m: raise RuntimeError(f"actual peer separation {separation:.3f}m unsafe")
                    for vehicle,state in states.items():
                        minimum_clearance[vehicle]=min(minimum_clearance[vehicle],fixture_clearance(state.position_world_ned_m))
                        if minimum_clearance[vehicle] < .30: raise RuntimeError(f"{vehicle} fixture clearance below 0.30m")
                    targets={v:paths[v][index] for v in VEHICLES}
                    errors={v:dist(states[v].position_world_ned_m,targets[v]) for v in VEHICLES}
                    if index==len(paths[VEHICLES[0]])-1 and max(errors.values())<.32: break
                    if max(errors.values())<.20 and index<len(paths[VEHICLES[0]])-1:
                        index+=1; targets={v:paths[v][index] for v in VEHICLES}
                    requests={}
                    for v in VEHICLES:
                        e=tuple(targets[v][i]-states[v].position_world_ned_m[i] for i in range(3))
                        requests[v]=VelocityCommand(tuple(1.15*x for x in e))
                    actuator.send_velocity_group(requests,limits.command_period_s,targets)
                else: raise RuntimeError("D3 flight timeout")
                actuator.hover(VEHICLES)
                final=actuator.snapshots(VEHICLES); samples+=1
                goal_errors={v:dist(final[v].position_world_ned_m,paths[v][-1]) for v in VEHICLES}
                minimum_sep=min(minimum_sep,minimum_pair_distance(final))
                if max(goal_errors.values())>=.45: raise RuntimeError("one or more vehicles missed formation goal")
                if any(s.collision for s in final.values()): raise RuntimeError("collision at D3 goal")
                summary.update({
                    "status":"passed","collision_free":True,"actual_state_group_samples":samples,
                    "approved_reference_minimum_separation_m":planned_min,
                    "minimum_actual_inter_uav_separation_m":minimum_sep,
                    "minimum_actual_fixture_clearance_m_by_vehicle":minimum_clearance,
                    "goal_error_m_by_vehicle":goal_errors,
                    "final_world_ned_m_by_vehicle":{v:final[v].position_world_ned_m for v in VEHICLES},
                    "inter_uav_avoidance_verified_from_actual_state":True,
                    "static_obstacle_avoidance_verified_from_actual_state":True,
                })
            except BaseException as exc:
                error=exc; summary["error"]=repr(exc); recorder.record("flight_failed",{"error":repr(exc)})
            finally:
                actuator.cleanup(land=True); recorder.write_json("gate_d3_report.json",summary)
            if error is not None: raise error
    print(json.dumps(summary,sort_keys=True)); return 0


if __name__=="__main__": raise SystemExit(main())
