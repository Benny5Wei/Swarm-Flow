#!/usr/bin/env python3
"""Bounded diagnostic in a NEW owned renderer. Never attaches to an existing UE.

All probe frames are development diagnostics, NOT episodes or calibration passes.
Use --launch-owned-renderer to explicitly authorize process lifecycle. No arming.
"""
import argparse
import json
import math
import numpy as np
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'datasets/multidrone_language/service'))
import cosysairsim as airsim
from rgbd import RGBDCapture, RGBDArchive, write_json, sha256, rotation, vector
from rgbd_validation import verify_archive


def downward_camera_pose(z=0.):
    """Use SDK-native xyzw directly; this SDK does not export to_quaternion."""
    return airsim.Pose(airsim.Vector3r(1., 0., z),
                       airsim.Quaternionr(0., -math.sqrt(.5), 0., math.sqrt(.5)))


def stop_owned_process(process):
    """Only terminate the Popen handle created by this invocation."""
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


def run(output,port,*,launch=False,plane=False):
    if not launch:
        raise ValueError('must explicitly authorize a NEW owned renderer; no automatic attach')
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1',port))==0:
            raise RuntimeError('refusing to attach to or replace an occupied port')
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    engine=ROOT/'UE5/Engine/Binaries/Linux/UnrealEditor'
    project=ROOT/'Cosys-AirSim/Unreal/Environments/Blocks/Blocks.uproject'
    captures=[dict(ImageType=t,Width=1920,Height=1080,FOV_Degrees=90,MotionBlurAmount=0) for t in (0,1)]
    origins={'Drone1':[0,0,-5], 'Drone2':[0,3,-5]}
    settings={'SettingsVersion':1.2,'SimMode':'Multirotor','ApiServerPort':port,'LocalHostIp':'127.0.0.1',
              'ClockType':'SteppableClock','ClockSpeed':1.,'ViewMode':'NoDisplay',
              'CameraDefaults':{'CaptureSettings':captures},
              'Vehicles':{name:{'VehicleType':'SimpleFlight','AutoCreate':True,**dict(zip(('X','Y','Z'),p))} for name,p in origins.items()}}
    if plane:
        for vehicle in settings['Vehicles'].values():
            vehicle['Cameras']={'0':{'X':1.,'Y':0.,'Z':0.,'Pitch':-90.,'CaptureSettings':captures}}
            vehicle['Sensors']={'calibration_distance':{'SensorType':5,'Enabled':True,'X':1.,'Y':0.,'Z':0.,
                'Pitch':-90.,'MinDistance':.05,'MaxDistance':100.,'UncorrelatedNoiseSigma':0.,'DrawDebugPoints':False}}
    write_json(output/'settings.json',settings)
    # Deliberately broad development-only limits. This is NOT a frozen sensor qualification.
    config={'depth_min_m':.1,'depth_max_m':100.,'max_timestamp_spread_ns':1000000000}
    write_json(output/'diagnostic-config.json',{'scope':'development_diagnostic_not_qualification',**config})
    command=[str(engine),str(project),'/Game/FlyingCPP/Maps/FlyingExampleMap?game=/Script/AirSim.AirSimGameMode',
             '-game','-RenderOffscreen','-ResX=640','-ResY=360','-nosound','-NoSplash','-Unattended',
             f'-settings={output}/settings.json',f'-userdir={output}/user',f'-abslog={output}/ue.log']
    report={'scope':'development_diagnostic_not_research_episode','physical_registration_verified':False,
            'research_ready':False,'port':port,'command':command,'error':None,'source':'real_ue_renderer',
            'control_calls':'new owned process only; pause/step and optional camera pose; NEVER reset/arm/vehicle move; no historical batches'}
    process=None
    try:
        with (output/'launcher.log').open('wb') as log:
            process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        report['owned_pid']=process.pid;write_json(output/'owner.json',{'pid':process.pid,'port':port,'command':command})
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            if process.poll() is not None:raise RuntimeError(f'owned UE exited {process.returncode}')
            with socket.socket() as sock:
                if sock.connect_ex(('127.0.0.1',port))==0:break
            time.sleep(1)
        else:raise TimeoutError('new renderer did not start within 120 seconds')
        c=airsim.MultirotorClient(ip='127.0.0.1',port=port,timeout_value=15)
        if not c.ping() or set(c.listVehicles())!=set(origins):raise RuntimeError('unexpected owned vehicle fleet')
        c.simPause(True)
        if plane:
            # Camera ID aliases are not necessarily camera-settings names.
            # Set the exact requested live camera pose and validate its response.
            for name in origins:
                c.simSetCameraPose('0',downward_camera_pose(),vehicle_name=name)
            # Let live scene-capture components settle after the explicit pose change.
            for _ in range(20):
                c.simContinueForTime(.020);c.simPause(True)
        capture=RGBDCapture(c,list(origins),origins,config,overview=False)
        capture.preflight();archive=RGBDArchive(output/'diagnostic')
        plane_measurements=[]
        for i in range(3):
            states={};wall={};references={}
            for name in origins:
                states[name]=c.getMultirotorState(vehicle_name=name);wall[name]=time.time_ns()
                if plane:
                    # Read the independent ray at the same paused simulation time
                    # as the state and RGB-D capture; never advance time to build a
                    # noisy pseudo-static reference while the unarmed vehicle drifts.
                    references[name]=c.getDistanceSensorData('calibration_distance',vehicle_name=name)
            packet,groups=capture.collect(states,state_read_wall_ns=wall)
            archive.append(packet)
            if plane:
                for name in origins:
                    reading=references[name]
                    distance=float(reading.distance)
                    if not math.isfinite(distance) or not .05<distance<100:
                        raise RuntimeError(f'{name}: invalid same-frame independent-ray reference')
                    state=states[name];body=rotation(state.kinematics_estimated.orientation)
                    sensor_position=np.array(vector(state.kinematics_estimated.position))+body@np.array(vector(reading.relative_pose.position))
                    sensor_direction=body@rotation(reading.relative_pose.orientation)@np.array([1.,0.,0.])
                    if sensor_direction[2]<.99:
                        raise RuntimeError('independent reference ray is not downward')
                    reference_plane_z=sensor_position[2]+distance*sensor_direction[2]
                    item=packet['vehicles'][name];camera=item['rgb_camera_pose']
                    # The centre ROI is a flat-ground experiment, not an arbitrary scene assumption.
                    q=airsim.Quaternionr(*camera['orientation_xyzw']);forward=rotation(q)[:,0]
                    if forward[2]<.99:raise RuntimeError('camera not facing the reference plane')
                    expected=(reference_plane_z-camera['position_local_ned_m'][2])/forward[2]
                    patch=item['depth'][532:548,952:968];mask=item['valid_mask'][532:548,952:968]
                    if not mask.all():raise RuntimeError('invalid depth in plane ROI')
                    capture_stamp=max(item['timestamps_ns'].values())
                    plane_measurements.append({'capture_id':packet['capture_id'],'vehicle':name,
                        'reference_source':'same-paused-frame-independent_distance_sensor_collision_ray_not_rendered_depth',
                        'reference_timestamp_ns':int(reading.time_stamp),
                        'reference_to_rgbd_timestamp_delta_ns':int(reading.time_stamp)-capture_stamp,
                        'reference_distance_m':distance,
                        'sensor_relative_position_m':vector(reading.relative_pose.position),
                        'sensor_direction_local_ned':sensor_direction.tolist(),'reference_plane_z_local_ned_m':float(reference_plane_z),
                        'camera_forward_local_ned':forward.tolist(),'expected_optical_depth_m':float(expected),
                        'measured_depth_median_m':float(np.median(patch)),
                        'max_abs_error_m':float(np.max(np.abs(patch-expected))),
                        'vehicle_velocity_ned_mps':vector(state.kinematics_estimated.linear_velocity),
                        'qualification_pass':None,'note':'diagnostic only; unarmed dynamics/noise remain, no frozen tolerance or full registration certificate'})
            if i<2:
                if plane:
                    for name in origins:
                        c.simSetCameraPose('0',downward_camera_pose(-.25*(i+1)),vehicle_name=name)
                c.simContinueForTime(.020);c.simPause(True)
        report['metric_plane_measurements']=plane_measurements
        report['archive']=archive.report();report['integrity']=verify_archive(archive.root)
        report['diagnostic_transport_pass']=report['integrity']['integrity_pass']
        report['calibration_blockers']=['known-plane metric depth','RGB/depth edge registration','motion/projection/time alignment',
                                        'frozen thresholds and deployment identity binding']
    except Exception as exc:
        report['error']=f'{type(exc).__name__}: {exc}';report['diagnostic_transport_pass']=False
    finally:
        stop_owned_process(process)
        report['owned_process_stopped']=process is None or process.poll() is not None
        report['source_sha256']={p.name:sha256(p) for p in [Path(__file__),ROOT/'datasets/multidrone_language/service/rgbd.py']}
        write_json(output/'probe-report.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report['diagnostic_transport_pass'] else 2

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--port',type=int,default=41481)
    parser.add_argument('--launch-owned-renderer',action='store_true')
    parser.add_argument('--plane-diagnostic',action='store_true',help='new owned scene only; independent distance reference and camera-only translation')
    args=parser.parse_args()
    raise SystemExit(run(args.output,args.port,launch=args.launch_owned_renderer,plane=args.plane_diagnostic))
