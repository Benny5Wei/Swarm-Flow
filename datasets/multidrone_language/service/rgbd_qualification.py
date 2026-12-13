"""Auditable numeric RGB-D qualification, independent of capture success flags.

References are operator-owned calibration evidence, not policy input. A suite
must cover every vehicle with plane, edge and known-point motion checks. All
limits and reference geometry are explicit; there are no guessed tolerances.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from rgbd import RGBDError, rotation, sha256
from rgbd_validation import load_packet, verify_archive


def number(value, name, minimum=0):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or value < minimum:
        raise RGBDError(f'invalid {name}')
    return value


def roi(value,shape):
    if not isinstance(value,list) or len(value)!=4 or any(type(x) is not int for x in value):
        raise RGBDError('ROI must be four integer pixels')
    x0,y0,x1,y1=value
    if not 0<=x0<x1<=shape[1] or not 0<=y0<y1<=shape[0]:
        raise RGBDError('ROI outside image')
    return x0,y0,x1,y1


def _project(data,name,world):
    item=data['vehicles'][name];cal=data['calibration'][name]
    q=SimpleNamespace(**dict(zip(('x_val','y_val','z_val','w_val'),item['rgb_camera_pose']['orientation_xyzw'])))
    camera_world=np.array(item['rgb_camera_pose']['position_local_ned_m'])+cal['vehicle_home_world_ned_m']
    frd=rotation(q).T@(np.asarray(world,dtype=float)-camera_world)
    if frd.shape!=(3,) or not np.isfinite(frd).all() or frd[0]<=0:raise RGBDError('reference point behind camera/invalid')
    optical=np.array([frd[1],frd[2],frd[0]])
    pixel=np.array(cal['intrinsics_nominal'])@optical
    return pixel[:2]/pixel[2]


def qualify(root,spec):
    root=Path(root)
    if not isinstance(spec,dict) or set(spec)!={'version','source','deployment_id','max_timestamp_spread_ns','checks'}:
        raise RGBDError('qualification requires complete reference specification')
    if spec['version']!='rgbd-qualification-v1' or spec['source'] not in ('real_calibration','synthetic_test') or not isinstance(spec['deployment_id'],str) or not spec['deployment_id'].strip():
        raise RGBDError('invalid calibration source/deployment identity')
    if type(spec['max_timestamp_spread_ns']) is not int or spec['max_timestamp_spread_ns']<0:
        raise RGBDError('timestamp tolerance must be explicit nonnegative integer')
    integrity=verify_archive(root)
    if not integrity['integrity_pass']:raise RGBDError(f'archive not intact: {integrity["errors"]}')
    first,_=load_packet(root/'00000000');names=set(first['vehicles']);coverage={n:set() for n in names}
    measurements=[];bound_hashes={}
    def read(capture_id):
        if not isinstance(capture_id,str) or len(capture_id)!=8 or not capture_id.isdigit():raise RGBDError('invalid reference capture ID')
        p=root/capture_id;data,arrays=load_packet(p)
        if data['timestamp_spread_ns']>spec['max_timestamp_spread_ns']:raise RGBDError('qualification timestamp spread exceeded')
        bound_hashes[capture_id]=sha256(p/'packet.json')
        return data,arrays
    if not isinstance(spec['checks'],list):raise RGBDError('checks must be a list')
    for check in spec['checks']:
        kind,name=check['kind'],check['vehicle']
        if name not in names or kind not in ('plane','edge','motion'):raise RGBDError('unknown qualification check/vehicle')
        limit=number(check['max_error'],'max_error')
        data,arrays=read(check['capture_id']);image=arrays[name]
        if kind=='plane':
            depth,valid=image['depth'],image['valid_mask']
            x0,y0,x1,y1=roi(check['roi_xyxy'],depth.shape)
            patch=depth[y0:y1,x0:x1];mask=valid[y0:y1,x0:x1]
            if not mask.all():raise RGBDError('known plane ROI contains invalid depth')
            expected=number(check['expected_optical_depth_m'],'expected_optical_depth_m',1e-12)
            error=float(np.max(np.abs(patch-expected)))
            detail={'median_depth_m':float(np.median(patch)),'expected_optical_depth_m':expected,'units':'metres'}
        elif kind=='edge':
            # Locate strongest RGB and depth discontinuities independently in a
            # frozen ROI; minimum contrast prevents flat/no-return false passes.
            rgb=image['rgb'].astype(float).mean(axis=2);depth=image['depth'];valid=image['valid_mask']
            x0,y0,x1,y1=roi(check['roi_xyxy'],depth.shape)
            if x1-x0<3 or y1-y0<3 or not valid[y0:y1,x0:x1].all():raise RGBDError('edge ROI too small/invalid')
            axis=check['axis']
            if axis not in ('x','y'):raise RGBDError('edge axis must be x or y')
            reduce_axis=0 if axis=='x' else 1
            r=np.median(rgb[y0:y1,x0:x1],axis=reduce_axis)
            d=np.median(depth[y0:y1,x0:x1],axis=reduce_axis)
            rg,dg=np.abs(np.diff(r)),np.abs(np.diff(d))
            if rg.max()<number(check['min_rgb_contrast'],'min_rgb_contrast',1e-12) or dg.max()<number(check['min_depth_step_m'],'min_depth_step_m',1e-12):
                raise RGBDError('reference edge not present in both RGB and depth')
            error=float(abs(int(rg.argmax())-int(dg.argmax())))
            detail={'rgb_edge_index':int(rg.argmax()),'depth_edge_index':int(dg.argmax()),'units':'pixels'}
        else:
            after,_=read(check['after_capture_id'])
            t0=max(data['vehicles'][name]['timestamps_ns'].values());t1=min(after['vehicles'][name]['timestamps_ns'].values())
            if t1<=t0:raise RGBDError('motion references are not strictly causal')
            expected_before=_project(data,name,check['landmark_world_ned_m'])
            expected_after=_project(after,name,check['landmark_world_ned_m'])
            observed_before=np.asarray(check['observed_before_xy'],dtype=float);observed_after=np.asarray(check['observed_after_xy'],dtype=float)
            if observed_before.shape!=(2,) or observed_after.shape!=(2,) or not np.isfinite([*observed_before,*observed_after]).all():raise RGBDError('invalid independently annotated image landmark')
            motion=float(np.linalg.norm(expected_after-expected_before))
            if motion<number(check['min_motion_pixels'],'min_motion_pixels',1e-12):raise RGBDError('stationary frames cannot certify motion alignment')
            error=float(max(np.linalg.norm(expected_before-observed_before),np.linalg.norm(expected_after-observed_after)))
            detail={'projected_before_xy':expected_before.tolist(),'projected_after_xy':expected_after.tolist(),'motion_pixels':motion,'units':'pixels'}
        coverage[name].add(kind)
        measurements.append({'kind':kind,'vehicle':name,'capture_id':check['capture_id'],'max_error':limit,
                             'measured_error':error,'pass':error<=limit,**detail})
    missing={n:sorted({'plane','edge','motion'}-done) for n,done in coverage.items() if done!={'plane','edge','motion'}}
    numeric_pass=bool(measurements) and not missing and all(m['pass'] for m in measurements)
    return {'version':spec['version'],'source':spec['source'],'deployment_id':spec['deployment_id'],
            'reference_sha256':hashlib.sha256(json.dumps(spec,sort_keys=True,allow_nan=False).encode()).hexdigest(),
            'packet_manifest_sha256':bound_hashes,'measurements':measurements,'missing_checks':missing,
            'numeric_checks_pass':numeric_pass,
            'physical_registration_verified':False,
            'independent_registration_review_required':True,
            'research_ready':False,
            'note':'Numeric sensor evidence only; source is an operator assertion and cannot certify physical registration, flight, targets, F/A tasks or split readiness.'}
