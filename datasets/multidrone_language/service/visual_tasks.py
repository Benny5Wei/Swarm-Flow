"""RGB-D visual grounding / approach / observation adapter, not an autopilot.

A trusted operator supplies a detector that receives ONLY RGB and public text.
No default oracle, target coordinates, object IDs, overview, or detector weights
are inferred. The legacy language compiler remains conservative. References must
still pass the existing obstacle, motion, landing and execution stack.
"""
from __future__ import annotations
import copy
from types import SimpleNamespace
import numpy as np
from rgbd import RGBDError, rotation


class VisualTaskError(ValueError):
    pass


def _finite(value,name,positive=False):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or (positive and value<=0):
        raise VisualTaskError(f'invalid {name}')
    return float(value)


def _position(item):
    return np.array(item['state']['position_local_ned_m'])+np.array(item['calibration']['vehicle_home_world_ned_m'])


def ground(observation,detector,*,min_confidence,min_valid_fraction):
    """Diagnostic grounding is permitted before calibration; commands are not."""
    for v in (min_confidence,min_valid_fraction):
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not 0<v<=1:raise VisualTaskError('explicit confidence/valid-fraction thresholds required')
    results={}
    for name,item in observation['vehicles'].items():
        rgb=item['rgb'];depth=item['depth'];valid=item['valid_mask']
        # Do not give the detector the observation container or privileged calibration truth.
        detections=detector.detect(rgb.copy(),observation['instruction'])
        if not isinstance(detections,list):raise VisualTaskError('detector must return a list')
        if not isinstance(rgb,np.ndarray) or rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
            raise VisualTaskError('RGB input must be uint8 HxWx3')
        if depth.shape!=rgb.shape[:2] or valid.shape!=depth.shape or valid.dtype!=np.bool_:
            raise VisualTaskError('invalid RGB-D dimensions/mask')
        candidates=[]
        for detection in detections:
            if not isinstance(detection,dict):raise VisualTaskError('each detection must be a mapping')
            confidence=_finite(detection['confidence'],'confidence')
            if not 0<=confidence<=1:raise VisualTaskError('confidence outside [0,1]')
            if confidence>=min_confidence:
                box=detection.get('bbox_xyxy')
                if not isinstance(box,(list,tuple)) or len(box)!=4 or any(type(x) is not int for x in box):raise VisualTaskError('bbox must be four integer pixels')
                x0,y0,x1,y1=box
                if not 0<=x0<x1<=depth.shape[1] or not 0<=y0<y1<=depth.shape[0]:raise VisualTaskError('invalid RGB-D/bbox dimensions')
                label=detection.get('label')
                if label is not None and not isinstance(label,str):raise VisualTaskError('label must be text')
                candidates.append({'bbox_xyxy':list(box),'confidence':float(confidence),'label':label})
        if len(candidates)!=1:
            results[name]={'status':'not_found' if not candidates else 'ambiguous',
                           'candidate_count':len(candidates),'detections':candidates};continue
        box=candidates[0]['bbox_xyxy']
        x0,y0,x1,y1=box
        if any(item['calibration']['distortion_k1_k2_k3_p1_p2']):raise VisualTaskError('distorted pixels require an explicitly validated undistortion adapter')
        # A central patch reduces (but cannot prove absence of) box-background contamination.
        dx,dy=(x1-x0)//4,(y1-y0)//4
        patch=depth[y0+dy:y1-dy,x0+dx:x1-dx];mask=valid[y0+dy:y1-dy,x0+dx:x1-dx]
        if float(mask.mean())<min_valid_fraction or not mask.any():
            results[name]={'status':'invalid_depth','candidate_count':len(candidates),
                           'bbox_xyxy':list(box),'confidence':candidates[0]['confidence'],
                           'label':candidates[0]['label'],'detections':candidates,
                           'depth_valid_fraction':float(mask.mean()),
                           'capture_id':observation['capture_id']};continue
        z=float(np.median(patch[mask]));k=np.array(item['calibration']['intrinsics_nominal'])
        if not np.isfinite(z) or z<=0:raise VisualTaskError('invalid metric depth')
        pixel=np.array([(x0+x1-1)/2,(y0+y1-1)/2,1.])
        optical=np.linalg.solve(k,pixel)*z
        body=np.array(item['camera_optical_to_body_frd'])@np.r_[optical,1.]
        q=SimpleNamespace(**dict(zip(('x_val','y_val','z_val','w_val'),item['state']['orientation_xyzw'])))
        world=rotation(q)@body[:3]+_position(item)
        results[name]={'status':'observed','surface_point_world_ned_m':world.tolist(),
                       'bbox_xyxy':list(box),'confidence':candidates[0]['confidence'],
                       'label':candidates[0]['label'],'detections':candidates,'candidate_count':1,
                       'depth_m':z,'depth_valid_fraction':float(mask.mean()),
                       'capture_id':observation['capture_id'],
                       'source':'onboard_rgb_detector_plus_depth_not_target_truth'}
    return results


def task_contract(raw,names):
    keys={'task','class','standoff_m','max_reference_step_m'}
    if not isinstance(raw,dict) or raw.get('class') not in ('F','A'):raise VisualTaskError('F/A class required')
    if raw['class']=='F':keys.add('explicit_offsets_ned_m')
    if set(raw)!=keys or raw.get('task') not in ('approach','observe'):raise VisualTaskError('unknown/missing task fields; A must not inherit formation offsets')
    _finite(raw['standoff_m'],'standoff_m',True);_finite(raw['max_reference_step_m'],'max_reference_step_m',True)
    if raw['class']=='F':
        offsets=raw['explicit_offsets_ned_m']
        if not isinstance(offsets,dict) or set(offsets)!=set(names):raise VisualTaskError('F requires explicit offsets for every vehicle')
        for offset in offsets.values():
            a=np.asarray(offset,dtype=float)
            if a.shape!=(3,) or not np.isfinite(a).all():raise VisualTaskError('invalid F offset')
    return copy.deepcopy(raw)


def reference_candidates(observation,groundings,contract):
    """Pure reference planner. No AirSim/control calls; A has no terminal template."""
    names=list(observation['vehicles']);contract=task_contract(contract,names)
    if set(groundings)!=set(names) or any(g['status']!='observed' for g in groundings.values()):
        return {'status':'hold_for_visual_evidence','references':None}
    positions={n:_position(observation['vehicles'][n]) for n in names}
    targets={n:np.array(groundings[n]['surface_point_world_ned_m']) for n in names}
    references={};step=contract['max_reference_step_m'];distance=contract['standoff_m']
    if contract['class']=='F':
        root=np.mean(list(positions.values()),axis=0);target=np.mean(list(targets.values()),axis=0)
        direction=root-target;norm=np.linalg.norm(direction)
        if norm==0:raise VisualTaskError('undefined approach direction')
        goal=target+direction/norm*distance
        # Common progress factor preserves the explicitly requested F offsets
        # whenever starting offsets already satisfy that contract.
        goals={n:goal+np.array(contract['explicit_offsets_ned_m'][n]) for n in names}
        largest=max(np.linalg.norm(goals[n]-positions[n]) for n in names)
        fraction=min(1.,step/largest) if largest else 1.
        references={n:(positions[n]+(goals[n]-positions[n])*fraction).tolist() for n in names}
    else:
        # Task-driven independent approach; observe greedily prefers a new view
        # from local stay/left/right alternatives, not fixed formation slots.
        chosen=[]
        for n in names:
            bearing=positions[n]-targets[n];norm=np.linalg.norm(bearing)
            if norm==0:raise VisualTaskError('undefined approach direction')
            radial=targets[n]+bearing/norm*distance
            options=[radial]
            if contract['task']=='observe':
                side=np.cross(bearing,[0,0,1]);side_norm=np.linalg.norm(side)
                if side_norm>0:options.extend([radial+sign*step*side/side_norm for sign in (-1,1)])
            def gain(candidate):
                v=candidate-targets[n];v=v/np.linalg.norm(v)
                diversity=min((1-float(np.dot(v,u)) for u in chosen),default=0.)
                return diversity,-float(np.linalg.norm(candidate-positions[n]))
            best=max(options,key=gain);delta=best-positions[n];length=np.linalg.norm(delta)
            point=positions[n]+delta*min(1.,step/length) if length else positions[n]
            references[n]=point.tolist()
            direction=point-targets[n];chosen.append(direction/np.linalg.norm(direction))
    return {'status':'reference_only_requires_shared_safety_stack','references':references,
            'class':contract['class'],'task':contract['task'],'capture_id':observation['capture_id'],
            'execution_success':None}


class VisualTaskAdapter:
    """Dormant unless a trusted deployment policy verifies registration evidence."""
    def __init__(self,detector,*,deployment_id,qualification=None,
                 qualification_verifier=None,min_confidence,min_valid_fraction):
        self.detector=detector;self.deployment_id=deployment_id;self.qualification=qualification
        self.qualification_verifier=qualification_verifier
        self.thresholds={'min_confidence':min_confidence,'min_valid_fraction':min_valid_fraction}
    def inspect(self,observation):
        return ground(observation,self.detector,**self.thresholds)
    def propose(self,observation,contract):
        q=self.qualification
        if (not isinstance(q,dict) or q.get('physical_registration_verified') is not True or
                q.get('source')!='real_calibration' or q.get('deployment_id')!=self.deployment_id or
                not q.get('numeric_checks_pass') or q.get('missing_checks')):
            raise VisualTaskError('visual reference generation is gated on independent real RGB-D qualification')
        if not callable(self.qualification_verifier):
            raise VisualTaskError('trusted independent qualification verifier is not configured')
        try:
            independently_verified=self.qualification_verifier(
                copy.deepcopy(q),deployment_id=self.deployment_id)
        except Exception as exc:
            raise VisualTaskError('trusted independent qualification verification failed') from exc
        if independently_verified is not True:
            raise VisualTaskError('trusted independent qualification verification failed')
        measurements=q.get('measurements',[])
        for name in observation['vehicles']:
            if {m['kind'] for m in measurements if m.get('vehicle')==name and m.get('pass') is True}!={'plane','edge','motion'}:
                raise VisualTaskError('qualification does not cover every vehicle')
        return reference_candidates(observation,self.inspect(observation),contract)
