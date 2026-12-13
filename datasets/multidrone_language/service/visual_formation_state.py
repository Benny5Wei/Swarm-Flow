"""Read-only self-state check for an explicitly declared F contract.

This is a SINGLE paused snapshot of relative slots, not a formation controller,
flight-readiness check, independent calibration or whole-maneuver acceptance.
It never infers the desired contract from spawn coordinates or feeds self-state,
scene IDs, camera poses or target truth to the language/vision model.
"""
import math
from visual_instruction import canonical_hash, normalize_request
from visual_instruction_inputs import MAX_SKEW_NS


def unchecked_formation(request, reason='尚无与该 RGB 快照绑定的自机状态证据'):
    form=request['formation_contract']
    status='not_applicable' if request['instruction_class']=='A' else 'missing_contract' if form is None else 'unverified'
    return {'schema':'visual-formation-snapshot-v1','status':status,
            'contract_sha256':canonical_hash(form) if form else None,
            'contract_origin':'explicit_request_not_inferred_from_spawn' if form else None,
            'scope':'single_rgb_observation_only','snapshot_matches':None,
            'entire_maneuver_verified':False,'flight_readiness_verified':False,
            'independently_calibrated':False,'execution_authorized':False,
            'issues':[] if status=='not_applicable' else [reason]}


def assess_snapshot(raw_request, settings, samples, frames, binding):
    request=normalize_request(raw_request)
    result=unchecked_formation(request)
    form=request['formation_contract']
    if form is None:return result
    try:
        fleet=request['fleet']
        if set(samples)!=set(fleet) or set(frames)!=set(fleet) or set(settings['Vehicles'])!=set(fleet):
            raise ValueError('状态/相机/配置的完整具名机群不一致')
        positions={}; stamps=[]
        def finite(values):
            if any(type(x) not in (int,float) or not math.isfinite(x) for x in values):raise ValueError('自机位置或坐标原点无效')
            return list(values)
        for name in fleet:
            # Same local-NED + configured per-vehicle home convention as runtime.Collector.
            # Homes only transform MEASURED state, never define the desired F contract.
            home=finite([settings['Vehicles'][name][k] for k in ('X','Y','Z')])
            local=finite(samples[name]['position_local_ned_m'])
            if len(local)!=3:raise ValueError('自机位置必须为三维')
            ts=samples[name]['timestamp_ns']; rgb=frames[name]['simulation_timestamp_ns']
            if type(ts) is not int or type(rgb) is not int or ts<=0 or rgb<=0:raise ValueError('自机/RGB 时间戳无效')
            stamps.extend([ts,rgb]);positions[name]=[home[k]+local[k] for k in range(3)]
        if max(stamps)-min(stamps)>MAX_SKEW_NS:raise ValueError('自机状态与 RGB 不在同一个受限时间窗')
        center=[sum(p[k] for p in positions.values())/len(fleet) for k in range(3)]
        cosine,sine=math.cos(form['mission_yaw_rad']),math.sin(form['mission_yaw_rad'])
        offsets={}
        for name,p in positions.items():
            dx,dy,dz=[p[k]-center[k] for k in range(3)]
            offsets[name]=[cosine*dx+sine*dy,-sine*dx+cosine*dy,dz]
        errors={name:math.dist(offsets[name],form['offsets_m'][name]) for name in fleet}
        matches=all(error<=form['max_error_m'] for error in errors.values())
        result.update(status='snapshot_match' if matches else 'snapshot_mismatch',snapshot_matches=matches,
            issues=[] if matches else ['当前自机相对槽位不符合所声明 F 合同；不得当作当前编队已成立'],
            binding={**binding,'airsim_settings_sha256':canonical_hash(settings),
                     'rgb_frames_sha256':canonical_hash(frames),'self_state_sha256':canonical_hash(samples)},
            simulation_timestamp_range_ns=[min(stamps),max(stamps)],ingress_max_skew_ns=MAX_SKEW_NS,
            measured_offsets_in_declared_frame_m=offsets,slot_error_m_by_vehicle=errors,
            role_mapping='exact_vehicle_names_no_permutation',reference_yaw_origin='explicit_contract',
            coordinate_convention='collector_local_ned_plus_vehicle_home',
            native_sync_certified=False)
    except (ValueError,KeyError,TypeError,OverflowError) as exc:
        result['issues']=[str(exc)]
    return result


def capture_formation_snapshot(client, request, settings, frames, binding):
    if request['formation_contract'] is None:return unchecked_formation(request,'未显式声明当前 F 合同'),{}
    samples={}
    try:
        for name in request['fleet']:
            state=client.getMultirotorState(vehicle_name=name)
            p=state.kinematics_estimated.position
            samples[name]={'timestamp_ns':state.timestamp,'position_local_ned_m':[p.x_val,p.y_val,p.z_val]}
        # Do not persist NaN/Infinity as trusted evidence; assess_snapshot rejects them.
        result=assess_snapshot(request,settings,samples,frames,binding)
        if result['status']=='unverified':return result,{}
        return result,samples
    except Exception as exc:
        return unchecked_formation(request,'读取自机状态失败：'+type(exc).__name__+': '+str(exc)),{}
