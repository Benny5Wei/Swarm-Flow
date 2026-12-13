"""Read-only RGB snapshots from the service-owned, already paused simulator.

No reset, pause/resume, camera moves, actor truth, depth, overview or flight
commands exist in this adapter. Starting a scene remains a separate operation.
"""
import hashlib
import json
from pathlib import Path

from PIL import Image
from visual_instruction import InstructionError, canonical_hash, normalize_request
from visual_instruction_inputs import MAX_SKEW_NS
from visual_rgb import write_json, sha256
from visual_formation_state import capture_formation_snapshot


def capture_owned_rgb(manager, raw_request, destination, *, client_factory=None):
    request=normalize_request(raw_request)
    if request['source']!={'type':'live_scene_rgb'}:
        raise InstructionError('实时接口只接受 live_scene_rgb，不混用历史录像索引')
    state=manager.status()
    process=manager.process
    if (state.get('status')!='ready' or process is None or process.poll() is not None
            or state.get('pid')!=process.pid):
        raise InstructionError('仅支持当前服务实际持有且就绪的 UE；不接管外部仿真')
    if not manager.signature:
        raise InstructionError('服务没有持有场景配置签名')
    signature=manager.signature
    try:
        scene_id,settings=json.loads(signature)
        settings_path=Path(state['settings'])
        if settings_path.is_symlink() or not settings_path.resolve().is_relative_to((manager.root/'system/console/runtime').resolve()):
            raise InstructionError('场景设置不属于本服务运行目录')
        if state['scene_id']!=scene_id or json.loads(settings_path.read_text())!=settings:
            raise InstructionError('当前场景配置与服务持有的签名不一致')
    except (OSError,ValueError,KeyError) as exc:
        raise InstructionError('无法核实本服务场景设置: '+str(exc)) from exc
    if set(settings.get('Vehicles',{}))!=set(request['fleet']):
        raise InstructionError('请求机群与当前场景的完整机群不一致')
    default=settings['CameraDefaults']
    camera_settings=[s for s in default['CaptureSettings'] if s.get('ImageType')==0]
    if len(camera_settings)!=1:
        raise InstructionError('机载 RGB 相机配置不唯一')
    width,height=camera_settings[0]['Width'],camera_settings[0]['Height']
    if (width,height)!=(1920,1080):
        raise InstructionError('当前实时接口要求既有原生1080p机载相机')
    for name in request['fleet']:
        camera=settings['Vehicles'][name].get('Cameras',{}).get('0',{})
        if camera.get('External') or camera.get('ExternalLocal') or camera.get('CaptureSettings'):
            raise InstructionError('相机0必须是既有默认机载RGB配置，不能有外置或未审计覆写')
    from runtime import managed_client
    import cosysairsim as airsim
    with managed_client(timeout=30, factory=client_factory) as c:
        if c.simIsPause() is not True:
            raise InstructionError('当前仿真未暂停；只读接口不会替用户暂停/继续或读取异步飞行帧')
        if set(c.listVehicles())!=set(request['fleet']):
            raise InstructionError('RPC机群与持有的场景配置不一致')
        images,frames={},{}
        for name in request['fleet']:
            responses=c.simGetImages([airsim.ImageRequest('0',airsim.ImageType.Scene,False,False)],vehicle_name=name)
            if len(responses)!=1:raise InstructionError('实时RGB响应数量不符')
            r=responses[0]
            if (r.camera_name!='0' or r.message or r.compress or r.pixels_as_float
                    or r.image_type!=airsim.ImageType.Scene or (r.width,r.height)!=(width,height)
                    or type(r.time_stamp) is not int or r.time_stamp<=0):
                raise InstructionError('实时RGB响应类型、相机、尺寸或时间戳无效')
            data=bytes(r.image_data_uint8)
            if len(data)!=width*height*3:raise InstructionError('实时RGB字节长度异常')
            images[name]=Image.frombytes('RGB',(width,height),data)
            frames[name]={'camera_name':'0','simulation_timestamp_ns':r.time_stamp,
                          'width':width,'height':height,'rgb_sha256':hashlib.sha256(data).hexdigest(),
                          'camera_configuration_sha256':canonical_hash({'defaults':default,'onboard':settings['Vehicles'][name].get('Cameras',{}).get('0',{})})}
        formation,samples=capture_formation_snapshot(c,request,settings,frames,{'scene_pid':process.pid,'scene_id':scene_id})
        if (c.simIsPause() is not True or process.poll() is not None or manager.status().get('pid')!=process.pid
                or manager.signature!=signature or json.loads(settings_path.read_text())!=settings):
            raise InstructionError('读取期间场景暂停状态或进程归属发生变化')
    stamps=[f['simulation_timestamp_ns'] for f in frames.values()]
    if max(stamps)-min(stamps)>MAX_SKEW_NS:raise InstructionError('实时机载RGB时间差超过入口限制')
    out=Path(destination)
    out.mkdir(parents=True,exist_ok=False)
    for name,image in images.items():
        path=out/(name+'.input.png');image.save(path,format='PNG')
        frames[name]['png_sha256']=sha256(path)
    if 'binding' in formation:
        formation['binding']['rgb_frames_sha256']=canonical_hash(frames)
    evidence={'source_kind':'live_paused_owned_scene_onboard_rgb',
        'frames':frames,'scene_id':scene_id,'scene_pid':process.pid,
        'airsim_settings_sha256':canonical_hash(settings),'fleet_timestamp_spread_ns':max(stamps)-min(stamps),
        'ingress_max_skew_ns':MAX_SKEW_NS,'observation_modality':'RGB','source_read_only':True,
        'native_sync_certified':False,'geometry_available':False,'research_accepted':False,
        'ownership_scope':'live_service_process_handle_and_runtime_configuration',
        'deployment_independently_qualified':False}
    write_json(out/'airsim-settings.json',settings)
    write_json(out/'request.json',request)
    evidence['formation_verification']=formation
    write_json(out/'formation-self-state.json',samples)
    write_json(out/'formation-verification.json',formation)
    write_json(out/'input-evidence.json',evidence)
    return {'images':images,'evidence':evidence}
