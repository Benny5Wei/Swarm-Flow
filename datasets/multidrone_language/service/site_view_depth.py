"""Paused, teacher-only UE DepthPlanar evidence. Never commands or advances simulation."""
import math
from pathlib import Path

import numpy as np

from landmark_framing import quaternion, rotate, xyz
from selection_plugin import file_hash

POLICY_ID = 'site-onboard-mesh-render-depth-v2'
DEPTH_TOL_M = .05  # Same surface tolerance as the selected-instance mesh probe.


def verify(ok, why):
    if not ok:
        raise ValueError('Type 02 机载渲染深度证据无效：'+why)


def forward_depth(cam, point):
    return rotate(cam['quaternion'], [v-s for v,s in zip(point,cam['position'])], inverse=True)[0]


def resolve_pixel(frame, cam, pixel, point, exact_target, other):
    """Depth alone never identifies an instance. Require a uniform 3x3 patch;
    mixed edges, background, coplanar rivals and absent depth stay unresolved."""
    if frame is None:
        return 'unknown'
    x,y = (int(v) for v in pixel)  # normalised viewport coordinates refer to pixel edges
    patch = frame[max(0,y-1):y+2,max(0,x-1):x+2]
    if patch.shape != (3,3) or not np.isfinite(patch).all() or not (patch>0).all():
        return 'unknown'
    target_z = forward_depth(cam, point)
    other_z = None
    if other['start_penetrating']:
        return 'unknown'
    if other['blocking_hit']:
        other_z = forward_depth(cam, other['impact_world_ned_m'])
        if abs(other_z-target_z)<=2*DEPTH_TOL_M:
            return 'unknown'  # Depth cannot disambiguate coincident layers.
    lo,hi = float(patch.min()),float(patch.max())
    if exact_target and max(abs(lo-target_z),abs(hi-target_z))<=DEPTH_TOL_M:
        return 'visible'
    if (other_z is not None and 0 < other_z < target_z-2*DEPTH_TOL_M and
            max(abs(lo-other_z),abs(hi-other_z))<=DEPTH_TOL_M):
        return 'blocked'
    return 'unknown'


def validate_meta(name, meta, cam, stamp):
    from re import fullmatch
    pos=meta['position']; q=meta['quaternion']
    verify(fullmatch(r'Drone[1-9][0-9]*',name) and meta['file']==name+'-type2-depth.npy' and
           meta['vehicle']==name and meta['camera']=='0' and meta['kind']=='DepthPlanar_m' and
           meta['width']==cam['width'] and meta['height']==cam['height'] and
           type(meta['stamp_ns']) is int and 0<meta['stamp_ns']==cam['image_stamp_ns']==stamp and
           len(pos)==3 and math.dist(pos,cam['position'])<=.001 and len(q)==4 and
           abs(math.hypot(*q)-1)<1e-4 and min(math.dist(q,cam['quaternion']),
           math.dist(q,[-v for v in cam['quaternion']]))<=1e-4,'错误的机体、相机、尺寸、时刻或位姿')


def capture(client, name, origin, cam, stamp, directory):
    import cosysairsim as api
    verify(client.simIsPause() is True,'场景未暂停')
    replies=client.simGetImages([api.ImageRequest('0',api.ImageType.DepthPlanar,True,False)],vehicle_name=name)
    verify(len(replies)==1 and client.simIsPause() is True,'响应不全或场景已恢复')
    im=replies[0]
    verify(im.camera_name=='0' and not im.message and im.image_type==api.ImageType.DepthPlanar and
           im.pixels_as_float is True and im.compress is False,'不是请求的机载原始平面深度')
    meta=dict(kind='DepthPlanar_m',camera='0',vehicle=name,file=name+'-type2-depth.npy',
              stamp_ns=im.time_stamp,width=im.width,height=im.height,
              position=[a+b for a,b in zip(origin,xyz(im.camera_position))],quaternion=quaternion(im.camera_orientation))
    validate_meta(name,meta,cam,stamp)
    arr=np.asarray(im.image_data_float,dtype=np.float32)
    verify(arr.shape==(im.width*im.height,),'深度帧截断')
    arr=arr.reshape(im.height,im.width)
    path=Path(directory)/meta['file']
    with path.open('xb') as fp:
        np.save(fp,arr,allow_pickle=False)
    meta['sha256']=file_hash(path)
    return meta,arr


def load(name, meta, cam, stamp, directory):
    validate_meta(name,meta,cam,stamp)
    path=Path(directory)/meta['file']
    verify(path.is_file() and file_hash(path)==meta['sha256'],'深度文件缺失或哈希不匹配')
    arr=np.load(path,allow_pickle=False,mmap_mode='r')
    verify(arr.shape==(cam['height'],cam['width']) and arr.dtype==np.float32,'归档尺寸或数据格式错误')
    return arr
