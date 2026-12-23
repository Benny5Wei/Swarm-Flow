"""Inspect the loaded scene through the same four cameras as collection."""
import math
import time

import cosysairsim as airsim
from PIL import ImageStat

from capture_rendering import configure_capture_rendering
from ground_calibration import assess_ground
from image_capture import ImageCapture
from runtime import CameraRig, managed_client, preserve_authored_lighting, raw_scene_image
from scene_catalog import SCENES

# External camera in world NED metres, followed by pitch and yaw in degrees.
VIEWS = {'citysample': (-105,28,-13,-14,9), 'soulcity': (42,-2,-15,-13,-32),
         'forest': (-15,-8,-14,-9,12), 'coast': (-19,-32,-24,-10,29),
         'canyon': (-14,6,-13,-6,-6)}


def capture_preview(manager, req, directory, cancel=None):
    key = req['scene_id']
    origins = {row['vehicle_name']: [row[k] for k in 'xyz'] for row in req['spawn_positions_ned_m']}
    names = sorted(origins)
    with managed_client(timeout=60, factory=manager.client_factory) as client:
        if sorted(client.listVehicles()) != names or not client.simIsPause():
            raise RuntimeError('预览要求机群一致且 UE 已暂停')
        # This bridge also confirms the full world package path, guarding against
        # UE silently falling back to the Blocks startup level.
        rendering = configure_capture_rendering(client,directory,SCENES[key]['map'],len(names)+1)
        # Soul City's baked directional light cannot be rotated at runtime.
        lighting = preserve_authored_lighting(client, req)
        # Match the collector's flare setting so bright neon doesn't obscure the view.
        if key == 'soulcity' and not client.simRunConsoleCommand('r.LensFlareQuality 0'):
            raise RuntimeError('无法关闭 Soul City 预览的镜头眩光')
        client.simContinueForTime(2.)  # settle on the ground with motors off
        ground = assess_ground({n:client.getMultirotorState(vehicle_name=n) for n in names},origins)
        if not ground['pass'] or not client.simIsPause():
            raise RuntimeError('预览接地检查失败 '+str(ground['errors']))
        capture = ImageCapture(client,names,mode='batch')
        rig = CameraRig(client,origins)
        x,y,z,pitch,yaw = SCENES[key].get('preview_view') or VIEWS[key]
        pose = airsim.Pose(airsim.Vector3r(x-rig.offset[0], y-rig.offset[1], z-rig.offset[2]),
                           airsim.euler_to_quaternion(0,math.radians(pitch),math.radians(yaw)))
        client.simSetCameraPose('overview',pose,vehicle_name=names[0])
        # Warm temporal rendering history without advancing the paused world.
        for _ in range(12):
            if cancel is not None and cancel.is_set():
                raise RuntimeError('已取消场景预览')
            _, channels, frames, *_ = next(capture.groups())
            time.sleep(.06)
        images, stats = {}, {}
        for (channel,_),frame in zip(channels,frames):
            _,image = raw_scene_image(frame,(1280,720))
            stats[channel] = ImageStat.Stat(image.convert('L')).stddev[0]
            if stats[channel] <= 5:
                raise RuntimeError(f'{channel} 预览画面对比度过低')
            images[channel] = image
    return images, dict(world_verified=rendering['pass'],lighting=lighting,ground=ground,rgb_luma_stddev=stats)
