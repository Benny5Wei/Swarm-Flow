"""Native-camera capture transport. Batch requires the matching isolated plugin.

No proxies, no concurrent UE requests, no fallback after a failed capture.
The default serial mode remains usable with the unmodified production plugin.
"""
import time
import cosysairsim as airsim


class ImageCapture:
    def __init__(self, client, names, *, mode='serial'):
        if mode not in ('serial','batch'):
            raise ValueError('unknown image capture mode')
        if not 1 <= len(names) <= 10 or len(set(names)) != len(names) or 'Drone1' not in names:
            raise ValueError('capture requires 1..10 unique vehicles including Drone1')
        self.client, self.mode = client, mode
        self.channels = [(vehicle,name,camera) for vehicle in names
                         for name,camera in ([(vehicle,'0')]+([('overview','overview')] if vehicle=='Drone1' else []))]
        self.capabilities = None
        if mode == 'batch':
            capabilities = client.client.call('simGetCollectionCaptureCapabilities')
            if (not isinstance(capabilities,dict) or capabilities.get('protocol') != 1
                    or capabilities.get('paused_only') != 1
                    or type(capabilities.get('maximum_cameras')) is not int
                    or capabilities['maximum_cameras'] < len(self.channels)):
                raise RuntimeError('UE 批量取图协议不兼容；拒绝解锁启动采集')
            self.capabilities = dict(capabilities)

    def groups(self):
        if self.mode == 'batch':
            requests = [airsim.ImageRequest(camera,airsim.ImageType.Scene,False,False) for _,_,camera in self.channels]
            before = time.monotonic()
            raw = self.client.client.call('simGetCollectionImages',requests,[v for v,_,_ in self.channels])
            captured_at = time.monotonic()
            if not isinstance(raw,list) or len(raw) != len(self.channels):
                raise RuntimeError('批量相机返回数量不符，拒绝缺帧采集')
            responses = [airsim.ImageResponse.from_msgpack(r) for r in raw]
            for (_,name,camera),response in zip(self.channels,responses):
                if (response.camera_name != camera or response.message
                        or response.pixels_as_float or response.compress
                        or response.image_type != airsim.ImageType.Scene):
                    raise RuntimeError(f'{name} 批量相机元数据异常，拒绝错配帧')
            yield 'batch_all_vehicles',[(n,c) for _,n,c in self.channels],responses,captured_at,captured_at-before
        else:
            # Keep the deployed safe serial order; never parallelize image RPCs.
            for vehicle in dict.fromkeys(v for v,_,_ in self.channels):
                channels = [(n,c) for v,n,c in self.channels if v==vehicle]
                before = time.monotonic()
                responses = self.client.simGetImages([airsim.ImageRequest(c,airsim.ImageType.Scene,False,False)
                                                     for _,c in channels],vehicle_name=vehicle)
                captured_at = time.monotonic()
                if len(responses) != len(channels):
                    raise RuntimeError(f'{vehicle} 相机返回数量不符，拒绝缺帧采集')
                yield vehicle,channels,responses,captured_at,captured_at-before
