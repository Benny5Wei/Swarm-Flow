"""Native RGB dimensions shared by planning, rendering, encoding and review."""
DEFAULT_CAPTURE_RESOLUTION = '1280×720'
RESOLUTION_SIZES = {
    '640×360': (640, 360),
    '1280×720': (1280, 720),
    '1920×1080': (1920, 1080),
    '2560×1440': (2560, 1440),
    '3840×2160': (3840, 2160),
}


def normalize_resolutions(capture):
    if not isinstance(capture, dict):
        raise ValueError('capture 必须为对象')
    overview = capture.get('third_person_native_resolution', DEFAULT_CAPTURE_RESOLUTION)
    # Historical requests specified only 1080p/4K overview, with implicit 1080p FPV.
    # New requests always write both dimensions; an empty request defaults to 720p.
    legacy_fpv = ('third_person_native_resolution' in capture
                  and isinstance(overview, str) and overview in ('1920×1080', '3840×2160'))
    fpv = capture.get('fpv_native_resolution', '1920×1080' if legacy_fpv else overview)
    result = {'fpv_native_resolution': fpv, 'third_person_native_resolution': overview}
    for key, value in result.items():
        if not isinstance(value, str) or value not in RESOLUTION_SIZES:
            raise ValueError(f'{key} 仅支持 360p、720p、1080p、1440p 或 4K 的原生分辨率')
    return result


def capture_dimensions(request, channel):
    capture = normalize_resolutions(request.get('capture', {}))
    key = 'third_person_native_resolution' if channel == 'overview' else 'fpv_native_resolution'
    return RESOLUTION_SIZES[capture[key]]
