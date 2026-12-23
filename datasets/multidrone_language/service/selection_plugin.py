"""Refuse stale picker binaries instead of silently running old preflight rules."""
import hashlib
import json
from pathlib import Path


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def backend_source_hashes():
    """Detect source updates that the running Python process has not loaded."""
    from atomic_pilot import TABLE
    root = Path(__file__).resolve().parent
    hashes = {name: file_hash(root/name) for name in (
        'server.py', 'site_collection.py','site_campaigns.py','site_landmark.py','site_landmark_audit.py','site_landmark_live.py','site_view_depth.py','landmark_framing.py','motion_guard.py','console_portal.py','atomic_pilot.py', '../tools/auto_collect.py', 'planner.py', 'selection_plugin.py', 'manual_selection.py',
        'scene_catalog.py', 'selection_contract.py', 'selection_preview.py', 'runtime.py', 'capture_streaming.py', 'ambient_population.py', 'map_landmark_instruction.py',
        'english_landmark_instruction.py', 'approach_course.py', 'formation_motion.py',
        'swarm_navigation.py', 'full_navigation.py', 'full_trajectory.py', 'route_visibility.py', 'landmark_altitude.py',
        'automatic_altitude.py', 'airborne_start.py','landing.py','site_motion.py','site_m06_clearance.py','episode_release.py', 'initial_visibility.py', 'initial_visibility_ue.py')}
    return {**hashes,'site_atomic_template_table':file_hash(TABLE)}


def source_hashes(plugin):
    plugin = Path(plugin)
    paths = list((plugin / 'Source').rglob('*')) + list(plugin.glob('*.uplugin'))
    return {str(p.relative_to(plugin)): file_hash(p) for p in sorted(paths) if p.is_file()}


def verify_plugin(plugin):
    plugin = Path(plugin)
    try:
        manifest = json.loads((plugin / 'build/build-manifest.json').read_text())
        binary = plugin / 'Binaries/Linux/libUnrealEditor-ManualSceneSelection.so'
        if (manifest.get('schema') != 'manual-selection-build-v1'
                or manifest.get('sources') != source_hashes(plugin)
                or manifest.get('binary_sha256') != file_hash(binary)):
            raise ValueError('选点源码与已编译插件不一致')
    except (OSError, ValueError) as exc:
        raise ValueError('UE 选点插件缺失或已过期；请运行 build_manual_scene_selection.sh 并重新进入选点环境') from exc
    return manifest
