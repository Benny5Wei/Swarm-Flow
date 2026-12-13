"""Capture configuration source, independent of F/A and who pressed start."""
PRESET = 'type1'
PICKER = 'type2'


def request_workflow(request):
    # The caller must still resolve and validate a supplied reference. A tag
    # by itself never authorizes the picker or chooses a different executor.
    return PICKER if 'selection_ref' in request else PRESET


def manifest_view(manifest):
    """Add historical classifications to an API view, never rewrite an episode."""
    if 'capture_workflow' in manifest:
        return manifest
    req = manifest['request']
    if req.get('selection_ref') or manifest.get('collection_type') == PICKER:
        kind = 'ue_picker'
    elif (manifest.get('provenance') or {}).get('kind') == 'batch':
        kind = 'auto_collect'
    elif (req.get('spawn_preset_id') or manifest.get('collection_type') == PRESET
          or (req.get('collection_context') or {}).get('profile_id') == 'continuous_airborne_20261111'):
        kind = 'preset'
    else:
        # Some old UI/smoke recordings have no evidence of either workflow.
        kind = None
    return {**manifest, 'collection_type': None, 'task_id':None, 'capture_workflow':kind}
