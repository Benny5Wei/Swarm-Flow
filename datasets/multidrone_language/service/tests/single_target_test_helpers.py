def numeric_phases(plan):
    """Retained executable numerical legs must remain exactly equal, not just endpoints."""
    if not plan.get('terminal_contract'):
        return plan['phases']
    phases = [p for p in plan['phases'] if 'numeric_phase_index' in p]
    assert [p['numeric_phase_index'] for p in phases] == list(range(len(phases)))
    return [{k: p[k] for k in ('name','kind','targets','hold_s')} for p in phases]
