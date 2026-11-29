"""Accepted contact behavior for simulated door episodes."""
EDGE_REGRASP = 'edge_regrasp'
KNOB_HOLD_OPEN = 'knob_hold_open'


def normalize_behavior_family(value: str) -> str:
    family = value
    if family not in (EDGE_REGRASP, KNOB_HOLD_OPEN):
        raise ValueError(f'unsupported door behavior family: {family!r}')
    return family
