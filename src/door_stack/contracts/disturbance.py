"""Signed artificial grasp displacement along the arm mount's Z axis, in metres."""

from math import isfinite


def displacement_m(value):
    metres = float(value)
    if not isfinite(metres):
        raise ValueError("mount-Z displacement must be finite")
    return metres


def recovery_displacement_m(value):
    metres = displacement_m(value)
    if metres == 0:
        raise ValueError("artificial recovery requires a nonzero mount-Z displacement")
    return metres
