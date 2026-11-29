"""Privileged online intervention criteria in measured mount coordinates.

Observation columns are XYZ tool minus grasp target (m), sensed opening (m),
minimum knob contact force (N), hinge and handle (rad), latch (m), and wire grip (m).
"""
import numpy as np

from .outcome import STRICT_THRESHOLDS

OPEN_M = np.float32(.028)
HOLD_MARGIN_S = .30
HANDLE_MARGIN_DEG = 44.25
LATCH_MARGIN_M = .01565


def unlock_margin(door):
    """The handle hard stop is 45 degrees and the latch stroke is 16 mm."""
    return (door[..., 1] >= np.deg2rad(HANDLE_MARGIN_DEG)) & (door[..., 2] >= LATCH_MARGIN_M)


def trigger(trace, hz, *, open_stall_s=.5):
    """Return the reason for intervention at the last measured policy step."""
    sample = trace[-1]
    norm = np.linalg.norm(sample[:3])
    closed = sample[8] == 0
    load = sample[4] >= STRICT_THRESHOLDS["finger_force_n"]
    if load and closed:
        # Once the panel has cleared the strike, a handle may relax naturally.
        if sample[5] >= np.deg2rad(STRICT_THRESHOLDS["knob_gap_angle_deg"]):
            return None
        if unlock_margin(sample[5:8]):
            return None
        recent = np.asarray(trace[-max(2, round(.4 * hz)):])
        loaded = (recent[:, 4] >= STRICT_THRESHOLDS["finger_force_n"]) & (recent[:, 8] == 0)
        tail = np.flatnonzero(~loaded)
        recent = recent[tail[-1] + 1:] if len(tail) else recent
        if recent[:, 6].max() - sample[6] >= np.deg2rad(.8):
            return "handle_rebound"
        if sample[5] > np.deg2rad(.2):
            return "pull_before_secure_unlock"
        if len(recent) >= round(.4 * hz) and sample[6] - recent[0, 6] < np.deg2rad(1):
            return "stalled_loaded_twist"
        return None
    if not load and closed and norm >= .012:
        return "premature_close"
    window = round(.5 * hz)
    if not load and closed and len(trace) >= window and all(s[8] == 0 and s[4] < 3 for s in trace[-window:]):
        return "missed_grip"
    if .012 <= norm <= .12 and not load and len(trace) >= window:
        long_window = round(open_stall_s * hz)
        if (len(trace) >= long_window and np.linalg.norm(trace[-window][:3]) - norm <= .0015
                and np.linalg.norm(trace[-long_window][:3]) - norm <= .0015):
            return "stalled_alignment"
    return None


LOADED_REASONS = ("handle_rebound", "pull_before_secure_unlock", "stalled_loaded_twist")


def training_door_offset(xyz, station, training_bounds):
    """Validate a physical reset perturbation without entering another split's workspace."""
    delta = np.asarray(xyz, dtype=float)
    if delta.shape != (3,) or not np.isfinite(delta).all() or np.linalg.norm(delta) > .045:
        raise ValueError("door reset offset must be a finite XYZ vector of at most 45 mm")
    relative = np.asarray(station[:2]) - delta[:2]
    bounds = np.asarray(training_bounds)[:2]
    if np.any(relative < bounds[:, 0]) or np.any(relative > bounds[:, 1]):
        raise ValueError("door perturbation moves relative station geometry outside training")
    return delta


def open_stall_seconds(value):
    """Validate the training trial's JSON/HDF5 timing at its external boundary."""
    if not isinstance(value, (float, int, np.floating, np.integer)) or value not in (.5, 1.5):
        raise ValueError("open_stall_s must be either 0.5 or 1.5 seconds")
    return float(value)


def recorded_open_stall(group):
    return open_stall_seconds(group.attrs.get("open_stall_s", .5))


def recorded_door_offset(group):
    """A source without a physical perturbation uses the nominal reset (verified from sensors by 05)."""
    return group.attrs.get("door_offset_station_xyz_m", np.zeros(3))
