"""Timing shared by acquisition, replay and policy execution."""

from dataclasses import dataclass
from pathlib import Path
import math

import yaml


@dataclass(frozen=True)
class Control:
    policy_hz: int
    physics_hz: int
    substeps: int
    replan_steps: int
    horizon_steps: int
    hold_steps: int
    shape_position: bool
    speed_limit: float
    target_rate: float
    smoothing_time: float

    @classmethod
    def load(cls, path: Path, condition: str):
        cfg = yaml.safe_load(path.read_text())
        trial = cfg["conditions"][condition]
        hz, physics = trial["policy_hz"], cfg["physics_hz"]
        if physics != 120 or hz not in (15, 30) or cfg["arm_speed_limit_rad_s"] != 1.0:
            raise ValueError("invalid paired control or safety sampling frequency / speed limit")
        steps = []
        for key in ("replan_seconds", "horizon_seconds", "hold_seconds"):
            value = cfg[key] * hz
            if not math.isfinite(value) or value <= 0 or not math.isclose(value, round(value)):
                raise ValueError(f"{key} must be a positive whole number of policy steps")
            steps.append(round(value))
        rate, tau = cfg["target_rate_limit_rad_s"], cfg["target_smoothing_seconds"]
        if not (0 < rate <= cfg["arm_speed_limit_rad_s"] and math.isfinite(tau) and tau > 0):
            raise ValueError("invalid position shaping rate or smoothing time")
        return cls(
            hz,
            physics,
            physics // hz,
            *steps,
            trial["shape_position"],
            cfg["arm_speed_limit_rad_s"],
            rate,
            tau,
        )
