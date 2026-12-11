"""Frozen domain-randomization ranges and trial files for the door teacher."""
import json
from pathlib import Path

import numpy as np

PHYSICS_RANGES = {
    "handle_stiffness_scale": (0.5, 1.8),
    "handle_damping_scale": (0.5, 2.0),
    "hinge_damping_scale": (0.4, 2.5),
    "hinge_stiffness_abs": (0.0, 0.25),
    "panel_mass_scale": (0.7, 1.4),
    "friction_scale": (0.6, 1.4),
}
NOMINAL = (1.0, 1.0, 1.0, 0.0, 1.0, 1.0)
HANDLE_K, HANDLE_D, HINGE_D, PANEL_MASS = 0.60, 0.04, 0.10, 3.0
STATION_LIMIT = (0.030, 0.030, 5.0)
JOINT_JITTER = 0.015
FRICTION_BUCKETS = tuple(np.r_[np.linspace(0.6, 1.0, 9), np.linspace(1.0, 1.4, 8)[1:]])
PANEL_LOOKS = ("white_laminate", "warm_wood", "matte_gray", "brushed_metal")
KNOB_FINISHES = ("polished_chrome", "satin_steel", "brass", "dark_matte")
LIGHT_RANGES = {
    "light_intensity_scale": (0.65, 1.45),
    "light_elevation_deg": (25.0, 75.0),
    "light_azimuth_deg": (-180.0, 180.0),
}
LIGHT_COLOR_RANGE = (0.80, 1.0)
UNSEEN_SEED = 20261211
UNSEEN_PATH = Path(__file__).with_name("dr_unseen.json")
BLIND_SEED = 20261299
BLIND_PATH = Path(__file__).with_name("dr_blind.json")


def bounded(value, lo, hi, name):
    if type(value) not in (float, int) or not lo <= value <= hi:
        raise ValueError(f"{name} must be finite and in [{lo}, {hi}]: {value!r}")
    return value


def load_trials(path, *, randomize):
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or len(rows) != 10:
        raise ValueError(f"{path}: expected 10 frozen trials")
    seeds = set()
    for row in rows:
        seed = row["seed"]
        if type(seed) is not int or not 0 <= seed < 2**32 or seed in seeds:
            raise ValueError(f"Invalid or duplicate seed: {seed!r}")
        seeds.add(seed)
        station = row["station"]
        if not isinstance(station, list) or len(station) != 3:
            raise ValueError(f"Expected station [x, y, yaw_deg]: {station!r}")
        for value, limit in zip(station, STATION_LIMIT, strict=True):
            bounded(value, -limit, limit, "station")
        if randomize:
            for key, (lo, hi) in (PHYSICS_RANGES | LIGHT_RANGES).items():
                bounded(row[key], lo, hi, key)
            if row["friction_scale"] not in FRICTION_BUCKETS:
                raise ValueError("Frozen friction scale must be an exact bucket")
            if row["panel_look"] not in PANEL_LOOKS or row["knob_finish"] not in KNOB_FINISHES:
                raise ValueError("Unknown appearance variant")
            color = row["light_color_rgb"]
            if not isinstance(color, list) or len(color) != 3:
                raise ValueError("Expected light_color_rgb with three channels")
            for channel in color:
                bounded(channel, *LIGHT_COLOR_RANGE, "light_color_rgb")
    return rows


def generate_trials(seed=UNSEEN_SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(10):
        row = dict(seed=seed + index, station=rng.uniform(-np.array(STATION_LIMIT), STATION_LIMIT).tolist())
        row.update({key: float(rng.uniform(*bounds)) for key, bounds in PHYSICS_RANGES.items()})
        row["friction_scale"] = float(rng.choice(FRICTION_BUCKETS))
        row.update(panel_look=str(rng.choice(PANEL_LOOKS)), knob_finish=str(rng.choice(KNOB_FINISHES)))
        row.update({key: float(rng.uniform(*bounds)) for key, bounds in LIGHT_RANGES.items()})
        row["light_color_rgb"] = rng.uniform(*LIGHT_COLOR_RANGE, size=3).tolist()
        rows.append(row)
    return rows


def physics_for_trial(row, *, randomize):
    return tuple(row[key] for key in PHYSICS_RANGES) if randomize else NOMINAL


def training_paths(root, experiment):
    layout = "nominal" if experiment == "m1" else "stratified"
    paths = sorted((root / layout).glob("seed-*.h5"))
    if len(paths) != 5:
        raise ValueError(f"expected five {layout} source episodes")
    if experiment == "m2":
        directory = root / "skillgen"
        result = json.loads((directory / "results.json").read_text())
        successes = [directory / row["file"] for row in result["episodes"] if row["status"] == "success"]
        if len(successes) != 100 or len(set(successes)) != 100:
            raise ValueError("M2 needs 100 distinct successful physical replays")
        paths.extend(successes)
    return paths


def reset_dr_batch(cell, looks, finishes, light_intensity, light_color, light_elevation, light_azimuth,
                   seed, stations, physics):
    cell.variants(looks, finishes)
    cell.lighting(light_intensity, light_color, light_elevation, light_azimuth)
    cell.reset(seed, np.asarray(stations))
    cell.reset_physics(physics)


if __name__ == "__main__":
    print(json.dumps(generate_trials(), indent=2, allow_nan=False))
