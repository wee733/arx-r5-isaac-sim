# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Entry points that AutoData's official ``scripts/generate_dataset.py`` loads.

    --external_callback door_stack.autodata_plugin.register:register
    --recorder_cfg      door_stack.autodata_plugin.register:recorder_cfg

``register`` runs after the simulation app starts. It receives the environment
arguments through ``sys.argv`` (``--task``, ``--device``, ``--num_envs``,
``--enable_cameras`` from AutoData, plus ``--assets``/``--physics`` from us), builds
the door environment in ``ik_abs`` mode and registers it under ``--task``. It also
registers the ARX cuRobo planner profile, which the official script builds after
this callback returns.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import sys

_REGISTERED: dict = {}


def parse_environment_args(argv: list[str]) -> argparse.Namespace:
    """Parse the callback's own argv; unknown options are an error, never ignored."""
    parser = argparse.ArgumentParser(
        prog="door_stack.autodata_plugin.register", allow_abbrev=False
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--enable_cameras", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--assets", type=Path, required=True, help="relative-path workcell asset manifest"
    )
    parser.add_argument("--embodiment", choices=("fixed", "b2arx"), default="fixed")
    parser.add_argument("--shared-venue", action="store_true")
    parser.add_argument("--physics", choices=("source_cpu", "lab_default"), default="source_cpu")
    args = parser.parse_args(argv)
    if args.shared_venue and (args.embodiment != "b2arx" or args.num_envs != 24):
        parser.error("--shared-venue requires the registered 24-env b2arx grid")
    if args.embodiment == "b2arx" and args.physics != "source_cpu":
        parser.error("the floating embodiment requires source_cpu")
    if not args.assets.is_file():
        parser.error(f"asset manifest not found: {args.assets}")
    if args.physics == "source_cpu" and args.device != "cpu":
        parser.error("source_cpu physics needs --device cpu on generate_dataset.py")
    if not args.enable_cameras:
        parser.error("the ARX recorders capture the wrist camera; pass --enable_cameras")
    return args


def register() -> list[str]:
    """Register the door env and the ARX planner profile; return unconsumed argv."""
    from door_stack.sim.workcell_manifest import load_asset_manifest
    from autodata_interfaces.motion_planners.curobo.curobo_planner_cfg import PLANNER_PROFILES

    args = parse_environment_args(sys.argv[1:])
    manifest = load_asset_manifest(args.assets)
    if manifest["embodiment"] != args.embodiment:
        raise ValueError(f"{args.assets} does not describe the requested {args.embodiment} workcell")
    if args.embodiment == "b2arx":
        from door_stack.sim.b2arx import build
        from door_stack.sim.floating_recorders import passed
        from isaaclab.managers import TerminationTermCfg
        from door_stack.sim.scenes.venue_3dgs import grid_layout
        from door_stack.sim.b2_planner import planner_profile, PROFILE_NAME

        profile = partial(planner_profile, manifest["bindings"], shared_venue=args.shared_venue)
        env_id, cfg, _ = build(
            manifest,
            num_envs=args.num_envs,
            action="ik_abs",
            name=args.task,
            layout=grid_layout() if args.shared_venue else None,
        )
        cfg.terminations.success = TerminationTermCfg(func=passed)
        if args.shared_venue:
            _REGISTERED["rig"] = (cfg.scene.wrist_camera, cfg.scene.ego_camera)
            cfg.scene.wrist_camera = cfg.scene.ego_camera = cfg.scene.overview_camera = None
            cfg.observations.camera_obs = None
    else:
        from door_stack.sim.env_door import build
        from door_stack.sim.arx_planner import planner_profile, PROFILE_NAME

        profile = partial(planner_profile, manifest["bindings"])

        env_id, cfg, _ = build(
            manifest,
            args.num_envs,
            action="ik_abs",
            physics=args.physics,
            name=args.task,
            ego_camera={},
        )
    if PROFILE_NAME in PLANNER_PROFILES:
        existing = PLANNER_PROFILES[PROFILE_NAME]
        if (not isinstance(existing, partial) or existing.func is not profile.func
                or existing.args != profile.args or existing.keywords != profile.keywords):
            raise ValueError(f"cuRobo planner profile {PROFILE_NAME!r} is already registered")
    else:
        PLANNER_PROFILES[PROFILE_NAME] = profile
    _REGISTERED.update(
        embodiment=args.embodiment,
        shared_venue=args.shared_venue,
        env_id=env_id,
        cfg=cfg,
        assets=args.assets.resolve(),
        physics=args.physics,
    )
    return []


def recorder_cfg():
    """ARX wrist-camera and physical-acceptance recorders merged with the env's own."""
    from door_stack.sim.recorders import merge_arena_recorders

    if "cfg" not in _REGISTERED:
        raise RuntimeError(
            "recorder_cfg needs --external_callback door_stack.autodata_plugin.register:register"
        )
    if _REGISTERED["embodiment"] == "b2arx":
        from door_stack.sim.floating_recorders import FloatingRecordersCfg

        cfg = FloatingRecordersCfg()
        if _REGISTERED["shared_venue"]:
            from door_stack.sim.camera_bank import camera_bank_recorder_cfg

            wrist, ego = _REGISTERED["rig"]
            cfg.camera_bank = camera_bank_recorder_cfg(wrist_cfg=wrist, ego_cfg=ego, pairs=4)
        return cfg
    return merge_arena_recorders(_REGISTERED["cfg"].recorders)
