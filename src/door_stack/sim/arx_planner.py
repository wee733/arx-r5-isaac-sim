# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Build the fixed-arm kinematic model and configure linkwise cuRobo collision checks."""

from __future__ import annotations

from pathlib import Path
import tempfile

PROFILE_NAME = 'arx_r5a_door'
DESCRIPTION = Path(__file__).resolve().parents[3] / 'assets' / 'arx_r5a'
URDF = DESCRIPTION / 'urdf' / 'r5a_cumotion.urdf'
XRDF = DESCRIPTION / 'xrdf' / 'r5a.xrdf'
# cuRobo's URDF parser resolves joint8 as a mimic of joint7; it is not an
# independently lockable planning DOF. The simulator still drives both fingers.
GRIPPER_JOINTS = ('joint7',)
GRIPPER_OPEN_M = 0.044  # URDF upper limit of both mirrored fingers
# Prims that are not obstacles for the arm: shared ground, cameras, cuRobo debug.
# A custom list replaces cuRobo's defaults, including its robot-root exclusion.
# Self-collision is handled by the robot model, not by static world meshes.
WORLD_IGNORE = ['/R5a/', '/World/ground', '/curobo', 'WristCamera', 'OverviewCamera', 'EgoCamera']


def robot_config_file(output_dir: str | Path | None = None) -> Path:
    """Write a cuRobo robot YAML (``{'robot_cfg': ...}``) converted from the ARX XRDF."""
    import yaml
    from curobo.types.file_path import ContentPath
    from curobo.util.xrdf_utils import convert_xrdf_to_curobo

    for path in (URDF, XRDF):
        if not path.is_file():
            raise FileNotFoundError(f'ARX planning model missing from assets: {path}')
    content = ContentPath(robot_urdf_absolute_path=str(URDF),
                          robot_xrdf_absolute_path=str(XRDF),
                          robot_asset_absolute_path=str(DESCRIPTION))
    converted = convert_xrdf_to_curobo(content, yaml.safe_load(XRDF.read_text()))
    robot_cfg = converted.get('robot_cfg', converted)
    kinematics = robot_cfg['kinematics']
    kinematics['urdf_path'] = str(URDF)
    kinematics['asset_root_path'] = str(DESCRIPTION)
    # Fixed base is bolted to BaseSupport: its coarse spheres protrude 17 mm
    # through that mounting plane. It cannot move during this closed-door
    # transit, and the per-obstacle audit found no other base/world conflict.
    # Exempt the fixed base from world queries only. cuRobo compensates this
    # world buffer in self_collision_buffer, preserving base/arm self checks.
    # Moving links and the physical simulator's colliders are unchanged.
    kinematics['collision_sphere_buffer']['base_link'] = -1.1
    if kinematics.get('ee_link') != 'link6':
        raise ValueError(f"XRDF tool frame must be link6, got {kinematics.get('ee_link')!r}")
    output = Path(output_dir or tempfile.gettempdir()) / 'arx_r5a_curobo.yml'
    output.write_text(yaml.safe_dump({'robot_cfg': robot_cfg}, sort_keys=False))
    return output


def planner_profile(shared_collision_roots=()):
    """cuRobo planner settings for transit to the knob; the skill segment is replayed, not planned."""
    from autodata_interfaces.motion_planners.curobo.curobo_planner_cfg import CuroboPlannerCfg

    return CuroboPlannerCfg(
        robot_config_file=str(robot_config_file()),
        robot_name='arx_r5a',
        ee_link_name='link6',
        gripper_joint_names=list(GRIPPER_JOINTS),
        gripper_open_positions={name: GRIPPER_OPEN_M for name in GRIPPER_JOINTS},
        gripper_closed_positions={name: 0.0 for name in GRIPPER_JOINTS},
        hand_link_names=['link6', 'link7', 'link8'],
        grasp_gripper_open_val=GRIPPER_OPEN_M,
        linkwise_sync=True,
        base_body_path='{env}/R5a/base_link',
        shared_collision_roots=list(shared_collision_roots),
        world_ignore_substrings=list(WORLD_IGNORE),
        # SkillGen replays the recorded approach/grasp; the planner only bridges to it.
        approach_distance=0.0,
        retreat_distance=0.0,
        collision_activation_distance=0.01,
        max_planning_attempts=3,
        enable_finetune_trajopt=True,
        # ARX seeds are deterministic: no motion noise on planned transits.
        motion_noise_scale=0.0,
        visualize_spheres=False,
        visualize_plan=False,
        debug_planner=True,
    )
