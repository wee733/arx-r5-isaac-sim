# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Build the fixed-arm kinematic model and configure linkwise cuRobo collision checks."""

from __future__ import annotations

from pathlib import Path
import tempfile

PROFILE_NAME = 'arx_r5a_door'
GRIPPER_OPEN_M = 0.044  # URDF upper limit of both mirrored fingers
# Prims that are not obstacles for the arm: shared ground, cameras, cuRobo debug.
# A custom list replaces cuRobo's defaults, including its robot-root exclusion.
# Self-collision is handled by the robot model, not by static world meshes.
WORLD_IGNORE = ['/World/ground', '/curobo', 'WristCamera', 'OverviewCamera', 'EgoCamera']


def robot_config_file(robot, output_dir: str | Path | None = None) -> Path:
    """Write a cuRobo robot YAML (``{'robot_cfg': ...}``) converted from the ARX XRDF."""
    import yaml
    from curobo.types.file_path import ContentPath
    from curobo.util.xrdf_utils import convert_xrdf_to_curobo

    urdf = Path(robot["planning"]["urdf"])
    xrdf = Path(robot["planning"]["xrdf"])
    description = Path(robot["spec_path"]).parent
    content = ContentPath(robot_urdf_absolute_path=str(urdf),
                          robot_xrdf_absolute_path=str(xrdf),
                          robot_asset_absolute_path=str(description))
    converted = convert_xrdf_to_curobo(content, yaml.safe_load(xrdf.read_text()))
    robot_cfg = converted.get('robot_cfg', converted)
    kinematics = robot_cfg['kinematics']
    kinematics['urdf_path'] = str(urdf)
    kinematics['asset_root_path'] = str(description)
    # Fixed base is bolted to BaseSupport: its coarse spheres protrude 17 mm
    # through that mounting plane. It cannot move during this closed-door
    # transit, and the per-obstacle audit found no other base/world conflict.
    # Exempt the fixed base from world queries only. cuRobo compensates this
    # world buffer in self_collision_buffer, preserving base/arm self checks.
    # Moving links and the physical simulator's colliders are unchanged.
    kinematics['collision_sphere_buffer'][robot['bodies']['arm_mount']] = -1.1
    if kinematics["ee_link"] != robot["bodies"]["end_effector"]:
        raise ValueError(f"XRDF tool frame {kinematics['ee_link']!r} differs from the asset spec")
    directory = Path(output_dir) if output_dir is not None else Path(tempfile.mkdtemp(prefix="door_arm_"))
    output = directory / 'arx_r5a_curobo.yml'
    output.write_text(yaml.safe_dump({'robot_cfg': robot_cfg}, sort_keys=False))
    return output


def planner_profile(bindings, shared_collision_roots=()):
    """cuRobo planner settings for transit to the knob; the skill segment is replayed, not planned."""
    from autodata_interfaces.motion_planners.curobo.curobo_planner_cfg import CuroboPlannerCfg

    robot = bindings["robot"]
    # XRDF lists both fingers but the fixed URDF parser exposes only the active one.
    fingers = [name for name, path in zip(robot["joints"]["fingers"], robot["semantics"]["joints"]["fingers"], strict=True)
               if path not in robot["semantics"]["passive_joints"]]
    end_effector = robot["bodies"]["end_effector"]
    instance = robot["instance_path"]
    return CuroboPlannerCfg(
        robot_config_file=str(robot_config_file(robot)),
        robot_name='arx_r5a',
        ee_link_name=end_effector,
        gripper_joint_names=fingers,
        gripper_open_positions={name: GRIPPER_OPEN_M for name in fingers},
        gripper_closed_positions={name: 0.0 for name in fingers},
        hand_link_names=[end_effector, *robot["contact_groups"]["grasp_bodies"]],
        grasp_gripper_open_val=GRIPPER_OPEN_M,
        linkwise_sync=True,
        base_body_path=instance.replace("{ENV_REGEX_NS}", "{env}") + "/" + robot["semantics"]["frames"]["arm_mount"],
        shared_collision_roots=list(shared_collision_roots),
        world_ignore_substrings=[instance.removeprefix("{ENV_REGEX_NS}") + "/", *WORLD_IGNORE],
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
