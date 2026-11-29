"""Floating B2+ARX cuRobo profile in the moving R5a mount frame."""

from pathlib import Path
import tempfile

PROFILE_NAME = "b2arx_door"


def robot_config_file(bindings, output_dir):
    """Reuse arm sphere geometry in identical link frames, with full-model names."""
    import yaml
    from curobo.types.file_path import ContentPath
    from curobo.util.xrdf_utils import convert_xrdf_to_curobo

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fixed, floating = bindings["reference_robot"], bindings["robot"]
    old = Path(fixed["planning"]["xrdf"])
    def arm_model_names(robot):
        groups, joints = robot["contact_groups"], robot["joints"]
        return [robot["bodies"]["arm_mount"], *groups["arm_chain"], *groups["grasp_bodies"],
                *joints["arm"], *joints["fingers"]]

    names = dict(zip(arm_model_names(fixed), arm_model_names(floating), strict=True))

    def rename(v):
        if isinstance(v, dict):
            return {names.get(k, k): rename(x) for k, x in v.items()}
        if isinstance(v, list):
            return [rename(x) for x in v]
        return names.get(v, v) if isinstance(v, str) else v

    xrdf = rename(yaml.safe_load(old.read_text()))
    # No attached-object link is necessary for a door handle that stays articulated.
    xrdf["modifiers"] = [{"set_base_frame": floating["bodies"]["arm_mount"]}]
    for section in ("collision", "self_collision"):
        if "buffer_distance" in xrdf[section]:
            xrdf[section]["buffer_distance"].pop("attached_object", None)
    xrdf["self_collision"]["ignore"].pop("attached_object", None)
    for key, items in xrdf["self_collision"]["ignore"].items():
        xrdf["self_collision"]["ignore"][key] = [x for x in items if x != "attached_object"]
    xp = output / "b2arx.xrdf"
    xp.write_text(yaml.safe_dump(xrdf, sort_keys=False))
    urdf = Path(floating["planning"]["urdf"])
    cfg = convert_xrdf_to_curobo(
        ContentPath(
            robot_urdf_absolute_path=str(urdf),
            robot_xrdf_absolute_path=str(xp),
            robot_asset_absolute_path=str(urdf.parent),
        ),
        xrdf,
    )
    cfg = cfg.get("robot_cfg", cfg)
    kin = cfg["kinematics"]
    kin.update(urdf_path=str(urdf), asset_root_path=str(urdf.parent))
    if kin["ee_link"] != floating["bodies"]["end_effector"]:
        raise ValueError(f"converted XRDF tool frame {kin['ee_link']!r} differs from the floating asset spec")
    # Both fingers in this URDF are independent prismatic joints.
    kin["lock_joints"] = {name: 0.044 for name in floating["joints"]["fingers"]}
    if any(v < 0 for v in kin["collision_sphere_buffer"].values()):
        raise ValueError(
            "negative world collision exemptions are forbidden for the floating robot"
        )
    path = output / "b2arx_curobo.yaml"
    path.write_text(yaml.safe_dump({"robot_cfg": cfg}, sort_keys=False))
    return path


def planner_profile(bindings, *, shared_venue=False):
    from autodata_interfaces.motion_planners.curobo.curobo_planner_cfg import CuroboPlannerCfg

    robot = bindings["robot"]
    frames, groups = robot["semantics"]["frames"], robot["semantics"]["contact_groups"]
    arms = [frames["arm_mount"], *groups["arm_chain"], *groups["grasp_bodies"], frames["tool_frame"]]
    instance = robot["instance_path"]
    prefix = instance.removeprefix("{ENV_REGEX_NS}")
    fingers = robot["joints"]["fingers"]
    end_effector = robot["bodies"]["end_effector"]
    # Keep body and leg colliders in the world. cuRobo owns the arm's self collision.
    ignore = [f"{prefix}/{name}/" for name in arms] + [
        "/curobo",
        "WristCamera",
        "EgoCamera",
        "OverviewCamera",
    ]
    roots = ["/World/ground"]
    if shared_venue:
        roots.append("/World/SharedReconstruction")
    cfg_path = robot_config_file(bindings, tempfile.mkdtemp(prefix="door_b2_kinematics_"))
    return CuroboPlannerCfg(
        robot_config_file=str(cfg_path),
        robot_name="b2arx",
        ee_link_name=end_effector,
        gripper_joint_names=fingers,
        gripper_open_positions={name: 0.044 for name in fingers},
        gripper_closed_positions={name: 0.0 for name in fingers},
        hand_link_names=[end_effector, *robot["contact_groups"]["grasp_bodies"]],
        base_body_path=instance.replace("{ENV_REGEX_NS}", "{env}") + "/" + frames["arm_mount"],
        linkwise_sync=True,
        shared_pool_size=1,
        shared_collision_roots=roots,
        world_ignore_substrings=ignore,
        grasp_gripper_open_val=0.044,
        approach_distance=0.0,
        retreat_distance=0.0,
        collision_activation_distance=0.01,
        max_planning_attempts=3,
        enable_finetune_trajopt=True,
        motion_noise_scale=0.0,
        visualize_spheres=False,
        visualize_plan=False,
    )
