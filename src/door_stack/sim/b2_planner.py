"""Floating B2+ARX cuRobo profile in the moving R5a mount frame."""

from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[3]
PROFILE_NAME = "b2arx_door"


def robot_config_file(output_dir):
    """Reuse arm sphere geometry in identical link frames, with full-model names."""
    import yaml
    from curobo.types.file_path import ContentPath
    from curobo.util.xrdf_utils import convert_xrdf_to_curobo

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    old = ROOT / "assets/arx_r5a/xrdf/r5a.xrdf"
    names = {
        "base_link": "R5a",
        **{f"link{i}": f"R5a_link{i}" for i in range(1, 9)},
        **{f"joint{i}": f"R5a_joint{i}" for i in range(1, 9)},
    }

    def rename(v):
        if isinstance(v, dict):
            return {names.get(k, k): rename(x) for k, x in v.items()}
        if isinstance(v, list):
            return [rename(x) for x in v]
        return names.get(v, v) if isinstance(v, str) else v

    xrdf = rename(yaml.safe_load(old.read_text()))
    # No attached-object link is necessary for a door handle that stays articulated.
    xrdf["modifiers"] = [{"set_base_frame": "R5a"}]
    for section in ("collision", "self_collision"):
        if "buffer_distance" in xrdf[section]:
            xrdf[section]["buffer_distance"].pop("attached_object", None)
    xrdf["self_collision"]["ignore"].pop("attached_object", None)
    for key, items in xrdf["self_collision"]["ignore"].items():
        xrdf["self_collision"]["ignore"][key] = [x for x in items if x != "attached_object"]
    xp = output / "b2arx.xrdf"
    xp.write_text(yaml.safe_dump(xrdf, sort_keys=False))
    urdf = ROOT / "assets/b2arx_robot/my_robot.urdf"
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
    # Both fingers in this URDF are independent prismatic joints.
    kin["lock_joints"] = {"R5a_joint7": 0.044, "R5a_joint8": 0.044}
    if any(v < 0 for v in kin["collision_sphere_buffer"].values()):
        raise ValueError(
            "negative world collision exemptions are forbidden for the floating robot"
        )
    path = output / "b2arx_curobo.yaml"
    path.write_text(yaml.safe_dump({"robot_cfg": cfg}, sort_keys=False))
    return path


def planner_profile(*, shared_venue=False):
    from autodata_interfaces.motion_planners.curobo.curobo_planner_cfg import CuroboPlannerCfg

    arms = ["R5a", *(f"R5a_link{i}" for i in range(1, 9)), "R5a_ee"]
    # Keep body and leg colliders in the world. cuRobo owns the arm's self collision.
    ignore = [f"/R5a/{name}/" for name in arms] + [
        "/curobo",
        "WristCamera",
        "EgoCamera",
        "OverviewCamera",
    ]
    roots = ["/World/ground"]
    if shared_venue:
        roots.append("/World/SharedReconstruction")
    cfg_path = robot_config_file(tempfile.mkdtemp(prefix="door_b2_kinematics_"))
    return CuroboPlannerCfg(
        robot_config_file=str(cfg_path),
        robot_name="b2arx",
        ee_link_name="R5a_link6",
        gripper_joint_names=["R5a_joint7", "R5a_joint8"],
        gripper_open_positions={f"R5a_joint{i}": 0.044 for i in (7, 8)},
        gripper_closed_positions={f"R5a_joint{i}": 0.0 for i in (7, 8)},
        hand_link_names=["R5a_link6", "R5a_link7", "R5a_link8"],
        base_body_path="{env}/R5a/R5a",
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


def shared_profile():
    return planner_profile(shared_venue=True)
