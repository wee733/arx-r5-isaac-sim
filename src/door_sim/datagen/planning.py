"""Native AutoData interfaces shared by seed cuRobo and SkillGen transit."""
from pathlib import Path

import yaml
from autodata_core.pool import DataGenInfoPool
from autodata_interfaces.datastream import Datastream
from autodata_interfaces.embodiments import embodiment_adapter_from_dict
from autodata_interfaces.motion_planners.curobo.curobo_planner import CuroboPlanner
from autodata_interfaces.motion_planners.curobo.curobo_planner_cfg import CuroboPlannerCfg
from autodata_interfaces.tasks.task_descriptor import TaskDescriptor
from curobo.types.file_path import ContentPath
from curobo.util.xrdf_utils import convert_xrdf_to_curobo

from door_sim.assets.workcell import ROOT, read_yaml
from door_sim.env.contract import OPEN
from .hand_geometry import hand_spheres


def descriptors():
    config = ROOT / "configs/autodata"
    task = TaskDescriptor.from_yaml(str(config / "tasks/arx_door_knob_hold_open.yaml"))
    embodiment = embodiment_adapter_from_dict(read_yaml(config / "embodiments/arx_r5a.yaml"))
    return task, embodiment


def seed_stream(cell):
    task, embodiment = descriptors()
    pool = DataGenInfoPool(task, embodiment, cell.env.device, False)
    return Datastream(cell.env, task, embodiment, source_pool=pool)


def planner(cell, stream, env_id, directory, pool_size=1):
    entry = cell.spec["assets"]["robot"]
    paths = {k: str(entry["directory"] / v) for k, v in entry["semantics"]["planning_files"].items()}
    content = ContentPath(robot_urdf_absolute_path=paths["urdf"], robot_xrdf_absolute_path=paths["xrdf"],
                          robot_asset_absolute_path=str(entry["directory"]))
    robot = convert_xrdf_to_curobo(content, read_yaml(Path(paths["xrdf"])))
    kin = robot["robot_cfg"]["kinematics"]
    kin.update(urdf_path=paths["urdf"], asset_root_path=str(entry["directory"]))
    # The fixed base is bolted into its support. Moving links retain their XRDF collision spheres.
    kin["collision_sphere_buffer"]["base_link"] = -1.1
    spheres = hand_spheres(entry["usd"])
    kin["collision_spheres"].update(spheres)
    for name in spheres:
        kin["collision_sphere_buffer"][name] = 0.
    model = Path(directory) / "arx.yml"
    model.write_text(yaml.safe_dump(robot, sort_keys=False))
    cfg = CuroboPlannerCfg(robot_config_file=str(model), robot_name="arx_r5a", ee_link_name="link6",
                           gripper_joint_names=["joint7"], gripper_open_positions={"joint7": OPEN},
                           gripper_closed_positions={"joint7": 0.}, grasp_gripper_open_val=OPEN,
                           hand_link_names=["link7", "link8"], linkwise_sync=True, shared_pool_size=pool_size,
                           base_body_path="{env}/R5a/base_link",
                           world_ignore_substrings=["/R5a/", "/curobo"], approach_distance=0., retreat_distance=0.,
                           collision_activation_distance=.001, motion_noise_scale=0., max_planning_attempts=3,
                           n_repeat=0, visualize_plan=False, visualize_spheres=False)
    return CuroboPlanner(stream, cfg, env_id=env_id, interpolation_dt=1/30)
