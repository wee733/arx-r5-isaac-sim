"""Fixed-base Isaac Lab scene. Physical drive gains and geometry are authored in USD."""
import numpy as np

from autodata_utils.tensor_utils import as_torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
from isaaclab.envs.mdp import DifferentialInverseKinematicsActionCfg, JointPositionActionCfg, reset_scene_to_default
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.sim import PinholeCameraCfg, SimulationCfg, UsdFileCfg
from isaaclab.utils import configclass, math as lab_math
from isaaclab_physx.physics import PhysxCfg

from .contract import OPEN


def tool_pose(env):
    arm = env.scene["robot"]
    mount, tool = arm.find_bodies(["base_link", "link6"], preserve_order=True)[0]
    links = as_torch(arm.data.body_link_state_w)
    return lab_math.subtract_frame_transforms(links[:, mount, :3], links[:, mount, 3:7],
                                              links[:, tool, :3], links[:, tool, 3:7])


def physx_cfg():
    return PhysxCfg(solver_type=1, enable_ccd=True, enable_stabilization=True,
                    friction_correlation_distance=.025, friction_offset_threshold=.04, bounce_threshold_velocity=0.)


def physical_scene_class(workcell, *, with_cameras):
    entries = workcell["assets"]
    robot, door = entries["robot"], entries["door"]
    arm, fingers = [[path.split("/")[-1] for path in robot["semantics"]["joints"][key]]
                    for key in ("arm", "fingers")]
    root = robot["instance_path"]
    groups = robot["semantics"]["contact_groups"]
    grasp_body, = door["semantics"]["contact_groups"]["grasp_bodies"]
    filters = [door["instance_path"] + "/" + grasp_body]

    def model(name, kind, **kwargs):
        entry = entries[name]
        placement = entry["initial_pose"]
        return kind(prim_path=entry["instance_path"], spawn=UsdFileCfg(
            usd_path=entry["usd"], scale=tuple(placement["scale"]), activate_contact_sensors=kind is ArticulationCfg),
            init_state=kind.InitialStateCfg(pos=tuple(placement["position"]), rot=tuple(placement["quaternion_xyzw"])),
            **kwargs)

    robot_cfg = model("robot", ArticulationCfg, actuators={
        "arm": ImplicitActuatorCfg(joint_names_expr=arm, effort_limit_sim=30., stiffness=None, damping=None),
        "fingers": ImplicitActuatorCfg(joint_names_expr=fingers, effort_limit_sim=30., stiffness=None, damping=None)})
    robot_cfg.init_state.joint_pos = dict(zip(arm, workcell["initial_arm_state_rad"], strict=True)) | dict.fromkeys(fingers, OPEN)

    @configclass
    class BaseScene(InteractiveSceneCfg):
        robot = robot_cfg
        door = model("door", ArticulationCfg, actuators={})
        workcell_geometry = model("workcell", AssetBaseCfg)
        ground = model("ground", AssetBaseCfg, collision_group=-1)
        left = ContactSensorCfg(prim_path=root + "/" + groups["grasp_bodies"][0], filter_prim_paths_expr=filters)
        right = ContactSensorCfg(prim_path=root + "/" + groups["grasp_bodies"][1], filter_prim_paths_expr=filters)
        arm_contact = ContactSensorCfg(prim_path=root + "/(" + "|".join(groups["arm_chain"]) + ")")

    if not with_cameras:
        return BaseScene, arm, fingers

    wrist_intrinsics = workcell["camera"]["attributes"]

    def camera(name, focal, horizontal, vertical, clipping):
        return CameraCfg(prim_path="{ENV_REGEX_NS}/" + name, width=640, height=480, data_types=["rgb"],
                         spawn=PinholeCameraCfg(focal_length=focal, horizontal_aperture=horizontal,
                                               vertical_aperture=vertical, clipping_range=tuple(clipping)))

    @configclass
    class CameraScene(BaseScene):
        wrist = camera("WristCamera", wrist_intrinsics["focalLength"], wrist_intrinsics["horizontalAperture"],
                       wrist_intrinsics["verticalAperture"], wrist_intrinsics["clippingRange"])
        ego = camera("EgoCamera", 20.955 / (2 * np.tan(np.deg2rad(87 / 2))), 20.955, 15.71625, (.02, 20.))

    return CameraScene, arm, fingers


def build(workcell, count, seed):
    Scene, arm, fingers = physical_scene_class(workcell, with_cameras=True)

    @configclass
    class Actions:
        arm_ik = DifferentialInverseKinematicsActionCfg(asset_name="robot", joint_names=arm, body_name="link6",
            controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls",
                                                   ik_params={"lambda_val": .05}))
        fingers_opening = JointPositionActionCfg(asset_name="robot", joint_names=[fingers[0]], use_default_offset=False)

    @configclass
    class Observations:
        @configclass
        class Proprio(ObservationGroupCfg):
            eef_pos = ObservationTermCfg(func=lambda env: tool_pose(env)[0])
            eef_quat = ObservationTermCfg(func=lambda env: tool_pose(env)[1])
            concatenate_terms = False
        policy = Proprio()

    @configclass
    class Events:
        reset_scene = EventTermCfg(func=reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})

    sim = SimulationCfg(dt=1/120, render_interval=4, device="cpu", physics=physx_cfg())
    cfg = ManagerBasedEnvCfg(scene=Scene(num_envs=count, env_spacing=workcell["env_spacing_m"],
                                         replicate_physics=False, filter_collisions=True),
                             sim=sim, decimation=4, observations=Observations(), actions=Actions(), events=Events(), seed=seed)
    return ManagerBasedEnv(cfg=cfg)
