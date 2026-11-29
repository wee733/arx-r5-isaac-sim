"""Exercise acquisition, evaluation sensing and IK observables with replacement asset names."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


class Scene(dict):
    pass


class Articulation:
    def __init__(self, joints, bodies, positions):
        import torch

        self.joint_names, self.body_names = joints, bodies
        pose = torch.zeros(1, len(bodies), 13, dtype=torch.float64)
        pose[0, :, :3] = torch.tensor(positions, dtype=torch.float64)
        pose[0, :, 6] = 1.
        state = torch.arange(len(joints), dtype=torch.float64)[None]
        self.data = SimpleNamespace(joint_pos=state, joint_vel=state * 2, body_link_state_w=pose)
        self.cfg = SimpleNamespace(prim_path="/Test/Cell")

    def find_bodies(self, names, *, preserve_order):
        assert preserve_order
        return [self.body_names.index(n) for n in names], names

    def find_joints(self, names, *, preserve_order):
        assert preserve_order
        return [self.joint_names.index(n) for n in names], names


@pytest.fixture
def renamed_env():
    import torch
    from pxr import Gf, Usd, UsdGeom

    joints = [f"axis_{i}" for i in range(6)]
    robot = Articulation(["jaw_l", *reversed(joints), "jaw_r"],
                         ["platform", "wrist_tool", "moving_shoulder"],
                         [[-4, 10, 0], [1, 3, 3], [1, 2, 3]])
    robot.data.body_link_state_w[0, 1:, 3:7] = torch.tensor(
        Rotation.from_euler("z", 90, degrees=True).as_quat())
    door = Articulation(["slide", "twist", "swing"], ["board", "dial"], [[1, 3, 1], [1, 3, 1.5]])
    scene = Scene(robot=robot, door=door)
    scene.stage = Usd.Stage.CreateInMemory()
    scene.env_prim_paths = ["/Test/Cell"]
    UsdGeom.Xform.Define(scene.stage, "/Test/Cell/Opening")
    UsdGeom.Xform.Define(scene.stage, "/Test/Cell/Opening/dial")
    UsdGeom.Xform.Define(scene.stage, "/Test/Cell/Opening/board")
    hinge = UsdGeom.Xform.Define(scene.stage, "/Test/Cell/Opening/board/pivot")
    hinge.AddTranslateOp().Set(Gf.Vec3d(0, .25, 0))
    point = UsdGeom.Xform.Define(scene.stage, "/Test/Cell/Opening/dial/aim")
    point.AddTranslateOp().Set(Gf.Vec3d(.125, 0, 0))
    contact = SimpleNamespace(data=SimpleNamespace(normal_force_matrix_w=np.zeros((1, 1, 2, 3))))
    scene.sensors = dict(left_panel_contact=contact, right_panel_contact=contact,
                         arm_contacts=SimpleNamespace(data=SimpleNamespace(net_normal_forces_w=np.zeros((1, 6, 3)))))
    bindings = {
        "robot": {"joints": {"arm": joints, "fingers": ["jaw_l", "jaw_r"]},
                  "bodies": {"chassis": "platform", "arm_mount": "moving_shoulder", "end_effector": "wrist_tool"}},
        "door": {"instance_path": "{ENV_REGEX_NS}/Opening", "bodies": {"panel": "board", "handle": "dial"},
                 "joints": {"hinge": "swing", "actuator": "twist", "latch": "slide"},
                 "semantics": {"frames": {"grasp_target": "dial/aim", "hinge_origin": "board/pivot",
                                          "panel_front_normal_local": [0, -1, 0]},
                               "contact_groups": {"grasp_bodies": ["dial"], "panel_bodies": ["board"]},
                               "panel_box": {"center_m": [0, 0, 1], "half_size_m": [.2, .3, .25]}}}}
    return SimpleNamespace(cfg=SimpleNamespace(asset_bindings=bindings), scene=scene, num_envs=1,
                           _approved_wrist_mount=np.eye(4))


def test_recording_and_control_resolve_reordered_dofs_and_panel_geometry(renamed_env):
    from door_stack.contracts.control import Control
    from door_stack.sim.fixed import FixedStep
    from door_stack.sim.recorders import read_physical_state

    ctrl = Control.load(Path("configs/contracts/arx_fixed.yaml"), "B")
    step = FixedStep(renamed_env, ctrl)
    assert step.shape.last.tolist() == [6, 5, 4, 3, 2, 1]
    sensed = read_physical_state(renamed_env)
    assert sensed["door_joint_pos"].tolist() == [[2, 1, 0]]
    np.testing.assert_allclose(sensed["camera_clearance"], [[.75]])
    renamed_env.cfg.asset_bindings["door"]["joints"]["hinge"] = "missing"
    with pytest.raises(ValueError, match="missing"):
        read_physical_state(renamed_env)


def test_ik_observables_and_autodata_share_the_moving_mount_frame(renamed_env):
    pytest.importorskip("isaaclab")
    from door_stack.autodata_plugin.embodiment import descriptor
    from door_stack.sim import mdp

    assert mdp.robot_state(renamed_env).tolist() == [[6, 5, 4, 3, 2, 1, 0]]
    assert mdp.robot_velocity(renamed_env).tolist() == [[12, 10, 8, 6, 4, 2, 0]]
    assert mdp.door_joint_state(renamed_env).tolist() == [[2, 1, 0]]
    np.testing.assert_allclose(mdp.eef_pos_base(renamed_env), [[1, 0, 0]], atol=1e-14)
    np.testing.assert_allclose(mdp.eef_quat_base(renamed_env), [[0, 0, 0, 1]], atol=1e-14)
    document = descriptor("configs/autodata/embodiments/b2arx.yaml", renamed_env.cfg.asset_bindings)
    assert document["reference_frame"] == {"asset_name": "robot", "body_name": "moving_shoulder"}


def test_expert_reads_target_on_renamed_door_instance(renamed_env):
    from door_stack.teacher.feedback_expert import FeedbackExpert

    recorder = SimpleNamespace()
    session = SimpleNamespace(control=SimpleNamespace(policy_hz=30))
    teacher = FeedbackExpert(renamed_env, session, Path("."), recorder, floating=True)
    np.testing.assert_allclose(teacher.tool()[:3, 3], [1, 0, 0], atol=1e-14)
    np.testing.assert_allclose(teacher.knob.hinge_center(np.eye(4)), [0, .25, 0])
    np.testing.assert_allclose(teacher.knob.local[:3, 3], [.125, 0, 0])
    grasp_world = np.linalg.inv(teacher.mount_inverse) @ recorder.read_grasp_target()
    np.testing.assert_allclose(grasp_world[:3, 3], [1.125, 2.855, 1.5])
    renamed_env.cfg.asset_bindings["door"]["semantics"]["frames"]["grasp_target"] = "wrong"
    with pytest.raises(ValueError, match="missing or detached"):
        FeedbackExpert(renamed_env, session, Path("."), recorder, floating=True)
