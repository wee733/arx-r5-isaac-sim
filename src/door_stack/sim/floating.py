"""Pair a freely supported B2 arm with a fixed-arm station and sample support at 120 Hz."""

from collections import defaultdict
import json
import numpy as np
from scipy.spatial.transform import Rotation

from .b2arx_stability import Stability
from .fixed import FixedStep, offset_pose, open_workcell, prepare_stage
from .recorders import _body_pose
from .workcell_manifest import assemble_workcell


def station_poses(assets, floating, offset):
    """Align the nominal installation frame in XY and yaw, keeping the B2 standing reset height."""
    from pxr import Usd, UsdGeom
    from door_stack.contracts.asset_spec import AssetSpec

    fixed = json.loads((assets / floating["paired_standing_reset"]["reference_workcell"]).read_text())
    reference = fixed["assets"]["robot"]["initial_pose"]
    offset_pose(reference, offset)

    def root_from_mount(binding):
        spec = AssetSpec.load(binding["spec_path"])
        stage = Usd.Stage.Open(str(spec.entry_usd))
        root = stage.GetDefaultPrim()
        mount = root.GetPrimAtPath(spec.semantics["frames"]["arm_mount"])
        if not mount:
            raise ValueError(f"missing {spec.path} installation frame")
        transform, reset = UsdGeom.XformCache().ComputeRelativeTransform(mount, root)
        if reset:
            raise ValueError(f"arm installation frame on {spec.path} has no rigid root transform")
        return np.asarray(transform).T

    target = np.eye(4)
    target[:3, :3] = Rotation.from_quat(reference["quaternion_xyzw"]).as_matrix()
    target[:3, 3] = reference["position"]
    target = target @ root_from_mount(floating["bindings"]["reference_robot"])
    chassis = target @ np.linalg.inv(root_from_mount(floating["bindings"]["robot"]))
    measured = np.asarray(
        floating["paired_standing_reset"]["measured_horizontal_settling_shift_m"]
    )
    if (
        floating["embodiment"] != "b2arx"
        or measured.shape != (2,)
        or not np.isfinite(measured).all()
    ):
        raise ValueError("floating workcell requires a measured planar standing offset")
    chassis[:2, 3] -= target[:2, :2] @ measured
    chassis[2, 3] = floating["assets"]["robot"]["initial_pose"]["position"][2]
    return target, chassis


def build_floating(manifest, assets, control, seed, offset, *, with_cameras=True):
    from .b2arx import build

    prepare_stage()
    spec = assemble_workcell(manifest, assets, "b2arx")
    target, chassis = station_poses(assets, spec, offset)
    pose = spec["assets"]["robot"]["initial_pose"]
    pose["position"] = chassis[:3, 3].tolist()
    pose["quaternion_xyzw"] = Rotation.from_matrix(chassis[:3, :3]).as_quat().tolist()
    config = build(spec, name="DoorStack-Floating-v0", policy_hz=control.policy_hz)
    config[1].paired_arm_mount = target.tolist()
    return open_workcell(config, seed, with_cameras)


class FloatingStep(FixedStep):
    """Apply identical IK target shaping to ARX and observe the free chassis after every PhysX step."""

    def __init__(self, env, control):
        if env.scene["robot"].is_fixed_base:
            raise ValueError("floating workcell has a fixed robot root")
        super().__init__(env, control)
        self.stability = Stability(env)
        self.trace = defaultdict(list)
        self.first_support_failure = None

    def settle(self, output, *, name="standing"):
        """Let gravity load the feet for 2 s, then verify another 2 s at physics frequency."""
        pose = np.linalg.solve(
            _body_pose(self.env, "robot", "arm_mount")[0],
            _body_pose(self.env, "robot", "end_effector")[0],
        )
        hold = np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat(), 0.028].astype(
            np.float32
        )
        for _ in range(2 * self.control.policy_hz):
            super().execute(hold)
        self.stability.start()
        for _ in range(2 * self.control.policy_hz):
            super().execute(hold, substep_observer=self._sample)
        standing = self.stability.summary()
        measured = _body_pose(self.env, "robot", "arm_mount")[0]
        target = np.asarray(self.env.cfg.paired_arm_mount)
        residual = np.linalg.solve(target, measured)
        standing.update(
            target_mount_world=target.tolist(),
            settled_mount_world=measured.tolist(),
            mount_translation_error_m=residual[:3, 3].tolist(),
            mount_rotation_error_rotvec_rad=Rotation.from_matrix(residual[:3, :3])
            .as_rotvec()
            .tolist(),
            first_failure=self.first_support_failure,
        )
        np.savez_compressed(output / f"{name}.npz", **self.trace)
        (output / f"{name}.json").write_text(json.dumps(standing, indent=2, allow_nan=False))
        if not standing["accepted"] or standing["samples"] != 2 * self.control.physics_hz:
            raise RuntimeError(f"floating standing reset failed: {standing['failures']}")
        self.trace.clear()
        self.tick = 0
        self.stability = Stability(self.env)
        self.stability.start()
        self.first_support_failure = None
        return standing

    def _sample(self, tick, physics):
        row = self.stability.snapshot()
        self.stability.observe(row)
        self.trace["tick"].append(tick)
        for key, value in row.items():
            self.trace[key].append(value)
        if self.stability.failures and self.first_support_failure is None:
            self.first_support_failure = {"tick": tick, "reasons": sorted(self.stability.failures)}

    def execute(self, action, *, substep_observer=None):
        def observe(tick, physics):
            self._sample(tick, physics)
            if substep_observer is not None:
                substep_observer(tick, physics)

        return super().execute(action, substep_observer=observe)
