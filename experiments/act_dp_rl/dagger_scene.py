"""Runtime-only appearance and physical DR, using the official workcell."""
import numpy as np
import torch
from pxr import Gf, UsdGeom, UsdLux

from autodata_utils.tensor_utils import as_torch
from door_sim.env.physical import GRASP_AXES
from door_sim.env.workcell import Workcell
from isaaclab.sim.utils.stage import use_stage
from .dr import FRICTION_BUCKETS, NOMINAL
from .rl_env import (
    CLEAR_DEG, FrictionMaterials, apply_door_physics, build_teacher_obs, lm,
    normalize_physics, update_grasp_unlock,
)

LIGHTS = ("DistantLight", "EnvironmentLight")


class RandomizedWorkcell(Workcell):
    def __init__(self, count, seed):
        super().__init__(count, seed)
        scene = self.env.scene
        self.paths = scene.env_prim_paths
        self.stage = scene.stage
        self.door = scene["door"]
        self.panel_id, self.handle_id = self.door.find_bodies(
            [self.sensors.panel, self.sensors.handle], preserve_order=True)[0]
        self.mount_id, self.tool_id = self.arm.find_bodies(["base_link", "link6"], preserve_order=True)[0]
        self.finger_bodies = self.arm.find_bodies(["link7", "link8"], preserve_order=True)[0]
        # USD distant/dome lights illuminate the whole stage; disable copies on env_1..N-1
        # so parallel envs share one physically consistent light intensity without N-fold stacking.
        for path in self.paths[1:]:
            for name in LIGHTS:
                self.stage.GetPrimAtPath(f"{path}/Workcell/{name}").SetActive(False)
        self.lights = tuple(UsdLux.LightAPI(self.stage.GetPrimAtPath(f"{self.paths[0]}/Workcell/{name}")) for name in LIGHTS)
        self.intensities = tuple(light.GetIntensityAttr().Get() for light in self.lights)
        self.colors = tuple(light.GetColorAttr().Get() for light in self.lights)
        distant = UsdGeom.Xformable(self.lights[0].GetPrim())
        existing_ops = list(distant.GetOrderedXformOps())
        self.direction = next((op for op in existing_ops if op.GetOpName() == "xformOp:orient:daggerDR"), None)
        if self.direction is None:
            self.direction = distant.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "daggerDR")
            existing_ops.append(self.direction)
        self.light_ops = existing_ops
        distant.SetXformOpOrder(self.light_ops)
        self.knob_offset = torch.tensor(self.sensors.offset[:3, 3], dtype=torch.float32).expand(count, -1)
        self.hinge_local = torch.tensor(self.sensors.hinge_local, dtype=torch.float32).expand(count, -1)
        self.grasp_rotation = lm.quat_from_matrix(torch.tensor(GRASP_AXES)).expand(count, -1)
        self.axis_open = torch.tensor([[0., 0., -1.]]).expand(count, -1)
        self.friction_scales = torch.tensor(FRICTION_BUCKETS, dtype=torch.float32)
        self.clear_rad = float(np.deg2rad(CLEAR_DEG))
        self.dr = torch.zeros((count, len(NOMINAL)), dtype=torch.float32)
        self._bind_physics_views()
        self._reset_teacher_state(count)

    def _bind_physics_views(self):
        self.panel_inertia = as_torch(self.door.data.body_inertia)[0, self.panel_id].clone()
        self.materials = (FrictionMaterials(self.door, [self.handle_id]),
                          FrictionMaterials(self.arm, self.finger_bodies))

    def _reset_teacher_state(self, count):
        self.grasp_seen = torch.zeros(count, dtype=torch.bool)
        self.valid_grasp = torch.zeros(count, dtype=torch.bool)
        self.unlocked = torch.zeros(count, dtype=torch.bool)
        self.forces = torch.zeros((count, 3), dtype=torch.float32)

    def reset(self, seed, offsets):
        super().reset(seed, offsets)
        self._reset_teacher_state(len(offsets))

    def variants(self, looks, finishes):
        # Recomposition can remove a generated root joint. Release all PhysX tensor
        # views before authoring variants, then recreate the views against the new stage.
        self.env.sim.stop()
        for path, look, finish in zip(self.paths, looks, finishes, strict=True):
            variants = self.stage.GetPrimAtPath(f"{path}/Door").GetVariantSets()
            for set_name, choice in (("PanelLook", str(look)), ("KnobFinish", str(finish))):
                vset = variants.GetVariantSet(set_name)
                if not vset.SetVariantSelection(choice) or vset.GetVariantSelection() != choice:
                    raise RuntimeError(f"failed to apply USD variant {set_name}={choice!r} on {path}/Door")
        with use_stage(self.stage):
            self.env.sim.reset()
        self._bind_physics_views()

    def lighting(self, intensity, color, elevation, azimuth):
        for light, base_intensity, base_color in zip(self.lights, self.intensities, self.colors, strict=True):
            light.GetIntensityAttr().Set(base_intensity * intensity)
            light.GetColorAttr().Set(Gf.Vec3f(*(float(a * b) for a, b in zip(base_color, color, strict=True))))
        e, a = np.deg2rad([elevation, azimuth])
        incoming = Gf.Vec3d(-np.cos(e) * np.cos(a), -np.cos(e) * np.sin(a), -np.sin(e))
        orient = Gf.Rotation(Gf.Vec3d(0., 0., -1.), incoming).GetQuat()
        UsdGeom.Xformable(self.lights[0].GetPrim()).SetXformOpOrder(self.light_ops)
        self.direction.Set(orient)

    def reset_physics(self, values):
        p = torch.tensor(values, dtype=torch.float32)
        ids = torch.arange(len(p), dtype=torch.int32)
        self.dr = normalize_physics(p)
        apply_door_physics(self.door, self.materials, self.sensors.joints[:2], self.panel_id,
                           self.panel_inertia, p, ids, self.friction_scales)
        self._reset_teacher_state(len(p))

    def teacher_obs(self, state):
        obs, _, _ = build_teacher_obs(
            self.arm, self.door, self.mount_id, self.tool_id, self.panel_id, self.handle_id,
            self.ids[:6], self.sensors.joints, self.sensors.joints[0], torch.from_numpy(state[:, :14]),
            self.forces, self.dr, self.knob_offset, self.hinge_local, self.grasp_rotation,
            self.axis_open, self.valid_grasp, self.unlocked, self.grasp_seen, self.clear_rad)
        return obs

    def update_teacher(self, trace, joint):
        t = torch.from_numpy(trace)
        self.forces.copy_(t[:, -1, [3, 4, 6]])
        self.valid_grasp, *_ = update_grasp_unlock(
            t, torch.from_numpy(joint[:, 6]) == 0., self.grasp_seen, self.unlocked)
