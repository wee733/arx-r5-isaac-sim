"""Read the door asset's physical target for expert control and outcome diagnostics."""

import numpy as np
from scipy.spatial.transform import Rotation


class KnobTarget:
    def __init__(self, semantics):
        import omni.usd
        from pxr import UsdGeom

        (self.handle,) = semantics["contact_groups"]["grasp_bodies"]
        (self.panel,) = semantics["contact_groups"]["panel_bodies"]
        stage = omni.usd.get_context().get_stage()
        path = "/World/envs/env_0/Door/" + semantics["frames"]["grasp_target"]
        prim = stage.GetPrimAtPath(path)
        self.local = np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation()).T

    def in_mount(self, env, mount_inverse):
        from .recorders import _body_pose

        panel = mount_inverse @ _body_pose(env, "door", self.panel)[0]
        knob = mount_inverse @ _body_pose(env, "door", self.handle)[0] @ self.local
        pose = np.eye(4)
        pose[:3, :3] = panel[:3, :3] @ Rotation.from_euler("z", 90, degrees=True).as_matrix()
        pose[:3, 3] = knob[:3, 3] - 0.145 * pose[:3, 0]
        return pose
