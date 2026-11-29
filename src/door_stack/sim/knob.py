"""Read the door asset's physical target for expert control and outcome diagnostics."""

import numpy as np


class KnobTarget:
    def __init__(self, env):
        from pxr import UsdGeom

        door = env.cfg.asset_bindings["door"]
        instance = door["instance_path"].replace("{ENV_REGEX_NS}", str(env.scene.env_prim_paths[0]))
        root = env.scene.stage.GetPrimAtPath(instance)
        target = root.GetPrimAtPath(door["semantics"]["frames"]["grasp_target"])
        (handle_path,) = door["semantics"]["contact_groups"]["grasp_bodies"]
        handle = root.GetPrimAtPath(handle_path)
        if not target or not handle or not target.GetPath().HasPrefix(handle.GetPath()):
            raise ValueError(f"missing or detached grasp target on door instance {instance}")
        cache = UsdGeom.XformCache()
        transform, reset = cache.ComputeRelativeTransform(target, handle)
        if reset:
            raise ValueError(f"grasp target on {instance} does not inherit its handle transform")
        self.local = np.asarray(transform).T
        frames = door["semantics"]["frames"]
        (panel_path,) = door["semantics"]["contact_groups"]["panel_bodies"]
        panel = root.GetPrimAtPath(panel_path)
        hinge = root.GetPrimAtPath(frames["hinge_origin"])
        panel_world = np.asarray(cache.GetLocalToWorldTransform(panel)).T
        hinge_world = np.asarray(cache.GetLocalToWorldTransform(hinge)).T
        self.hinge_in_panel = np.linalg.solve(panel_world, hinge_world)[:3, 3]

        # The wrist approaches into the front face, with its Z aligned to panel up.
        approach = -np.asarray(frames["panel_front_normal_local"], dtype=float)
        side = np.cross([0., 0., 1.], approach)
        if (approach.shape != (3,) or not np.isfinite(approach).all()
                or not np.isclose(np.linalg.norm(approach), 1.) or np.linalg.norm(side) < 1e-8):
            raise ValueError("panel front normal must be finite, unit length and distinct from panel up")
        side /= np.linalg.norm(side)
        self.grasp_axes = np.column_stack([approach, side, np.cross(approach, side)])

    def hinge_center(self, panel_in_mount):
        return panel_in_mount[:3, :3] @ self.hinge_in_panel + panel_in_mount[:3, 3]

    def in_mount(self, env, mount_inverse):
        from .recorders import _body_pose

        panel = mount_inverse @ _body_pose(env, "door", "panel")[0]
        knob = mount_inverse @ _body_pose(env, "door", "handle")[0] @ self.local
        pose = np.eye(4)
        pose[:3, :3] = panel[:3, :3] @ self.grasp_axes
        pose[:3, 3] = knob[:3, 3] - 0.145 * pose[:3, 0]
        return pose
