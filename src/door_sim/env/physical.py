"""Post-substep physical measurements for the scorecard and seed geometry."""
import numpy as np
from pxr import UsdGeom

from .contract import finite

TCP_LENGTH = 0.145
GRASP_AXES = ((0., -1., 0.), (1., 0., 0.), (0., 0., 1.))


class DoorSensors:
    def __init__(self, cell):
        self.cell = cell
        entry = cell.spec["assets"]["door"]
        sem = entry["semantics"]
        root = cell.env.scene.stage.GetPrimAtPath(entry["instance_path"].replace("{ENV_REGEX_NS}", cell.env.scene.env_prim_paths[0]))
        target = root.GetPrimAtPath(sem["frames"]["grasp_target"])
        panel = root.GetPrimAtPath(sem["contact_groups"]["panel_bodies"][0])
        hinge = root.GetPrimAtPath(sem["frames"]["hinge_origin"])
        cache = UsdGeom.XformCache()
        self.offset = np.asarray(cache.ComputeRelativeTransform(target, target.GetParent())[0]).T
        self.hinge_local = np.linalg.solve(np.asarray(cache.GetLocalToWorldTransform(panel)).T,
                                           np.asarray(cache.GetLocalToWorldTransform(hinge)).T)[:3, 3]
        self.handle = target.GetParent().GetName()
        self.panel = panel.GetName()
        self.axes = np.array(GRASP_AXES)
        self.joints = cell.env.scene["door"].find_joints([sem["joints"][k] for k in ("hinge", "actuator", "latch")],
                                                        preserve_order=True)[0]

    def geometry(self):
        c = self.cell
        panel = np.linalg.solve(c.mount, c.body("door", self.panel))
        knob = np.linalg.solve(c.mount, c.body("door", self.handle) @ self.offset)
        grasp = panel.copy()
        grasp[:, :3, :3] = panel[:, :3, :3] @ self.axes
        grasp[:, :3, 3] = knob[:, :3, 3] - TCP_LENGTH * grasp[:, :3, 0]
        center = panel[:, :3, :3] @ self.hinge_local + panel[:, :3, 3]
        return grasp, center, knob[:, :3, 3]

    def read(self, velocity):
        c = self.cell
        physical = c.env.scene["door"].data.joint_pos.numpy()[:, self.joints].copy()
        forces = [np.linalg.norm(c.env.scene[name].data.normal_force_matrix_w.numpy()[:, 0, 0], axis=-1)
                  for name in ("left", "right")]
        contact = np.linalg.norm(c.env.scene["arm_contact"].data.net_normal_forces_w.numpy(), axis=-1).max(axis=1)
        tool = np.linalg.solve(c.mount, c.body("robot", "link6"))
        tcp = tool[:, :3, 3] + TCP_LENGTH * tool[:, :3, 0]
        distance = np.linalg.norm(self.geometry()[2] - tcp, axis=-1)
        return finite(np.column_stack((np.rad2deg(physical[:, :2]), physical[:, 2], *forces, distance,
                                       contact, velocity)), "PhysX sensor data")
