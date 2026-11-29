"""Fixed-arm free-space planning, tactile grasp recovery and loaded hinge tracking."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

PHASES = ("transit_pregrasp", "approach_knob", "grasp_offset", "recover_alignment",
          "grasp_knob", "unlock", "pull", "hold")


class EpisodeRejected(RuntimeError):
    """A physically valid attempt failed its task gate."""


def pose_action(pose, grip):
    q = Rotation.from_matrix(pose[:3, :3]).as_quat(canonical=True)
    return np.r_[pose[:3, 3], q, grip].astype(np.float32)


def interpolate(start, goal, steps):
    orientations = Slerp([0, 1], Rotation.from_matrix(np.stack([start[:3, :3], goal[:3, :3]])))
    for t in np.arange(1, steps + 1) / steps:
        u = t * t * (3 - 2 * t)
        pose = np.eye(4)
        pose[:3, :3] = orientations(u).as_matrix()
        pose[:3, 3] = (1 - u) * start[:3, 3] + u * goal[:3, 3]
        yield pose


def alignment_command(measured, desired, travel_m):
    """Move along the observed position error, retaining the desired grasp orientation."""
    displacement = desired[:3, 3] - measured[:3, 3]
    distance = np.linalg.norm(displacement)
    command = desired.copy()
    if distance > travel_m:
        command[:3, 3] = measured[:3, 3] + displacement * (travel_m / distance)
    return command


def pregrasp_plan(env, root, target, hz):
    import torch
    from autodata_core.pool import DataGenInfoPool
    from autodata_interfaces.datastream import Datastream
    from autodata_interfaces.embodiments import embodiment_adapter_from_yaml
    from autodata_interfaces.tasks.task_descriptor import TaskDescriptor
    from autodata_interfaces.motion_planners.curobo.curobo_planner import CuroboPlanner
    from door_stack.sim.arx_planner import planner_profile
    from door_stack.sim.acceptance import as_numpy

    config = root / "configs/autodata"
    emb = embodiment_adapter_from_yaml(config / "embodiments/arx_r5a.yaml")
    task = TaskDescriptor.from_yaml(str(config / "tasks/arx_door_knob_hold_open.yaml"))
    pool = DataGenInfoPool(task, emb, env.device, False)
    stream = Datastream(env, task, emb, source_pool=pool)
    planner = CuroboPlanner(stream, planner_profile(), env_id=0, interpolation_dt=1 / hz)
    planner.update_world()
    if not planner.plan_motion(torch.as_tensor(target, dtype=torch.float32, device=env.device)):
        raise EpisodeRejected("cuRobo rejected pregrasp")
    poses = np.stack([as_numpy(p) for p in planner.get_planned_poses()])
    q = as_numpy(planner.current_plan.position).reshape(-1, len(planner.current_plan.joint_names))
    # Time-scale the collision-checked joint path to the same conservative segment
    # speed as the source expert. cuRobo only owns the initial free-space segment.
    steps = np.maximum(1, np.ceil(np.abs(np.diff(q, axis=0)).max(axis=1) * hz / .38)).astype(int)
    for index, count in enumerate(steps):
        yield from interpolate(poses[index], poses[index + 1], count)
    yield poses[-1]


class FeedbackExpert:
    def __init__(self, env, session, root, door_spec, recorder):
        import omni.usd
        from pxr import UsdGeom
        from door_stack.sim.recorders import _body_pose

        self.body_pose = lambda name, body: _body_pose(env, name, body)[0]
        self.mount_inverse = np.linalg.inv(self.body_pose("robot", "base_link"))
        self.spec = door_spec["semantics"]
        self.handle_body, = self.spec["contact_groups"]["grasp_bodies"]
        self.panel_body, = self.spec["contact_groups"]["panel_bodies"]
        stage = omni.usd.get_context().get_stage()
        handle_path = self.spec["frames"]["grasp_target"]
        prim = stage.GetPrimAtPath("/World/envs/env_0/Door/" + handle_path)
        self.grasp_local = np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation()).T
        self.env, self.session, self.root, self.record = env, session, root, recorder
        recorder.read_grasp_target = self.grasp
        self.hz = session.control.policy_hz

    def tool(self):
        return self.mount_inverse @ self.body_pose("robot", "link6")

    def grasp(self):
        panel = self.mount_inverse @ self.body_pose("door", self.panel_body)
        knob = self.mount_inverse @ self.body_pose("door", self.handle_body) @ self.grasp_local
        pose = np.eye(4)
        pose[:3, :3] = panel[:3, :3] @ Rotation.from_euler("z", 90, degrees=True).as_matrix()
        pose[:3, 3] = knob[:3, 3] - .145 * pose[:3, 0]
        return pose

    def move(self, goal, grip, phase, seconds, *, start=None):
        current = self.tool() if start is None else start
        for p in interpolate(current, goal, round(seconds * self.hz)):
            action = pose_action(p, grip)
            self.record.step(action, action, phase)

    def hold(self, goal, grip, phase, seconds):
        action = pose_action(goal, grip)
        for _ in range(round(seconds * self.hz)):
            self.record.step(action, action, phase)

    def run(self, disturbance, *, pregrasp=None):
        pre = pregrasp
        if pre is None:
            pre = self.grasp()
            pre[:3, 3] -= .060 * pre[:3, 0]
        for p in pregrasp_plan(self.env, self.root, pre, self.hz):
            action = pose_action(p, .028)
            self.record.step(action, action, "transit_pregrasp")
        goal = self.grasp()
        # Inject a smooth positional perturbation in the final approach.
        for k, p in enumerate(interpolate(self.tool(), goal, 4 * self.hz), start=1):
            action = pose_action(p, .028)
            perturbed = action.copy()
            u = k / (4 * self.hz)
            perturbed[2] += disturbance * u * u * (3 - 2 * u)
            self.record.step(perturbed, action, "approach_knob")
        if disturbance:
            measured = self.tool()
            error = np.linalg.norm(measured[:3, 3] - self.grasp()[:3, 3])
            misplaced = goal.copy()
            misplaced[2, 3] += disturbance
            self.hold(misplaced, .006, "grasp_offset", .5)
            if error < .012 or min(self.record.knob_contact_n) >= 3:
                raise EpisodeRejected("injection did not produce a measured off-target grasp")
            self.record.events["offset_error_m"] = float(error)
            # Release a failed grasp before realignment. Every valid correction is
            # recomputed from the current tool and handle state.
            self.hold(misplaced, .028, "grasp_offset", .4)
            settled = 0
            for _ in range(6 * self.hz):
                measured, desired = self.tool(), self.grasp()
                cmd = alignment_command(measured, desired, .0025)
                action = pose_action(cmd, .028)
                self.record.step(action, action, "recover_alignment")
                error = np.linalg.norm(self.tool()[:3, 3] - self.grasp()[:3, 3])
                settled = settled + 1 if error < .004 else 0
                if settled >= round(.25 * self.hz):
                    break
            else:
                raise EpisodeRejected(f"grasp feedback did not realign, residual {error:.4f} m")
            self.record.events["recovered_error_m"] = float(error)
        grasp = self.grasp()
        self.hold(grasp, 0., "grasp_knob", 2.)
        if min(self.record.knob_contact_n) < 3.:
            raise EpisodeRejected("failed to establish bilateral grasp")
        # Use the last commanded loaded pose as the next segment's start
        # to keep the stored contact preload through unlock, pull and hold.
        command = grasp.copy()
        acceptance = self.spec["acceptance_semantics"]
        for angle in (45., 47., 49., 51.):
            target = grasp.copy()
            target[:3, :3] = grasp[:3, :3] @ Rotation.from_euler("x", -angle, degrees=True).as_matrix()
            self.move(target, 0., "unlock", 3. if angle == 45. else .8, start=command)
            command = target
            _, handle, latch = self.record.door
            if min(self.record.knob_contact_n) < 3.:
                raise EpisodeRejected("knob contact lost under unlock torque")
            if np.degrees(handle) >= acceptance["unlock_actuator_angle_deg"] and latch >= acceptance["unlock_latch_retract_m"]:
                break
        else:
            raise EpisodeRejected("loaded twist failed to retract latch")
        for _ in range(20):
            angle = np.degrees(self.record.door[0])
            delta = min(3., 32. - angle)
            if delta <= .15:
                break
            center = (self.mount_inverse @ self.body_pose("door", self.panel_body))[:3, 3]
            rot = Rotation.from_euler("z", -delta, degrees=True).as_matrix()
            target = command.copy()
            target[:3, 3] = center + rot @ (command[:3, 3] - center)
            target[:3, :3] = rot @ command[:3, :3]
            self.move(target, 0., "pull", 1.8, start=command)
            command = target
            if min(self.record.knob_contact_n) < 3. or np.degrees(self.record.door[0]) < angle + .1:
                raise EpisodeRejected("lost knob contact or hinge did not advance under load")
        self.hold(command, 0., "hold", self.session.control.hold_steps / self.hz)
