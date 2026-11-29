"""Per-step physics, pre-action images and expert labels for one arm trial."""
from collections import defaultdict
import io
import json

import h5py
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from door_stack.contracts.pose_codec import decode, encode
from door_stack.contracts.takeover import LOADED_REASONS, OPEN_M, recorded_open_stall, trigger

def append(group, key, value):
    data = np.asarray(value)
    if key not in group:
        group.create_dataset(key, shape=(0, *data.shape), maxshape=(None, *data.shape),
                             chunks=True, dtype=data.dtype)
    dataset = group[key]
    size = len(dataset)
    dataset.resize(size + 1, axis=0)
    dataset[size] = data


def append_camera(group, key, pixels):
    data = np.ascontiguousarray(pixels)
    if data.ndim != 3 or data.shape[-1] != 3 or data.dtype != np.uint8 or np.ptp(data) == 0:
        raise ValueError(f"invalid {key} RGB frame")
    if key not in group:
        dataset = group.create_dataset(key, shape=(0,), maxshape=(None,), chunks=True,
                                       dtype=h5py.vlen_dtype(np.uint8))
        dataset.attrs.update(encoding="jpeg", height=data.shape[0], width=data.shape[1])
    buffer = io.BytesIO()
    Image.fromarray(data).save(buffer, "JPEG", quality=90)
    dataset = group[key]
    size = len(dataset)
    dataset.resize(size + 1, axis=0)
    dataset[size] = np.frombuffer(buffer.getvalue(), dtype=np.uint8)


class Trial:
    def __init__(self, env, session, episode, rgb, replay=False, *, floating=False):
        from door_stack.sim.acceptance import acceptance_state
        self.env, self.session, self.episode = env, session, episode
        self.rgb, self.replay = rgb, replay
        self.floating = floating
        self.strict = acceptance_state(env)
        self.events, self.phases, self.input, self.joints, self.velocities = {}, [], [], [], []
        self.recovery_rows = []
        self.replay_substeps = defaultdict(list)
        self.phase_names = json.loads(episode.attrs["phase_names"])
        self.policy_trace = []
        self.online = "online" in episode
        self.online_trace = []
        self.online_first_trigger = None
        if self.online:
            self.open_stall_s = recorded_open_stall(episode["online"])
        self.first_failure = None
        self.hold_steps = 0
        self.last_phase = None

    def command_pose(self):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_rotvec(self.last_wire[3:6].astype(float)).as_matrix()
        pose[:3, 3] = self.last_wire[:3]
        return pose

    def prepare_rgb(self):
        from door_stack.sim.camera_rig import prepare_rgb
        self.events["camera_readiness"] = prepare_rgb(self.env, self.session)

    def step(self, executed, expert, phase, *, policy=None):
        from door_stack.sim.acceptance import as_numpy
        from door_stack.sim.recorders import _body_pose, capture_pre_step

        if phase != self.last_phase:
            self.phases.append({"name": phase, "start_frame": len(self.input)})
            print(f"PHASE {phase} frame={len(self.input)}", flush=True)
            self.last_phase = phase
        step = self.session
        mount = np.linalg.inv(_body_pose(self.env, "robot", "arm_mount")[0])
        tool = mount @ _body_pose(self.env, "robot", "end_effector")[0]
        goal = self.read_grasp_target()
        if phase == "recover_alignment":
            error = goal[:3, 3] - tool[:3, 3]
            correction = executed[:3] - tool[:3, 3]
            self.recovery_rows.append([float(np.linalg.norm(error)), float(error @ correction), float(-error[2])])
        if not self.replay:
            group = self.episode["obs_pre"]
            append(group, "grasp_target_mount", goal)
            sensed = as_numpy(self.env.cfg.observations.policy.joint_pos.func(self.env))[0]
            state = np.r_[tool[:3, 3], Rotation.from_matrix(tool[:3, :3]).as_rotvec(), sensed[6], sensed[:6]]
            append(group, "state", state.astype("float32"))
            append(group, "timestamp_s", step.tick / step.control.physics_hz)
            append(group, "object_pose_mount", mount @ _body_pose(self.env, "door", "root")[0])
            if self.rgb:
                _, obs = capture_pre_step(self.env)
                for camera in ("wrist", "ego"):
                    append_camera(group, camera + "_rgb", as_numpy(obs[camera + "_rgb"])[0])
                    frame = as_numpy(self.env.scene.sensors[camera + "_camera"].frame)[0]
                    append(group, camera + "_frame_id", int(frame))
                if policy is not None:
                    executed = policy(step.tick / step.control.physics_hz, state.astype("float32"),
                                      as_numpy(obs["wrist_rgb"])[0], as_numpy(obs["ego_rgb"])[0])
                    append(self.episode["policy"], "frame", len(self.input))
                    append(self.episode["policy"], "raw_action", policy.last_raw)
            if self.online:
                if expert is not None and not np.array_equal(executed, expert):
                    raise ValueError("online teacher label differs from the proposed physical action")
                self.last_wire = policy.last_raw if policy is not None else encode(executed[None])[0]
                if self.last_wire[6] not in (0., OPEN_M):
                    raise ValueError("online training requires a two-position wire gripper")
                append(self.episode["online"], "wire_action", self.last_wire)
                executed = decode(self.last_wire[None])[0]
                if expert is not None:
                    expert = executed
            append(self.episode, "executed_action", executed)
            valid = phase != "grasp_offset" and np.array_equal(executed, expert)
            append(self.episode, "expert_recovery_action", expert if valid else np.full(8, np.nan, dtype=np.float32))
            append(self.episode, "phase_id", self.phase_names.index(phase))
            append(self.episode, "expert_label_valid", valid)
            append(self.episode, "recovery_label_valid", phase in ("recover_alignment", "loaded_unlock", "reopen"))

        if self.replay and self.online:
            self.last_wire = self.episode["online/wire_action"][len(self.input)]
        ticks, doors, fingers = [], [], []

        def observe(tick, physical):
            ticks.append(tick)
            doors.append(physical["door_joint_pos"][0].copy())
            fingers.append(np.linalg.norm(physical["finger_contacts"][0, :, 0], axis=-1))
            self.strict.observe_knob_tick(0, tick, doors[-1][0], fingers[-1])
            if tick % step.control.substeps:
                self.strict.observe_safety([0], physical["arm_contacts"], physical["camera_clearance"])
            if self.replay or phase == "policy_prefix":
                self.replay_substeps["tick"].append(tick)
                self.replay_substeps["door_joint_pos"].append(doors[-1])
                self.replay_substeps["finger_contacts"].append(physical["finger_contacts"][0].copy())
                self.replay_substeps["arm_contacts"].append(physical["arm_contacts"][0].copy())
                self.replay_substeps["camera_clearance"].append(float(physical["camera_clearance"].reshape(-1)[0]))

        samples, post = step.execute(executed, substep_observer=observe)
        if not self.replay and "policy" in self.episode:
            group = self.episode["policy"]
            append(group, "actuator_frame", len(self.input))
            append(group, "ik_joint_target_rad", [sample[1] for sample in samples])
            append(group, "position_target_rad", [sample[2] for sample in samples])
        self.door = np.asarray(doors[-1])
        self.knob_contact_n = fingers[-1]
        self.frame_finger_forces = np.asarray(fingers)
        if phase == "policy_approach":
            tool = mount @ _body_pose(self.env, "robot", "end_effector")[0]
            residual = float(np.linalg.norm(self.read_grasp_target()[:3, 3] - tool[:3, 3]))
            grip = float(as_numpy(self.env.cfg.observations.policy.joint_pos.func(self.env))[0, 6])
            self.policy_trace.append([residual, grip, float(min(self.knob_contact_n))])
            if not self.replay:
                append(self.episode["policy"], "post_error_grip_min_knob_force", self.policy_trace[-1])
        if phase == "policy_control":
            tool = mount @ _body_pose(self.env, "robot", "end_effector")[0]
            offset = tool[:3, 3] - self.read_grasp_target()[:3, 3]
            grip = float(as_numpy(self.env.cfg.observations.policy.joint_pos.func(self.env))[0, 6])
            sample = np.r_[offset, grip, min(self.knob_contact_n), self.door, executed[7]]
            if not np.isfinite(sample).all():
                raise ValueError("nonfinite post-action takeover measurement")
            self.online_trace.append(sample)
            if self.online_first_trigger is None:
                reason = trigger(self.online_trace, self.session.control.policy_hz, open_stall_s=self.open_stall_s)
                if reason is not None:
                    self.online_first_trigger = len(self.online_trace) - 1, reason
            if not self.replay:
                append(self.episode["policy"], "post_observation", sample)
        velocities = np.stack([row[3] for row in samples])
        peak = np.max(np.abs(velocities))
        self.velocities.append(velocities)
        self.input.append(executed.copy())
        self.joints.append(doors)
        self.strict.update([0], post["door_joint_pos"], post["finger_contacts"], post["arm_contacts"],
                           post["camera_clearance"], panel_normal=post["panel_pose"][:, :3, 1])
        self.hold_steps = self.hold_steps + 1 if self.strict.accepted()[0] else 0
        if not self.replay:
            group = self.episode["post_physics"]
            for key, value in (("timestamp_s", np.array(ticks) / 120), ("arm_velocity", velocities),
                               ("door_joint_pos", doors), ("knob_contact_n", fingers)):
                append(group, key, value)
        if self.online and phase.startswith("loaded_") and (executed[7] != 0 or np.any(self.frame_finger_forces < 3.)):
            from .feedback_expert import EpisodeRejected
            raise EpisodeRejected("online loaded intervention lost bilateral contact")
        if self.floating and step.first_support_failure is not None and self.first_failure is None:
            self.first_failure = {"frame": len(self.input)-1, "phase": phase, "reason": "floating_support",
                                  **step.first_support_failure}
            from .feedback_expert import EpisodeRejected
            raise EpisodeRejected(f"floating support failed at {step.first_support_failure}")
        if self.first_failure is None and (peak > step.control.speed_limit or self.strict.max_arm[0] > 2
                  or self.strict.min_clearance[0] < .01 or self.strict.first_loss[0] >= 0):
            self.first_failure = {"phase": phase, "tick": int(step.tick), "peak_arm_rad_s": float(peak),
                                  "arm_contact_n": float(self.strict.max_arm[0]),
                                  "min_camera_clearance_m": float(self.strict.min_clearance[0]),
                                  "first_hold_loss": int(self.strict.first_loss[0])}

    def result(self, needs_recovery):
        speeds = np.abs(self.velocities).max(axis=2) if self.velocities else np.array([[0.]])
        strict = bool(self.input and self.strict.accepted()[0] and self.first_failure is None and
                      self.hold_steps >= self.session.control.hold_steps)
        if needs_recovery and self.recovery_rows:
            observed = np.asarray(self.recovery_rows)
            material = observed[:, 0] > .005
            self.events.update(recovery_entry_error_m=float(observed[0, 0]),
                               recovery_exit_error_m=float(observed[-1, 0]),
                               recovery_entry_mount_z_m=float(observed[0, 2]),
                               correction_points_toward_target=bool(material.any() and
                                                                    np.all(observed[material, 1] > 0)))
        recovery_verified = bool(needs_recovery and self.recovery_rows and
                                 (self.episode.attrs["disturbance_m"] == 0 or
                                  np.sign(self.events["recovery_entry_mount_z_m"]) == np.sign(self.episode.attrs["disturbance_m"])) and
                                 self.events["recovery_entry_error_m"] > .012 and
                                 self.events["recovery_exit_error_m"] < .004 and
                                 self.events["correction_points_toward_target"])
        if self.policy_trace:
            from .sim_dagger import failure_case
            self.events["policy_failure"] = failure_case(self.policy_trace, self.session.control.policy_hz)
            recovery_verified = recovery_verified and self.events["policy_failure"] is not None
        if self.online and self.online_trace:
            frame, reason = self.online_first_trigger if self.online_first_trigger is not None else (None, None)
            self.events["policy_failure"] = dict(reason=reason, first_frame=frame, open_stall_s=self.open_stall_s,
                                                policy_frames=len(self.online_trace),
                                                offset_mount_xyz_m=self.online_trace[-1][:3].tolist())
            phases = [p["name"] for p in self.phases]
            if reason in LOADED_REASONS:
                recovery_verified = phases == ["policy_control", "loaded_unlock", "loaded_pull", "loaded_hold"]
            elif reason is not None and self.recovery_rows:
                recovery_verified = bool(observed[-1, 0] < .004 and
                                         (not material.any() or np.all(observed[material, 1] > 0)))
            else:
                recovery_verified = False
            recovery_verified = recovery_verified and frame == len(self.online_trace) - 1
        return {"passed": strict and (not needs_recovery or recovery_verified),
                "recovery_passed": strict and recovery_verified, "strict": strict, "frames": len(self.input), "phases": self.phases,
                "events": self.events, "first_failure": self.first_failure,
                "peak_arm_rad_s": float(speeds.max()), "seconds_above_limit": float((speeds > 1).sum() / 120),
                "physical": self.strict.summary(0), "hold_s": self.hold_steps / self.session.control.policy_hz,
                "recovery_requested": needs_recovery}
