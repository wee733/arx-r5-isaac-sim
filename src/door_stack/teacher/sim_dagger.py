"""Run a learned policy from reset and continue a measured failure with tactile feedback."""
from collections import deque
import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from door_stack.contracts.policy_rpc import PolicyRPC
from door_stack.contracts.pose_codec import decode
from door_stack.contracts.takeover import LOADED_REASONS, OPEN_M
from .feedback_expert import EpisodeRejected, pose_action


def failure_case(trace, hz):
    """Evaluate measured post-action translation, finger opening and bilateral knob force."""
    error, opening, min_force = trace[-1]
    if error < .012 or min_force >= 3.:
        return None
    if opening <= .014:
        reason = "closed_off_target"
    else:
        window = round(.5 * hz)
        if len(trace) < window or trace[-window][0] - error > .0015:
            return None
        reason = "stalled_off_target"
    return dict(reason=reason, policy_frames=len(trace), residual_m=error, measured_finger_m=opening,
                min_knob_force_n=min_force)


class LearnedApproach:
    def __init__(self, rpc, control):
        self.rpc, self.control = rpc, control
        self.buffers = [deque(maxlen=2), deque(maxlen=2)]
        self.frame = 0
        self.requests = []

    def __call__(self, stamp, state, wrist, ego):
        for buffer, pixels in zip(self.buffers, (wrist, ego), strict=True):
            if not buffer:
                buffer.append(pixels.copy())
            buffer.append(pixels.copy())
        slot = self.frame % self.control.replan_steps
        if slot == 0:
            wrist_history, ego_history = (np.stack(buf) for buf in self.buffers)
            self.chunk = self.rpc.infer(stamp, state, wrist_history, ego_history)
            self.requests.append(dict(timestamp_s=stamp, state_sha256=hashlib.sha256(state).hexdigest(),
                wrist_sha256=hashlib.sha256(wrist_history).hexdigest(), ego_sha256=hashlib.sha256(ego_history).hexdigest()))
        self.last_raw = self.chunk[slot].copy()
        if self.last_raw[6] not in (0., OPEN_M):
            raise ValueError(f"online DAgger requires a binary policy gripper, got {self.last_raw[6]}")
        self.frame += 1
        return decode(self.last_raw[None])[0]


def centered_command(measured, desired):
    """Center the open fingers in the plane perpendicular to the insertion axis."""
    result = measured.copy()
    delta = desired[:3, 3] - measured[:3, 3]
    axis = desired[:3, 0]
    axial = float(axis @ delta)
    transverse = delta - axial * axis
    advance = transverse if axial > .008 and np.linalg.norm(transverse) > .002 else delta
    travel = np.linalg.norm(advance)
    if travel > .0014:
        advance *= .0014 / travel
    result[:3, 3] += advance
    attitude = Rotation.from_matrix(measured[:3, :3])
    offset = (attitude.inv() * Rotation.from_matrix(desired[:3, :3])).as_rotvec()
    angle = np.linalg.norm(offset)
    if angle > np.deg2rad(.35):
        offset *= np.deg2rad(.35) / angle
    result[:3, :3] = (attitude * Rotation.from_rotvec(offset)).as_matrix()
    return result


def center_open_fingers(expert):
    trial = expert.record
    best = np.linalg.norm(expert.tool()[:3, 3] - expert.grasp()[:3, 3])
    frames_remaining = 7 * expert.hz
    settled = 0
    while frames_remaining:
        measured, desired = expert.tool(), expert.grasp()
        action = pose_action(centered_command(measured, desired), OPEN_M)
        trial.step(action, action, "recover_alignment")
        if trial.first_failure is not None:
            raise EpisodeRejected("physical safety threshold failed during learned-policy recovery")
        error = np.linalg.norm(expert.tool()[:3, 3] - expert.grasp()[:3, 3])
        settled = settled + 1 if error < .004 else 0
        if settled >= round(.25 * expert.hz):
            return float(error)
        # Two sequential motions may both be advancing after seven seconds.
        # Only a new 1.5 mm net gain can renew the stall window.
        frames_remaining -= 1
        if best - error >= .0015:
            best = error
            frames_remaining = 7 * expert.hz
    raise EpisodeRejected(f"open-finger centering stalled for 7 s, residual {error:.4f} m")


def recover_off_target(expert):
    from door_stack.sim import mdp
    from door_stack.sim.acceptance import as_numpy
    trial = expert.record
    release = pose_action(expert.tool(), OPEN_M)
    for _ in range(3 * expert.hz):
        trial.step(release, release, "reopen")
        if float(as_numpy(mdp.robot_state(expert.env))[0, 6]) >= .026:
            break
    else:
        raise EpisodeRejected("fingers did not reopen at the measured off-target pose")
    if np.linalg.norm(expert.tool()[:3, 3] - expert.grasp()[:3, 3]) > .12:
        # Route a far miss through the collision-checked free-space planner.
        expert.transit()
    trial.events["recovered_error_m"] = center_open_fingers(expert)
    expert.hold(expert.grasp(), .028, "grasp_knob", .8)
    expert.finish_contact()


def run_policy_takeover(expert, socket, checkpoint_id, timeout, reset_seed):
    from .loaded_takeover import continue_loaded
    trial = expert.record
    control = expert.session.control
    rpc = PolicyRPC(socket, control.horizon_steps, timeout, reset_seed)
    try:
        if rpc.checkpoint_id != checkpoint_id:
            raise ValueError("policy checkpoint differs from requested takeover experiment")
        trial.episode.attrs["policy_checkpoint"] = rpc.checkpoint_id
        trial.episode.create_group("policy")
        policy = LearnedApproach(rpc, control)
        for _ in range(60 * expert.hz):
            trial.step(None, None, "policy_control", policy=policy)
            if trial.first_failure is not None:
                raise EpisodeRejected(f"policy violated strict physics: {trial.first_failure}")
            if trial.online_first_trigger is not None:
                _, reason = trial.online_first_trigger
                break
            if trial.hold_steps >= control.hold_steps:
                raise EpisodeRejected("policy completed task without an intervention")
        else:
            raise EpisodeRejected("no measured recoverable policy failure within 60 seconds")
        trial.events["takeover"] = dict(reason=reason, frame=len(trial.input), checkpoint=checkpoint_id,
                                        offset_mount_xyz_m=trial.online_trace[-1][:3].tolist(),
                                        rpc_requests=policy.requests)
    finally:
        rpc.close()
    if reason in LOADED_REASONS:
        continue_loaded(expert, stable=True)
    else:
        trial.events["offset_error_m"] = float(np.linalg.norm(trial.online_trace[-1][:3]))
        recover_off_target(expert)
