"""Floating workcell recorders for the native AutoData generator."""

import numpy as np
import torch

from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg
from isaaclab.managers import RecorderTerm, RecorderTermCfg
from isaaclab.utils import configclass

from door_stack.sim.acceptance import acceptance_state, as_numpy
from door_stack.sim.b2arx_stability import Stability
from door_stack.sim.recorders import read_physical_state


class FloatingPhysicsRecorder(RecorderTerm):
    """Latch support and arm safety at 120 Hz and physical task progress at control rate."""

    def record_post_reset(self, env_ids):
        env = self._env
        if not hasattr(env, "support_monitors"):
            env.support_monitors = [None] * env.num_envs
        ids = range(env.num_envs) if env_ids is None else as_numpy(env_ids)
        for index in ids:
            monitor = Stability(env, int(index))
            monitor.start()
            env.support_monitors[index] = monitor
        return None, None

    def record_pre_step(self):
        self.substep_calls = 0
        return None, None

    def _sample_completed_substep(self):
        env = self._env
        state = read_physical_state(env)
        acceptance_state(env).observe_safety(
            None, state["arm_contacts"], state["camera_clearance"]
        )
        for monitor in env.support_monitors:
            monitor.observe(monitor.snapshot())

    def record_post_physics_decimation_step(self):
        # Lab refreshes scene data immediately AFTER this callback. The second
        # callback sees the first updated substep, and post_step sees the last.
        if self.substep_calls:
            self._sample_completed_substep()
        self.substep_calls += 1
        return None, None

    def record_post_step(self):
        if self.substep_calls != self._env.cfg.decimation:
            raise RuntimeError("missing individual floating-base PhysX substep callbacks")
        self._sample_completed_substep()
        env = self._env
        state = read_physical_state(env)
        acceptance = acceptance_state(env)
        acceptance.update(
            None,
            state["door_joint_pos"],
            state["finger_contacts"],
            state["arm_contacts"],
            state["camera_clearance"],
            panel_normal=state["panel_pose"][:, :3, 1],
        )
        summaries = [monitor.summary() for monitor in env.support_monitors]
        evidence = {
            **state,
            "door_accepted": acceptance.accepted(),
            "support_accepted": [s["accepted"] for s in summaries],
            "support_samples": [s["samples"] for s in summaries],
        }
        for key in summaries[0]["metrics"]:
            evidence[key] = [s["metrics"][key] for s in summaries]
        return "obs/floating_physics", {
            key: torch.as_tensor(np.asarray(v), device=env.device) for key, v in evidence.items()
        }


@configclass
class FloatingPhysicsRecorderCfg(RecorderTermCfg):
    class_type = FloatingPhysicsRecorder


@configclass
class FloatingRecordersCfg(ActionStateRecorderManagerCfg):
    physics = FloatingPhysicsRecorderCfg()


def passed(env):
    support = [monitor.summary()["accepted"] for monitor in env.support_monitors]
    return torch.as_tensor(acceptance_state(env).accepted() & support, device=env.device)
