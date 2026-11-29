"""Native Isaac Lab recorder terms; import after Kit startup."""

from .recorders import (
    capture_pre_step,
    capture_post_step,
    capture_joint_target_substep,
    reset_recording,
)
from isaaclab.managers import RecorderTerm, RecorderTermCfg
from isaaclab.utils import configclass


class ArxPreActionRecorder(RecorderTerm):
    def record_pre_step(self):
        return capture_pre_step(self._env)


class ArxPostStepRecorder(RecorderTerm):
    def record_post_physics_decimation_step(self):
        capture_joint_target_substep(self._env)
        return None, None

    def record_post_step(self):
        return capture_post_step(self._env)

    def record_post_reset(self, env_ids):
        reset_recording(self._env, env_ids)
        return None, None


@configclass
class ArxPreActionRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = ArxPreActionRecorder


@configclass
class ArxPostStepRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = ArxPostStepRecorder
