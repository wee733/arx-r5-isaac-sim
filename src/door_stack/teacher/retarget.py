"""Retarget the recorded transit endpoint. The continuous expert owns contact and recovery."""
from pathlib import Path

from autodata_core import DataGenerator
from autodata_core.algorithms import MimicGen
from autodata_interfaces.datastream import Datastream
from autodata_interfaces.embodiments import embodiment_adapter_from_dict
from door_stack.autodata_plugin.embodiment import descriptor
from autodata_interfaces.tasks.task_descriptor import TaskDescriptor

import numpy as np


def pregrasp(env, annotated: Path, configs: Path):
    task = TaskDescriptor.from_yaml(str(configs / "tasks/arx_door_knob_hold_open.yaml"))
    adapter = embodiment_adapter_from_dict(descriptor(configs / "embodiments/arx_r5a.yaml", env.cfg.asset_bindings))
    stream = Datastream(env, task, adapter, source_dataset_path=str(annotated), uses_start_signals=True)
    generator = DataGenerator(stream, MimicGen())
    (eef,) = task.get_eef_names()
    selected = {eef: None}
    boundaries = {name: np.asarray(indices) for name, indices in stream.subtask_boundaries.items()}
    segment = generator.generate_eef_subtask_trajectory(0, eef, 0, boundaries, {}, selected)
    return segment[0].pose.detach().cpu().numpy()
