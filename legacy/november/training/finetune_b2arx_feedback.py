"""Run the project's audited full GR00T trainer with equal parent and corrective dataset sampling."""
import copy
import json
import os
from pathlib import Path
import runpy

from gr00t.experiment import experiment

original_run = experiment.run


def feedback_mix(config):
    parent = config.data.datasets[0]
    extra = copy.deepcopy(parent)
    extra.dataset_paths = [os.environ['B2ARX_FEEDBACK_DATA']]
    parent.mix_ratio = extra.mix_ratio = .5
    config.data.datasets = [parent, extra]
    config.data.ds_weights_alpha = None
    path = Path(os.environ['B2ARX_EVIDENCE']) / 'feedback_mix.json'
    path.write_text(json.dumps([dict(paths=d.dataset_paths, mix_ratio=d.mix_ratio)
                                for d in config.data.datasets], indent=2))
    return original_run(config)


if __name__ == '__main__':
    experiment.run = feedback_mix
    runpy.run_path(os.environ['B2ARX_OFFICIAL_LAUNCH'], run_name='__main__')
