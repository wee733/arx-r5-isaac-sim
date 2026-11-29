# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Guard replay physics and the migration away from the host simulation venv."""
import json
from types import SimpleNamespace

import pytest

from arx_door.autodata import runtime


@pytest.mark.parametrize('physics', ('source_cpu', 'lab_default'))
def test_replay_keeps_generation_physics_and_relative_assets(tmp_path, physics):
    run = tmp_path / 'runs' / 'one'
    run.mkdir(parents=True)
    (run / 'run.json').write_text(json.dumps({'assets': '../../assets/manifest.json', 'physics': physics}))
    assets, selected = runtime.replay_inputs(run)
    assert assets == tmp_path / 'assets/manifest.json'
    assert selected == physics


def test_replay_refuses_missing_physics_instead_of_guessing(tmp_path):
    (tmp_path / 'run.json').write_text('{"assets": "manifest.json"}')
    with pytest.raises(KeyError, match='physics'):
        runtime.replay_inputs(tmp_path)


def test_host_runtime_is_rejected_with_container_command(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'PYTHON', tmp_path / 'absent-python')
    with pytest.raises(RuntimeError, match='run_container.sh --exec'):
        runtime.simulation_environment()


def test_container_does_not_accept_wrong_import_tree(tmp_path, monkeypatch):
    python = tmp_path / 'python.sh'
    python.touch()
    monkeypatch.setattr(runtime, 'PYTHON', python)
    for name, _, pin in runtime.source_checkouts():
        monkeypatch.setenv(f'ARX_{name.upper()}_COMMIT', pin)
    monkeypatch.setattr(runtime.importlib.util, 'find_spec',
                        lambda _: SimpleNamespace(origin='/old-host/isaaclab/__init__.py'))
    with pytest.raises(RuntimeError, match='not loaded from the pinned image'):
        runtime.runtime_provenance()


@pytest.mark.parametrize('physics', ('source_cpu', 'lab_default'))
def test_replay_launcher_preserves_long_episode_and_generation_acceptance(tmp_path, monkeypatch, physics):
    import importlib.util
    import sys
    import h5py
    import numpy as np
    from arx_door.autodata import PROJECT_ROOT

    spec = importlib.util.spec_from_file_location('arx_replay_check', PROJECT_ROOT / 'scripts/door/policy/replay_check.py')
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    run, output = tmp_path / 'run', tmp_path / 'check'
    run.mkdir()
    (run / 'run.json').write_text(json.dumps({'assets': 'manifest.json', 'physics': physics}))
    with h5py.File(run / 'accepted.hdf5', 'w') as file:
        file['data/demo_0/actions'] = np.zeros((3000, 8), dtype=np.float32)
    monkeypatch.setattr(sys, 'argv', ['replay_check', str(run), '--output', str(output)])
    monkeypatch.setattr(script, 'simulation_environment', lambda: {})

    def rollout(argv, **kwargs):
        assert argv[argv.index('--physics') + 1] == physics
        assert argv[argv.index('--max-steps') + 1] == '3000'
        assert argv[argv.index('--success-hold-steps') + 1] == '1'
        assert argv[0] == '/isaac-sim/python.sh'
        directory = tmp_path / 'check/000_run_demo_0/rollout'
        directory.mkdir()
        (directory / 'result.json').write_text(json.dumps({'status': 'completed', 'success': True, 'steps': 3000}))
        return 0

    monkeypatch.setattr(script.subprocess, 'call', rollout)
    assert script.main() == 0
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['episodes'][0]['physics'] == physics
