# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Dependency boundaries, without importing AutoData or starting a simulator."""
import os
import shlex
import subprocess

from arx_door.autodata import AUTODATA_COMMIT, DEPENDENCY, PROJECT_ROOT, source_checkouts
from arx_door.autodata import preflight


def git(path, *args):
    return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()


def new_repo(path):
    path.mkdir()
    git(path, 'init', '-q')
    git(path, '-c', 'user.name=Dependency Test', '-c', 'user.email=test@example.invalid',
        'commit', '-q', '--allow-empty', '-m', 'fixture')
    return git(path, 'rev-parse', 'HEAD')


def test_lock_matches_parent_gitlink_and_nested_git_trees():
    entry = git(PROJECT_ROOT, 'ls-files', '--stage', '--', DEPENDENCY['source']['path']).split()
    assert entry[:2] == ['160000', AUTODATA_COMMIT]
    checkouts = source_checkouts()
    for (_, parent, _), (_, child, expected) in zip(checkouts, checkouts[1:]):
        entry = git(parent, 'ls-tree', 'HEAD', '--', str(child.relative_to(parent))).split()
        assert entry[:3] == ['160000', 'commit', expected]
    assert preflight.checkout_evidence()['source_ready']


def test_missing_submodules_never_inherit_parent_git_head(tmp_path):
    parent = tmp_path / 'project'
    new_repo(parent)
    root = parent / 'third_party/AutoData'
    for _, path, _ in source_checkouts(root):
        path.mkdir(parents=True, exist_ok=True)
    report = preflight.checkout_evidence(root)
    assert not report['source_ready']
    assert all(pin['actual'] is None for pin in report['pins'].values())


def test_vendor_untracked_code_is_rejected(tmp_path, monkeypatch):
    root = tmp_path / 'vendor'
    commit = new_repo(root)
    monkeypatch.setattr(preflight, 'source_checkouts', lambda _: (('autodata', root, commit),))
    assert preflight.checkout_evidence(root)['source_ready']
    (root / 'local_extension.py').write_text('unexpected = True\n')
    report = preflight.checkout_evidence(root)
    assert not report['source_ready']
    assert 'local changes' in report['problems'][0]


def test_foreign_image_tag_does_not_count_as_pinned_runtime(monkeypatch):
    monkeypatch.setattr(preflight, 'checkout_evidence', lambda _: {'pins': {}, 'problems': []})

    def command(argv):
        if argv[0] == 'nvidia-smi':
            return '24000, 1000'
        return 'image-id' if argv[-1] == '{{.Id}}' else 'wrong-revision'

    monkeypatch.setattr(preflight, '_command', command)
    report = preflight.runtime_evidence()
    assert report['docker_image_available']
    assert not report['ready_for_simulation']
    assert any('revision label' in problem for problem in report['problems'])


def test_official_preview_requires_no_arx_assets_and_never_runs_docker(tmp_path):
    nvidia = tmp_path / 'nvidia-smi'
    nvidia.write_text('#!/bin/sh\nprintf "12.0\\n"\n')
    nvidia.chmod(0o755)
    docker = tmp_path / 'docker'
    docker.write_text('#!/bin/sh\nexit 99\n')
    docker.chmod(0o755)
    env = dict(os.environ, PATH=f'{tmp_path}:{os.environ["PATH"]}')
    result = subprocess.run(['bash', str(PROJECT_ROOT / 'scripts/door/autodata/run_container.sh'),
                             '--official'], env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert DEPENDENCY['runtime']['image'] in result.stdout
    command = shlex.split(next(line for line in result.stdout.splitlines() if line.startswith('docker run ')))
    assert any('dst=/workspaces/arx,readonly' in arg for arg in command)
    assert not any('dst=/reference/autodata' in arg or 'dst=/assets/arx_model' in arg for arg in command)
    assert command[command.index('--workdir') + 1] == '/workspaces/autodata'
    assert any('dst=/workspaces/autodata/scripts,readonly' in arg for arg in command)
    assert any('dst=/workspaces/autodata/datasets,readonly' in arg for arg in command)
    assert any('/.cache' in arg for arg in command)


def test_noninteractive_runner_keeps_command_arguments_and_checks_image(tmp_path):
    import json
    tools = tmp_path / 'tools'
    tools.mkdir()
    nvidia = tools / 'nvidia-smi'
    nvidia.write_text('#!/bin/sh\nprintf "12.0\\n"\n')
    nvidia.chmod(0o755)
    invocation = tmp_path / 'invocation.json'
    docker = tools / 'docker'
    pins = {name: pin for name, _, pin in source_checkouts()}
    docker.write_text('#!/usr/bin/env python3\nimport json,sys\n'
                      f'pins={pins!r}\n'
                      'if sys.argv[1:3] == ["image", "inspect"]:\n'
                      ' print(next(pin for name,pin in pins.items() if "arx."+name+"_commit" in sys.argv[-1]))\n'
                      'elif sys.argv[1] == "run":\n'
                      f' open({str(invocation)!r},"w").write(json.dumps(sys.argv[1:]))\n'
                      'else: raise SystemExit(99)\n')
    docker.chmod(0o755)
    env = dict(os.environ, PATH=f'{tools}:{os.environ["PATH"]}')
    command = ['/isaac-sim/python.sh', '-c', 'print("argument with spaces")']
    completed = subprocess.run(['bash', str(PROJECT_ROOT / 'scripts/door/autodata/run_container.sh'),
                                '--output', str(tmp_path / 'outputs'), '--exec', *command],
                               env=env, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stderr
    argv = json.loads(invocation.read_text())
    assert '-it' not in argv
    assert argv[-len(command):] == command
