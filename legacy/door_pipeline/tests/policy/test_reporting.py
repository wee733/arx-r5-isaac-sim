# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""A policy can fail before executing its first command and still needs a report."""

import json
import subprocess
import sys
from pathlib import Path


def test_zero_step_joint_limit_failure_produces_an_honest_report(tmp_path):
    summary = {
        'completed': 1, 'requested': 1, 'successes': 0, 'evaluation_complete': True,
        'episodes': [{'scenario': {'name': 'initial_limit'}, 'result': {
            'status': 'completed', 'steps': 0, 'success': False,
            'stop_reason': 'predicted_joint_limit', 'physical_metrics': {},
        }}],
    }
    (tmp_path / 'summary.json').write_text(json.dumps(summary))
    script = Path(__file__).resolve().parents[2] / 'scripts/door/policy/report.py'
    completed = subprocess.run([sys.executable, str(script), str(tmp_path)],
                               capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    audit = json.loads((tmp_path / 'artifact_audit.json').read_text())
    assert audit[0]['frames'] == 0
    assert audit[0]['artifact_status'] == 'no_executed_steps'
    report = (tmp_path / '报告.md').read_text()
    assert 'predicted_joint_limit' in report
    assert 'overview.mp4' not in report
