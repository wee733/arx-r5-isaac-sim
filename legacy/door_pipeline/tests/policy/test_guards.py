# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""Deployable gripper gate and stage prompter."""

import numpy as np

from arx_door.policy.contract import observation
from arx_door.policy.guards import GRIPPER_CLOSED_M, GRIPPER_OPEN_M, GripperGate, RuleStagePrompter


def test_gate_ignores_midair_partial_closure_and_debounces():
    gate = GripperGate()
    # The first checkpoint's mid-air predictions: 14 to 21 mm.
    assert {gate(value) for value in (0.0204, 0.014, 0.0209, 0.0213)} == {GRIPPER_OPEN_M}
    assert [gate(0.004) for _ in range(3)] == [GRIPPER_OPEN_M, GRIPPER_OPEN_M, GRIPPER_CLOSED_M]
    # A brief open spike while holding does not release the knob.
    assert {gate(0.028) for _ in range(14)} == {GRIPPER_CLOSED_M}
    assert gate(0.001) == GRIPPER_CLOSED_M
    assert [gate(0.028) for _ in range(15)][-1] == GRIPPER_OPEN_M


def run(prompter, gate, rows):
    stages = []
    for state, command in rows:
        gate(command)
        stage, missed = prompter.update(state, command, gate.closed)
        stages.append((stage, missed))
    return stages


def state(width, wrist=0.0):
    return np.array([0, 1, 1, 0, 0, wrist, width])


def test_prompter_follows_grasp_unlock_open_from_robot_signals():
    gate, prompter = GripperGate(), RuleStagePrompter()
    rows = [(state(0.028), 0.028)] * 5                      # approach
    rows += [(state(0.0279), 0.0270)] * 2                   # starts closing
    rows += [(state(0.027 - 0.0001 * k), 0.005) for k in range(5)]
    rows += [(state(0.0264), 0.0)] * 12                     # blocked by the knob, settled
    rows += [(state(0.0264, -0.05 * k), 0.0) for k in range(20)]  # wrist turns the knob
    stages = [stage for stage, _ in run(prompter, gate, rows)]
    assert stages[4] == 0 and stages[6] == 1
    assert 2 in stages and stages[-1] == 3
    first_open = stages.index(3)
    assert abs(rows[first_open][0][5]) >= 0.79


def test_closing_on_air_is_reported_as_a_missed_grasp():
    gate, prompter = GripperGate(), RuleStagePrompter()
    rows = [(state(0.028), 0.0)] * 3 + [(state(0.004), 0.0)] * 12
    results = run(prompter, gate, rows)
    first = next(index for index, (_, missed) in enumerate(results) if missed)
    assert results[first][0] == 0
    gate.force_open()
    assert run(prompter, gate, [(state(0.028), 0.028)] * 5)[-1] == (0, False)


def test_observation_carries_every_view_and_the_configured_language_key():
    wrist = np.zeros((480, 640, 3), np.uint8)
    ego = np.full((480, 640, 3), 7, np.uint8)
    obs = observation({'wrist': wrist, 'ego': ego}, np.full(7, 0.01, np.float32), 'Turn it.',
                      language_key='annotation.human.stage_description')
    assert set(obs['video']) == {'wrist', 'ego'}
    assert obs['video']['ego'][0, 0, 0, 0, 0] == 7
    assert obs['language'] == {'annotation.human.stage_description': [['Turn it.']]}
