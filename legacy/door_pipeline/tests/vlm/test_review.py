# Copyright 2026 wee733
# SPDX-License-Identifier: Apache-2.0
"""VLM review: keyframes, strict parsing and triage; no network access."""

import json

import numpy as np
import pytest

from arx_door.vlm.review import (
    OpenAICompatibleClient,
    build_prompt,
    contact_sheet,
    keyframes,
    parse_review,
    triage,
)


def test_keyframes_cover_every_stage_boundary_and_the_end():
    stage = np.array([0] * 5 + [1] * 3 + [2] * 4 + [3] * 6)
    assert keyframes(stage, len(stage)) == [0, 4, 5, 7, 8, 11, 12, 17]
    assert keyframes(None, 100, uniform=3) == [0, 49, 99]


def test_reply_parsing_accepts_wrapped_json_and_rejects_unknown_labels():
    reply = 'Here you go:\n' + json.dumps({'verdict': 'fail', 'failure_mode': 'missed_grasp',
                                           'stages': {}, 'visual_defects': []})
    assert parse_review(reply)['failure_mode'] == 'missed_grasp'
    with pytest.raises(ValueError):
        parse_review(json.dumps({'verdict': 'probably', 'failure_mode': 'none'}))
    with pytest.raises(ValueError):
        parse_review(json.dumps({'verdict': 'pass', 'failure_mode': 'gremlins'}))
    with pytest.raises(ValueError):
        parse_review('no json here')


def test_triage_never_overrides_physics():
    passing = {'verdict': 'pass', 'visual_defects': []}
    assert triage(passing, True) == 'consistent'
    assert triage(passing, False) == 'human_review'
    assert triage({'verdict': 'pass', 'visual_defects': ['finger clips knob']}, True) == 'human_review'
    assert triage({'verdict': 'uncertain', 'visual_defects': []}, True) == 'human_review'
    assert triage(passing, None) == 'vlm_only'


def test_sheet_and_prompt_are_self_describing():
    jpeg = contact_sheet([('f0 wrist approach', np.zeros((48, 64, 3), np.uint8))] * 3, columns=2,
                         tile_width=64)
    assert jpeg[:2] == b'\xff\xd8'
    prompt = build_prompt('Open the door.', ['wrist', 'ego'])
    assert 'approach, grasp, unlock, open' in prompt and 'missed_grasp' in prompt


def test_client_requires_an_explicit_model_and_key(monkeypatch):
    with pytest.raises(ValueError):
        OpenAICompatibleClient('https://example.invalid/v1', '')
    monkeypatch.delenv('DOOR_VLM_API_KEY', raising=False)
    client = OpenAICompatibleClient('https://example.invalid/v1', 'some-model')
    with pytest.raises(RuntimeError, match='DOOR_VLM_API_KEY'):
        client.complete('prompt', b'\xff\xd8')
