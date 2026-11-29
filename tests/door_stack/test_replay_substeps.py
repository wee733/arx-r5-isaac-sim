import hashlib
from io import BytesIO

import numpy as np
import pytest

from door_stack.contracts.pose_codec import decode
from door_stack.contracts.replay_substeps import metrics, raw_knob_hold, verify_sidecar, write_sidecar


def signals():
    # The first gap opens at tick 3. One finger drops only on tick 6, between actions.
    door = np.zeros((8, 3))
    door[2:, 0] = np.deg2rad(32)
    contacts = np.zeros((8, 2, 2, 3))
    contacts[:, :, 0, 0] = [4, -4]
    contacts[5, 0, 0, 0] = 2.9
    wire = np.zeros((2, 7), np.float32)
    content = BytesIO()
    np.save(content, wire, allow_pickle=False)
    digest = hashlib.sha256(content.getvalue()).hexdigest()
    raw = dict(wire_action=wire, input_action=decode(wire), tick=np.arange(1, 9),
               arm_velocity=np.zeros((8, 6)), door_joint_pos=door, finger_contacts=contacts,
               camera_clearance=np.full(8, .04), arm_contacts=np.zeros((8, 2, 3)))
    hold = dict(samples=8, first_gap_tick=3, first_loss_tick=6)
    outcome = dict(frames=2, passed=False, physical=dict(knob_hold_120hz=hold))
    return raw, digest, outcome


def test_120hz_loss_between_valid_policy_endpoints(tmp_path):
    raw, digest, outcome = signals()
    recording = "a" * 64
    receipt = write_sidecar(tmp_path, raw, 30, recording, digest, outcome)
    assert not receipt["passed"]
    assert receipt["first_failure_tick"] == 6
    assert receipt["knob_hold_120hz"] == dict(samples=8, first_gap_tick=3, first_loss_tick=6)
    assert verify_sidecar(tmp_path, source_sha256=recording, wire_sha256=digest) == receipt
    with pytest.raises(ValueError, match="identity"):
        verify_sidecar(tmp_path, source_sha256="b" * 64, wire_sha256=digest)
    trace = tmp_path / "replay_120hz.npz"
    with trace.open("ab") as stream:
        stream.write(b"corrupted")
    with pytest.raises(ValueError, match="identity"):
        verify_sidecar(tmp_path, source_sha256=recording, wire_sha256=digest)


def test_missing_substep_nan_negative_and_wrong_export_rejected():
    raw, digest, outcome = signals()
    raw["tick"][3] += 1
    with pytest.raises(ValueError, match="substeps"):
        metrics(raw, 30, digest, outcome)
    with pytest.raises(ValueError, match="wire"):
        metrics(raw, 30, "a" * 64, outcome)
    for force in (np.nan, -1.):
        with pytest.raises(ValueError, match="hinge/finger"):
            raw_knob_hold([.3], [[4., force]])


def test_transient_arm_contact_or_clearance_is_located_at_physics_tick():
    raw, digest, outcome = signals()
    raw["arm_contacts"][2, 1, 2] = 2.1
    raw["camera_clearance"][1] = .009
    row = metrics(raw, 30, digest, outcome)
    assert row["first_failure_tick"] == 2
    assert row["max_arm_contact_n"] == 2.1
