import json

import pytest

from door_stack.data.fingerprint import file_digest
from door_stack.data.campaign import order
from training.lerobot_dp_act import cohort


def test_resume_uses_original_cohort_and_rejects_changed_files(tmp_path):
    stations = {"config": {"bounds": {"training": [[-1, 1]] * 3},
                            "narrow_training_radius_m": .006, "rng_seeds": {"training": 3}},
                "stations": {"training": [{"source": "fixed_train_0001", "offset": [.1, .1, 0]}]}}
    schedule = order(stations)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    values = (stations, schedule, {"rows": {}}, {"accepted_source_ids": []}, {}, {})
    for name, value in zip((*cohort.INPUTS, *cohort.OUTPUTS), values, strict=True):
        (inputs / name).write_text(json.dumps(value))
    manifest = {name: file_digest(inputs / name) for name in (*cohort.INPUTS, *cohort.OUTPUTS)}
    (inputs / "manifest.json").write_text(json.dumps({"sha256": manifest}))
    registered = tmp_path / "registered.json"
    registered.write_text(json.dumps(stations))
    schedule_file = tmp_path / "schedule.json"
    schedule_file.write_text(json.dumps(schedule))
    # A completed acquisition must resume even after its live ledgers have moved or grown.
    args = (tmp_path / "campaign", registered, schedule_file, tmp_path / "gone", tmp_path / "gone", inputs)
    cohort.freeze(*args)
    schedule_file.write_text("[]")
    with pytest.raises(ValueError, match="training order differs"):
        cohort.freeze(*args)
    schedule_file.write_text(json.dumps(schedule))
    (inputs / "train-lists.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="files differ"):
        cohort.freeze(*args)
