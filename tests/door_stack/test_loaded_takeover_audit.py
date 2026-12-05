import numpy as np
import pytest

from door_stack.data.loaded_takeover import PHASES, intervals, match_forces, verify_loaded_motion


def phase_data():
    phases = np.repeat(np.arange(4), [2, 3, 2, 30])
    return phases, phases != 0, phases == 1


@pytest.mark.parametrize(
    "corruption", ["order", "absent", "repeat", "prefix_label", "pull_recovery", "short_hold"]
)
def test_loaded_masks_are_contiguous_and_semantic(corruption):
    phases, labels, recovery = phase_data()
    assert intervals(PHASES, phases, labels, recovery, 30) == (2, 5, 7)
    if corruption == "order":
        phases[2:5], phases[5:7] = 2, 1
    elif corruption == "absent":
        phases[2:5] = 2
    elif corruption == "repeat":
        phases[3] = 0
    elif corruption == "prefix_label":
        labels[1] = True
    elif corruption == "pull_recovery":
        recovery[5] = True
    else:
        phases, labels, recovery = phases[:-1], labels[:-1], recovery[:-1]
    with pytest.raises(ValueError):
        intervals(PHASES, phases, labels, recovery, 30)


def signals():
    phases, labels, recovery = phase_data()
    bounds = intervals(PHASES, phases, labels, recovery, 30)
    wire = np.zeros((len(phases), 7), dtype=np.float32)
    wire[2:5, 3] = [-0.01, -0.02, -0.03]
    wire[5:, 3] = -0.03
    door = np.zeros((len(phases) * 4, 3), np.float32)
    door[7:, :2] = np.deg2rad([0.4, 32.0])
    door[19:, 1:] = [np.deg2rad(44.0), 0.016]
    door[21:, 0] = np.deg2rad(12.0)
    door[28:, 0] = np.deg2rad(31.0)
    force = np.full((len(door), 2), 8.0, np.float32)
    return wire, bounds, door, force


@pytest.mark.parametrize(
    "corruption",
    [
        "copy",
        "wrong_axis",
        "released",
        "one_substep_lost",
        "early_gap",
        "early_unlock",
        "late_unlock",
        "dwell_loss",
        "nonfinite",
    ],
)
def test_recovery_needs_executed_turn_and_continuous_loaded_physics(corruption):
    wire, bounds, door, force = signals()
    verify_loaded_motion(wire, bounds, door, force, 30)
    if corruption == "copy":
        wire[2:5] = wire[1]
    elif corruption == "wrong_axis":
        wire[3, 4] = 0.02
    elif corruption == "released":
        wire[2, 6] = 0.044
    elif corruption == "one_substep_lost":
        force[14, 0] = 2.99
    elif corruption == "early_gap":
        door[12, 0] = np.deg2rad(10.1)
    elif corruption == "early_unlock":
        door[5, 1:] = [np.deg2rad(44.0), 0.016]
    elif corruption == "late_unlock":
        door[19, 2] = 0.01
    elif corruption == "dwell_loss":
        door[34, 0] = np.deg2rad(28.0)
    else:
        force[14, 0] = np.nan
    with pytest.raises(ValueError):
        verify_loaded_motion(wire, bounds, door, force, 30)


def test_only_native_loaded_right_force_can_differ_without_crossing_the_threshold():
    four = np.float32(4.0)
    next_four = np.nextafter(four, np.float32(np.inf))
    original = np.array([[four, four]], dtype=np.float32)
    match_forces(original, [[four, next_four]])
    for changed, reference in (
        ([[next_four, four]], original),
        ([[four, np.nextafter(np.float32(3.0), np.float32(0.0))]], [[four, 3.0]]),
        ([[four, np.nan]], original),
        ([[four, four + 0.00001]], original),
    ):
        with pytest.raises(ValueError):
            match_forces(changed, reference)


@pytest.fixture
def origin_tree(tmp_path):
    import json

    import h5py

    from door_stack.data.fingerprint import file_digest

    origin, attempt = tmp_path / "pair/discrete/trial", tmp_path / "qualified/attempts/a002"
    origin.mkdir(parents=True)
    (attempt / "replay").mkdir(parents=True)
    assets = {}
    for filename in ("physical.npz", "rollout.mp4"):
        path = origin / filename
        path.write_bytes(b"test bytes: " + filename.encode())
        assets[filename] = file_digest(path)
    reference = tmp_path / "qualified/prefix-reference.npz"
    reference.write_bytes(b"test prefix")
    digest = file_digest(reference)
    source = {
        "station_id": "T01",
        "station_offset": [1.0, 0.0, 0.0],
        "reset_seed": 15,
        "split": "training",
        "embodiment": "fixed",
        "condition": "B",
        "checkpoint": "abc",
        "evidence_sha256": assets,
    }
    (origin / "result.json").write_text(json.dumps(source))
    origin_hash = file_digest(origin / "result.json")
    from pathlib import Path

    pin = json.loads(
        (Path(__file__).resolve().parents[2] / "dependencies/autodata.lock.json").read_text()
    )["source"]["commit"]
    registered = {
        "source_commit": "phys",
        "source_fork": pin,
        "image": "image",
        "station": "T01",
        "offset": source["station_offset"],
        "seed": 15,
        "condition": "B",
        "source_receipt_sha256": origin_hash,
        "source_artifacts": assets,
        "policy_checkpoint": "abc",
        "reference_sha256": digest,
    }
    (tmp_path / "qualified/inputs.json").write_text(json.dumps(registered))
    qual = {
        k: registered[k] for k in ("station", "offset", "seed", "condition", "reference_sha256")
    }
    qual.update(stage="replay", status="strict_independent_replay", image="image")
    in_digest = file_digest(tmp_path / "qualified/inputs.json")
    (tmp_path / "qualified/ready.json").write_text(
        json.dumps(
            {"source": "phys", "image": "image", "script_sha256": {"inputs.json": in_digest}}
        )
    )
    (tmp_path / "pair/runtime.json").write_text(json.dumps({"physics_commit": "phys"}))
    (attempt / "replay/result.json").write_text(json.dumps(qual))
    with h5py.File(tmp_path / "scratch.h5", "w") as f:
        ep = f.create_group("episode")
        ep.attrs.update(
            source_id="T01",
            station_offset=source["station_offset"],
            reset_seed=15,
            condition="B",
            split="training",
        )
        ep.create_group("loaded").attrs.update(
            inputs_sha256=in_digest,
            source_commit="phys",
            source_image="image",
            source_fork=pin,
            policy_origin="pair/discrete/trial",
            qualified_attempt="qualified/attempts/a002",
            checkpoint_id="abc",
            source_receipt_sha256=origin_hash,
            source_physical_sha256=assets["physical.npz"],
            qualification_sha256=file_digest(attempt / "replay/result.json"),
            reference_sha256=digest,
            prefix_frames=2,
            prefix_mode="recorded_policy_wire",
        )
        yield ep


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_id", "other"),
        ("split", "sealed"),
        ("reset_seed", 16),
        ("condition", "C"),
        ("station_offset", [2.0, 0.0, 0.0]),
    ],
)
def test_source_cannot_borrow_proof_from_another_reset(tmp_path, origin_tree, field, value):
    from door_stack.data.loaded_takeover import verify_origin

    origin_tree.attrs[field] = value
    with pytest.raises(ValueError, match="another station"):
        verify_origin(origin_tree, tmp_path, (2, 5, 7), None, None)


def test_substituted_checkpoint_or_source_bytes_rejected(tmp_path, origin_tree):
    from door_stack.data.loaded_takeover import verify_origin

    origin_tree["loaded"].attrs["checkpoint_id"] = "substituted"
    with pytest.raises(ValueError, match="digest differs"):
        verify_origin(origin_tree, tmp_path, (2, 5, 7), None, None)
    origin_tree["loaded"].attrs["checkpoint_id"] = "abc"
    (tmp_path / "pair/discrete/trial/physical.npz").write_bytes(b"tampered trace")
    with pytest.raises(ValueError, match="digest differs"):
        verify_origin(origin_tree, tmp_path, (2, 5, 7), None, None)


def test_missing_provenance_is_a_boundary_error(tmp_path, origin_tree):
    from door_stack.data.loaded_takeover import verify_origin

    del origin_tree["loaded"].attrs["source_receipt_sha256"]
    with pytest.raises(KeyError):
        verify_origin(origin_tree, tmp_path, (2, 5, 7), None, None)


def test_loaded_observations_bind_camera_roles_to_the_original_video(tmp_path):
    from io import BytesIO

    import av
    from PIL import Image

    from door_stack.data.loaded_takeover import camera_parity

    clip = tmp_path / "trial.mp4"
    left = np.full((48, 64, 3), [180, 15, 10], np.uint8)
    right = np.full((48, 64, 3), [10, 180, 20], np.uint8)
    with av.open(str(clip), "w") as movie:
        channel = movie.add_stream("libx264", rate=30)
        channel.width, channel.height, channel.pix_fmt = 128, 48, "yuv420p"
        joint = av.VideoFrame.from_ndarray(np.concatenate([left, right], axis=1), format="rgb24")
        for packet in channel.encode(joint):
            movie.mux(packet)
        for packet in channel.encode():
            movie.mux(packet)
    ep = {}
    for k, img in (("wrist", left), ("ego", right)):
        payload = BytesIO()
        Image.fromarray(img).save(payload, format="JPEG")
        ep[f"obs_pre/{k}_rgb"] = [np.frombuffer(payload.getvalue(), np.uint8)]
    assert camera_parity(ep, clip, 1, 30)["frames_compared"] == 1
    ep["obs_pre/wrist_rgb"] = ep["obs_pre/ego_rgb"]
    with pytest.raises(ValueError, match="camera identity"):
        camera_parity(ep, clip, 1, 30)
