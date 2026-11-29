import json
import sys
from types import ModuleType

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from door_stack.contracts.pose_codec import POSE_NAMES
from door_stack.data import expansion
from door_stack.data.auditor import file_digest
from door_stack.data.fingerprint import directory_digest, fingerprint
from training.lerobot_dp_act import gripper


def dump(path, data):
    path.write_text(json.dumps(data))


def calibration(tmp_path, monkeypatch, grip=(0.0, 0.028, 0.0)):
    """Exercise the packager using real Parquet/H5 bytes and an isolated physical-audit result."""
    baseline, inputs = tmp_path / "baseline", tmp_path / "cohort"
    cohort = inputs / "train-lists.json"
    stations = inputs / "stations.json"
    checkpoint, dataset = baseline / "checkpoint", baseline / "dataset"
    inputs.mkdir()
    checkpoint.mkdir(parents=True)
    (dataset / "meta").mkdir(parents=True)
    dump(stations, {"stations": {"training": [{"source": "train1", "offset": [0, 0, 0]}]}})
    raw = tmp_path / "raw"
    raw.mkdir()
    path = raw / "episode.h5"
    absolute = np.zeros((len(grip), 8), dtype=np.float32)
    absolute[:, 7] = grip
    with h5py.File(path, "w") as f:
        ep = f.create_group("episode")
        ep.attrs.update(source_id="train1", split="training")
        ep["expert_label_valid"] = np.ones(len(grip), dtype=bool)
        ep["expert_recovery_action"] = absolute
    sha = file_digest(path)
    packaged = dataset / "provenance/replays" / sha
    packaged.mkdir(parents=True)
    wire = raw / "wire_actions.npy"
    np.save(wire, np.zeros((len(grip), 7), dtype=np.float32))
    trace = raw / "replay_120hz.npz"
    np.savez(trace, tick=np.arange(len(grip) * 4))
    (packaged / trace.name).write_bytes(trace.read_bytes())
    bindings = [
        {
            "path": str(path),
            "source_id": "train1",
            "source_hdf5_sha256": sha,
            "exported_action_sha256": file_digest(wire),
            "trace_sha256": file_digest(trace),
        }
    ]
    dump(cohort, {"all": {"sources": [str(path)], "source_bindings": bindings}})
    dump(
        inputs / "manifest.json", {"sha256": {p.name: file_digest(p) for p in (cohort, stations)}}
    )
    pqfile = dataset / "clip.parquet"
    pq.write_table(
        pa.table(
            {
                "action": pa.array(
                    absolute[:, [0, 1, 2, 3, 4, 5, 7]].tolist(), type=pa.list_(pa.float32(), 7)
                )
            }
        ),
        pqfile,
    )
    dump(dataset / "meta/info.json", {"total_frames": len(grip)})
    row = {"source_id": "train1", "station_offset": [0, 0, 0], "recovery_frames": 0}
    dump(dataset / "meta/audit.json", {"episodes": [row]})
    physical = (
        [30, {"action": {"dtype": "float32", "shape": [7], "names": POSE_NAMES}}],
        {sha: {"replay": {"exported_action_sha256": file_digest(wire)}}},
        {(sha, 0, len(grip)): (row, {"parquet": pqfile})},
        {},
        {},
    )
    monkeypatch.setattr(expansion, "inspect", lambda *args: physical)
    weights = checkpoint / "act.safetensors"
    weights.write_bytes(b"unchanged-test-weights")
    train = {
        "backend": "lerobot_act",
        "training_dataset_fingerprint": fingerprint(dataset),
        "sources": 1,
        "weights_sha256": file_digest(weights),
        "training_sources": {
            sha: {"source_id": "train1", "station_offset": [0, 0, 0], "recovery": False}
        },
    }
    dump(checkpoint / "training.json", train)
    dump(
        baseline / "identity.json", {"training": train, "checkpoint": directory_digest(checkpoint)}
    )
    return baseline, inputs, "all", tmp_path / "new" / "checkpoint"


def test_exact_midpoint_smaller_and_fresh_untouched_pose():
    values = np.asarray([0.0, np.float32(0.028)], dtype=np.float64)
    midpoint = values[1] / 2
    raw = np.arange(35, dtype=np.float64).reshape(5, 7)
    raw[:, 6] = [
        -0.01,
        np.nextafter(midpoint, 0.0),
        midpoint,
        np.nextafter(midpoint, np.inf),
        0.055,
    ]
    copy = raw.copy()
    out = gripper.decode(raw, values)
    np.testing.assert_array_equal(raw, copy)
    np.testing.assert_array_equal(out[:, :6], raw[:, :6])
    assert out[:, 6].tolist() == [values[0], values[0], values[0], values[1], values[1]]
    np.testing.assert_array_equal(gripper.decode(raw[0], values), out[0])


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(6),
        np.ones((2, 8)),
        np.zeros((2, 1, 7)),
        np.zeros((0, 7)),
        np.full(7, np.nan),
        np.full(7, np.inf),
    ],
)
def test_bad_chunk_fails(bad):
    with pytest.raises(ValueError, match="finite floating-point 7D"):
        gripper.decode(bad, [0.0, 0.028])


@pytest.mark.parametrize(
    "values", [[0.01], [0, 0.015, 0.028], [0, 0.045], [np.nan, 0.03], [0.03, 0.01]]
)
def test_bad_calibration_fails(values):
    with pytest.raises(ValueError, match="two distinct ordered"):
        gripper.decode(np.ones(7), values)


@pytest.mark.parametrize("grip", [(0.0, 0.0), (0.0, 0.014, 0.028), (0.0, 0.045), (0.0, np.nan)])
def test_reject_invalid_supervised_modes_and_dont_publish(tmp_path, monkeypatch, grip):
    args = calibration(tmp_path, monkeypatch, grip)
    with pytest.raises(ValueError, match="two distinct ordered|invalid supervised"):
        gripper.build(*args)
    assert not args[-1].exists()


def test_publish_separate_candidate_and_pass_observation_verbatim(tmp_path, monkeypatch):
    base, inputs, group, output = calibration(tmp_path, monkeypatch)
    receipt = gripper.build(base, inputs, group, output)
    assert receipt["counts"] == [2, 1]
    assert (
        receipt["checkpoint"] == directory_digest(output) != directory_digest(base / "checkpoint")
    )
    for file in gripper.BASE_FILES:
        assert (output / file).read_bytes() == (base / "checkpoint" / file).read_bytes()
    with pytest.raises(ValueError, match="fresh path"):
        gripper.build(base, inputs, group, output)
    obs = {"state": np.full(13, 0.01723), "ego": object(), "wrist": object()}
    raw = np.arange(14, dtype=np.float32).reshape(2, 7)
    raw[:, 6] = [0.009, 0.02]

    def fake_load(path, horizon):
        assert path == output and horizon == 2

        def predict(arg):
            assert arg is obs
            return raw

        return predict

    module = ModuleType("training.lerobot_dp_act.act")
    module.load = fake_load
    monkeypatch.setitem(sys.modules, module.__name__, module)
    np.testing.assert_array_equal(
        gripper.load(output, 2)(obs), gripper.decode(raw, receipt["commands_m"])
    )
    assert obs["state"][6] == 0.01723


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("weight", "baseline identity"),
        ("dirty-checkpoint", "unexpected checkpoint"),
        ("dataset", "baseline identity"),
        ("source-id", "source identity"),
        ("raw", "approved SHA-256"),
        ("frozen-manifest", "frozen training roster"),
    ],
)
def test_refuse_dirty_or_mismatched_input(tmp_path, monkeypatch, mutation, match):
    base, inputs, group, output = calibration(tmp_path, monkeypatch)
    if mutation == "weight":
        (base / "checkpoint/act.safetensors").write_bytes(b"other")
    elif mutation == "dirty-checkpoint":
        (base / "checkpoint/junk").touch()
    elif mutation == "dataset":
        (base / "dataset/meta/audit.json").write_text("{}")
    elif mutation == "source-id":
        roster = inputs / "train-lists.json"
        data = gripper.read(roster)
        data[group]["source_bindings"][0]["source_id"] = "other"
        dump(roster, data)
        manifest = inputs / "manifest.json"
        frozen = gripper.read(manifest)
        frozen["sha256"][roster.name] = file_digest(roster)
        dump(manifest, frozen)
    elif mutation == "raw":
        (tmp_path / "raw/episode.h5").write_bytes(b"other")
    else:
        (inputs / "train-lists.json").write_text("{}")
    with pytest.raises(ValueError, match=match):
        gripper.build(base, inputs, group, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "mutation", ["missing-stations", "source-id", "counts", "extra-file", "wire-hash", "bad-level"]
)
def test_checkpoint_ingress_rejects_stale_or_missing_manifest(tmp_path, monkeypatch, mutation):
    base, inputs, group, output = calibration(tmp_path, monkeypatch)
    gripper.build(base, inputs, group, output)
    path = output / gripper.MANIFEST
    data = gripper.read(path)
    row = next(iter(data["sources"].values()))
    if mutation == "missing-stations":
        del data["stations_sha256"]
    elif mutation == "source-id":
        row["source_id"] = "unrelated"
    elif mutation == "counts":
        data["counts"][0] += 1
    elif mutation == "extra-file":
        (output / "extra.bin").touch()
    elif mutation == "wire-hash":
        row["wire_sha256"] = "x"
    else:
        data["commands_m"][0] = float("nan")
    dump(path, data)
    with pytest.raises((ValueError, KeyError)):
        gripper.validate(output)


def test_rpc_selects_discrete_backend_and_refuses_silent_continuous_use(tmp_path, monkeypatch):
    from door_stack.policy import serve

    base, inputs, group, output = calibration(tmp_path, monkeypatch)
    receipt = gripper.build(base, inputs, group, output)
    socket = tmp_path / "rpc.sock"
    called = []
    predict = lambda obs: obs

    def loader(path, horizon):
        assert path == output and horizon == 16
        return predict

    monkeypatch.setattr(gripper, "load", loader)
    monkeypatch.setattr(serve, "serve", lambda *args: called.append(args))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06",
            "--backend",
            "act-discrete-gripper",
            "--socket",
            str(socket),
            "--checkpoint",
            str(output),
            "--horizon",
            "16",
        ],
    )
    serve.main()
    assert called == [(socket, predict, 16, 60.0, receipt["checkpoint"], serve.seed_backend)]
    sys.argv[2] = "act"
    with pytest.raises(SystemExit):
        serve.main()
