import hashlib
import io
import json

import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
import pytest
from test_data_admission import valid_policy_rollout

from door_stack.data.fingerprint import file_digest
from door_stack.data.expansion import check
from door_stack.data.package import clip_paths
from door_stack.contracts.pose_codec import decode
from door_stack.contracts.replay_substeps import write_sidecar


def dump(path, value):
    path.write_text(json.dumps(value))


def replay_fixture(directory, source, result):
    directory.mkdir(parents=True)
    count = result["frames"]
    wire = np.zeros((count, 7), dtype=np.float32)
    encoded = io.BytesIO()
    np.save(encoded, wire)
    wire_sha = hashlib.sha256(encoded.getvalue()).hexdigest()
    outcome = dict(result, source_hdf5_sha256=source, exported_action_sha256=wire_sha,
                   action_source="decoded_export")
    ticks = 4 * count
    door = np.zeros((ticks, 3))
    door[120:, 1:] = [np.deg2rad(44), 0.016]
    door[188:, 0] = np.deg2rad(31)
    fingers = np.zeros((ticks, 2, 2, 3))
    fingers[60:, :, 0, 0] = [5, -6]
    data = dict(tick=np.arange(1, ticks+1), wire_action=wire, input_action=decode(wire),
                door_joint_pos=door, finger_contacts=fingers, arm_velocity=np.zeros((ticks, 6)),
                arm_contacts=np.zeros((ticks, 1, 3)), camera_clearance=np.full(ticks, 0.06))
    write_sidecar(directory, data, 30, source, wire_sha, outcome)
    return outcome


def package(path, sites, manifest):
    meta = path / "meta"
    meta.mkdir(parents=True)
    rows, files, sources = [], [], {}
    for i, site in enumerate(sites):
        sha = hashlib.sha256(site.encode()).hexdigest()
        offset = [0, 0, int(site[-1])]
        result = dict(
            valid_policy_rollout(),
            condition="B",
            station_offset=offset,
            reset_seed=100,
            passed=True,
        )
        substeps = path / "provenance/replays" / sha
        replay = replay_fixture(substeps, sha, result)
        sources[sha] = dict(
            condition="B",
            source=result,
            replay=replay,
            parent_sha256=None,
            trace_sha256="x",
            substeps_sha256=file_digest(substeps / "replay_120hz.json"),
        )
        rows.append(
            dict(
                source_id=site,
                source_sha256=sha,
                source_interval=[0, 2],
                parent_source_ids=[],
                station_offset=offset,
                frames=result["frames"],
                fps=30,
                reset_seed=100,
                split="training",
            )
        )
        paths = clip_paths(path, i)
        for k, p in paths.items():
            p.parent.mkdir(parents=True, exist_ok=True)
            if k == "parquet":
                pq.write_table(
                    pa.table(
                        {
                            "action": [0.0, 1.0],
                            "episode_index": [i] * 2,
                            "index": [i * 2, i * 2 + 1],
                        }
                    ),
                    p,
                )
            else:
                p.write_bytes((site + k).encode())
        files.append({k: file_digest(p) for k, p in paths.items()})
    dump(
        meta / "info.json",
        dict(
            splits={"train": f"0:{len(rows)}"},
            codebase_version="v2.1",
            robot_type="arx_r5a_fixed",
            total_episodes=len(rows),
            fps=30,
            features={},
        ),
    )
    dump(
        meta / "audit.json",
        dict(split="training", clips=len(rows), accepted=len(sources), episodes=rows),
    )
    dump(
        meta / "source_receipts.json",
        dict(
            version=3,
            parents={},
            stations_sha256=file_digest(manifest),
            sources=sources,
            clips=files,
        ),
    )
    dump(meta / "modality.json", {})
    dump(meta / "tasks.jsonl", {"task": "door"})


@pytest.mark.parametrize(
    "mutation,reason",
    [
        ("station", "unregistered"),
        ("controller", "qualified B"),
        ("parent", "missing or mismatched parent"),
        ("clips", "changed a qualified observation"),
        ("bytes", "clip bytes changed"),
        ("substeps", "120 Hz replay artifact bytes/identity"),
        ("source", "strict source superset"),
    ],
)
def test_extension_rejects_tampering(tmp_path, mutation, reason):
    stations = tmp_path / "stations.json"
    dump(
        stations,
        {"stations": {"training": [dict(source=f"site{i}", offset=[0, 0, i]) for i in (1, 2)]}},
    )
    base, large = tmp_path / "initial", tmp_path / "expanded"
    package(base, ["site1"], stations)
    package(large, ["site2", "site1"] if mutation != "source" else ["site2"], stations)
    if mutation != "source":
        assert check(base, large, stations)["expanded_sources"] == 2
    evidence = large / "meta/source_receipts.json"
    audit = large / "meta/audit.json"
    e, a = json.loads(evidence.read_text()), json.loads(audit.read_text())
    new = a["episodes"][0]
    if mutation == "station":
        new["source_id"] = "sealed3"
    if mutation == "parent":
        new["parent_source_ids"] = ["site1"]
        e["sources"][new["source_sha256"]]["parent_sha256"] = "other-source"
    if mutation == "controller":
        record = e["sources"][new["source_sha256"]]
        record["condition"] = record["source"]["condition"] = record["replay"]["condition"] = "A"
    if mutation == "bytes":
        clip_paths(large, 1)["ego"].write_bytes(b"wrong-view")
    if mutation == "substeps":
        (large / "provenance/replays" / new["source_sha256"] / "replay_120hz.npz").write_bytes(b"wrong ticks")
    if mutation == "clips":
        p = clip_paths(large, 1)["parquet"]
        pq.write_table(
            pa.table({"action": [-0.5, 1.0], "episode_index": [1, 1], "index": [2, 3]}), p
        )
        e["clips"][1]["parquet"] = file_digest(p)
    dump(audit, a)
    dump(evidence, e)
    with pytest.raises(ValueError, match=reason):
        check(base, large, stations)
