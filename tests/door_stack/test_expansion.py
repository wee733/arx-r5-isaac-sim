import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_data_admission import valid_policy_rollout

from door_stack.data.auditor import file_digest
from door_stack.data.expansion import check, clip_paths


def dump(path, value):
    path.write_text(json.dumps(value))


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
        sources[sha] = dict(
            condition="B",
            source=result,
            replay=dict(result, source_hdf5_sha256=sha, action_source="decoded_export"),
            parent_sha256=None,
            trace_sha256="x",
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
            version=2,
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
