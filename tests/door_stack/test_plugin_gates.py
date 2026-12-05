import json
import h5py
import numpy as np
import pytest

from door_stack.data.autodata_sources import annotate_source, _probe_replay
from door_stack.data.fingerprint import file_digest


def test_gate_rejects_an_unregistered_source_before_loading_sim(tmp_path):
    source = tmp_path / "episode.h5"
    source.write_bytes(b"unregistered")
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"normal_replay_passed":True, "recovery_replay_passed":True,
                                "source_hdf5_sha256":"different"}))
    with pytest.raises(ValueError, match="does not admit"):
        annotate_source(source, gate, tmp_path / "stations.json", tmp_path / "annotated.h5", tmp_path)
    assert not (tmp_path / "annotated.h5").exists()


@pytest.mark.parametrize("fault", ["velocity", "door_nan", "wire_digest"])
def test_controller_gate_requires_raw_evidence(tmp_path, fault):
    from door_stack.contracts.pose_codec import encode, decode
    actions = np.array([[0,0,0,0,0,0,1,0.02]], dtype=np.float32)
    wire = tmp_path / "wire_actions.npy"
    np.save(wire, encode(actions))
    source = tmp_path / "episode.h5"
    with h5py.File(source, "w") as output:
        ep = output.create_group("episode")
        ep.attrs.update(condition="B",strict=True,fps=30)
        ep["phase_id"] = [1]
        ep["executed_action"] = actions
    (tmp_path/"replay.json").write_text(json.dumps(dict(action_source="decoded_export", passed=True, strict=True,
            recovery_passed=False, frames=1, hold_s=1,exported_action_sha256=file_digest(wire) if fault!="wire_digest" else "wrong", source_hdf5_sha256=file_digest(source))))
    np.savez(tmp_path/"replay.npz",input_action=decode(encode(actions)),arm_velocity=np.full((1,4,6),np.nan if fault=="velocity" else 0.),
             door_joint_pos=np.full((1,4,3),np.nan if fault=="door_nan" else 1.))
    with pytest.raises(ValueError, match="physics trace" if fault!="wire_digest" else "different exported action"):
        _probe_replay(tmp_path,"B",False)


def test_augmentation_lineage_requires_an_intact_annotation_and_distinct_destination(tmp_path):
    from door_stack.data.source_provider import make_pregrasp_provider

    numeric = tmp_path / "source.hdf5"
    with h5py.File(numeric, "w") as f:
        f.create_group("data/demo_0").attrs.update(source_id="train_A", source_hdf5_sha256="parent", split="training")
    audit = dict(source_id="train_A", source_hdf5_sha256="parent", annotation_sha256=file_digest(numeric), controller="B")
    provider = make_pregrasp_provider(numeric, audit, tmp_path)
    with h5py.File(tmp_path / "episode.h5", "w") as f:
        episode = f.create_group("episode")
        episode.attrs.update(source_id="train_A", condition="B", split="training")
        with pytest.raises(ValueError, match="distinct training"):
            provider.bind(episode)
        episode.attrs["source_id"] = "train_B"
        provider.bind(episode)
        assert episode.attrs["parent_episode_sha256"] == "parent"
        assert json.loads(episode.attrs["parent_sources_json"]) == ["train_A"]
    numeric.write_bytes(b"bad annotation")
    with pytest.raises(ValueError, match="digest"):
        make_pregrasp_provider(numeric, audit, tmp_path)
