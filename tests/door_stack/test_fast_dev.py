"""Verify the preregistered five-reset experiment and single-LoRA admission boundary."""
import json

import pytest

from door_stack.data.workspace import freeze
from door_stack.eval.fast_dev import PROTOCOL, load, validate_probe
from training.groot_n17 import check_bundle


@pytest.fixture
def workspace(tmp_path):
    frozen = tmp_path / "workspace.json"
    freeze(PROTOCOL.parents[1] / "metadata/workspace.yaml", frozen)
    return frozen


def test_probe_reproduces_geometric_selection_from_frozen_configuration(workspace):
    probe = load(PROTOCOL)
    validate_probe(probe, workspace)
    assert len(probe["stations"]["development"]) == 5
    assert probe["config"]["evaluation_replicates"] == [587]


@pytest.mark.parametrize("change", ["swap", "training", "seed", "nan", "no_seed"])
def test_reject_mutated_probe(workspace, change):
    probe = load(PROTOCOL)
    sites = probe["stations"]["development"]
    if change == "swap":
        sites[0], sites[1] = sites[1], sites[0]
    elif change == "training":
        sites[1] = load(workspace)["stations"]["training"][0]
    elif change == "nan":
        sites[1]["offset"][0] = float("nan")
    elif change == "no_seed":
        del probe["config"]["evaluation_replicates"]
    else:
        probe["config"]["evaluation_replicates"].append(773)
    with pytest.raises((KeyError, ValueError)):
        validate_probe(probe, workspace)


def test_server_refuses_offline_bc_before_staging_or_network(tmp_path):
    pytest.importorskip("pyarrow.parquet")
    (tmp_path / "training.json").write_text(json.dumps(dict(training_sources={"bc": {}})))
    with pytest.raises(ValueError, match="DAgger"):
        check_bundle.qualify(None, None, None, tmp_path)


def test_technical_stage_progress_does_not_open_lora(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow.parquet")
    (tmp_path / "training.json").write_text('{"datasets": [], "fit_source_sha256": []}')
    monkeypatch.setattr(check_bundle, "measured_report",
                        lambda *_: dict(strict=2, grasp=5, unlock=4, attempts=5))
    with pytest.raises(ValueError, match="2/5"):
        check_bundle.qualify(None, None, None, tmp_path)


@pytest.mark.parametrize("online,fit,digest,ok", [(20, 1, "d", True), (19, 1, "d", False),
                                                   (20, 0, "d", False), (20, 1, "other", False)])
def test_lora_requires_fitted_online_sources_and_same_dataset(
        tmp_path, workspace, monkeypatch, online, fit, digest, ok):
    pytest.importorskip("pyarrow.parquet")
    from door_stack.data import expansion

    sites = [f"source_{i}" for i in range(20)]
    group = dict(path="dataset", domain="dagger", weight=1)
    mix = tmp_path / "mix.json"
    mix.write_text(json.dumps(dict(datasets=[group])))
    receipt = dict(datasets=[dict(domain="dagger", weight=1, fingerprint=digest, sources=sites)],
                   fit_source_sha256=sites[:fit], validation_source_sha256=sites[fit:])
    (tmp_path / "training.json").write_text(json.dumps(receipt))
    monkeypatch.setattr(check_bundle, "measured_report", lambda *_: dict(strict=3, attempts=5))
    monkeypatch.setattr(check_bundle, "load_mixture", lambda _: [dict(dataset_paths=["dataset"])])
    monkeypatch.setattr(check_bundle, "fingerprint", lambda _: "d")
    clips = {(src, 2, 5): (dict(online_dagger={}, recovery_frames=3), {}) for src in sites[:online]}
    monkeypatch.setattr(expansion, "inspect", lambda *a, **kw: (None, sites, clips, None, None))
    if ok:
        assert len(check_bundle.qualify(mix, workspace, tmp_path, tmp_path)["online_source_sha256"]) == 20
    else:
        with pytest.raises(ValueError):
            check_bundle.qualify(mix, workspace, tmp_path, tmp_path)
