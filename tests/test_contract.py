import numpy as np
import pytest
from pxr import Usd

from door_sim.assets.workcell import load_workcell
from door_sim.env.contract import state
from door_sim.eval.ensemble import TemporalEnsemble
from door_sim.eval.score import FIELDS, score
from door_sim.rpc.policy import observation, validate_chunk


def test_asset_composition():
    _, manifest = load_workcell()
    for entry in manifest["assets"].values():
        stage = Usd.Stage.Open(entry["usd"])
        assert stage.GetDefaultPrim() and not stage.GetCompositionErrors()


def test_observation_and_binary_ensemble():
    q = np.arange(7, dtype="f4")
    eef = np.arange(6, dtype="f4")
    np.testing.assert_array_equal(state(q, q, eef), np.r_[q, np.zeros(7), eef])
    np.testing.assert_array_equal(state(q, q-1, eef)[7:14], -np.ones(7))
    ensemble = TemporalEnsemble()
    old = np.zeros((2, 7))
    new = np.ones((2, 7))
    assert ensemble.action(old)[6] == 0.
    blended = ensemble.action(new)
    assert blended[0] == pytest.approx(np.exp(-.01) / (1 + np.exp(-.01)))
    assert blended[6] == 0.
    assert ensemble.action(new)[6] == pytest.approx(.028)


def test_ingress_errors():
    rgb = np.zeros((480, 640, 3), dtype="u1")
    request = dict(timestamp=1., state=np.zeros(20), wrist_rgb=rgb, ego_rgb=rgb)
    with pytest.raises(KeyError):
        observation({"timestamp": 1.}, 0.)
    with pytest.raises(ValueError, match="stale"):
        observation(request, 1.)
    with pytest.raises(FloatingPointError):
        observation(dict(request, state=np.full(20, np.nan)), 0.)
    with pytest.raises(FloatingPointError):
        validate_chunk(np.full((16, 7), np.nan))


def test_threshold_and_hold():
    samples = np.zeros((120, len(FIELDS)))
    samples[:, 0] = 29.999
    samples[5:64, 0] = 30.
    samples[65:118, 0] = 30.
    assert not score(samples)["opened_door"]
    samples[64, 0] = 30.
    assert score(samples)["opened_door"]
    samples[-1, 1] = np.nan
    with pytest.raises(FloatingPointError):
        score(samples)
