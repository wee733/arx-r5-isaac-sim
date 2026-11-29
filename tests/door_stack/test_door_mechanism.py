import math
from pathlib import Path

import pytest
import yaml

from door_stack.sim.door_mechanism import evaluate


ASSET = Path(__file__).resolve().parents[2] / "assets/door"
SPEC = yaml.safe_load((ASSET / "asset_spec.yaml").read_text())


def test_round_knob_units_and_native_mimic():
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(ASSET / SPEC["asset"]["entry_usd"]))
    constraints = SPEC["semantics"]["mechanism_constraints"]
    handle_limit = stage.GetAttributeAtPath(constraints["handle_limit_attr"]).Get()
    latch_limit = stage.GetAttributeAtPath(constraints["latch_limit_attr"]).Get()
    gearing = stage.GetAttributeAtPath(constraints["gearing_attr"]).Get()
    reference, = stage.GetRelationshipAtPath(constraints["reference_joint_rel"]).GetTargets()
    handle = UsdPhysics.RevoluteJoint.Get(stage, reference)
    axis = stage.GetAttributeAtPath(constraints["reference_joint_axis_attr"]).Get()

    assert reference.name == SPEC["semantics"]["joints"]["actuator"]
    assert axis == "rot" + handle.GetAxisAttr().Get()
    for q in (handle.GetLocalRot0Attr().Get(), handle.GetLocalRot1Attr().Get()):
        assert q.GetReal() == 0 and tuple(q.GetImaginary()) == (0., 0., 1.)
    assert handle_limit == 45.0
    assert latch_limit == pytest.approx(0.016)
    assert -gearing * handle_limit == pytest.approx(latch_limit)
    expected_si = {"hinge_damping": 0.1, "handle_spring_stiffness": 0.6, "handle_damping": 0.04}
    for key, si_value in expected_si.items():
        item = SPEC["tunables"]["physics"][key]
        assert item["calibration"] == "unmeasured_initial"
        assert item["input_to_usd_scale"] == pytest.approx(math.pi / 180)
        assert stage.GetAttributeAtPath(item["usd_attr"]).Get() == pytest.approx(si_value * math.pi / 180)


def test_visual_payloads_are_optional_for_mechanism():
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(ASSET / SPEC["asset"]["entry_usd"]), Usd.Stage.LoadNone)
    root = stage.GetDefaultPrim()
    assert stage.GetPrimAtPath(root.GetPath().AppendPath(SPEC["semantics"]["frames"]["grasp_target"]))
    assert UsdPhysics.CollisionAPI(stage.GetPrimAtPath("/Door/latch_link/Colliders/bolt"))
    assert not stage.GetPrimAtPath("/Door/door_panel/Visuals/Meshes")
    for key, variants in SPEC["tunables"]["appearance"]["usd_variants"].items():
        assert set(root.GetVariantSets().GetVariantSet(key).GetVariantNames()) == set(variants)


@pytest.mark.parametrize("failure", ["locked_pull", "turn", "pull_open"])
def test_event_order_rejects_failed_phase(failure):
    thresholds = SPEC["semantics"]["acceptance_semantics"]
    samples = [[0, "settle", 0, 0, 0], [1, "locked_pull", 0, 0, 0],
               *[[2 + n / 120, "turn", 0, 45, 0.016] for n in range(12)],
               [4, "pull_open", 40, 45, 0.016]]
    assert evaluate(samples, thresholds)["passed"]
    for s in samples:
        if s[1] == failure:
            s[2:] = [30, 0, 0] if failure == "locked_pull" else [0, 0, 0]
    assert not evaluate(samples, thresholds)["passed"]


def test_nonfinite_measurement_raises():
    samples = [[0, name, 0, 0, math.nan] for name in ("settle", "locked_pull", "turn", "pull_open")]
    with pytest.raises(ValueError, match="non-finite"):
        evaluate(samples, SPEC["semantics"]["acceptance_semantics"])
