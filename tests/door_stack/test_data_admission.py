import pytest
from door_stack.data.auditor import check_physics_receipt
from door_stack.data.coverage import select_pairs
from door_stack.eval.release import score, wilson


def receipt():
    return dict(
        passed=True,
        strict=True,
        first_failure=None,
        frames=30,
        hold_s=1.0,
        peak_arm_rad_s=1.0,
        seconds_above_limit=0.0,
        physical=dict(accepted=True, finite_evidence=True),
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("passed", 1),
        ("hold_s", float("nan")),
        ("peak_arm_rad_s", 1.01),
        ("frames", 29),
        ("first_failure", {"phase": "grasp"}),
    ],
)
def test_failed_evidence_cannot_enter_training(key, value):
    row = receipt()
    row[key] = value
    with pytest.raises(ValueError):
        check_physics_receipt(row, 30)


def test_incomplete_receipt_is_a_boundary_error():
    row = receipt()
    del row["physical"]["finite_evidence"]
    with pytest.raises(KeyError):
        check_physics_receipt(row, 30)


def test_matched_coverage_must_include_both_recovery_and_normal():
    narrow = dict(coverage="narrow", disturbance_m=0.0)
    wide = dict(coverage="continuous", disturbance_m=0.045)
    with pytest.raises(ValueError):
        select_pairs([(narrow, "a"), (wide, "b")])


def test_empty_evaluation_matrix_rejected():
    stations = dict(
        stations={"sealed": [dict(source="site", offset=[0, 0, 0])]},
        config={"evaluation_replicates": [587]},
    )
    with pytest.raises(ValueError, match="incomplete"):
        score([], stations, "sealed", "checkpoint")


def test_three_deterministic_repeats_do_not_prove_certain_success():
    lower, upper = wilson(3, 3)
    assert 0.43 < lower < 0.45
    assert upper == pytest.approx(1.0)
