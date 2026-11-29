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
        check_physics_receipt(row, 30, 30)


def test_incomplete_receipt_is_a_boundary_error():
    row = receipt()
    del row["physical"]["finite_evidence"]
    with pytest.raises(KeyError):
        check_physics_receipt(row, 30, 30)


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


def valid_policy_rollout():
    from door_stack.contracts.outcome import STRICT_THRESHOLDS

    return dict(
        embodiment="fixed",
        strict=True,
        frames=90,
        video="rollout.mp4",
        peak_arm_rad_s=0.7,
        seconds_above_limit=0.0,
        hold_s=1.0,
        first_failure=None,
        physical=dict(
            accepted=True,
            finite_evidence=True,
            frames=90,
            sample_alignment="post_action_physics",
            thresholds=STRICT_THRESHOLDS,
            knob_grasp_frame=15,
            unlock_frame=30,
            gap_frame=47,
            knob_hold_start_frame=47,
            knob_hold_120hz={"samples": 360, "first_gap_tick": 189, "first_loss_tick": None},
            knob_hold_checked_frames=43,
            knob_hold_contact_fraction=1.0,
            knob_hold_first_loss_frame=None,
            grasp_unlock_gap_ordered=True,
            final_finger_force_n=[5.0, 6.0],
            knob_hold_min_finger_force_n=[3.0, 4.0],
            final_door_angle_deg=31.0,
            max_arm_contact_n=0.5,
            min_camera_clearance_m=0.06,
            final_knob_force_dot_n2=-28.0,
            reasons=[],
            behavior_family="knob_hold_open",
            final_contact_object="knob",
        ),
    )


@pytest.mark.parametrize(
    "part,key,value",
    [
        ("root", "embodiment", "b2arx"),
        ("root", "peak_arm_rad_s", float("nan")),
        ("root", "hold_s", float("nan")),
        ("root", "seconds_above_limit", 2.0),
        ("physical", "unlock_frame", None),
        ("physical", "knob_hold_first_loss_frame", 72),
        ("physical", "final_finger_force_n", [2.0, 7.0]),
        ("physical", "max_arm_contact_n", 2.1),
        ("physical", "final_door_angle_deg", 29.0),
    ],
)
def test_release_refuses_false_strict_success(part, key, value):
    from door_stack.eval.release import validate_rollout

    row = valid_policy_rollout()
    validate_rollout(row)
    (row if part == "root" else row["physical"])[key] = value
    with pytest.raises(ValueError):
        validate_rollout(row)


def test_policy_takeover_requires_observed_stall_or_actual_early_closure():
    import numpy as np
    from door_stack.data.takeover import measured_failure

    good = np.array([[0.030, 0.020, 0.1]] * 15)
    assert measured_failure(good, 30) == "stalled_off_target"
    with pytest.raises(ValueError, match="stall"):
        measured_failure(good[:14], 30)
    good[-1] = [0.020, 0.020, 0.1]
    with pytest.raises(ValueError, match="stall"):
        measured_failure(good, 30)
    good[-1] = [0.020, 0.010, 0.1]
    assert measured_failure(good[-1:], 30) == "closed_off_target"
    good[-1, 2] = float("nan")
    with pytest.raises(ValueError, match="missing"):
        measured_failure(good, 30)


@pytest.mark.parametrize("ego", [[5, 6, 7], [4, 6, 7], [4.0, 5.0, 6.0], [4, 4, 5]])
def test_camera_frame_ids_share_one_fixed_arm_capture_clock(ego):
    import numpy as np
    from door_stack.data.auditor import verify_camera_clock

    wrist = np.array([4, 5, 6])
    verify_camera_clock(wrist, wrist, 3)
    with pytest.raises(ValueError):
        verify_camera_clock(wrist, np.array(ego), 3)
