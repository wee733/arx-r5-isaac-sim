from door_stack.eval.stage_metrics import grasp_attempts


def test_grasp_after_reopening_is_a_measured_recovery():
    row = grasp_attempts([.028, .006, .006, .028, .006, .006],
                         [.03, .02, .02, .005, .002, .001], 5)
    assert not row["first_close_succeeded"]
    assert row["missed_off_target"] and row["recovered_after_off_target_close"]
    assert len(row["attempts"]) == 2


def test_contact_is_required_to_count_a_success():
    row = grasp_attempts([.006, .006], [.002, .002], None)
    assert not row["first_close_succeeded"] and not row["recovered_after_off_target_close"]
    assert grasp_attempts([.006, .006], [.002, .002], 1)["first_close_succeeded"]
