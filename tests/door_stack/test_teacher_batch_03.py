import pytest
from door_stack.autodata_plugin.bulk import check_plan


def test_preregistered_batch_rejects_seed_leakage_and_parent_cycles():
    row = {
        "source_id": "fixed_train_0012",
        "seed": 8743,
        "disturbance_m": 0.045,
        "coverage": "continuous",
    }
    check_plan([row], [row], "fixed_train_0000")
    for invalid in (
        row | {"seed": 1},
        row | {"source_id": "fixed_test_0012"},
        row | {"disturbance_m": 0},
    ):
        with pytest.raises(ValueError, match="preregistered"):
            check_plan([invalid], [row], "fixed_train_0000")
    with pytest.raises(ValueError, match="distinct"):
        check_plan([row], [row], row["source_id"])
    with pytest.raises(ValueError, match="unique"):
        check_plan([row, row], [row], "fixed_train_0000")
