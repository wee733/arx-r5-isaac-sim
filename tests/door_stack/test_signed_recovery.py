import json
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from door_stack.autodata_plugin import cli, collect as augment
from door_stack.data.auditor import verify_injected_grasp, verify_recovery_alignment
from door_stack.teacher import collect
from door_stack.teacher.batch import read_plan, run_batch
from door_stack.teacher.feedback_expert import PHASES
from door_stack.teacher.recording import Trial


@pytest.mark.parametrize("entry", ["02", "03", "03-worker", "04"])
@pytest.mark.parametrize("value", ["0", "-0.045", "0.045", "nan", "inf", "-inf"])
def test_signed_cli_ingress(monkeypatch, tmp_path, entry, value):
    class ReachedLauncher(Exception):
        pass

    def stop_before_kit(**kwargs):
        raise ReachedLauncher

    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=stop_before_kit))
    args = ["--manifest", "unused", "--output", str(tmp_path), "--disturbance-m=" + value]
    if entry == "03":
        args.extend(["--gate", "unused", "--source", "unused", "--stations", str(tmp_path / "missing"),
                     "--source-id", "unit", "--seed", "1"])
    elif entry == "03-worker":
        args.extend(["--source-audit", "unused", "--annotated", "unused", "--stations", "unused",
                     "--assets", "unused", "--contract", "unused", "--source-id", "unit", "--seed", "1", "--condition", "B"])
    valid = np.isfinite(float(value)) and (entry != "04" or float(value) != 0)
    expected = (FileNotFoundError if entry == "03" else ReachedLauncher) if valid else SystemExit
    monkeypatch.setattr(sys, "argv", [entry, *args])
    with pytest.raises(expected):
        if entry == "03":
            cli.main()
        elif entry == "03-worker":
            augment.main()
        else:
            collect.main(recovery=entry == "04")


def test_signed_batch_checks_all_inputs_before_collection(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps([{"disturbance_m": d} for d in (-.045, .045, 0)]))
    assert [r["disturbance_m"] for r in read_plan(path)] == [-.045, .045, 0]
    with pytest.raises(ValueError, match="nonzero"):
        read_plan(path, recovery=True)
    for invalid in (np.nan, np.inf, -np.inf):
        path.write_text(json.dumps([{"disturbance_m": invalid}]))
        with pytest.raises(ValueError, match="finite"):
            read_plan(path)


def test_first_independent_batch_replay_compares_signed_plan_to_recording(tmp_path):
    station = "fixed_train_unit"
    (tmp_path / station).mkdir()
    (tmp_path / station / "result.json").write_text('{"passed":true}')
    with h5py.File(tmp_path / station / "episode.h5", "w") as f:
        f.create_group("episode").attrs.update(source_id=station, split="training", disturbance_m=.045,
                                               condition="B", reset_seed=1)
    stations = tmp_path / "stations.json"
    stations.write_text(json.dumps({"stations": {"training": [{"source": station}]}}))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps([dict(source_id=station, seed=1, disturbance_m=-.045)]))
    args = SimpleNamespace(batch_phase="replay", batch_root=tmp_path, batch_plan=plan, stations=stations,
                           condition="B", qualified_source=None, control_gate=None)
    with pytest.raises(ValueError, match="registered trial"):
        run_batch(args)


@pytest.mark.parametrize("metres", [-.045, .045])
def test_recovery_checks_command_sensor_labels_and_independent_replay(tmp_path, metres):
    # Small numerical test of the audit equations. No simulated outcome is claimed.
    phases = np.array([PHASES.index(k) for k in ("approach_knob", "grasp_offset", "recover_alignment", "recover_alignment")])
    mask = phases == PHASES.index("recover_alignment")
    actions = np.zeros((4, 8), np.float32)
    actions[1, 2] = metres
    actions[1, 7] = .006
    state = np.zeros((4, 13))
    state[2, 2] = metres
    with h5py.File(tmp_path / "unit.h5", "w") as ep:
        ep.attrs["disturbance_m"] = metres
        ep["obs_pre/state"] = state
        ep["executed_action"] = actions
        ep["expert_recovery_action"] = actions
        ep["expert_label_valid"] = mask
        ep["obs_pre/grasp_target_mount"] = np.repeat(np.eye(4)[None], 4, axis=0)
        ep["post_physics/knob_contact_n"] = np.zeros((4, 4, 2))
        assert verify_injected_grasp(ep, PHASES, phases) == metres
        passed = {"recovery_passed": True}
        verify_recovery_alignment(ep, mask, passed, passed)
        with pytest.raises(ValueError, match="independent replay"):
            verify_recovery_alignment(ep, mask, passed, {"recovery_passed": False})
        ep["expert_recovery_action"][2, 2] = metres * 2
        with pytest.raises(ValueError, match="alignment"):
            verify_recovery_alignment(ep, mask, passed, passed)
        ep.attrs["disturbance_m"] = -metres
        with pytest.raises(ValueError, match="signed mount-Z"):
            verify_injected_grasp(ep, PHASES, phases)
        ep.attrs["disturbance_m"] = 0.
        with pytest.raises(ValueError, match="unregistered"):
            verify_injected_grasp(ep, PHASES, phases)
        for value in (np.nan, np.inf, -np.inf):
            ep.attrs["disturbance_m"] = value
            with pytest.raises(ValueError, match="finite"):
                verify_injected_grasp(ep, PHASES, phases)


@pytest.mark.parametrize("displacement", [-.045, .045])
def test_replay_trial_requires_the_measured_signed_entry(displacement):
    trial = SimpleNamespace(
        episode=SimpleNamespace(attrs={"disturbance_m": displacement}),
        velocities=[np.zeros((4, 6))], input=[1], first_failure=None, hold_steps=30,
        strict=SimpleNamespace(accepted=lambda: [True], summary=lambda _: {}),
        session=SimpleNamespace(control=SimpleNamespace(hold_steps=30, policy_hz=30)),
        recovery_rows=[[.044, .0001, displacement], [.003, .00001, 0.]], events={}, policy_trace=[], online=False, phases=[],
    )
    assert Trial.result(trial, True)["passed"]
    trial.recovery_rows[0][2] *= -1
    assert not Trial.result(trial, True)["passed"]
