from pathlib import Path
import socket

import numpy as np
import pytest
import yaml

from door_stack.contracts.control import Control
from door_stack.contracts.pose_codec import decode, encode, policy_state
from door_stack.contracts.policy_rpc import receive, send, verify_chunk, verify_observation
from door_stack.control.position import PositionCommand
from door_stack.data.workspace import freeze
from door_stack.real.sysid import load_capture

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs/contracts/arx_fixed.yaml"


def test_paired_reference_keeps_registered_reset_and_endpoints(tmp_path):
    import h5py
    from door_stack.eval.paired import reference

    path = tmp_path / "episode.h5"
    actions = np.zeros((4, 8), dtype=np.float32)
    actions[:, 0] = np.arange(4)
    actions[:, 6] = 1
    with h5py.File(path, "w") as f:
        ep = f.create_group("episode")
        ep["executed_action"] = actions
        ep["phase_id"] = [0, 0, 1, 1]
        ep.attrs.update(phase_names='["pregrasp","grasp"]', fps=30,
                        reset_seed=101, station_offset=[.01, -.02, 3.0])
    ctrl = Control.load(CFG, "C")
    retained, phase, _, offset = reference(path, ctrl, 101)
    np.testing.assert_array_equal(retained, actions[[1, 3]])
    np.testing.assert_array_equal(phase, [0, 1])
    np.testing.assert_array_equal(offset, [.01, -.02, 3.0])
    with pytest.raises(ValueError, match="registered reset"):
        reference(path, ctrl, 102)
    with h5py.File(path, "r+") as f:
        f["episode/executed_action"][3, 0] = np.nan
    with pytest.raises(ValueError, match="invalid source"):
        reference(path, ctrl, 101)
    with h5py.File(path, "r+") as f:
        del f["episode"].attrs["station_offset"]
    with pytest.raises(KeyError):
        reference(path, ctrl, 101)


def test_rates_and_actuator_bound():
    for cond, sub, replan, chunk, hold in (
        ("A", 4, 8, 16, 30),
        ("B", 4, 8, 16, 30),
        ("C", 8, 4, 8, 15),
    ):
        d = Control.load(CFG, cond)
        assert (d.substeps, d.replan_steps, d.horizon_steps, d.hold_steps) == (
            sub,
            replan,
            chunk,
            hold,
        )
        ctl = PositionCommand(d, np.zeros(6))
        command = ctl.step(np.ones(6))
        assert command[0] == (1 if cond == "A" else pytest.approx(0.9 / 120))
        with pytest.raises(ValueError, match="nonfinite"):
            ctl.step(np.full(6, np.nan))


def test_missing_control_key_crashes_at_load(tmp_path):
    d = yaml.safe_load(CFG.read_text())
    del d["hold_seconds"]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(d))
    with pytest.raises(KeyError, match="hold_seconds"):
        Control.load(path, "A")


def test_pose_roundtrip_antipodal_and_bad_quaternion():
    u = np.array([[0.1, 0, 0.2, 1.0, 0, 0, 0, 0.02], [0.1, 0, 0.2, -1, 0, 0, 0, 0.02]])
    assert np.allclose(abs(decode(encode(u))), abs(u), atol=1e-6)
    with pytest.raises(ValueError):
        encode(u * 0)


def test_policy_state_keeps_mount_pose_gripper_and_arm_joint_order():
    tool = np.array([[0, -1, 0, .1], [1, 0, 0, .2], [0, 0, 1, .3], [0, 0, 0, 1]])
    state = policy_state(tool, [-.1, -.2, -.3, -.4, -.5, -.6, .04])
    expected = [.1, .2, .3, 0, 0, np.pi / 2, .04, -.1, -.2, -.3, -.4, -.5, -.6]
    np.testing.assert_array_equal(state, np.array(expected, dtype=np.float32), strict=True)


def test_rpc_stale_and_nonfinite_ingress():
    obs = dict(
        protocol=2,
        timestamp_s=0.1,
        state=np.zeros(13),
        wrist=np.ones((2, 2, 3, 3), np.uint8),
        ego=np.ones((2, 2, 3, 3), np.uint8),
    )
    assert verify_observation(obs, 0) == 0.1
    with pytest.raises(ValueError, match="stale"):
        verify_observation(obs, 0.1)
    with pytest.raises(ValueError):
        verify_chunk(np.full((16, 7), np.nan), 16)


def test_transport_preserves_arrays():
    a, b = socket.socketpair()
    with a, b:
        sent = {"state": np.arange(13, dtype="float32"), "timestamp_s": 1.5}
        send(a, sent)
        got = receive(b)
        np.testing.assert_array_equal(got["state"], sent["state"])


def test_station_leakage_is_rejected(tmp_path):
    c = yaml.safe_load((ROOT / "configs/metadata/workspace.yaml").read_text())
    c["bounds"]["sealed"] = c["bounds"]["development"]
    cfg = tmp_path / "invalid.yaml"
    cfg.write_text(yaml.safe_dump(c))
    with pytest.raises(ValueError, match="intersect"):
        freeze(cfg, tmp_path / "split.json")


@pytest.mark.parametrize("times,number", [([0.0, 0.001], np.nan), ([0.0, 0.1], 0.0)])
def test_sysid_drops_stale_or_nan(tmp_path, times, number):
    csv = tmp_path / "joint0_step.csv"
    names = ["t"] + [f"{k}{i}" for k in ("q_cmd_smooth", "q_real") for i in range(6)]
    rows = np.zeros((2, 13))
    rows[:, 0] = times
    rows[1, -1] = number
    np.savetxt(csv, rows, delimiter=",", header=",".join(names), comments="")
    csv.with_suffix(".csv.meta.yaml").write_text(
        yaml.safe_dump(
            dict(set_target_hz=50, ema_rate_hz=1000, ema_alpha=0.05, control_rate_hz=100, n_rows=2)
        )
    )
    with pytest.raises(ValueError):
        load_capture(csv)


def test_relative_act_preserves_absolute_command_across_rotation_branch():
    from scipy.spatial.transform import Rotation
    from training.lerobot_dp_act.relative import relative_chunks, absolute_chunk

    state = np.zeros((3, 13), dtype=np.float32)
    state[:, 0] = [0.1, 0.2, 0.3]
    state[:, 3:6] = Rotation.from_euler(
        "yz", [[11, 179], [12, -179], [13, -177]], degrees=True
    ).as_rotvec()
    targets = np.c_[state[:, :6], [0.028, 0.0, 0.0]].astype(np.float32)
    relative, mask = relative_chunks(state, targets, 3)
    for i in range(3):
        absolute = absolute_chunk(state[i], relative[i, ~mask[i]])
        np.testing.assert_allclose(absolute[:, :3], targets[i:, :3], atol=1e-7)
        np.testing.assert_array_equal(absolute[:, 6], targets[i:, 6])
        delta = Rotation.from_rotvec(absolute[:, 3:6]).inv() * Rotation.from_rotvec(
            targets[i:, 3:6]
        )
        assert delta.magnitude().max() < 1e-6
    assert np.linalg.norm(relative[0, 1, 3:6]) < 0.1
