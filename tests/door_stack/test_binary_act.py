"""Run using the pinned LeRobot ACT interpreter."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")
pytest.importorskip("av")
from safetensors.torch import save_file

from training.lerobot_dp_act.binary_act import (
    BACKEND,
    COMMANDS_M,
    BinaryACT,
    binary_labels,
    load,
    objective,
    observation_image,
)
from training.lerobot_dp_act.binary_data import validation_station
from training.lerobot_dp_act.relative import REPRESENTATION


def test_only_two_expert_commands_are_accepted():
    np.testing.assert_array_equal(binary_labels(COMMANDS_M), [0.0, 1.0])
    for value in (0.014, 0.032, 0.044, np.nan):
        with pytest.raises(ValueError, match="gripper labels"):
            binary_labels(np.array([value], dtype=np.float32))


def test_classification_gradient_is_independent_of_pose_and_padding():
    raw = torch.zeros(1, 3, 7, requires_grad=True)
    target = torch.zeros_like(raw)
    target[0, 1:, 6] = 1
    batch = {"action": target, "action_is_pad": torch.tensor([[False, False, True]])}
    loss, metrics = objective((raw, (None, None)), batch, 1)
    loss.backward()
    assert metrics["gripper_bce"].item() == pytest.approx(np.log(2))
    torch.testing.assert_close(raw.grad[:, :, 6], torch.tensor([[0.25, -0.25, 0.0]]))
    assert not raw.grad[:, :, :6].any()


def test_history_matches_first_reset_and_uses_ordered_actual_previous_frame():
    frames = np.stack([np.full((4, 5, 3), value, np.uint8) for value in (20, 137)])
    np.testing.assert_array_equal(observation_image(frames, 1, 1), frames[1])
    for idx, prev in ((0, 0), (1, 0)):
        pair = observation_image(frames, idx, 2)
        np.testing.assert_array_equal(pair[:, :5], frames[prev])
        np.testing.assert_array_equal(pair[:, 5:], frames[idx])


def test_station_splits_stable_across_rounds_and_reject_nan():
    offsets = np.random.default_rng(20).normal(size=(100, 3))
    old = [validation_station(p, 8453) for p in offsets[:50]]
    assert any(old) and not all(old)
    assert old == [validation_station(p, 8453) for p in offsets][:50]
    with pytest.raises(ValueError, match="geometry"):
        validation_station([0.1, np.nan, 0], 8453)


def test_actual_cvae_gradient_and_reload_uses_only_binary_commands(tmp_path):
    torch.set_num_threads(1)
    network = BinaryACT(4, "cpu", 2)
    image = torch.zeros(2, 3, 96, 256)
    b = {
        "observation.state": torch.zeros(2, 13),
        "observation.images": [image, image],
        "action": torch.randn(2, 4, 7),
        "action_is_pad": torch.zeros(2, 4, dtype=torch.bool),
    }
    b["action"][:, :, 6] = torch.tensor([0.0, 1.0, 0.0, 1.0])
    loss, metrics = objective(network(b), b, network.config.kl_weight)
    loss.backward()
    assert "kld" in metrics
    assert network.action_head.pose.weight.grad.norm() > 0
    assert network.action_head.gripper_logit.weight.grad.norm() > 0
    save_file(network.state_dict(), tmp_path / "act.safetensors")
    info = {
        "backend": BACKEND,
        "action_representation": REPRESENTATION,
        "horizon": 4,
        "video_history": 2,
        "commands_m": COMMANDS_M.tolist(),
        "state_mean": [0] * 13,
        "state_scale": [1] * 13,
        "pose_mean": [0] * 6,
        "pose_scale": [1] * 6,
    }
    (tmp_path / "training.json").write_text(json.dumps(info))
    predict = load(tmp_path, 4, "cpu")
    pixels = np.zeros((2, 120, 160, 3), dtype=np.uint8)
    obs = {"state": np.zeros(13, np.float32), "wrist": pixels, "ego": pixels}
    out = predict(obs)
    assert out.shape == (4, 7) and np.isin(out[:, 6], COMMANDS_M).all()
    with pytest.raises(ValueError, match="missing wrist"):
        predict(dict(obs, wrist=pixels[-1:]))
    del info["commands_m"]
    (tmp_path / "training.json").write_text(json.dumps(info))
    with pytest.raises(KeyError, match="commands_m"):
        load(tmp_path, 4, "cpu")


def test_flow_head_trains_and_replays_seeded_chunks_with_discrete_gripper(tmp_path):
    from training.lerobot_dp_act.flow import BACKEND as FLOW
    from training.lerobot_dp_act.flow import INTEGRATION_STEPS, FlowPolicy
    from training.lerobot_dp_act.flow import load as load_flow
    from training.lerobot_dp_act.train_binary import evaluate

    torch.set_num_threads(1)
    network = FlowPolicy(4, "cpu", 1)
    image = torch.zeros(2, 3, 96, 128)
    b = {
        "observation.state": torch.zeros(2, 13),
        "observation.images": [image, image],
        "action": torch.randn(2, 4, 7),
        "action_is_pad": torch.zeros(2, 4, dtype=torch.bool),
    }
    b["action"][:, :, 6] = torch.tensor([0.0, 0.0, 1.0, 1.0])
    b["action_is_pad"][0, -1] = True
    loss = network.training_loss(b)
    loss.backward()
    assert network.velocity_out.weight.grad.norm() > 0
    assert network.gripper_logit.weight.grad.norm() > 0
    evaluation = evaluate(network, [b], 33)
    assert evaluate(network, [b], 33) == evaluation
    assert evaluate(network, [b], 44)["pose_l1"] != evaluation["pose_l1"]
    save_file(network.state_dict(), tmp_path / "act.safetensors")
    (tmp_path / "training.json").write_text(
        json.dumps(
            {
                "backend": FLOW,
                "action_representation": REPRESENTATION,
                "horizon": 4,
                "integration_steps": INTEGRATION_STEPS,
                "video_history": 1,
                "commands_m": COMMANDS_M.tolist(),
                "state_mean": [0] * 13,
                "state_scale": [1] * 13,
                "pose_mean": [0] * 6,
                "pose_scale": [1] * 6,
            }
        )
    )
    predict = load_flow(tmp_path, 4, "cpu")
    pixels = np.zeros((1, 96, 128, 3), dtype=np.uint8)
    obs = {"state": np.zeros(13, np.float32), "wrist": pixels, "ego": pixels}
    torch.manual_seed(55)
    first = predict(obs)
    torch.manual_seed(55)
    np.testing.assert_array_equal(first, predict(obs))
    assert np.isin(first[:, 6], COMMANDS_M).all()
    path = tmp_path / "training.json"
    changed = json.loads(path.read_text())
    changed["integration_steps"] += 1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="integration step"):
        load_flow(tmp_path, 4, "cpu")
