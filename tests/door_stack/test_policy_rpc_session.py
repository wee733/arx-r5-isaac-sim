"""Exercise the policy session over a real Unix socket in a separate process."""

import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from door_stack.contracts.policy_rpc import PROTOCOL, PolicyRPC, send, serve

FRAME_TIMEOUT = 0.2


def observation(stamp=0.0, delay=0.0):
    state = np.zeros(13)
    state[0] = delay
    image = np.zeros((1, 2, 2, 3), dtype=np.uint8)
    return dict(timestamp_s=stamp, state=state, wrist=image, ego=image)


def predictor(obs):
    time.sleep(float(obs["state"][0]))
    return np.random.rand(1, 7)


@pytest.fixture
def server(tmp_path):
    path = tmp_path / "rpc"
    child = subprocess.Popen([sys.executable, __file__, str(path)], stderr=subprocess.PIPE, text=True)
    try:
        # Successful connection and seed handshake are the readiness signal.
        deadline = time.monotonic() + 10
        while True:
            try:
                client = PolicyRPC(path, 1, 2.0, 13)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if child.poll() is not None or time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)
        try:
            yield client, child, path
        finally:
            client.close()
    finally:
        if child.poll() is None:
            child.terminate()
        _, errors = child.communicate(timeout=3)
        print(errors)


def test_idle_session_between_frames_and_new_seed_after_eof(server):
    client, child, path = server
    rng = np.random.RandomState(13)
    for stamp in (0.0, 1.0):
        time.sleep(2 * FRAME_TIMEOUT)
        obs = observation(stamp)
        actual = client.infer(obs.pop("timestamp_s"), **obs)
        np.testing.assert_array_equal(actual, rng.rand(1, 7).astype("float32"))
    client.close()
    fresh = PolicyRPC(path, 1, 2.0, 57)
    try:
        obs = observation()
        actual = fresh.infer(obs.pop("timestamp_s"), **obs)
        np.testing.assert_array_equal(actual, np.random.RandomState(57).rand(1, 7).astype("float32"))
        assert child.poll() is None
    finally:
        fresh.close()


@pytest.mark.parametrize(("data", "message"), [
    (b"\x00", "TimeoutError"),
    (struct.pack("!I", 12) + b"\x01", "TimeoutError"),
    (struct.pack("!I", 0), "invalid RPC payload length"),
    (None, "stale policy observation timestamp"),
])
def test_incomplete_or_invalid_request_fails(server, data, message):
    client, child, _ = server
    if data is None:
        obs = observation()
        client.infer(obs["timestamp_s"], obs["state"], obs["wrist"], obs["ego"])
        send(client.socket, dict(protocol=PROTOCOL, **obs))
    else:
        client.socket.sendall(data)
    assert child.wait(timeout=3) != 0
    errors = child.stderr.read()
    print(errors)
    assert message in errors


def test_client_reply_timeout_remains_finite(server):
    client, _, _ = server
    obs = observation(delay=0.5)
    client.socket.settimeout(FRAME_TIMEOUT)
    with pytest.raises(socket.timeout):
        client.infer(obs.pop("timestamp_s"), **obs)


if __name__ == "__main__":
    serve(Path(sys.argv[1]), predictor, 1, FRAME_TIMEOUT, "test-checkpoint", np.random.seed)
