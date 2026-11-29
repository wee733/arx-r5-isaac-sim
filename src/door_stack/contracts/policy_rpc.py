"""Versioned local policy transport. Arrays use metre/radian mount-frame coordinates."""

import io
import socket
import struct
from pathlib import Path
import numpy as np

PROTOCOL = 2
LIMIT = 32 * 1024**2


def receive_exact(sock, count):
    data = bytearray()
    while len(data) < count:
        piece = sock.recv(count - len(data))
        if not piece:
            raise EOFError("policy socket closed during message")
        data.extend(piece)
    return data


def receive(sock):
    (length,) = struct.unpack("!I", receive_exact(sock, 4))
    if not 0 < length <= LIMIT:
        raise ValueError("invalid RPC payload length")
    with np.load(io.BytesIO(receive_exact(sock, length)), allow_pickle=False) as values:
        return {k: values[k] for k in values.files}


def send(sock, arrays):
    payload = io.BytesIO()
    np.savez(payload, **arrays)
    size = payload.tell()
    if size > LIMIT:
        raise ValueError("RPC payload exceeds frame limit")
    sock.sendall(struct.pack("!I", size))
    sock.sendall(payload.getbuffer())


def verify_observation(obs, previous):
    if (
        int(obs["protocol"]) != PROTOCOL
        or obs["state"].shape != (13,)
        or not np.isfinite(obs["state"]).all()
    ):
        raise ValueError("invalid policy observation")
    stamp = float(obs["timestamp_s"])
    if not np.isfinite(stamp) or stamp < 0 or stamp <= previous:
        raise ValueError("stale policy observation timestamp")
    for key in ("wrist", "ego"):
        pixels = obs[key]
        if (
            pixels.dtype != np.uint8
            or pixels.ndim != 4
            or pixels.shape[0] not in (1, 2)
            or pixels.shape[-1] != 3
        ):
            raise ValueError(f"invalid {key} RGB history")
    if obs["wrist"].shape[0] != obs["ego"].shape[0]:
        raise ValueError("camera history length mismatch")
    return stamp


def verify_chunk(actions, steps):
    if actions.shape != (steps, 7) or not np.isfinite(actions).all():
        raise ValueError("invalid predicted mount-frame XYZ/rotvec/gripper chunk")
    return actions.astype("float32")


class PolicyRPC:
    def __init__(self, path: Path, horizon: int, timeout: float, reset_seed: int):
        self.socket = socket.socket(socket.AF_UNIX)
        self.socket.settimeout(timeout)
        self.socket.connect(str(path))
        send(self.socket, dict(protocol=PROTOCOL, reset_seed=reset_seed))
        hello = receive(self.socket)
        if (
            int(hello["protocol"]) != PROTOCOL
            or int(hello["horizon"]) != horizon
            or int(hello["reset_seed"]) != reset_seed
        ):
            self.socket.close()
            raise ValueError("policy protocol or horizon mismatch")
        self.checkpoint_id = str(hello["checkpoint"])
        self.previous = -np.inf
        self.horizon = horizon

    def infer(self, stamp, state, wrist, ego):
        obs = dict(protocol=PROTOCOL, timestamp_s=stamp, state=state, wrist=wrist, ego=ego)
        self.previous = verify_observation(obs, self.previous)
        send(self.socket, obs)
        result = receive(self.socket)
        if float(result["timestamp_s"]) != stamp:
            raise ValueError("policy reply stamp differs from request")
        return verify_chunk(result["actions"], self.horizon)

    def close(self):
        self.socket.close()


def serve(path: Path, predictor, horizon, timeout, checkpoint_id, seed_backend):
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        try:
            path.chmod(0o600)
            listener.listen(1)
            while True:
                conn, _ = listener.accept()
                with conn:
                    conn.settimeout(timeout)
                    opening = receive(conn)
                    seed = opening["reset_seed"].item()
                    if (
                        int(opening["protocol"]) != PROTOCOL
                        or type(seed) is not int
                        or not 0 <= seed < 2**32
                    ):
                        raise ValueError("invalid experiment seed or protocol")
                    seed_backend(seed)
                    send(
                        conn,
                        dict(
                            protocol=PROTOCOL,
                            horizon=horizon,
                            checkpoint=checkpoint_id,
                            reset_seed=seed,
                        ),
                    )
                    previous = -np.inf
                    while True:
                        # Simulation may pause between observations in a live session.
                        conn.settimeout(None)
                        if not conn.recv(1, socket.MSG_PEEK):
                            break
                        conn.settimeout(timeout)
                        obs = receive(conn)
                        previous = verify_observation(obs, previous)
                        actions = verify_chunk(predictor(obs), horizon)
                        send(conn, dict(timestamp_s=previous, actions=actions))
        finally:
            path.unlink()
