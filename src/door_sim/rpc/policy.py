"""Length-prefixed NumPy arrays over a Unix socket. One connection per physical reset."""
import io
import logging
from pathlib import Path
import socket
import struct
from contextlib import closing

import numpy as np

from door_sim.env.contract import finite

LIMIT = 4 * 1024**2


def read_exact(conn, size):
    payload = bytearray()
    while len(payload) < size:
        part = conn.recv(size-len(payload))
        if not part:
            raise EOFError("incomplete policy RPC message")
        payload.extend(part)
    return payload


def receive(conn):
    size, = struct.unpack("!I", read_exact(conn, 4))
    if not 0 < size <= LIMIT:
        raise ValueError("invalid policy message length")
    with np.load(io.BytesIO(read_exact(conn, size)), allow_pickle=False) as message:
        return dict(message)


def send(conn, **arrays):
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    data = stream.getvalue()
    conn.sendall(struct.pack("!I", len(data)) + data)


def observation(message, previous):
    t = float(message["timestamp"])
    if not np.isfinite(t) or t <= previous:
        raise ValueError("stale or nonfinite policy timestamp")
    state = finite(message["state"], "policy state")
    wrist, ego = message["wrist_rgb"], message["ego_rgb"]
    if state.shape != (20,) or any(x.shape != (480, 640, 3) or x.dtype != np.uint8 for x in (wrist, ego)):
        raise ValueError("invalid state or camera shape/dtype")
    return t, (state, wrist, ego)


def validate_chunk(chunk):
    finite(chunk, "policy predictions")
    if chunk.ndim != 2 or chunk.shape[1] != 7 or len(chunk) == 0 or np.any((chunk[:, 6] < 0) | (chunk[:, 6] > 1)):
        raise ValueError("expected H x 7 joint/pose predictions with opening probabilities")
    return chunk


def serve_sessions(path, session_factory, action_space):
    path = Path(path)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        try:
            path.chmod(0o600)
            listener.listen()
            while True:
                conn, _ = listener.accept()
                with closing(conn):
                    session = session_factory()
                    try:
                        conn.settimeout(180)
                        previous = -np.inf
                        send(conn, action_space=action_space)
                        while True:
                            request = receive(conn)
                            op = str(request["op"])
                            if op == "end":
                                break
                            if op != "predict":
                                raise ValueError(f"unknown RPC operation {op!r}")
                            previous, features = observation(request, previous)
                            chunk = validate_chunk(session(*features))
                            send(conn, timestamp=previous, chunk=chunk)
                    except (EOFError, ConnectionError):
                        pass  # Closing a socket discards its session, even without an end message.
                    except (FloatingPointError, TimeoutError, KeyError, ValueError) as error:
                        code = "nonfinite" if isinstance(error, FloatingPointError) else "invalid"
                        logging.warning("PolicyRPC session closed (%s): %s", code, error)
                        try:
                            send(conn, error=code, detail=str(error))
                        except OSError:
                            pass
                    finally:
                        del session
        finally:
            path.unlink()


def serve(path, predict, action_space):
    serve_sessions(path, lambda: predict, action_space)


class Client:
    def __init__(self, path, action_space):
        self.conn = socket.socket(socket.AF_UNIX)
        self.conn.settimeout(180)
        self.conn.connect(str(path))
        if str(receive(self.conn)["action_space"]) != action_space:
            raise ValueError("policy checkpoint and requested action space disagree")

    def infer(self, timestamp, obs):
        send(self.conn, op="predict", timestamp=timestamp, state=obs["state"][0],
             wrist_rgb=obs["wrist_rgb"][0], ego_rgb=obs["ego_rgb"][0])
        reply = receive(self.conn)
        if "error" in reply:
            code = str(reply["error"])
            detail = str(reply["detail"])
            if code == "nonfinite":
                raise FloatingPointError(detail)
            raise ValueError(f"policy server error ({code}): {detail}")
        if float(reply["timestamp"]) != timestamp:
            raise ValueError("stale policy response")
        return validate_chunk(reply["chunk"])

    def close(self):
        send(self.conn, op="end")
        self.conn.close()
