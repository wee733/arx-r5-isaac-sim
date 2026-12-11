"""One recurrent policy session per PolicyRPC connection."""
import logging
import socket
from contextlib import closing
from pathlib import Path

import numpy as np

from door_sim.rpc.policy import observation, receive, send, validate_chunk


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
                    except FloatingPointError as error:
                        logging.warning("PolicyRPC session closed on nonfinite output: %s", error)
                        try:
                            send(conn, error="nonfinite", detail=str(error))
                        except OSError:
                            pass
                    except (TimeoutError, KeyError, ValueError) as error:
                        logging.warning("PolicyRPC session closed: %s", error)
                        try:
                            send(conn, error="invalid", detail=str(error))
                        except OSError:
                            pass
                    finally:
                        del session
        finally:
            path.unlink()
