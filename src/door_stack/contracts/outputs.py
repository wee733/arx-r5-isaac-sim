"""Serialize experiment outputs and preserve interrupted attempts for diagnosis."""

from contextlib import contextmanager
import fcntl
from uuid import uuid4


@contextmanager
def resume_output(directory, receipt):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with (directory.parent / f".{directory.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        complete = (directory / receipt).is_file()
        if not complete and directory.exists():
            directory.rename(directory.with_name(f".{directory.name}.interrupted-{uuid4().hex}"))
        yield complete
