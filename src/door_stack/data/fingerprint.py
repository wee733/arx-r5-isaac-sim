"""Portable digest of the exact LeRobot package, including frame and video bytes."""

import hashlib
from pathlib import Path


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def directory_digest(root: Path):
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"empty package {root}")
    digest = hashlib.sha256()
    for p in files:
        digest.update(p.relative_to(root).as_posix().encode() + b"\0")
        digest.update(p.stat().st_size.to_bytes(8, "big"))
        with p.open("rb") as src:
            for content in iter(lambda: src.read(4 * 1024 * 1024), b""):
                digest.update(content)
    return digest.hexdigest()


def fingerprint(root: Path):
    if not (root / "meta/audit.json").is_file():
        raise ValueError("dataset has no audited package")
    return directory_digest(root)
