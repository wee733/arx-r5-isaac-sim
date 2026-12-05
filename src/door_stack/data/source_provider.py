"""A verified AutoData source annotation shared by one or more collection processes."""
from dataclasses import dataclass
import errno
import json
from pathlib import Path
import tempfile

import h5py

from door_stack.data.fingerprint import file_digest
from door_stack.data.autodata_sources import annotate_source


@dataclass(frozen=True)
class QualifiedPregrasp:
    annotated: Path
    configs: Path
    source_id: str
    parent_digest: str
    controller: str

    def __call__(self, env):
        from door_stack.teacher.retarget import pregrasp
        return pregrasp(env, self.annotated, self.configs)

    def bind(self, episode):
        if (episode.attrs["split"] != "training" or episode.attrs["condition"] != self.controller
                or episode.attrs["source_id"] == self.source_id):
            raise ValueError("The target must be a distinct training station using the qualified controller")
        episode.attrs["parent_sources_json"] = json.dumps([self.source_id])
        episode.attrs["parent_episode_sha256"] = self.parent_digest


def make_pregrasp_provider(annotated, audit, configs):
    if file_digest(annotated) != audit["annotation_sha256"]:
        raise ValueError("AutoData annotation digest disagrees with the admitted source")
    with h5py.File(annotated) as f:
        attrs = f["data/demo_0"].attrs
        if (attrs["source_hdf5_sha256"] != audit["source_hdf5_sha256"] or attrs["split"] != "training"
                or attrs["source_id"] != audit["source_id"]):
            raise ValueError("AutoData annotations have different source provenance")
    return QualifiedPregrasp(annotated, configs, audit["source_id"], audit["source_hdf5_sha256"], audit["controller"])


def prepare_seed_provider(*, source, gate, stations, output, configs):
    """Atomically create one numeric annotation; validate evidence again in each production process."""
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "qualified_seed"
    if not cache.exists():
        with tempfile.TemporaryDirectory(dir=output, prefix=".annotation-") as tmp:
            staging = Path(tmp) / "qualified_seed"
            staging.mkdir()
            source_file = staging / "source.hdf5"
            audit = annotate_source(source, gate, stations, source_file, configs)
            audit["annotation_sha256"] = file_digest(source_file)
            (staging / "source.json").write_text(json.dumps(audit, indent=2))
            try:
                staging.rename(cache)
            except OSError as e:
                if e.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
    else:
        audit = annotate_source(source, gate, stations, None, configs)
    stored = json.loads((cache / "source.json").read_text())
    if any(stored[k] != v for k, v in audit.items() if k != "annotation_sha256"):
        raise ValueError("The batch annotation cache belongs to a different verified source")
    return make_pregrasp_provider(cache / "source.hdf5", stored, configs)
