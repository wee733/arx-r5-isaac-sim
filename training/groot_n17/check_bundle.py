"""Package or verify the measured fast_dev5 qualification for one GR00T LoRA run."""

import argparse
import json
from pathlib import Path
from shutil import copy2, copytree

from door_stack.data.auditor import file_digest
from door_stack.data.fingerprint import directory_digest, fingerprint
from door_stack.eval.fast_dev import load, measured_report
from training.common.mixer import load_mixture


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def qualify(mixture, workspace, evaluation, checkpoint, *, local=False):
    from door_stack.data.expansion import inspect, verify_raw

    trained = load(checkpoint / "training.json")
    if "datasets" not in trained or "fit_source_sha256" not in trained:
        raise ValueError("qualification requires a policy trained on a registered DAgger mixture")
    fast = measured_report(workspace, evaluation, directory_digest(checkpoint))
    if fast["strict"] < 3:
        raise ValueError(f"fast_dev5 measured strict opens {fast['strict']}/5; LoRA needs 3/5")
    groups = load(mixture)["datasets"]
    native = load_mixture(mixture)
    fit = set(trained["fit_source_sha256"])
    workspace_hash = file_digest(workspace)
    frozen = load(workspace)
    datasets = []
    online = set()
    all_sources = set()
    for group, config, binding in zip(groups, native, trained["datasets"], strict=True):
        root = Path(config["dataset_paths"][0])
        if group["domain"] not in {"sim", "dagger"}:
            raise ValueError("this zero-real-data LoRA comparison uses simulation and DAgger")
        signature, sources, clips, by_source, _ = inspect(
            root, frozen, workspace_hash, verify_parent_physics=local
        )
        digest = fingerprint(root)
        if (digest != binding["fingerprint"] or group["domain"] != binding["domain"]
                or group["weight"] != binding["weight"]
                or set(binding["sources"]) != set(sources)):
            raise ValueError("evaluated student and proposed LoRA differ in data or mixing weight")
        all_sources.update(sources)
        interventions = {source for (source, _, _), (clip, _) in clips.items()
                         if "online_dagger" in clip and clip["recovery_frames"] > 0}
        online.update(interventions)
        if local and interventions:
            raw_index = root.with_name(root.name + ".sources.json")
            paths = load(raw_index)
            for source in sorted(interventions):
                raw = (raw_index.parent / paths[source]).resolve(strict=True)
                verify_raw(raw, by_source[source], clips, sources[source], frozen, signature[0])
        datasets.append(dict(domain=group["domain"], weight=group["weight"], fingerprint=digest,
                             sources=len(sources)))
    validation = set(trained["validation_source_sha256"])
    if fit & validation or fit | validation != all_sources:
        raise ValueError("student fit and validation sources differ from the audited mixture")
    if len(online) < 20 or not fit.intersection(online):
        raise ValueError(f"expected an online DAgger round in training, found {len(online)} accepted sources")
    return dict(fast_dev5=fast, workspace_sha256=workspace_hash, datasets=datasets,
                online_source_sha256=sorted(online), mode="lora", video_history=2, state_dropout=0.2)


def stage(bundle, mixture, workspace, evaluation, checkpoint):
    gate = qualify(mixture, workspace, evaluation, checkpoint, local=True)
    write(bundle / "release.json", gate)
    copy2(workspace, bundle / "stations.json")
    copytree(checkpoint, bundle / "student")
    local_eval = bundle / "fast_dev5"
    local_eval.mkdir()
    copy2(evaluation / "stations.json", local_eval)
    (local_eval / "development").mkdir()
    copy2(evaluation / "development/matrix.json", local_eval / "development")
    for row in gate["fast_dev5"]["by_station"]:
        src, dst = evaluation / row["directory"], local_eval / row["directory"]
        dst.mkdir(parents=True)
        for name in ("result.json", "physical.npz", "rollout.mp4"):
            copy2(src / name, dst / name)
    packed = []
    for i, group in enumerate(load(mixture)["datasets"]):
        relative = f"datasets/{i}"
        copytree((mixture.parent / group["path"]).resolve(strict=True), bundle / relative)
        packed.append(dict(group, path=relative))
    write(bundle / "mix.json", dict(datasets=packed))


def verify(bundle):
    gate = qualify(bundle / "mix.json", bundle / "stations.json", bundle / "fast_dev5",
                   bundle / "student")
    if gate != load(bundle / "release.json"):
        raise ValueError("bundle differs from the actual local DAgger and fast_dev5 qualification")
    args = load(bundle / "training_args.json")
    if (args["dropout"] != 0.2 or args["history"] != 2
            or type(args["steps"]) is not int or args["steps"] <= 0):
        raise ValueError("expected one LoRA run with history 2 and state dropout 0.2")


def decode_media(dataset):
    """Load both views through the pinned GR00T decoder before asking Slurm for GPUs."""
    import numpy as np
    from gr00t.utils.video_utils import get_frames_by_indices

    info = json.loads((dataset / "meta/info.json").read_text())
    for camera in ("wrist", "ego"):
        key = f"observation.images.{camera}"
        path = info["video_path"].format(video_key=key, episode_chunk=0, episode_index=0)
        frame = get_frames_by_indices(str(dataset / path), [0], {"num_ffmpeg_threads": 1})
        if (
            frame.shape != (1, *info["features"][key]["shape"])
            or frame.dtype != np.uint8
            or not np.ptp(frame[0])
        ):
            raise ValueError(f"native GR00T video decoder returned an invalid {camera} input")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--stage-from", nargs=4, type=Path,
                        metavar=("MIXTURE", "WORKSPACE", "EVALUATION", "CHECKPOINT"))
    parser.add_argument("--decode-media", action="store_true")
    args = parser.parse_args()
    if args.stage_from:
        stage(args.bundle, *args.stage_from)
    else:
        verify(args.bundle)
    if args.decode_media:
        for group in load(args.bundle / "mix.json")["datasets"]:
            decode_media(args.bundle / group["path"])
