"""Make an ordinary N1.7 inference checkpoint, merging LoRA into its linear weights."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file

from . import GRIPPER_HEAD, GRIPPER_WEIGHTS


def export(run: Path, output: Path):
    audit = json.loads((run / "experiment_cfg/door_training.json").read_text())
    shards = sorted(run.glob("model*.safetensors"))
    if not shards or output.exists():
        raise ValueError("expected a complete training output and a fresh export path")
    index = {}
    for shard in shards:
        with safe_open(shard, framework="pt") as store:
            for key in store.keys():
                if key in index:
                    raise ValueError(f"duplicate tensor {key}")
                index[key] = shard

    def tensor(key):
        with safe_open(index[key], framework="pt") as store:
            return store.get_tensor(key)

    base_suffix = ".base_layer.weight"
    weights = [k for k in index if k.endswith(base_suffix)]
    adapters = {k for k in index if ".lora_" in k}
    expected = {
        k.removesuffix(base_suffix) + f".lora_{side}.default.weight"
        for k in weights
        for side in "AB"
    }
    if adapters != expected or bool(weights) != (audit["mode"] == "lora"):
        raise ValueError("adapter and base weight keys disagree with the trained mode")
    scale = audit["lora_alpha"] / audit["lora_rank"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        dest = Path(temporary) / "export"
        dest.mkdir()
        classifier_prefix = "action_head.classifier."
        classifier = {k.removeprefix(classifier_prefix): tensor(k) for k in index
                      if k.startswith(classifier_prefix)}
        if ("gripper_head" in audit) != bool(classifier):
            raise ValueError("missing or unregistered categorical gripper weights")
        if classifier:
            if audit["gripper_head"] != GRIPPER_HEAD or set(classifier) != {"0.weight", "0.bias", "2.weight", "2.bias"}:
                raise ValueError("unexpected categorical gripper architecture")
            save_file(classifier, dest / GRIPPER_WEIGHTS, metadata={"format": "pt"})
        names, size = {}, 0
        for shard in shards:
            packed = {}
            for key in (k for k in index if index[k] == shard and k not in adapters
                        and not k.startswith(classifier_prefix)):
                value = tensor(key)
                if key.endswith(base_suffix):
                    prefix = key.removesuffix(base_suffix)
                    a, b = (
                        tensor(prefix + f".lora_{side}.default.weight").float() for side in "AB"
                    )
                    if a.shape[0] != audit["lora_rank"] or b.shape[1] != a.shape[0]:
                        raise ValueError(f"unexpected LoRA dimensions: {prefix}")
                    value = (value.float() + (b @ a) * scale).to(value.dtype)
                target = key.replace(".base_layer.", ".").replace("action_head.flow.", "action_head.")
                if target in names:
                    raise ValueError(f"duplicate merged tensor {target}")
                packed[target] = value
                names[target] = shard.name
                size += value.numel() * value.element_size()
            if packed:
                save_file(packed, dest / shard.name, metadata={"format": "pt"})
        if len(shards) > 1:
            (dest / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": size}, "weight_map": names})
            )
        shutil.copy2(run / "config.json", dest)
        for name in ("processor_config.json", "statistics.json", "embodiment_id.json"):
            shutil.copy2(run / "processor" / name, dest)
        (dest / "door_training.json").write_text(
            json.dumps({**audit, "merged_language_projections": len(weights)}, indent=2)
        )
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.run, args.output)
