"""Reserve enough free space for data staging and three sequential N1.7 comparisons."""

import argparse
from pathlib import Path
import shutil

MODEL = Path(
    "/data2/buaalibozhao/gr00t-n1.7/huggingface/hub/models--nvidia--GR00T-N1.7-3B/"
    "snapshots/2fc962b973bccdd5d8ce4f67cc63b264d6886495"
)


def required_space(weights, transfer_bytes, modes=3):
    # Per completed mode: one rolling model-only checkpoint, final output and merged export.
    # Allow one additional model-sized generation while saving or replacing a checkpoint.
    return weights * (3 * modes + 1) + transfer_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--transfer-bytes", type=int, default=0)
    args = parser.parse_args()
    sizes = [f.stat().st_size for f in MODEL.glob("model*.safetensors")]
    if not sizes or args.transfer_bytes < 0:
        parser.error("the pinned offline checkpoint and a nonnegative transfer size are required")
    budget = required_space(sum(sizes), args.transfer_bytes)
    free = shutil.disk_usage(args.directory).free
    if free < budget:
        raise RuntimeError(f"Slurm release needs {budget} bytes, {free} free on {args.directory}")


if __name__ == "__main__":
    main()
