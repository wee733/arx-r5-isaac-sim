#!/usr/bin/env bash
#SBATCH --job-name=door-n17
#SBATCH --partition=gpu
#SBATCH --account=lab
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=slurm-%j.out
set -euo pipefail
bundle=${SLURM_SUBMIT_DIR:?}
cd "$bundle"
sha256sum --quiet -c MANIFEST.sha256
source training/groot_n17/server_env.sh
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
"$python" -m training.groot_n17.check_bundle --bundle "$bundle" --decode-media
args_json=$("$python" -c 'import json; d=json.load(open("training_args.json")); print(d["dropout"], d["history"], d["steps"])')
read -r dropout history steps <<< "$args_json"
mode=lora
job="$bundle/runs/${SLURM_JOB_ID}_$mode"
mkdir -p "$bundle/runs"
mkdir "$job"
mkdir "$job/nvidia"
hub=/data2/buaalibozhao/gr00t-n1.7/huggingface/hub
backbone="$hub/models--nvidia--Cosmos-Reason2-2B/snapshots/9ce19a195e423419c349abfc86fd07178b230561"
base="$hub/models--nvidia--GR00T-N1.7-3B/snapshots/2fc962b973bccdd5d8ce4f67cc63b264d6886495"
ln -s "$backbone" "$job/nvidia/Cosmos-Reason2-2B"
cd "$job"
# Upstream stores normalization statistics beside each dataset's metadata.
"$python" - "$bundle" <<'PY_MIX'
import json
from pathlib import Path
import shutil
import sys
bundle = Path(sys.argv[1])
mix = json.loads((bundle / "mix.json").read_text())
for part in mix["datasets"]:
    dest = Path(part["path"])
    source = bundle / dest
    shutil.copytree(source / "meta", dest / "meta")
    for name in ("data", "videos"):
        (dest / name).symlink_to(source / name, target_is_directory=True)
Path("mix.json").write_text(json.dumps(mix) + "\n")
PY_MIX
"$python" -m torch.distributed.run --standalone --nproc_per_node=2 --module training.groot_n17.train \
  --mode "$mode" --mix mix.json --base "$base" --backbone "$backbone" --output "$job/model" \
  --state-dropout "$dropout" --video-history "$history" --steps "$steps"
"$python" -m training.groot_n17.export "$job/model" "$job/inference"
# Bind the exported model to the submitted job and immutable training bundle.
"$python" - "$bundle" "$job" "$mode" <<'PY_RECEIPT'
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from door_stack.data.fingerprint import directory_digest

bundle, job = map(Path, sys.argv[1:3])
mode = sys.argv[3]
job_id = os.environ["SLURM_JOB_ID"]
issued = (bundle / "submission.txt").read_text().strip().split(";")[0]
if issued != job_id:
    raise ValueError("Slurm job differs from the submitted training receipt")
manifest = sha256((bundle / "MANIFEST.sha256").read_bytes()).hexdigest()
results = bundle / "results"
results.mkdir(exist_ok=True)
dest = results / f"{job_id}_{mode}.json"
receipt = dict(job_id=job_id, mode=mode,
               relative_checkpoint=str((job / "inference").relative_to(bundle)),
               checkpoint_sha256=directory_digest(job / "inference"),
               manifest_sha256=manifest, training_args=json.loads((bundle / "training_args.json").read_text()),
               stations_sha256=sha256((bundle / "stations.json").read_bytes()).hexdigest())
temporary = dest.with_suffix(".partial")
temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
temporary.replace(dest)
PY_RECEIPT
