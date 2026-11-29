#!/usr/bin/env bash
# Usage: sync_submit.sh DATASET STATIONS_JSON CANARY_JSON
set -euo pipefail
[[ $# == 3 ]] || { echo "usage: $0 DATASET STATIONS_JSON CANARY_JSON" >&2; exit 2; }
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
dataset=$(realpath -e -- "$1")
stations=$(realpath -e -- "$2")
canary=$(realpath -e -- "$3")
python=${PYTHON:-python3}
export PYTHONPATH="$repo/src:$repo"
transfer=$(mktemp -d)
trap 'rm -rf -- "$transfer"' EXIT
"$python" -m door_stack.eval.release --dataset "$dataset" --stations "$stations" --canary-report "$canary" > "$transfer/release.json"
mkdir "$transfer/src"
cp -a "$repo/src/door_stack" "$transfer/src/"
mkdir -p "$transfer/training"
cp -a "$repo/training/__init__.py" "$repo/training/common" "$repo/training/groot_n17" "$transfer/training/"
cp --reflink=auto -aL "$dataset" "$transfer/dataset"
cp -- "$stations" "$transfer/stations.json"
cp -- "$canary" "$transfer/canary.json"
"$python" - "${STATE_DROPOUT:-0}" "${VIDEO_HISTORY:-2}" "${TRAIN_STEPS:-10000}" "$transfer/training_args.json" <<'PYARGS'
import json
from pathlib import Path
import sys
dropout, history, steps = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
if not 0 <= dropout <= 1 or min(history, steps) <= 0:
    raise ValueError("invalid state dropout, camera history or training budget")
Path(sys.argv[4]).write_text(json.dumps(dict(dropout=dropout, history=history, steps=steps)) + "\n")
PYARGS
cd "$transfer"
"$python" -m door_stack.eval.release --dataset dataset --stations stations.json --canary-report canary.json > copied-release.json
cmp release.json copied-release.json
find . -name __pycache__ -type d -prune -exec rm -rf -- {} +
find . -type f ! -name MANIFEST.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > MANIFEST.sha256
ssh_config=${DOOR_SSH_CONFIG:-"$HOME/.ssh/arx_gr00t_monitor.conf"}
host=${DOOR_SSH_HOST:-arx-gr00t-server}
ssh=(ssh -o BatchMode=yes -F "$ssh_config")
release_id=$(sha256sum MANIFEST.sha256 | cut -d' ' -f1)
parent=/data2/buaalibozhao/gr00t-n1.7/tasks
remote="$parent/door_stack_$release_id"
stage=$("${ssh[@]}" "$host" "mktemp -d '$parent/.door_stack_transfer_XXXXXXXX'")
[[ $stage =~ ^/data2/buaalibozhao/gr00t-n1\.7/tasks/\.door_stack_transfer_[A-Za-z0-9]+$ ]]
printf -v ssh_command '%q ' "${ssh[@]}"
rsync -a -e "$ssh_command" ./ "$host:$stage/"
job=$("${ssh[@]}" "$host" bash -s -- "$stage" "$remote" "$release_id" <<'REMOTE'
set -euo pipefail
stage=$1
dest=$2
digest=$3
cd "$stage"
echo "$digest  MANIFEST.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c MANIFEST.sha256
(
  flock -x 8
  if [[ -d $dest ]]; then
    cmp -- MANIFEST.sha256 "$dest/MANIFEST.sha256"
    cd /
    rm -rf -- "$stage"
  else
    mv -T -- "$stage" "$dest"
  fi
) 8> "$dest.lock"
cd "$dest"
bash training/groot_n17/submit.sh
REMOTE
)
[[ $job =~ ^[0-9]+([\;][A-Za-z0-9._-]+)?$ ]]
local_receipt="$repo/generated/server_submissions/$release_id"
mkdir -p -- "$local_receipt"
cp release.json training_args.json MANIFEST.sha256 "$local_receipt/"
"$python" - "$host" "$remote" "$job" "$local_receipt/submission.json" <<'RECEIPT'
import json
from pathlib import Path
import sys
path = Path(sys.argv[4])
path.write_text(json.dumps(dict(host=sys.argv[1], directory=sys.argv[2], slurm_job=sys.argv[3]), indent=2) + "\n")
print(path.read_text())
RECEIPT
