#!/usr/bin/env bash
# Usage: sync_submit.sh QUALIFIED STATIONS CANARY [--expanded-dataset DATASET [--expanded-sources JSON]] [--prepare-only DIR]
set -euo pipefail
usage() { echo "usage: $0 QUALIFIED STATIONS CANARY [--expanded-dataset DATASET [--expanded-sources JSON]] [--prepare-only DIR]" >&2; exit 2; }
(( $# >= 3 )) || usage
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
qualified=$(realpath -e -- "$1")
stations=$(realpath -e -- "$2")
canary=$(realpath -e -- "$3")
shift 3
expanded=
raw_index=
prepare_only=
while (($#)); do
  (($# >= 2)) || usage
  case $1 in
    --prepare-only) prepare_only=$(realpath -m -- "$2");;
    --expanded-dataset) expanded=$(realpath -e -- "$2");;
    --expanded-sources) raw_index=$(realpath -e -- "$2");;
    *) usage;;
  esac
  shift 2
done
[[ -z $raw_index || -n $expanded ]] || usage
python=$(realpath -se -- "$(command -v -- "${PYTHON:-python3}")")
export PYTHONPATH="$repo/src:$repo"
if [[ -n $prepare_only ]]; then
  [[ ! -e $prepare_only ]] || { echo "Prepared output already exists: $prepare_only" >&2; exit 2; }
  mkdir -p -- "$(dirname -- "$prepare_only")"
  transfer=$(mktemp -d -- "$(dirname -- "$prepare_only")/.door-stack-prepare-XXXXXXXX")
else
  transfer=$(mktemp -d)
fi
trap 'rm -rf -- "$transfer"' EXIT
"$python" -m door_stack.eval.release --dataset "$qualified" --stations "$stations" --canary-report "$canary" --verify-parent-physics > "$transfer/release.json"
mkdir "$transfer/src"
cp -a "$repo/src/door_stack" "$transfer/src/"
mkdir -p "$transfer/training"
cp -a "$repo/training/__init__.py" "$repo/training/common" "$repo/training/groot_n17" "$transfer/training/"
if [[ -n $expanded ]]; then
  raw_index=${raw_index:-"${expanded}.sources.json"}
  "$python" -m door_stack.data.expansion --qualified "$qualified" --expanded "$expanded" --stations "$stations" \
      --raw-source-index "$raw_index" > "$transfer/expansion.json"
  cp --reflink=auto -aL "$qualified" "$transfer/qualified"
  cp --reflink=auto -aL "$expanded" "$transfer/dataset"
  echo '{"expanded":true}' > "$transfer/training_input.json"
else
  cp --reflink=auto -aL "$qualified" "$transfer/dataset"
  echo '{"expanded":false}' > "$transfer/training_input.json"
fi
cp -- "$stations" "$transfer/stations.json"
cp -- "$canary" "$transfer/canary.json"
"$python" - "${STATE_DROPOUT:-0}" "${VIDEO_HISTORY:-2}" "${TRAIN_STEPS:-10000}" "$transfer/training_args.json" <<'PYARGS'
import json
from pathlib import Path
import sys
dropout, history, steps = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
if not 0 <= dropout <= 1 or history not in (1, 2) or steps <= 0:
    raise ValueError("invalid state dropout, camera history or training budget")
Path(sys.argv[4]).write_text(json.dumps(dict(dropout=dropout, history=history, steps=steps)) + "\n")
PYARGS
cd "$transfer"
"$python" -m training.groot_n17.check_bundle --bundle "$transfer"
find . -name __pycache__ -type d -prune -exec rm -rf -- {} +
find . -type f ! -name MANIFEST.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > MANIFEST.sha256
if [[ -n $prepare_only ]]; then
  sha256sum --quiet -c MANIFEST.sha256
  mv -T -- "$transfer" "$prepare_only"
  trap - EXIT
  echo "Prepared verified Slurm bundle: $prepare_only"
  exit 0
fi
ssh_config=${DOOR_SSH_CONFIG:-"$HOME/.ssh/arx_gr00t_monitor.conf"}
host=${DOOR_SSH_HOST:-arx-gr00t-server}
ssh=(ssh -o BatchMode=yes -F "$ssh_config")
release_id=$(sha256sum MANIFEST.sha256 | cut -d' ' -f1)
parent=/data2/buaalibozhao/gr00t-n1.7/tasks
remote="$parent/door_stack_$release_id"
transfer_bytes=$(du -sb . | cut -f1)
"${ssh[@]}" "$host" python3 - --directory "$parent" --transfer-bytes "$transfer_bytes" < training/groot_n17/storage.py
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
cp release.json training_input.json training_args.json MANIFEST.sha256 "$local_receipt/"
if [[ -n $expanded ]]; then cp expansion.json "$local_receipt/"; fi
"$python" - "$host" "$remote" "$job" "$local_receipt/submission.json" <<'RECEIPT'
import json
from pathlib import Path
import sys
path = Path(sys.argv[4])
path.write_text(json.dumps(dict(host=sys.argv[1], directory=sys.argv[2], slurm_job=sys.argv[3]), indent=2) + "\n")
print(path.read_text())
RECEIPT
