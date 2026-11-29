#!/usr/bin/env bash
# Run from the verified release directory on a Slurm login node.
set -euo pipefail
bundle=$(pwd -P)
runtime=/data2/buaalibozhao/gr00t-n1.7/tasks/b2arx_wurenyuan_full_20261020/runtime
python="$runtime/venv-official-dac54b3/bin/python"
export PYTHONPATH="$bundle:$bundle/src"
exec 9> .submission.lock
flock -x 9
sha256sum --quiet -c MANIFEST.sha256
"$python" -m door_stack.eval.release --dataset dataset --stations stations.json --canary-report canary.json > .remote-release.json
cmp -- release.json .remote-release.json
if [[ ! -f submission.txt ]]; then
  receipt=$(sbatch --parsable training/groot_n17/train.sbatch)
  [[ $receipt =~ ^[0-9]+([\;][A-Za-z0-9._-]+)?$ ]]
  printf '%s\n' "$receipt" > .submission.tmp
  mv -- .submission.tmp submission.txt
fi
cat -- submission.txt
