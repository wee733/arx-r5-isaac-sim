#!/usr/bin/env bash
# Run from the verified release directory on a Slurm login node.
set -euo pipefail
bundle=$(pwd -P)
source training/groot_n17/server_env.sh
exec 9> .submission.lock
flock -x 9
sha256sum --quiet -c MANIFEST.sha256
"$python" -m training.groot_n17.check_bundle --bundle "$bundle" --decode-media
if [[ ! -f submission.txt ]]; then
  "$python" -m training.groot_n17.storage --directory "$bundle"
  receipt=$(sbatch --parsable training/groot_n17/train.sbatch)
  [[ $receipt =~ ^[0-9]+([\;][A-Za-z0-9._-]+)?$ ]]
  printf '%s\n' "$receipt" > .submission.tmp
  mv -- .submission.tmp submission.txt
fi
cat -- submission.txt
