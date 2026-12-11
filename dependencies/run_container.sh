#!/usr/bin/env bash
set -euo pipefail
[[ "$#" -ge 4 && "$1" == --output && "$3" == --exec ]] || {
  echo 'Usage: run_container.sh --output DIR --exec COMMAND [ARGS...]' >&2
  exit 2
}
root="$(cd "$(dirname "$0")/.." && pwd)"
output="$(realpath -m "$2")"
shift 3
cache="$root/generated/runtime/autodata_cache"
mkdir -p "$cache" "$output"
image="$(python3 -c 'import sys,json; print(json.load(open(sys.argv[1]))["runtime"]["image"])' "$root/dependencies/autodata.lock.json")"
args=(--rm --gpus all --runtime nvidia --ipc private --shm-size=2g --net host
  --ulimit memlock=-1 --ulimit stack=-1 --workdir /workspaces/arx
  -v "$root:/workspaces/arx:ro" -v "$output:/outputs" -v "$cache:/home/$(id -un)/.cache"
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y -e "DOCKER_RUN_USER_ID=$(id -u)" -e "DOCKER_RUN_USER_NAME=$(id -un)"
  -e "DOCKER_RUN_GROUP_ID=$(id -g)" -e "DOCKER_RUN_GROUP_NAME=$(id -gn)"
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1
  -e ISAACLAB_PATH=/workspaces/autodata/submodules/IsaacLab-Arena/submodules/IsaacLab)
if [[ -e "$root/assets/wurenyuan/Wurenyuan_Hybrid.usda" ]]; then
  args+=(-v "$(realpath "$root/assets/wurenyuan"):/workspaces/assets/wurenyuan:ro")
fi
exec docker run "${args[@]}" "$image" env PYTHONPATH=/workspaces/arx/src:/workspaces/arx:/workspaces/autodata "$@"
