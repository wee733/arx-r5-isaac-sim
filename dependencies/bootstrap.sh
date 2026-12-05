#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
GIT_LFS_SKIP_SMUDGE=1 git -c protocol.file.allow=always \
  -c "submodule.third_party/AutoData.url=$root/dependencies/autodata-fork.bundle" \
  submodule update --init -- third_party/AutoData
GIT_LFS_SKIP_SMUDGE=1 git -C third_party/AutoData -c url.https://github.com/.insteadOf=git@github.com: \
  submodule update --init --recursive --depth 1
