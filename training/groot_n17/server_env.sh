#!/usr/bin/env bash
# Source from the verified release directory on a login or compute node.
runtime=/data2/buaalibozhao/gr00t-n1.7/tasks/b2arx_wurenyuan_full_20261020/runtime
repo="$runtime/Isaac-GR00T-dac54b3"
python="$runtime/venv-official-dac54b3/bin/python"
ffmpeg_lib=/data2/buaalibozhao/gr00t-n1.7/tools/ffmpeg-env/lib
[[ -r "$ffmpeg_lib/libavdevice.so.60" ]]
[[ "$(git -C "$repo" rev-parse HEAD)" == dac54b313160c201c450f97df0fd74ebd379c892 ]]
[[ -z "$(git -C "$repo" status --porcelain -- gr00t)" ]]
export LD_LIBRARY_PATH="$ffmpeg_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$bundle:$bundle/src:$repo"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1
