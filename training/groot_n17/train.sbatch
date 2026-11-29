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
#SBATCH --array=0-2%1
#SBATCH --output=slurm-%A_%a.out
set -euo pipefail
bundle=${SLURM_SUBMIT_DIR:?}
cd "$bundle"
sha256sum --quiet -c MANIFEST.sha256
runtime=/data2/buaalibozhao/gr00t-n1.7/tasks/b2arx_wurenyuan_full_20261020/runtime
repo="$runtime/Isaac-GR00T-dac54b3"
python="$runtime/venv-official-dac54b3/bin/python"
[[ "$(git -C "$repo" rev-parse HEAD)" == dac54b313160c201c450f97df0fd74ebd379c892 ]]
[[ -z "$(git -C "$repo" status --porcelain -- gr00t)" ]]
export PYTHONPATH="$bundle:$bundle/src:$repo"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
"$python" -m door_stack.eval.release --dataset dataset --stations stations.json --canary-report canary.json > /dev/null
args_json=$("$python" -c 'import json; d=json.load(open("training_args.json")); print(d["dropout"], d["history"], d["steps"])')
read -r dropout history steps <<< "$args_json"
modes=(frozen_vlm lora full)
mode=${modes[${SLURM_ARRAY_TASK_ID:?}]}
job="$bundle/runs/${SLURM_JOB_ID}_$mode"
mkdir -p "$bundle/runs"
mkdir "$job"
mkdir "$job/nvidia"
hub=/data2/buaalibozhao/gr00t-n1.7/huggingface/hub
backbone="$hub/models--nvidia--Cosmos-Reason2-2B/snapshots/9ce19a195e423419c349abfc86fd07178b230561"
base="$hub/models--nvidia--GR00T-N1.7-3B/snapshots/2fc962b973bccdd5d8ce4f67cc63b264d6886495"
ln -s "$backbone" "$job/nvidia/Cosmos-Reason2-2B"
cd "$job"
# Upstream writes statistics beside each dataset. Keep the released bytes immutable.
mkdir dataset
cp -a "$bundle/dataset/meta" dataset/
ln -s "$bundle/dataset/data" dataset/data
ln -s "$bundle/dataset/videos" dataset/videos
echo '{"datasets":[{"domain":"sim","path":"dataset","weight":1.0}]}' > mix.json
"$python" -m torch.distributed.run --standalone --nproc_per_node=2 --module training.groot_n17.train \
  --mode "$mode" --mix mix.json --base "$base" --backbone "$backbone" --output "$job/model" \
  --state-dropout "$dropout" --video-history "$history" --steps "$steps"
"$python" -m training.groot_n17.export "$job/model" "$job/inference"
