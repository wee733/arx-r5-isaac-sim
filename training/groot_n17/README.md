# GR00T N1.7 训练和交付

训练入口基于 Isaac-GR00T 的 `dac54b313160c201c450f97df0fd74ebd379c892`。同一批数据、学习率与训练预算下，Slurm 数组逐个运行冻结视觉语言主干、语言注意力 LoRA、全参三组。阶段性输出保留处理器统计、可训练参数量及适配器结构；导出会将 LoRA 权重合入原线性层，使三组 checkpoint 可由同一 PolicyRPC 入口读取。

输入使用通过独立物理回放的 LeRobot v2.1 训练数据，包含两台相机、13 维状态和 7 维动作。配置可列出多个同构 sim、dagger、real 数据集，每个条目包含 `domain`、`path`、`weight`。混合器要求唯一的来源标识、相同的采样频率和模态；同一原始示范允许多个有效监督区间。

```json
{"datasets":[{"domain":"sim","path":"continuous","weight":0.85},{"domain":"real","path":"real_train","weight":0.15}]}
```

## 本机门控和服务器提交

从主仓运行。将三个路径换为封存清单、本机完成的全量数据与闭环报告。

```bash
PYTHONPATH=src python -m door_stack.eval.release --dataset "$DATASET" --stations "$STATIONS" --canary-report "$CANARY"
STATE_DROPOUT=0 VIDEO_HISTORY=2 TRAIN_STEPS=10000 \
  bash training/groot_n17/sync_submit.sh "$DATASET" "$STATIONS" "$CANARY"
```

同步脚本在执行任何 SSH 和 rsync 之前核验数据指纹、冻结站位和 ACT 每个站位的闭环记录。远端登录节点重新核对传输与金丝雀验收，再申请资源。若同一份清单已提交，重试会返回其现有作业号。远端 `submission.txt` 与本机 `generated/server_submissions/<清单摘要>/submission.json` 保存 Slurm job ID。手动从已同步的目录运行 `bash training/groot_n17/submit.sh` 可复用相同门控。数组任务在训练开始前重复核验。脚本默认使用已有的 `arx-gr00t-server` SSH 配置、`gpu` 分区和 2 张 GPU。训练预算包括全局 batch 8 和每次优化更新累积 8 个 microbatch。三组均保留一份滚动模型 checkpoint、最终模型和推理导出，使用 model-only 保存以控制磁盘占用；滚动 checkpoint 可用于回测，精确续训所需的优化器状态未保存。提交脚本按服务器现有基础权重文件大小预算空间。改变 `VIDEO_HISTORY=1` 或 `STATE_DROPOUT=0.2` 可以生成独立、带参数指纹的对照任务。

训练器以 `--mix mix.json --base PATH --backbone PATH --mode {frozen_vlm,lora,full} --output DIR` 启动。添加 `--config-only` 时，`--output` 指向保存配置的 YAML 文件。训练工作目录需含 `nvidia/Cosmos-Reason2-2B` 指向离线 backbone 的链接；sbatch 会创建该链接。上游与训练器均通过 PYTHONPATH 或对应的可编辑安装进入同一训练环境。

## 金丝雀通过后的扩充训练集

每条训练源都须在新的 PhysX 世界中用导出的七维动作独立回放。02 的回放会生成 `replay_120hz.npz` 和 `replay_120hz.json`。05 把它们保存在 `provenance/replays/<源 HDF5 的 SHA256>/`。本机和服务器均从实际子步数据复核开缝后双指持续抓握、六关节臂速、手臂碰撞、相机净空和门角，并核对动作字节、站位和复位种子。外部父示范包含相同的两份回放证据。

先封存已经完成 ACT 评估的初始集，继续仅在预注册训练区采集。用 05 将原始集和新增示范重新导出为完整扩充集。对于只作增广父源的示范，05 使用可重复的 `--parent-source PATH/episode.h5`，将父源原始 HDF5、动作、实验回执、独立回放回执与轨迹存放于 `provenance/parents/<SHA256>/`。父源不占训练片段。05 在数据旁写出本机原始 HDF5 索引 `<导出目录>.sources.json`，包内保存独立 PhysX 回执和 Parquet、双相机视频摘要。

```bash
bash training/groot_n17/sync_submit.sh "$QUALIFIED" "$STATIONS" "$CANARY" --expanded-dataset "$EXPANDED"
```

初始集继续绑定原金丝雀指纹。扩充验收核对初始片段的原始轨迹、监督区间、标签、双视角和父源。新增样本须扩展到已登记的训练站位，且使用同一 30 Hz B 控制。每条新增源在本机从原始 HDF5 和独立回放轨迹重新审计，并通过唯一导出器复现两路视频。移动实验目录后，可通过 `--expanded-sources FILE` 指定摘要到新本机路径的索引。服务器通过官方 TorchCodec/FFmpeg 解码两个相机的真实帧，核对父源的文件摘要、站位、控制和严格物理回执，再复核初始门控和 `expansion.json` 绑定的扩充数据字节，GR00T 使用 `dataset/` 下的扩充数据。扩充资格复用已封存的 ACT 分站位报告。

## 独立仿真闭环

从已完成的作业取回 `runs/<job_id>_<mode>/inference`。第一条命令在含官方 GR00T 依赖的环境中启动服务，第二条在固定基座 Isaac Sim 环境中执行。socket 应映射到两个进程可见的同一位置，录像与逐阶段诊断写入输出目录。

```bash
python scripts/06_serve_policy.py --backend groot --checkpoint "$CHECKPOINT" --socket "$SOCKET" --horizon 16
python scripts/07_eval_sim.py --socket "$SOCKET" --stations "$STATIONS" \
  --split development --station-id fixed_dev_0000 --seed 587 --condition B \
  --output "$OUTPUT" --checkpoint-id "$CHECKPOINT_ID"
```

每次实验按冻结站位清单和 reset seed 逐组运行并保留分子、分母与首次失败阶段。单个开发站位仅用于检查接线。

固定基座闭环达到门槛后，使用同一个 checkpoint、站位、复位种子和条件 B，将 07 的输出目录换到独立位置并加入 `--embodiment b2arx`。每次浮动复位先检测四足支撑，记录原始 120 Hz 站稳和执行轨迹、安装座与固定基座目标的配准残差、足端滑移与首次失稳时刻。对浮动专家和独立回放使用 02 的 `--embodiment b2arx --manifest assets/workcells/floating/manifest.json`。

## 离线交付与训练回测

需要离线交付时，使用 `--prepare-only` 将通过完整验收的数据、代码、Slurm 脚本和逐文件 SHA256 写入新目录。将整个目录交付到训练服务器后，在目录中运行 `bash training/groot_n17/submit.sh`。

```bash
bash training/groot_n17/sync_submit.sh "$QUALIFIED" "$STATIONS" "$CANARY" \
  --expanded-dataset "$EXPANDED" --prepare-only "$BUNDLE"
```

三组训练分别在成功导出模型后写入 `results/<array_job_id>_<mode>.json`。用提交回执里的 `host`、`directory` 和数组作业号取回需要的模型，保留该训练回执。以下命令在本机运行，`HOST_PYTHON` 指向安装主仓和数据依赖的解释器，`GROOT_PYTHON` 指向官方 GR00T 环境，`GROOT_SOURCE` 为文首锁定的上游源码目录，`BACKBONE` 为本机已缓存的 Cosmos-Reason2-2B 快照。以当前实验的冻结 checkout 为工作目录，指定该实验的站位文件。

```bash
SUBMISSION="$LOCAL_SUBMISSION_DIR/submission.json"
MODE=frozen_vlm
HOST=$(jq -r .host "$SUBMISSION")
REMOTE=$(jq -r .directory "$SUBMISSION")
ARRAY=$(jq -r '.slurm_job | split(";")[0]' "$SUBMISSION")
mkdir -p "$MODEL_DIR"
rsync -a -e "ssh -F $HOME/.ssh/arx_gr00t_monitor.conf" \
  "$HOST:$REMOTE/results/${ARRAY}_${MODE}.json" "$MODEL_DIR/training-receipt.json"
RELATIVE=$(jq -r .relative_checkpoint "$MODEL_DIR/training-receipt.json")
rsync -a -e "ssh -F $HOME/.ssh/arx_gr00t_monitor.conf" \
  "$HOST:$REMOTE/$RELATIVE/" "$MODEL_DIR/inference/"
PYTHONPATH="$PWD/src:$PWD:$GROOT_SOURCE" "$HOST_PYTHON" -m training.groot_n17.evaluate_local \
  --submission "$SUBMISSION" --training-receipt "$MODEL_DIR/training-receipt.json" \
  --checkpoint "$MODEL_DIR/inference" --stations "$STATIONS" --policy-python "$GROOT_PYTHON" \
  --backbone "$BACKBONE" --output "$EVAL_DIR"
```

回测将服务器导出权重的内容摘要、作业号、训练输入清单、训练模式和站位摘要与本机文件逐一核对。开发集达到预注册严格成功率后才运行封存矩阵。各站位和种子的 `result.json`、双视角录像和 120 Hz 物理轨迹保存在 `$EVAL_DIR/<split>/`，汇总分数写入相邻的 `<split>-scores.json`。
