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

同步脚本在执行任何 SSH 和 rsync 之前核验数据指纹、冻结站位和 ACT 每个站位的闭环记录。远端登录节点重新核对传输与金丝雀验收，再申请资源。若同一份清单已提交，重试会返回其现有作业号。远端 `submission.txt` 与本机 `generated/server_submissions/<清单摘要>/submission.json` 保存 Slurm job ID。手动从已同步的目录运行 `bash training/groot_n17/submit.sh` 可复用相同门控。数组任务在训练开始前重复核验。脚本默认使用已有的 `arx-gr00t-server` SSH 配置、`gpu` 分区和 2 张 GPU。训练预算包括全局 batch 8 和每次优化更新累积 8 个 microbatch。改变 `VIDEO_HISTORY=1` 或 `STATE_DROPOUT=0.2` 可以生成独立、带参数指纹的对照任务。

训练器以 `--mix mix.json --base PATH --backbone PATH --mode {frozen_vlm,lora,full} --output DIR` 启动。添加 `--config-only` 时，`--output` 指向保存配置的 YAML 文件。训练工作目录需含 `nvidia/Cosmos-Reason2-2B` 指向离线 backbone 的链接；sbatch 会创建该链接。上游与训练器均通过 PYTHONPATH 或对应的可编辑安装进入同一训练环境。

## 独立仿真闭环

从已完成的作业取回 `runs/<job_id>_<mode>/inference`。第一条命令在含官方 GR00T 依赖的环境中启动服务，第二条在固定基座 Isaac Sim 环境中执行。socket 应映射到两个进程可见的同一位置，录像与逐阶段诊断写入输出目录。

```bash
python scripts/06_serve_policy.py --backend groot --checkpoint "$CHECKPOINT" --socket "$SOCKET" --horizon 16
python scripts/07_eval_sim.py --socket "$SOCKET" --stations "$STATIONS" \
  --split development --station-id fixed_dev_0000 --seed 587 --condition B \
  --output "$OUTPUT" --checkpoint-id "$CHECKPOINT_ID"
```

每次实验按冻结站位清单和 reset seed 逐组运行并保留分子、分母与首次失败阶段。单个开发站位仅用于检查接线。
