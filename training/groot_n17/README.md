# GR00T N1.7 单组 LoRA 摸底

本轮使用 Isaac-GR00T 源码 `dac54b313160c201c450f97df0fd74ebd379c892`。本机先在五个固定开发站位、种子 587 上运行轻量学生。每个站位保留原生双视角录像、120 Hz 物理记录、抓握、解锁和严格开门结果。训练区和最终封存区域与这五站独立，开发探针反复用于调参。

## 本机评测

`WORKSPACE` 指向本次采集前冻结的完整站位清单。位姿按开发区的归一化前向、横向和偏航距离，从中心及其余距离最远的点依次选出。五个站位和种子已写入 [fast_dev5.json](../../configs/sim/fast_dev5.json)。

```bash
PYTHONPATH=src:. "$HOST_PYTHON" -m door_stack.eval.fast_dev \
  --workspace "$WORKSPACE" --backend act-binary --policy-python "$ACT_PYTHON" \
  --checkpoint "$STUDENT" --output "$FAST_DEV5_RUN"
```

使用 05 审计输出编写混合清单。学生与 GR00T 共用相同比例和数据字节。

```json
{"datasets":[{"domain":"sim","path":"base200","weight":0.7},{"domain":"dagger","path":"round1","weight":0.3}]}
```

## 提交与回执

在线 DAgger 轮次收集至少 20 条独立物理回放通过的接管轨迹，学生训练使用其中的恢复监督。新入口复核数据指纹、训练/验证源划分、各站录像和物理证据。学生在五站中严格开门至少三次后，可在 `arx-gr00t-server` 提交一个 LoRA 作业。作业使用两张 GPU，默认训练 10,000 步。模型看两帧视频，处理器以 0.2 概率丢弃本体状态，动作头的二次丢弃概率设为零。原生流匹配损失监督六维位姿。夹爪分类器从视觉语言特征和同一份经过状态丢弃的本体特征预测逐步开闭，用有效动作上的二元交叉熵训练。导出会合入 LoRA 权重并保存分类器，`groot-binary` 推理从类别还原 0 或 28 mm。

```bash
PYTHON="$HOST_PYTHON" VIDEO_HISTORY=2 STATE_DROPOUT=0.2 \
  bash training/groot_n17/sync_submit.sh "$MIXTURE" "$WORKSPACE" "$FAST_DEV5_RUN" "$STUDENT"
```

离线交付时，在同一命令末尾加 `--prepare-only "$BUNDLE"`。登录节点在该包目录执行 `bash training/groot_n17/submit.sh`。重复提交同一份包会返回其已有作业号。本机保存 `generated/server_submissions/<清单摘要>/submission.json` 和训练参数。

## 取回权重和五站闭环

作业完成后，在本机按回执取回导出权重。以下的 `GROOT_SOURCE`、`GROOT_PYTHON`、`BACKBONE` 分别指向锁定的上游源码、本机官方训练环境和已缓存的 Cosmos-Reason2-2B 快照。

```bash
HOST=$(jq -er .host "$SUBMISSION")
REMOTE=$(jq -er .directory "$SUBMISSION")
JOB=$(jq -er '.slurm_job | split(";")[0]' "$SUBMISSION")
mkdir -p "$MODEL_DIR"
rsync -a -e "ssh -F $HOME/.ssh/arx_gr00t_monitor.conf" \
  "$HOST:$REMOTE/results/${JOB}_lora.json" "$MODEL_DIR/training-receipt.json"
rsync -a -e "ssh -F $HOME/.ssh/arx_gr00t_monitor.conf" \
  "$HOST:$REMOTE/runs/${JOB}_lora/inference/" "$MODEL_DIR/inference/"
PYTHONPATH="$PWD/src:$PWD:$GROOT_SOURCE" "$HOST_PYTHON" -m training.groot_n17.evaluate_local \
  --submission "$SUBMISSION" --training-receipt "$MODEL_DIR/training-receipt.json" \
  --checkpoint "$MODEL_DIR/inference" --stations "$WORKSPACE" --policy-python "$GROOT_PYTHON" \
  --backbone "$BACKBONE" --output "$EVAL_DIR"
```

结果写在 `$EVAL_DIR/fast_dev5.json`。其中每站的相对目录含 `result.json`、`physical.npz` 和 `rollout.mp4`，可与轻量学生同站同种子的结果直接配对。
