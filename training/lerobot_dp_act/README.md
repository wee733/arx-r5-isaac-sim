# 固定臂 ACT 配对实验

实验读取通过独立七维动作回放的 LeRobot v2.1 数据。每个时间步使用双相机图像与 13 维状态预测安装座坐标系中的绝对 XYZ、旋转向量和夹爪位置。训练标签把同一动作块各目标的 XYZ 减去块首实测位置，旋转用块首实测姿态的逆与目标姿态作 SO(3) 复合，夹爪保留绝对值。请求时根据同一帧的本体观测恢复绝对目标。采用 LeRobot 0.4.4 的 ACT、ResNet18、两层 Transformer 编码器，预测 16 个 30 Hz 动作，每次执行前 8 步。

从仓库根目录运行。以下变量分别指向本次运行目录和装有 LeRobot 0.4.4、PyTorch、torchvision、PyAV、PyArrow、OpenCV、safetensors 与本仓包的 Python。执行命令的宿主环境需要安装 `.[data]`。

```bash
uv venv --python 3.12 "$RUN/act-locked"
uv pip sync --python "$RUN/act-locked/bin/python" training/lerobot_dp_act/requirements.txt
uv pip install --python "$RUN/act-locked/bin/python" --no-deps -e .
ACT_PYTHON="$RUN/act-locked/bin/python"
ACQUISITION="$RUN/canary/inputs/acquisition"

python -m training.lerobot_dp_act.cohort --campaign "$RUN/teacher/campaign" \
  --attempt-ledger "$RUN/teacher/campaign-ledger.json" \
  --substep-ledger "$RUN/teacher/substep-ledger.json" \
  --stations "$RUN/station-split.json" --order "$RUN/training-order.json" \
  --output "$ACQUISITION"

python -m training.lerobot_dp_act.experiment --train-lists "$ACQUISITION/train-lists.json" \
  --parent-source "$RUN/teacher/fixed_train_0486_normal_ready/episode.h5" \
  --stations "$ACQUISITION/stations.json" --output "$RUN/canary" --act-python "$ACT_PYTHON"
```

正式训练名单要求至少 200 个通过独立回放的扩增源。覆盖审计逐站将 `episode.h5`、`wire_actions.npy` 与 `replay_120hz.npz` 的 SHA‑256 同指定的 120 Hz 台账核对。每组名单的 `source_bindings` 按 `sources` 的顺序固定路径、站位 ID 和这三个摘要。启动或恢复 ACT 时，入口在读写实验产物前核验三组输入，并在训练前核对导出包内的站位、动作回放回执和 120 Hz 轨迹。复现实验时使用该批次封存的台账与名单。

窄覆盖与连续覆盖按正常/恢复分类匹配源数量、可采样帧数、优化器更新与随机种子。全部数据另训一组。先完成开发区的逐站位三重复。全量 ACT 达到预注册成功率才打开封存区。源码、权重、数据身份以及结果按条件落盘；逐回合保留双视图录像、120 Hz 臂速、开门事件与首次失败阶段。服务器使用 `all/dataset`、初始站位 JSON 和 `canary.json` 复核放行。
