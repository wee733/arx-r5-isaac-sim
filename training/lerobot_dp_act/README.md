# 固定臂 ACT 与在线 Sim-DAgger

当前学生使用 ACT CVAE。两路 RGB 与实测 13 维安装座坐标状态进入同一个模型。每个动作块输出六维相对位姿和独立夹爪 logit。训练对有效时间步分别计算位姿 L1 和夹爪二元交叉熵，推理把正 logit 解码为 28 mm，其余解码为 0 mm。专家动作列出现第三种夹爪目标会中止训练。30 Hz 时预测 16 帧，每 8 帧重规划。

`--video-history 1` 使用当前帧。`--video-history 2` 把每个相机相邻两个控制时刻的图像按时间沿宽度拼接。复位第一帧重复一次。专家接管切片起始处缺少上帧时跳过这个训练窗口。两种配置都通过原有 PolicyRPC 输入双相机和实测本体状态。

在仓库根目录运行。先将 `ACT_PYTHON` 指向安装了本仓包和此目录锁定依赖的解释器，将 `BASE`、`RUN` 分别指向通过独立回放的正式 LeRobot 包和本轮实验目录。

```bash
"$ACT_PYTHON" -m training.lerobot_dp_act.train_binary \
  --dataset "$BASE" --cache "$RUN/rgb-cache" --output "$RUN/round0" --video-history 1

"$ACT_PYTHON" -m training.lerobot_dp_act.train_binary \
  --mixture "$RUN/round1-mixture.json" --cache "$RUN/rgb-cache" \
  --output "$RUN/round1" --video-history 1

"$ACT_PYTHON" scripts/06_serve_policy.py --backend act-binary \
  --checkpoint "$RUN/round1" --horizon 16 --socket "$SOCKET"
```

每个 DAgger 轮次读取 `training.common.mixer` 定义的 `datasets` 清单，每项指定 `path`、`domain` 和正值 `weight`。程序按权重选训练包，再在该包的有效监督窗口内均匀采样。同一训练站位在所有轮次按固定种子划入拟合或优化器验证。均值和标准差只用拟合窗口估计。每轮保存验证集最优权重，在固定验证窗口的位姿 L1 与二元交叉熵之和连续多次停止改善后结束。达到计算上限时在 `training.json` 标记 `converged=false`。回执包含数据包指纹、来源、划分、观测配置与逐次验证损失。闭环结果另按 `fast_dev5` 五站一种子记录。

### Flow Matching 对照

DAgger 数据验证后，在同一混合清单、划分、种子和历史长度上将训练命令增加 `--backend flow-binary`。06 服务选择相同后端。该模型复用双视角图像和状态的 Transformer 编码器，对整块归一化六维位姿学习条件速度场，从高斯噪声经八次 Euler 积分生成位姿，夹爪仍单独做二分类。训练用线性噪声到标签的插值及其条件速度，验证对固定种子的生成动作计算同一组误差，RPC 按每次环境复位种子采样。[Flow Matching 原文](https://arxiv.org/abs/2210.02747)

### 历史 ACT 夹爪译码消融

`act-discrete-gripper` 读取同一个 ACT 的连续 7 维预测，逐步将第 7 维译为训练标签中距离最近的夹爪命令，中点取较小值。双视角、连续 13 维本体输入、六维位姿及动作时域沿用原模型。该消融不需要重新训练。

从仓库根目录执行以下命令。`--baseline` 指定含导出数据、原始权重与训练身份回执的组目录，`--acquisition` 指定已封存的采集名单，`--output` 须为新路径。构建使用主机数据审计环境，服务使用 ACT 环境。

```bash
GROUP=all
CANDIDATE="$RUN/verification/gripper-decoder/$GROUP/checkpoint"
python -m training.lerobot_dp_act.gripper --group "$GROUP" \
  --baseline "$RUN/canary/$GROUP" --acquisition "$RUN/canary/inputs/acquisition" \
  --output "$CANDIDATE"
"$ACT_PYTHON" scripts/06_serve_policy.py --backend act-discrete-gripper \
  --checkpoint "$CANDIDATE" --horizon 16 --socket "$SOCKET"
```

候选内的 `gripper.json` 保存算法版本、端点（米）、每个训练源及全组的标签数、数据和父权重身份。构建时核验每段 Parquet 与原始 H5 在有效监督区间内的夹爪标签。窄组计数包含导出后的全部监督帧。原始 `training.json` 和 `act.safetensors` 随包逐字复制。研究诊断可显式保存同次推理的 `raw = act.load(checkpoint, horizon)(obs)` 与 `decoded = gripper.decode(raw, gripper.validate(checkpoint))`，比较各自的 `[..., 6]`。闭环评测时使用候选目录身份。
