# ARX 开门 ACT 实验

## Round 1（提交 `a2a9e70`）

用五条首轮种子的动作前 RGB 和 20D 状态训练 LeRobot 0.4.4 的 ACT CVAE。共享的 ImageNet ResNet18 冻结，双图缩放到 224×224。预测 16 步，前六维监督为标准化的绝对关节位置，第七维用 BCE 监督开启概率。每步重算动作块，底座以 m=0.01 做时间集成，每回合清空历史。末帧动作块按有效标签屏蔽填充。

训练使用固定的 1,000 次参数更新，batch 24。五条种子全部用于拟合，评测用独立复位。DP、FlowPolicy 和非对称 RSL-RL 留作后续对比，本轮只训练 ACT。

```bash
python -m experiments.act_dp_rl.train --seeds generated/clean_round1/seeds --output generated/clean_round1/act
python -m experiments.act_dp_rl.serve --checkpoint generated/clean_round1/act/act.pt --socket generated/clean_round1/policy.sock
```

本轮从物理复位稳定开门 **0/5**。五次动作都未进到旋钮 1.5 cm 范围，每次跑满 360 步。可在本分支直接加载 `checkpoints/round1.pt`；Git LFS 提供该权重与五段原始录像。[逐回合实验日志](../../docs/experiment_log.md) · [JSON、CSV 和原始视频](../../docs/evidence/act/)

## Round 2

训练回归每个有效锚点与未来 16 个指令的关节增量 `q_cmd[t+k,:6] − q_meas[t,:6]`，均值与方差只取本次训练集的有效锚点对。推理用本帧原始编码器值还原每个未来绝对目标，再交给公共底座集成。ResNet18 的 layer3、layer4 学习率为 2e-5，Transformer 为 1e-4，KL 权重为 1。M1 使用五条标称种子，M2 使用五条分层种子与依次收到的 100 条物理成功回放。

```bash
python -m experiments.act_dp_rl.train --data generated/clean_round2 --experiment m1 --steps 4000 --output generated/clean_round2/m1
python -m experiments.act_dp_rl.train --data generated/clean_round2 --experiment m2 --steps 8000 --output generated/clean_round2/m2
```

首轮绝对关节模型和原始训练命令可在提交 `a2a9e70` 复跑。

| 二轮最终权重 | 训练数据与更新数 | 真实复位结果 | 评测记录 |
| --- | --- | --- | --- |
| [M1](checkpoints/round2-m1.pt) | 5 条标称源，4,000 步 | 同站稳定开门 4/5 | [5 组 JSON、CSV、MP4](../../docs/evidence/round2/m1-eval/) |
| [M2](checkpoints/round2-m2.pt) | 5 条分层源与 100 条成功回放，8,000 步 | 未见站位稳定开门 8/10 | [10 组 JSON、CSV、MP4](../../docs/evidence/round2/m2-eval/) |

M1 在 202 抓紧前超速中止。M2 在 307 单指解锁后未拉开，在 310 未达到 15 mm 的接近门槛。运行环境、真实复位命令、四阶段计数和力峰值分布见[实验日志](../../docs/experiment_log.md)。
