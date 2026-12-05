# 固定站位 ACT 基线

用五条本轮种子的动作前 RGB 和 20D 状态训练 LeRobot 0.4.4 的 ACT CVAE。共享的 ImageNet ResNet18 冻结，双图缩放到 224×224。预测 16 步，前六维监督为标准化的绝对关节位置，第七维用 BCE 监督开启概率。每步重算动作块，底座以 m=0.01 做时间集成，每回合清空历史。末帧动作块按有效标签屏蔽填充。

训练使用固定的 1,000 次参数更新，batch 24。五条种子全部用于拟合，评测用独立复位。DP、FlowPolicy 和非对称 RSL-RL 留作后续对比，本轮只训练 ACT。

```bash
python -m experiments.act_dp_rl.train --seeds generated/clean_round1/seeds --output generated/clean_round1/act
python -m experiments.act_dp_rl.serve --checkpoint generated/clean_round1/act/act.pt --socket generated/clean_round1/policy.sock
```
