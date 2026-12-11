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

## Round 3（混合特权教师 + 在线视觉 DAgger + 物理/视觉 DR + Diffusion Policy 对比）

本轮在不修改任何受保护基线、资产与评测合约的前提下，在同一套 CPU PhysX 闭环判据下新增并横向评测四种路线：
1. **混合特权教师（IK + PPO）**（`rl_env.py`, `rl_teacher.py`）：闭环解析 DLS-IK 负责接近/抓握/特权调速拧锁（实测占全程控制步的 **74.4%–78.8%**），解锁后交由 `rsl-rl-lib 5.4.1` GPU PhysX（`N=256`）全物理 DR 拉门 PPO（`MAX_LEAD=0.10 rad`，带脱手恢复状态机）完成拉门与保持（占 21.2%–25.6%）。
2. **在线视觉 DAgger + 全物理/视觉 DR 学生**（`dagger_model.py`, `dagger_train.py`, `dagger_serve.py`, `dagger_scene.py`, `rpc_session.py`）：纯 PyTorch 双视角 ResNet18（完整 `7×7` 空间 token + 2D 位置编码 + 视角编码）+ `K=4` 本体历史 + CVAE 动作分块（`H=16`、`TemporalEnsemble(0.01)`），仅从 ImageNet 权重起步（无 Round 2 离线热启动），使用 `±30 mm / ±5°` 全 DR `<500 N` 清洁教师池 + 在线教师接管（Roll-in-Roll-out）恢复后缀训练。
3. **Diffusion Policy**（`dp_model.py`, `dp_train.py`, `dp_serve.py`）：`lerobot==0.4.4` DDIM（`n_obs_steps=2, horizon=16, n_action_steps=8`, 16 步去噪, EMA `0.995`），使用与 Round 2 M2 ACT 完全相同的 105 条标称无 DR 物理轨迹（23,104 帧，`±25 mm / ±4°`）。
4. **物理+视觉 DR 评测器与盲测套件**（`dr.py`, `dr_unseen.json`, `dr_blind.json`, `eval_dr.py`）：在 `±30 mm / ±5°` 站位扰动（其中 `dr_unseen` 有 `6/10`、`dr_blind` 有 `7/10` 超出 Round 2 的 `±25 mm / ±4°` 训练盒）基础上叠加 6 维物理 DR 与 USD 外观/光照 DR。

下表全部由 120 组原始 120 Hz 轨迹复算核对（[完整汇总 JSON](../../docs/evidence/round3/benchmark_complete.json)）。`unseen_dev` 与 `dr_unseen_dev` 在开发阶段参与了教师调参或学生选优，故严格标为开发/选优套件；**`dr_blind`（seed `20261299`）为四策略全部冻结后的单次盲测**。

| 套件（角色） | 策略 | 官方开门 | 全里程碑开门 | 到达/抓握/解锁 | 超速 | 单指峰值中位 / 最大 (N) | `<600 N` 开门 | URDF 限位超界 (最大超量 rad) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `unseen_dev`（开发/选优） | Frozen Round 2 M2 ACT | 8/10 | 8/10 | 9 / 8 / 9 | 0 | 252.4 / 3,588.2 | 6 | 2 (0.2033) |
| `unseen_dev`（开发/选优） | Diffusion Policy (M2 数据) | 6/10 | 5/10 | 8 / 8 / 5 | 2 | 2,095.8 / 24,941.1 | 2 | 0 (0.0000) |
| `unseen_dev`（开发/选优） | M2 混合特权教师（IK+PPO） | **10/10** | **10/10** | 10 / 10 / 10 | 0 | **147.5 / 182.4** | **10** | 0 (0.0000) |
| `unseen_dev`（开发/选优） | M3 在线视觉 DAgger + DR (`v1`) | 8/10 | 8/10 | 9 / 9 / 8 | 0 | 1,994.5 / 16,196.4 | 1 | 1 (0.2605) |
| `dr_unseen_dev`（开发/选优） | Frozen Round 2 M2 ACT | 1/10 | 1/10 | 5 / 3 / 2 | 1 | 862.0 / 5,158.8 | 0 | 7 (0.1777) |
| `dr_unseen_dev`（开发/选优） | Diffusion Policy (M2 数据) | 2/10 | 1/10 | 4 / 6 / 3 | 1 | 1,890.3 / 18,879.9 | 0 | 6 (0.5092) |
| `dr_unseen_dev`（开发/选优） | M2 混合特权教师（IK+PPO） | **9/10** | **9/10** | 10 / 10 / 9 | 0 | **143.2 / 161.2** | **9** | 0 (0.0000) |
| `dr_unseen_dev`（开发/选优） | M3 在线视觉 DAgger + DR (`v1`) | **7/10** | **7/10** | 10 / 10 / 7 | 0 | 646.0 / 32,204.5 | 3 | 2 (0.2813) |
| **`dr_blind`（完全盲测）** | Frozen Round 2 M2 ACT | 3/10 | 3/10 | 8 / 8 / 5 | 1 | 835.9 / 11,087.0 | 2 | 6 (0.2906) |
| **`dr_blind`（完全盲测）** | Diffusion Policy (M2 数据) | 0/10 | 0/10 | 4 / 5 / 8 | 1 | 6,785.7 / 16,254.8 | 0 | 5 (0.5089) |
| **`dr_blind`（完全盲测）** | M2 混合特权教师（IK+PPO） | **9/10** | **9/10** | 10 / 10 / 9 | 0 | **163.3 / 3,409.2** | **7** | 0 (0.0000) |
| **`dr_blind`（完全盲测）** | M3 在线视觉 DAgger + DR (`v1`) | **6/10** | **6/10** | 10 / 10 / 8 | 0 | 793.3 / 10,594.9 | 1 | 4 (0.3462) |

说明：
- **对比口径分层**：同数据分布内（Round 2 105 条标称数据、`unseen_dev`）ACT（`8/10`, `252.4 N`）明显稳于当前 `n_action_steps=8` 开环配置的 DP（`6/10`, `full_ms 5/10`, `2,095.8 N`）；而在 20 组全 DR 测试（`dr_unseen_dev + dr_blind`，单套 `n=10`）中，在线视觉 DAgger `v1`（`13/20`，到达/抓握 `20/20`、超速 `0/20`）优于无 DR 训练的 ACT（`4/20`）与 DP（`2/20`），体现的是**完整 DR + 在线蒸馏管线的系统级泛化收益**（存在站位范围 `±30 mm/±5°` vs `±25 mm/±4°`、视觉/物理 DR 与历史帧的训练分布差异）。
- **未过闸物理限制**：`v1` **未通过** `<250 N` 中位 / `<600 N` 峰值接触力门禁（`unseen_dev` 仅 `1/8`、`dr_blind` 仅 `1/6` 成功开门 `<600 N`），主导根因为 16 步时序集成滞后下的张爪接近段旋钮边缘擦撞（`g_cmd=0.028 m`, `d=16–32 mm`）；所有视觉策略亦存在超 URDF 限位指令，真机前需结合指令限幅与接近柔顺控制解决。
- 详细分析、消融（`v0/v2/v3` 及 `H=1/2`）、盲审修复记录与复现命令见[实验日志](../../docs/experiment_log.md)与 [Round 3 证据目录](../../docs/evidence/round3/)。
