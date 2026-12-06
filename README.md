# ARX R5A 开门实验

固定基座 ARX R5A 用双相机和 20 维本体状态操作物理旋钮门。Isaac Sim 6.1 / PhysX 以 120 Hz 推进，30 Hz 采集动作前观测。开门成功要求铰链达到 30° 并连续保持至少 0.5 秒。

| 入口 | 输入与产物 |
| --- | --- |
| `scripts/01_collect_planner_seeds.py` | 在标称站位从复位规划，记录动作前双视角、IK 命令、实际关节目标和逐子步物理测量 |
| `scripts/02_amplify_with_autodata.py` | 五条种子，原生 SkillGen 变换整段技能，20 个预采样站位，共享 cuRobo 规划池 |
| `scripts/03_export_lerobot.py` | 成功物理回合导出为 LeRobot v3，保留两套动作和 20D 状态 |
| `scripts/04_eval_policy.py` | 从物理复位运行 PolicyRPC 策略，逐回合保存 CSV、JSON、双视角 MP4 |

运行命令、原始统计及失败分析见[实验日志](docs/experiment_log.md)。环境和资产分别见[容器说明](dependencies/README.md)和[资产目录](assets/README.md)。旧版本的快照为 `archive/pre-clean-v22`。

| 2026-12-06 首轮实验 | 实测结果 | 失败或限制 |
| --- | --- | --- |
| 单站规划种子 | 5/5 稳定开门，每条 223 帧 | 五次均在拉门时出现把手回弹 |
| 跨站位原生 SkillGen | 16/20 通过；两工位共用一个规划器 | 2 次开门不足，2 次超速。站位 10 达标但出现 27.53 kN 单指力峰值；20 次均选中同一种子 |
| LeRobot v3 | 21 个回合、3,883 帧，两路视频已完整解码 | 含五条种子和 16 条通过的增广回放 |
| 单站 ACT 闭环，分支 `exp/01-act-dp-rl` | 从物理复位 0/5，四个里程碑均为 0/5 | 五次均跑满 12 秒，最近仍距旋钮 45.04–45.24 cm |
