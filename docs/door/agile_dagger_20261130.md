# 固定基座开门 · 五站探针与在线接管

## 停止与数据保全

2026-11-30 05:40（本地时间）停止原 ACT 矩阵、队列和监控，包含 11 个 user systemd 单元及独立的 `remedial-0414-physics/execute.py`。复查时相关活动单元和同名进程均为零。逐条检查了 200 个正式 HDF5 和对应的通过回执、120 Hz 回放文件。保留的 Isaac Sim 6.1 镜像 ID 为 `2e71efc8f149`。[停止记录](../../generated/agile_door_20261130/stop.json) · [200 条源与回放清单](../../generated/agile_door_20261130/preserved-200.json)

原连续夹爪开发矩阵完成的回合为窄覆盖 0/60、等帧连续覆盖 0/60、全量 0/14。旧矩阵已终止。在同一训练站 0414、种子 9145、同一 200 源模型上，连续与事后两档解码分别取得严格开门 0/1、0/1。首次闭爪误差由 88.7 mm 降至 7.62 mm，两档解码在第 187 帧形成双指抓握，把手峰值为 3.73°，锁舌最大退回 1.33 mm，终态门角 0.15°。[配对原始 JSON](../../generated/redesign_20261129_172901/verification/paired-training-decoder-all/paired.json) · [分阶段结果与双相机录像](../../generated/redesign_20261129_172901/verification/0414-policy-and-expert/report.md)

## 本轮实验契约

- `fast_dev5` 按开发区几何中心和最远点选站。固定 0009、0018、0004、0007、0003 五个开发站，各执行种子 587。五站报告逐站抓稳、解锁、严格开门、首次失败及录像。20 站扩评以五站至少三次严格成功或已记录的显著进展为依据。[冻结几何](../../configs/sim/fast_dev5.json)
- 真正的二档 ACT 使用六维位姿回归和独立夹爪分类头，训练标签和执行指令均为 0、28 mm。可切换单帧或相邻两帧双相机图像。R0 用 200 条正式源，站位固定分出 176 条拟合及 24 条训练区内部验证。后续轮次沿用同一规则。[训练命令](../../generated/agile_door_20261130/model/round0-command.json)
- 在线 04 从物理复位开始，用策略动作驱动机器人。实际抓偏向量、提前闭爪、双指受载下的停转、回弹或提前拉门触发特权老师。采集保留策略前缀、纠偏标签及 120 Hz 子步。02 独立重放导出的动作。05 只导出有有效监督的区间。
- 首轮登记 24 个训练站，附 16 个候补。0414 是已诊断的训练站，其余从未进原 200 源的训练站按几何距离选择。物理门位姿设有标称、上下、侧向及组合偏移。实际抓偏方向按接管瞬间实测 XYZ 统计。[采样名单与几何](../../generated/agile_door_20261130/round1/roster.json)

## 解锁状态的离线可观测性

使用闭爪且两指受载、门未到 10° 的帧，按动作前时序提取本体信息。160 个训练站的专家数据拟合逻辑回归，另外 40 个训练站测量泛化。模拟器把手角和锁舌位移仅提供标签。表中统计真实闭锁帧被估计为已经解锁的次数。策略两列来自旧二档解码在 0414 的独立闭环。

| 学生可取得的特征 | 专家留出站误报 | 全量策略误报 | 窄覆盖策略误报 |
| --- | ---: | ---: | ---: |
| 当前本体状态 | 36/5,600 | 0/96 | 253/347 |
| 加前一帧本体变化 | 1/5,600 | 50/96 | 247/347 |
| 再加上一动作的跟踪误差 | 1/5,600 | 75/96 | 253/347 |

未见专家数据上的高准确率高估了该估计器在策略失效状态的可靠性。两个策略诊断在上述时间窗内均无已解锁正样本。当前专家继续使用实测机构反馈，学生侧观测消融保留真机能取得的信息。[完整混淆矩阵与站位清单](../../generated/agile_door_20261130/observation-ablation.json) · [复算脚本](../../generated/agile_door_20261130/probe_unlock.py)

```bash
env PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/lbz/Isaac/IsaacLab/.venv/bin/python generated/agile_door_20261130/probe_unlock.py
```

## 首次在线带载接管与独立回放

训练站 0414、种子 9145。行为策略为原有 200 源 ACT 加两档解码。从复位起由策略执行的前 209 帧中，第 187 帧形成双指接触。把手在带载时停转后，专家从第 209 帧开始保持闭爪并施加扭转，第 709 帧达到严格解锁，第 730 帧开始拉门。拉门前最后 36 个物理步的把手转角最低 44.32°，锁舌收回最低 15.76 mm。全程 1,354 帧均使用 0 或 28 mm 夹爪目标。

| 执行 | 最终门角 | 峰值臂速 | 超限 | 持续通过时间 | 严格成功 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始双相机采集 | 32.012° | 0.53848 rad/s | 0 s | 3.533 s | 1/1 |
| 独立 02 解码回放 | 32.012° | 0.53848 rad/s | 0 s | 3.533 s | 1/1 |

05 通过了一个监督片段，原始帧区间为 [209, 1354)，共 1,145 帧，其中 521 帧为带载纠偏。导出两路视频分别有 1,145 帧；包含策略前缀的完整录像经解码为 1,354 帧、30 fps。这个试次的行为策略单独登记，后续 DAgger 轮次按各自的学生权重归属。[04 命令](../../generated/agile_door_20261130/teacher-pilot-a02/04.cmd.json) · [采集结果](../../generated/agile_door_20261130/teacher-pilot-a02/source/result.json) · [02 命令](../../generated/agile_door_20261130/teacher-pilot-a02/02.cmd.json) · [逐步回放](../../generated/agile_door_20261130/teacher-pilot-a02/source/replay_120hz.json) · [05 命令](../../generated/agile_door_20261130/teacher-pilot-a02/05.cmd.json) · [导出审计](../../generated/agile_door_20261130/teacher-pilot-a02/lerobot/meta/audit.json) · [完整视频](../../generated/agile_door_20261130/teacher-pilot-a02/dual-camera.mp4)

## R0 分类夹爪 ACT

单帧双视角 R0 在第 11,000 次参数更新时达到预设验证损失停滞条件，最低验证损失出现在第 9,500 步，位姿归一化 L1 为 0.06042，夹爪 BCE 为 0.00184，夹爪分类准确率为 99.93%。在训练区内部留出的 24 站，专家静止期间的 133 个动作块中没有提前拉门。在历史 0414 带载失效的 16 个动作块上，同一 R0 在 16/16 块里都提前拉门，尽管全部 128 个夹爪输出均正确。这项逐状态预测对比暴露了单纯离线示范在带载纠偏上的缺口。[训练回执](../../generated/agile_door_20261130/model/round0/training.json) · [条件动作对比](../../generated/agile_door_20261130/model/round0-transition.json)

## 五站学生闭环

| 学生 | 开发站 | 双指抓稳 | 解锁 | 严格成功 | 首次失败 |
| --- | --- | ---: | ---: | ---: | --- |
| R0 | [fixed_dev_0009](../../generated/agile_door_20261130/fast5-r0/development/fixed_dev_0009/587/result.json) | 1/1 | 0/1 | 0/1 | 超时，第 1799 帧 |
| R0 | [fixed_dev_0018](../../generated/agile_door_20261130/fast5-r0/development/fixed_dev_0018/587/result.json) | 0/1 | 0/1 | 0/1 | 臂速超限，第 225 帧 |
| R0 | [fixed_dev_0004](../../generated/agile_door_20261130/fast5-r0/development/fixed_dev_0004/587/result.json) | 0/1 | 0/1 | 0/1 | 臂速超限，第 439 帧 |
| R0 | [fixed_dev_0007](../../generated/agile_door_20261130/fast5-r0/development/fixed_dev_0007/587/result.json) | 1/1 | 0/1 | 0/1 | 臂速超限，第 553 帧 |
| R0 | [fixed_dev_0003](../../generated/agile_door_20261130/fast5-r0/development/fixed_dev_0003/587/result.json) | 1/1 | 0/1 | 0/1 | 臂速超限，第 333 帧 |

R0 合计抓稳 3/5、解锁 0/5、严格成功 0/5。各站视频及逐物理步证据保存在同一回合目录。[五站汇总](../../generated/agile_door_20261130/fast5-r0/fast_dev5.json) · [07 实际命令](../../generated/agile_door_20261130/fast5-r0/development.cmd.json)

## 观测历史消融

同一份 200 源数据、相同种子和停滞规则下，两帧双相机 ACT 在第 11,500 步收敛，最佳第 10,750 步。相邻 RGB 完整的窗口参与训练；40 个从源中段截出的片段缺少上一帧，双帧训练跳过了这些片段的第一个锚点。

| 指标 | 单帧 R0 | 双帧 R0 |
| --- | ---: | ---: |
| 各自训练区验证目标值 | 0.06226 | 0.05993 |
| 相同 168 个转段动作块的中位旋转误差 | 0.133° | 0.091° |
| 相同动作块的中位平移误差 | 0.114 mm | 0.246 mm |
| 0414 真实带载失效状态上的提前拉门 | 16/16 | 16/16 |
| 上述状态预测拉门位移中位数 | 6.062 mm | 6.157 mm |
| 上述状态预测扭转中位数，专家为 0.727° | 0.00784° | 0.00464° |

两种学生在上述带载状态都给出了 128/128 个正确的夹爪目标。两帧模型仍缺少需要的带载扭转，R1 沿用单帧配置以便比较接管数据的作用。[双帧训练命令](../../generated/agile_door_20261130/model/round0-history2-command.json) · [双帧训练回执](../../generated/agile_door_20261130/model/round0-history2/training.json) · [相同动作块对照](../../generated/agile_door_20261130/model/round0-history2-transition.json)

## 06:29 本地状态

原 60 场矩阵已停止。分类夹爪 R0 的首轮在线采集已有 15 个不同训练站的源回执，12 条采集严格成功，其中 11 条已通过独立 120 Hz 回放。第一批 4 条已导出为包含 4,290 个监督帧的 LeRobot 包。另计旧全量权重在 0414 的一次带载接管。中断时本项目在运行的评测、策略服务和 watcher 数均为零。R1 学生尚未训练，服务器作业数为零。[逐站状态与原始回执路径](../../generated/agile_door_20261130/round1/interruption.json)

0294 站第 644 个物理步达到 1.00003684 rad/s，已拒绝。0384 站提前闭爪后，专家在 90 帧内持续给出 28 mm 张开目标，实测最大开度仅 25.601 mm，未达到 26 mm 的释放判据。0242 站的策略连接在本轮中断时被拒绝，须单独计为基础设施中断。0335 站原始采集通过，独立回放待执行。[0384 源结果](../../generated/agile_door_20261130/round1/batch04/episodes/fixed_train_0384/result.json) · [0384 原始动作和状态](../../generated/agile_door_20261130/round1/batch04/episodes/fixed_train_0384/episode.h5)

0199 首次复位的渲染调用超过 15 秒，有效图像返回后旧逻辑仍报超时。修复保留两路连续两帧、帧号递增及静止关节的要求。四项冷启动和负向测试通过。同站重跑并通过独立回放。[中断与修复记录](../../generated/agile_door_20261130/round1/incidents/batch03-reset01/resolution.json)
