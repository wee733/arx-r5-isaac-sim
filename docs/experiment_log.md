# 开门实验日志

## 2026-12-06 首轮

环境为本地 RTX 5090、Isaac Sim 6.1、PhysX CPU、双路 RTX RGB 和 cuRobo CUDA。物理频率 120 Hz，控制频率 30 Hz。配置见 [fixed.yaml](../configs/workcell/fixed.yaml) 和 [pool.yaml](../configs/autodata/pool.yaml)。实验记录按实际运行追加。

```bash
run=generated/clean_round1
bash dependencies/run_container.sh --output "$run" --exec /isaac-sim/python.sh scripts/01_collect_planner_seeds.py --output /outputs/seeds
bash dependencies/run_container.sh --output "$run" --exec /isaac-sim/python.sh scripts/02_amplify_with_autodata.py --seeds /outputs/seeds --output /outputs/skillgen
```

### 规划器调通记录

`seed-launch01.log` 在第一个控制步前因单环境四元数维度错误退出。`seed-launch02.log`、`seed-launch03.log` 均到达预抓规划，抓取目标规划失败。第三次返回 `MotionGenStatus.IK_FAIL`，没有执行开门轨迹。第一次针对新碰撞包围球的启动被中断，未生成新种子。原日志均位于 `generated/clean_round1/`。

从分层 USD 读取的 link6 碰撞网格沿掌体 X 轴最大坐标为 84 mm，原 XRDF 将部分掌体球心放在 145 mm，球半径 35 mm。固定掌体在规划模型中占据了真实手指的工作空间。修正后的 cuRobo 从 USD 计算掌体及两指的保守分块包围球，接近时同步开启 28 mm 的手指位置。臂部 XRDF、PhysX 资产、门驱动和摩擦保留原值。规划器近障代价激活距离为 1 mm，手部球已经覆盖几何，不另加手部球半径膨胀。

### 五条单站规划种子

五次均从标称安装位和同一组关节复位值开始。控制频率 30 Hz，每次 223 帧、7.433 秒，共 1,115 个动作。每条依次经历 83 帧到预抓附近、23 帧接近、3 帧闭爪、36 帧扭转、66 帧单圆弧、12 帧末端保持。预抓交界处三个控制步均有实测关节运动，五条轨迹在交界第一帧的六轴峰值为 0.363–0.410 rad/s。双指均在闭爪第 3 帧达到 3 N，第 4 帧即下发扭转。

| 复位 | 末态铰链 ° | 连续 ≥30° 秒 | 峰值关节速度 rad/s | 双指同时接触峰值¹ N | 到达 / 抓紧 / 解锁 / 开门 |
| --- | ---: | ---: | ---: | ---: | --- |
| 101 | 32.208 | 0.608 | 1.010 | 34.05 | ✓ / ✓ / ✓ / ✓ |
| 102 | 32.253 | 0.617 | 1.029 | 37.44 | ✓ / ✓ / ✓ / ✓ |
| 103 | 32.617 | 0.617 | 1.016 | 34.57 | ✓ / ✓ / ✓ / ✓ |
| 104 | 33.920 | 0.642 | 1.038 | 33.16 | ✓ / ✓ / ✓ / ✓ |
| 105 | 32.011 | 0.617 | 1.019 | 33.48 | ✓ / ✓ / ✓ / ✓ |

¹ 每个物理子步取左右指旋钮法向力的较小值，再取整回合最大值。五次非指臂段合力传感器的最高读数均为 0 N。五次把手都到过 45°、锁舌都退回约 16.0 mm。拉门全程命令维持 48° 扭转，但圆弧结束时实测把手角只剩 0.0002–0.336°，铰链已经达到 31.39–33.24°。成功开门与持续夹持预紧需要分别解读。[原始逐回合 JSON](evidence/seeds/)

![五条种子的六轴实测速度，横轴为仿真秒，每个样本为一个 120 Hz 物理子步](evidence/seed-joint-velocities.png)

五个完整 HDF5 位于 `generated/clean_round1/seeds/seed-{101..105}.h5`。逐行复算的腕视和外视均为 640×480 RGB `uint8`，每个动作前的残差等于上一行实际执行的关节目标减去本行编码器读数，复位首行七维残差全零。曲线由 HDF5 原生 `physical` 列重建。

```bash
.venv/bin/python docs/evidence/plot_seed_velocities.py generated/clean_round1/seeds docs/evidence/seed-joint-velocities.png
```

### 跨站位原生 AutoData SkillGen

以随机种子 1206 一次采样 20 个站位。安装座系 X、Y 分别均匀采样于 ±25 mm，偏航采样于 ±4°。两工位在同一 PhysX 场景并行执行，每次复位核对实际基座坐标与转角。两者通过原生 `make_planner_pool` 共用一个 cuRobo 引擎。第一次启动遗漏了 cuRobo 构造配置 `shared_pool_size`，在切换第二工位时抛出 `AttributeError: _environment_worlds`，当时尚无物理回放。保留 `generated/clean_round1/skillgen-launch01.log`，第二次使用同一组站位。

算法先用原生 `SkillGen.plan_subtask_trajectory` 规划 transit，再一次性生成从预抓附近到末帧的门根相对轨迹。PhysX 逐步执行冻结后的安装座系 IK 指令，同时记录两路 RGB、实测状态及实际关节目标。增广数据的纳入条件为完成回放且末态铰链 ≥30°。另用与策略评测相同的 120 Hz 计分函数报告达到 30° 连续 0.5 秒的回合数。

| 规划种子输入 | 预定站位 | 规划失败 | 完整回放但未开门 | 数值中止 | 末态合格 | 连续保持合格 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 20 | 0 | 2 | 2 | 16/20 | 16/20 |

`nearest_neighbor_object` 使用 `nn_k=1`。五条种子的门根位姿相同，原生选择器在这 20 次全部选中了 `seed-101`。这些结果覆盖 20 个安装位和 1 条实际入选的技能轨迹。完整回合有 32 帧原生规划 transit，随后是 141 个技能点，包含首个实测末端位姿和源动作 83–222。对 20 个 HDF5 的**所有已执行技能点**复算 `T_new × inv(T_seed) × T_source`，最大位置差为 1.83×10⁻⁷ m，最大旋转差为 9.80×10⁻⁶°。受速度阈值中止的两条保留已执行前缀。

| 站位 | 状态 | 帧 | 终态铰链 ° | 最长保持 s | 峰值关节速度 rad/s | 单指旋钮力峰值 N |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 00 | 通过 | 173 | 34.805 | 0.642 | 1.012 | 364.9 |
| 01 | 回放未开门 | 173 | 29.570 | 0.000 | 1.071 | 384.2 |
| 02 | 通过 | 173 | 34.041 | 0.633 | 1.012 | 365.8 |
| 03 | 回放未开门 | 173 | 29.918 | 0.000 | 1.010 | 366.3 |
| 04 | 通过 | 173 | 32.494 | 0.608 | 1.034 | 363.0 |
| 05 | 通过 | 173 | 31.982 | 0.583 | 1.045 | 399.6 |
| 06 | 通过 | 173 | 33.718 | 0.633 | 1.108 | 377.3 |
| 07 | 通过 | 173 | 34.411 | 0.608 | 1.034 | 398.4 |
| 08 | 通过 | 173 | 33.718 | 0.650 | 1.007 | 358.3 |
| 09 | 通过 | 173 | 34.045 | 0.667 | 1.053 | 345.7 |
| 10 | 通过 | 173 | 34.649 | 0.633 | 1.490 | 27534.0 |
| 11 | 通过 | 173 | 30.573 | 0.533 | 1.069 | 358.7 |
| 12 | 通过 | 173 | 34.193 | 0.608 | 1.020 | 387.1 |
| 13 | 通过 | 173 | 34.690 | 0.642 | 1.070 | 349.6 |
| 14 | 超速中止 | 165 | 31.616 | 0.317 | 7.860 | 4065.1 |
| 15 | 通过 | 173 | 33.285 | 0.600 | 1.010 | 348.1 |
| 16 | 通过 | 173 | 30.894 | 0.575 | 1.038 | 379.5 |
| 17 | 通过 | 173 | 34.807 | 0.658 | 1.008 | 371.8 |
| 18 | 通过 | 173 | 34.830 | 0.642 | 1.016 | 355.3 |
| 19 | 超速中止 | 165 | 30.478 | 0.258 | 6.524 | 4112.2 |

01、03 均达到双指接触、45° 把手和约 16 mm 锁舌行程，末态分别差 0.430°、0.082°。拉门中测到过单指失去接触，末态两指仍有读数，证据仅支持其拉门行程不足。14、19 在第 165 个控制步因关节 5 分别达到 7.860、6.524 rad/s 中止，单指峰值分别为 4.07、4.11 kN；当时铰链虽短暂超过 30°，均未达到保持时长。

**接触动力学限制。** 五条种子的单指峰值为 346.5–358.8 N。增广站位 10 通过角度和保持判据，但单指在一个 120 Hz 采样中测到 27.53 kN。这些是 PhysX 接触求解器的传感器读数，单指峰值、双指较小值、非指臂段碰撞力是三个不同指标。该异常限制了对真实抓持载荷的解释；16/20 是按预定开门规则计算的仿真成绩。本轮没有调整物理参数或重采站位。

[20 条原始 JSON](evidence/skillgen/results.json) · [预采样的安装位](evidence/skillgen/stations.json) · [全部 25 条种子及回放的 120 Hz 原始测量 CSV，gzip](evidence/physical-substeps.csv.gz)。完整双相机 HDF5 位于 `generated/clean_round1/{seeds,skillgen}/`。

### LeRobot v3 导出与读回

实际使用 LeRobot 0.4.4、PyTorch 2.9.0、torchvision 0.24.0、PyAV 15.1.0、OpenCV 4.11.0.86 和 h5py 3.16.0。导出为 21 个回合，3,883 帧，前 1,115 帧来自五条种子，余下 2,768 帧来自 16 个通过回放。四个未通过回合的 HDF5 参与读取并按物理成功标记排除。`action` 选择 `joint_pos`，另外两列完整保留 `action_joint` 和 `action_eef`。实际逐行回读了状态和三个动作列，与对应 HDF5 一致。PyAV 对腕视、外视分别完整解码 3,883 帧，官方 `LeRobotDataset` 离线打开了 21 个回合，首尾样本均可取出两幅 RGB 和 7D 动作。[已导出的可用数据集](evidence/lerobot/)

从工作树根目录执行。生成脚本要求输出为一个新目录，示例中的 `run` 可替换为新的运行位置。图示的可选绘图库使用 matplotlib 3.11.2。

```bash
run=generated/clean_round1
py="$PWD/generated/redesign_20261129_172901/act-locked/bin/python"
export PYTHONPATH="$PWD/src:$PWD:$PWD/$run/python"
# 此机复用锁定的训练解释器，补充 h5py 位于本次独立目录
uv pip install --target "$run/python" --no-deps h5py==3.16.0
"$py" scripts/03_export_lerobot.py --input "$run"/seeds/seed-*.h5 "$run"/skillgen/attempt-*.h5 --output "$run/lerobot"
```

如新建环境，安装 `.[data,test]`、上述 torch/torchvision 版本以及 h5py 即可使用导出与 ACT 入口。PhysX 与 cuRobo 使用本文开头的容器入口，源代码版本见 [AutoData 锁定配置](../dependencies/autodata.lock.json)。

### 首轮策略结果索引

`exp/01-act-dp-rl` 使用上述五条单站种子的 1,115 帧训练一次 ACT。安装位固定，五次真实复位均跑满 360 个控制步，接近、抓住、解锁、稳定开门均为 0/5。TCP 最近距离为 45.04–45.24 cm。该分支在本日志中追加了逐回合分析和原始录像，底座与其他分支可用 `git show exp/01-act-dp-rl:docs/experiment_log.md` 查阅。

### ACT 训练与五次真实闭环

训练数据为五条标称站位的原始 HDF5。源为 LeRobot 0.4.4 ACT CVAE，共享 ImageNet-1K V1 预训练 ResNet18 并冻结整条视觉主干；腕部和外部相机各自从 640×480 缩放到 224×224，用 ImageNet 均值和标准差归一化。模型宽度 128，4 个注意力头，2 层编码器、1 层解码器，潜变量 16。以随机种子 1206、batch 24、AdamW 学习率 2×10⁻⁴、权重衰减 10⁻⁴ 固定训练 1,000 次更新，使用最终检查点。标准化绝对关节位置使用 L1，夹爪开启使用 BCE，CVAE 的 KL 权重为 10。最后一个训练批次的 L1 / BCE / KL 分别为 0.06158 / 0.00728 / 0.00386。[实际训练曲线数值](../experiments/act_dp_rl/training.json) · [最终权重](../experiments/act_dp_rl/checkpoints/round1.pt)

每次 `ManagerBasedEnv.reset()` 后直接从动作前两路 RGB 与 20D 状态推理。前七维是编码器实测值，中间七维是上一个实际下发的关节目标减去当前实测值，末六维是安装座系末端实测位姿。首帧跟踪残差为零。Socket 的单调时钟只用于收发新鲜度检查。策略每步预测 16 个 7D 关节动作，按原 ACT 时间集成从最早到最新以 exp(−0.01 k) 加权；开启概率融合后以 >0.5 选择 0.028 m，否则 0 m。所有动作从物理复位开始由该模型的输出驱动。

| 复位 | 到达 / 抓住 / 解锁 / 稳定开门 | 最近距离 cm | 末态距离 cm | 峰值关节速度 rad/s | 臂段碰撞峰值 N | 原始记录 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 201 | 否 / 否 / 否 / 否 | 45.12 | 45.92 | 0.997 | 0.0 | [JSON](evidence/act/episode-201.json) · [CSV](evidence/act/episode-201.csv) · [MP4](evidence/act/episode-201.mp4) |
| 202 | 否 / 否 / 否 / 否 | 45.19 | 45.90 | 0.991 | 0.0 | [JSON](evidence/act/episode-202.json) · [CSV](evidence/act/episode-202.csv) · [MP4](evidence/act/episode-202.mp4) |
| 203 | 否 / 否 / 否 / 否 | 45.04 | 46.00 | 0.994 | 0.0 | [JSON](evidence/act/episode-203.json) · [CSV](evidence/act/episode-203.csv) · [MP4](evidence/act/episode-203.mp4) |
| 204 | 否 / 否 / 否 / 否 | 45.13 | 45.85 | 0.994 | 0.0 | [JSON](evidence/act/episode-204.json) · [CSV](evidence/act/episode-204.csv) · [MP4](evidence/act/episode-204.mp4) |
| 205 | 否 / 否 / 否 / 否 | 45.24 | 45.86 | 0.997 | 0.0 | [JSON](evidence/act/episode-205.json) · [CSV](evidence/act/episode-205.csv) · [MP4](evidence/act/episode-205.mp4) |

五回合均跑满 360 控制步，各含 1,440 个物理子步。每段 MP4 的左半为腕视、右半为外视，H.264、1280×480、30 fps，从复位后的第一张图到末张图时间戳为 0 至 12.000 秒。五份文件各完整解码 361 帧，五份 JSON 的全部分数已经从 CSV 独立重算。[评测总表 JSON](evidence/act/results.json)

**失败发生在接近阶段。** 五次从距旋钮约 45.2 cm 起步，最接近时仍相距 45.04–45.24 cm，进入 1.5 cm 范围的回合数为 0。两指对旋钮的法向力始终为 0 N，铰链角保持在数值零点。末一秒六关节中最大绝对速度为 0.008–0.013 rad/s，录像中门板和旋钮均未动。`failure_stage = reached_knob` 这里记的是第一个未完成的里程碑。训练批次损失持续下降，实际从复位执行却只在初始位置附近小幅运动，对扭转、拉门能力没有获得闭环证据。五次复位使用同一标称安装位，覆盖的是该工位的重复运行。

以下命令从 `exp/01-act-dp-rl` 的工作树根运行。`py` 和 `PYTHONPATH` 与上文导出段一致。`act-review`、`eval-review` 作为复跑的新输出目录。

```bash
run=generated/clean_round1
py="$PWD/generated/redesign_20261129_172901/act-locked/bin/python"
export PYTHONPATH="$PWD/src:$PWD:$PWD/$run/python"
"$py" -m experiments.act_dp_rl.train --seeds "$run/seeds" --output "$run/act-review" --steps 1000
# 终端 A 加载本次已提交的最终权重
"$py" -m experiments.act_dp_rl.serve --checkpoint experiments/act_dp_rl/checkpoints/round1.pt --socket "$PWD/$run/policy.sock"
# 终端 B 从真实复位评测五次，终端 A 保持运行
bash dependencies/run_container.sh --output generated/clean_round1 --exec /isaac-sim/python.sh scripts/04_eval_policy.py --socket /outputs/policy.sock --output /outputs/eval-review
```

## 2026-12-06 Round 2

预先固定 M1 标称站位与复位 101–105，沿用首轮的初始关节姿态。M2 五个采集点为中心和四个半幅象限点，偏航符号按棋盘交错。前 100 个训练安装位由 PCG64 种子 1206 在 X/Y ±25 mm、偏航 ±4° 内生成。若出现失败，沿同一随机流顺序补足 100 个成功回放，保留前 100 次和所有尝试的两种分母。10 个独立测试点用种子 1207 预先生成，随提交 `4c6dcfa` 固定；测试复位编号 301–310。[冻结测试安装位](../configs/workcell/unseen.json)

物理使用 DLS λ=0.05，初次收集时核对到首轮 Isaac Lab 的 DLS 默认 λ=0.01。IK 平滑后的目标被限制在实测关节的 ±0.18 rad 范围内，记录的 `action_joint` 就是送往执行器的实际目标。策略直接下发关节位置。种子的接近采用联合弧长等距插值，保留 36 帧扭转及 12 帧末端保持，拉门圆弧改为 120 帧、−36°。角度、夹爪闭合接触阈值，以及稳定开门需要的连续 60 个物理子步均沿用首轮。

### 标称种子和分层原时间曲线

五条标称种子全部通过末态与稳定保持判据，各 277 帧、9.233 秒。末态铰链角 35.07°–35.31°。与首轮标称种子逐条比较，拉门两指较小力的最低值均为 0 N，中位数从全为 0 N 上升到 24.31–24.51 N。至少一指失接触的物理子步从 53.03%–54.55% 减少至 28.96%–29.17%。拉门单指峰值从 346.5–358.8 N 降至 258.6–306.9 N，全回合末态把手角从 2.96°–6.68° 升至 13.62°–22.58°。实际下发的六轴关节目标超前量上限从 0.698 rad 降到 0.180 rad。测量仍显示末段单指间歇脱开。[标称源原始 JSON](evidence/round2/nominal/)

原时间曲线的五个分层站位末态通过 4/5。编号 102 在扭转期间把手达到 45°，铰链最高 34.12°，超过 30° 保持 1.208 秒。拉门尾部两指与旋钮完全失去接触，末态回弹至 28.72°，按原规则排除。其余四站均完成，所有 HDF5 保存在 `generated/clean_round2/stratified-smoothstep/`。[五站原始评分及失败记录](evidence/round2/stratified-smoothstep/)

独立对该站实测关节做 URDF 正运动学，安装座变换误差全程低于 0.5 µm。从实测抓姿出发沿同一 IK 解支连续求解原圆弧，末端理想 J5 达到 1.618 rad，超出 1.57 rad 硬上限，原时间曲线还需要约 1.31 rad/s。实测 J5 越过零后，目标超前量在后段饱和，末端与旋钮分离。时间调整不能使超限末端姿态变得精确可达。

经确认保留 M1 原实验。M2 在扭转结束时使用当时的六轴编码器、既定几何和 URDF，沿 181 个圆弧采样作有硬限位的阻尼雅可比迭代。各区间按 `max_j |Δq_j| / v_lim,j` 累计所需时间，再按具有首尾加减速段的梯形速度曲线重采 120 个时刻。所得 4 秒、−36° 圆弧在拉门第一步前已全部确定。控制器、真实夹爪、末端保持与门槛沿用 v2。M1、M2 的种子拉门时间参数化不同，比较时须计入这一因素。

### M2 五点训练来源

两种时间曲线分别在同一组五个安装位执行。原时间曲线获得 4/5 条合格源，统一关节速度重定时也获得 4/5 条合格源。重定时使 102 末态铰链由 28.72° 提高到 35.87°，末态把手由 0° 提高到 39.56°，至少一指失接触的拉门子步由 29.58% 降到 2.08%，单指峰值由 245.8 N 降到 94.3 N。105 在新曲线拉门第 104 帧触发数值中止，J5 实测 11.23 rad/s，两指法向力一度同时超过 4.5 kN，单指峰值 4.82 kN。原曲线的 105 末态开到 33.97°，单指峰值 307.4 N。

按用户确认的来源选择，正式训练源使用重定时 101、102、103、104，以及原曲线 105。两套曲线的全部十次原始尝试留存，正式五条是成功示范的选择集。数值中止的 105 保留 249 帧 HDF5 和失败记录，另由已写入的物理子步重算评分。一次额外启动在执行首个动作前停止，原始文件未覆盖。[来源表](evidence/round2/stratified/source_selection.json) · [重定时五点原始结果](evidence/round2/stratified-joint-speed/) · [正式五条源](evidence/round2/stratified/)

从仓库根运行以下命令。`round2-repro` 使用新输出位置。采集器在真实失败处抛错并保留已执行的 HDF5，`--resets` 可继续尚未执行的编号。示例的来源选择重现本轮实际使用的文件；新运行应核实每条原始结果，增广入口也会拒绝不合格源。

```bash
r=generated/round2-repro
run_sim() { bash dependencies/run_container.sh --output "$r" --exec /isaac-sim/python.sh "$@"; }
run_sim scripts/01_collect_planner_seeds.py --layout nominal --pull-profile smoothstep --output /outputs/nominal
run_sim scripts/01_collect_planner_seeds.py --layout stratified --pull-profile smoothstep --output /outputs/stratified-smoothstep
# 本次原曲线在 102 中止，随后独立完成尚未运行的三个站位
run_sim scripts/01_collect_planner_seeds.py --layout stratified --pull-profile smoothstep --resets 103 104 105 --output /outputs/stratified-smoothstep
run_sim scripts/01_collect_planner_seeds.py --layout stratified --pull-profile joint-speed --output /outputs/stratified-joint-speed
mkdir "$r/stratified"
for n in 101 102 103 104; do ln "$r/stratified-joint-speed/seed-$n.h5" "$r/stratified/"; done
ln "$r/stratified-smoothstep/seed-105.h5" "$r/stratified/"
run_sim scripts/02_amplify_with_autodata.py --seeds /outputs/stratified --output /outputs/skillgen
```

![102 与 105 两种时间曲线的原始拉门与末端保持物理测量](evidence/round2/source-pull-comparison.png)

图中上排实线为铰链角、虚线为把手角，中排浅色为两指较大力、深色为较小力，下排为 J5 实测速度。竖虚线标出 4 秒拉门结束时刻。105 新曲线在触发超速后结束，曲线如实保留已执行前缀。[作图脚本](evidence/round2/plot_pull.py)

### 原生 SkillGen 的 113 次跨站位实测

预定 100 次得到 87 条成功回放，随后从同一随机流依次补采 13 次，合计得到 100 条成功回放、21,719 帧。合格回放必须完成原定整段轨迹、末态铰链角 ≥30° 且全程六轴速度峰值 ≤5 rad/s。另逐子步核对策略使用的开门判据，即铰链 ≥30° 连续 60 个物理子步且速度合格。编号 01、65、66 曾分别保持 0.717、1.125、1.508 秒，末态回弹至 28.34°、27.48°、26.34°，均未进入训练集。[预定站位](evidence/round2/skillgen/initial_stations.json) · [全部 113 次原始结果及对应 HDF5 文件名](evidence/round2/skillgen/results.json)

| 回放范围 | 尝试 | 规划失败 | 末态不足 | 超速中止 | 末态纳入 | 稳定开门 | 源 101 / 102 / 103 / 104 / 105 的选择次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 首轮匹配的 20 站 | 20 | 0 | 2 | 2 | 16/20 | 16/20 | 20 / 0 / 0 / 0 / 0 |
| 二轮同一批 20 站 | 20 | 0 | 1 | 0 | 19/20 | 20/20 | 8 / 5 / 2 / 1 / 4 |
| 二轮预定 100 站 | 100 | 0 | 3 | 10 | 87/100 | 90/100 | 35 / 15 / 11 / 15 / 24 |
| 二轮所有尝试 | 113 | 0 | 3 | 10 | 100/113 | 103/113 | 37 / 16 / 12 / 19 / 29 |
| 二轮入选训练集 | 100 | 0 | 0 | 0 | 100/100 | 100/100 | 31 / 13 / 9 / 19 / 28 |

逐点将实际执行的技能位姿与 `T_new × inv(T_seed) × T_source` 对齐，113 条已执行前缀的最大平移差为 2.25×10⁻⁷ m 以内，最大旋转差为 1.18×10⁻⁵° 以内。原生 cuRobo 规划 transit，源的选择、整段几何变换和待执行位姿序列在回放第一步之前完成。所有 HDF5 均保留动作前 20D 状态、两幅 640×480 RGB、实际 7D 关节指令、原始源帧映射和每步 4 个物理采样。实际关节指令与动作前实测之差符合 0.18 rad 的 IK 驱动限幅。时间戳只用于 Socket 新鲜度校验。

| 回放范围 | 单指峰值中位数 / P95 / 最大值（N） | 峰值 ≥1 kN 的回合数 | 六轴速度峰值中位数 / P95 / 最大值（rad/s） |
| --- | ---: | ---: | ---: |
| 预定 100 站 | 269.3 / 5,694.9 / 10,256.9 | 14/100 | 1.024 / 6.371 / 16.238 |
| 全部 113 次 | 270.1 / 5,581.2 / 10,256.9 | 14/113 | 1.025 / 6.009 / 16.238 |
| 实际纳入的 100 条 | 256.7 / 698.0 / 3,011.0 | 4/100 | 1.022 / 1.392 / 1.748 |

表中先对每回合全部子步和左右指取最大法向力，再计算跨回合分位数。首轮站位 10 的 27,534.0 N 出现在末端保持期。二轮同一站位最大为 105.3 N。首轮站位 14、19 的 J5 在保持期达到 7.860、6.524 rad/s，二轮同站全程最大速度降至 1.080、1.012 rad/s，两次稳定开门。但二轮站位 64 在拉门时出现 10,256.9 N 左指力，站位 36 的 J5 在拉门时达到 16.238 rad/s。入选的 05、73、79、90 四站仍有 2.59–3.01 kN 瞬时载荷。所有通过率均保留这些回合，载荷读数不能用作真机可承受抓持力的证据。

| 来源 | 拉门时两指较小力的全组最低值（N） | 拉门时至少一指零力的子步比例 | 拉门单指峰值 / 全程单指峰值（N） | 末态把手角中位数 | 拉门最坏位置跟踪差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首轮标称种子 5 条 | 0 | 53.86% | 358.8 / 358.8 | 3.59° | 52.33 mm |
| 二轮标称种子 5 条 | 0 | 29.08% | 306.9 / 306.9 | 18.88° | 34.77 mm |
| 二轮正式五点源 5 条 | 0 | 9.50% | 382.4 / 458.3 | 39.56° | 40.90 mm |
| 首轮跨站位全部 20 次 | 0 | 53.05% | 421.8 / 27,534.0 | 2.37° | 58.84 mm |
| 二轮匹配的前 20 次 | 0 | 22.60% | 2,735.8 / 2,735.8 | 11.54° | 50.05 mm |
| 二轮跨站位全部 113 次 | 0 | 19.36% | 10,256.9 / 10,256.9 | 27.41° | 52.90 mm |

拉门区间按已执行源帧映射确定，零力比例以物理子步数加权。位置差为同一控制帧的指令位置减动作前实测 link6 位置。二轮标称五条各自的最大差为 33.88–34.77 mm，均高于手册的 10 mm 目标。入选的 100 条增广中有 96 条在拉门期间出现过至少一指零力。物理修复改善了标称把手保持与配对站位的大幅异常，跨站位的滑脱和速度、接触力瞬变仍然存在。[逐回合接触指标 CSV](evidence/round2/contact-metrics.csv) · [112,964 行二轮原始物理采样 CSV，gzip](evidence/round2/physics-substeps.csv.gz) · [从首轮与二轮 HDF5 重算指标的脚本](evidence/round2/contact_metrics.py)

原始双相机 HDF5 位于 `generated/clean_round2/{nominal,stratified-smoothstep,stratified-joint-speed,stratified,skillgen}/`。逐步物理 CSV 包含 5 条标称种子、两套各 5 条分层轨迹以及全部 113 次增广。正式训练源通过链接复用对应原始 HDF5，物理 CSV 中每个实际采集回合只出现一次。

### 二轮策略闭环结果索引

两组均从物理初始姿态调用 `env.reset()`，使用各组最终权重从第一帧控制。M1 的五次复位均使用标称站位，M2 在十个预先冻结的站位各运行一次。每个里程碑按各自的传感器判据计数。307 单指压下把手并退锁，因而解锁数可高于双指抓紧数。

| 训练与评测 | 数据 / 梯度更新 | TCP 距旋钮 ≤15 mm | 双指各 ≥3 N | 把手和锁舌达标 | 铰链 ≥30° 连续 0.5 s | 单指峰值中位数 / 最大值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M1 标称站位 | 5 条源，1,385 帧 / 4,000 步 | 5/5 | 4/5 | 4/5 | **4/5** | 320.0 / 6,438.3 N |
| M2 冻结的未见站位 | 5 条源 + 100 条回放，23,104 帧 / 8,000 步 | 9/10 | 8/10 | 9/10 | **8/10** | 252.4 / 3,588.2 N |

M1 的 202 在抓紧前因 J5 达到 7.566 rad/s 中止。M2 的 307、310 均跑满 360 步，两次全程右指旋钮力均为 0 N。307 左指峰值 3.59 kN，门最高仅 0.053°。310 的 TCP 最近距离为 27.67 mm，把手最大 24.10°，左指峰值 3.00 kN。M2 的八次成功中，末态铰链为 32.14°–34.04°，单指峰值为 62.6–825.0 N。

详细训练记录、最终权重、每次复位的 JSON、CSV 和原始双视角 MP4 在 `exp/01-act-dp-rl`。M1 与 M2 分别逐帧解码 1,099 和 2,587 帧，并从 4,376 和 10,308 个物理子步复算阶段计数。可在任一分支执行 `git show exp/01-act-dp-rl:docs/experiment_log.md` 查阅详细记录。

### ACT 的动作与训练集

动作块长 16。对每个未填充的样本，前六轴回归 `q_cmd[t+k] − q_meas[t]`，夹爪以 0.028 m 开、0 m 关做二分类 BCE。每个回合末尾的填充从损失和归一化统计中排除。推理先用当前编码器还原整个绝对关节目标块，然后按预测产生先后做指数时间集成（系数 0.01），每个真实复位清空历史。RPC 送入模型的只有双路 RGB 和 20D 状态，即 7D 实测关节、7D 上一指令减当前实测及 6D 工具位姿。

两项实验分别从同一 ImageNet ResNet18 初始化，共享双视角权重。layer3、layer4 的学习率为 2×10⁻⁵，Transformer 等其余可训练参数为 10⁻⁴。两次均用 AdamW、batch 24、KL 权重 1.0、训练种子 1206。M1 取固定的第 4,000 步，M2 取固定的第 8,000 步。只用各自训练回合计算归一化量，实际重新读取了 HDF5 并复算权重文件内的六轴增量均值与标准差。[训练与动作块实现](../experiments/act_dp_rl/train.py) · [推理还原与视觉主干](../experiments/act_dp_rl/model.py)

**M1 冷启动。** 首轮在种子 101 第 0 帧实测 J2 为 1.00021 rad，旧模型第 0、15 个预测为 0.93090、1.02870 rad。二轮标称种子对应帧的实测 J2 同为 1.00021 rad，专家首步为 1.00794 rad，新模型第 0、15 个预测为 1.00603、1.14847 rad。五次实际评测的首步命令均在 1.00510–1.00630 rad，腕部均进入距离旋钮 1.5 cm 的范围。202 在第 417 个物理子步左指达到 6,438.3 N、J5 达到 7.566 rad/s，此前双指从未同时达到 3 N。204 完成开门，全程 J5 最高 4.941 rad/s。[五条源的首帧复算](../experiments/act_dp_rl/round2/m1-first-frame.json) · [M1 的 120 Hz 原始数据与双视角录像](evidence/round2/m1-eval/)

| 固定训练预算 | 回合 / 帧 / 有效锚点对 | 末步归一化关节 L1 | 末步关节 MAE（rad） | 末步夹爪 BCE | 末步 KL |
| --- | --- | ---: | ---: | ---: | ---: |
| M1，4,000 步 | 5 / 1,385 / 21,560 | 0.040628 | 0.004337 | 0.000434 | 0.000475 |
| M2，8,000 步 | 105 / 23,104 / 357,064 | 0.048737 | 0.006146 | 0.003300 | 0.000035 |

损失为最后一个训练小批次。最后五个记录点每隔 100 步采样，归一化关节 L1 均值分别为 0.045642、0.050756。M1 未达到手册预期的 0.015。M2 包含五条分层源的 1,385 帧和物理成功回放的 21,719 帧。复算的模型输入输出统计与两个权重文件一致。抽查两个权重的 conv1 和 layer2 首卷积，与 ImageNet 权重逐元素相同。layer3 和 layer4 首卷积的最大绝对改变量分别为 M1 的 0.00630、0.01376 和 M2 的 0.01082、0.01231。训练集内未出现任何冻结测试站位。

### M1 与 M2 逐回合闭环

到达要求 TCP 距旋钮 ≤15 mm，抓紧要求同一物理子步双指法向力均 ≥3 N，解锁要求把手 ≥43.5° 且锁舌行程 ≥15.4 mm，稳定开门要求铰链 ≥30° 连续至少 0.5 秒且全程六轴峰速 ≤5 rad/s。四列分别取全回合的实际达标情况。评测上限为 360 个控制步，达到开门条件或触发数值中止就结束。每段录像含动作前帧与最后一次物理步后的帧，左半幅为腕视，右半幅为外视，每秒 30 帧。

| 复位（JSON） | 帧 | 到达 / 抓紧 / 解锁 / 开门 | 最近 TCP 距离 mm | 双指较小力最大值 N | 单指峰值 N | 六轴峰速 rad/s | 末态铰链 ° | 最长保持 s | 中止或首个未达阶段 | 原始数据 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [M1 201](evidence/round2/m1-eval/episode-201.json) | 247 | ✓ / ✓ / ✓ / ✓ | 3.61 | 35.4 | 255.7 | 1.004 | 32.48 | 0.517 | 完成 | [CSV](evidence/round2/m1-eval/episode-201.csv) · [MP4](evidence/round2/m1-eval/episode-201.mp4) |
| [M1 202](evidence/round2/m1-eval/episode-202.json) | 105 | ✓ / × / × / × | 5.08 | 0.0 | 6,438.3 | 7.566 | -0.00 | 0.000 | 关节超速 | [CSV](evidence/round2/m1-eval/episode-202.csv) · [MP4](evidence/round2/m1-eval/episode-202.mp4) |
| [M1 203](evidence/round2/m1-eval/episode-203.json) | 247 | ✓ / ✓ / ✓ / ✓ | 3.04 | 34.8 | 320.0 | 1.000 | 32.45 | 0.525 | 完成 | [CSV](evidence/round2/m1-eval/episode-203.csv) · [MP4](evidence/round2/m1-eval/episode-203.mp4) |
| [M1 204](evidence/round2/m1-eval/episode-204.json) | 247 | ✓ / ✓ / ✓ / ✓ | 3.45 | 35.2 | 622.3 | 4.941 | 32.45 | 0.500 | 完成 | [CSV](evidence/round2/m1-eval/episode-204.csv) · [MP4](evidence/round2/m1-eval/episode-204.mp4) |
| [M1 205](evidence/round2/m1-eval/episode-205.json) | 248 | ✓ / ✓ / ✓ / ✓ | 2.96 | 35.3 | 273.8 | 1.065 | 32.45 | 0.517 | 完成 | [CSV](evidence/round2/m1-eval/episode-205.csv) · [MP4](evidence/round2/m1-eval/episode-205.mp4) |
| [M2 301](evidence/round2/m2-eval/episode-301.json) | 226 | ✓ / ✓ / ✓ / ✓ | 7.76 | 36.7 | 115.0 | 1.003 | 33.27 | 0.508 | 完成 | [CSV](evidence/round2/m2-eval/episode-301.csv) · [MP4](evidence/round2/m2-eval/episode-301.mp4) |
| [M2 302](evidence/round2/m2-eval/episode-302.json) | 233 | ✓ / ✓ / ✓ / ✓ | 8.31 | 38.8 | 62.6 | 1.000 | 32.63 | 0.508 | 完成 | [CSV](evidence/round2/m2-eval/episode-302.csv) · [MP4](evidence/round2/m2-eval/episode-302.mp4) |
| [M2 303](evidence/round2/m2-eval/episode-303.json) | 226 | ✓ / ✓ / ✓ / ✓ | 8.43 | 65.4 | 192.3 | 1.000 | 34.04 | 0.500 | 完成 | [CSV](evidence/round2/m2-eval/episode-303.csv) · [MP4](evidence/round2/m2-eval/episode-303.mp4) |
| [M2 304](evidence/round2/m2-eval/episode-304.json) | 246 | ✓ / ✓ / ✓ / ✓ | 8.93 | 543.3 | 749.7 | 1.131 | 32.14 | 0.508 | 完成 | [CSV](evidence/round2/m2-eval/episode-304.csv) · [MP4](evidence/round2/m2-eval/episode-304.mp4) |
| [M2 305](evidence/round2/m2-eval/episode-305.json) | 231 | ✓ / ✓ / ✓ / ✓ | 8.61 | 662.2 | 825.0 | 1.035 | 33.34 | 0.500 | 完成 | [CSV](evidence/round2/m2-eval/episode-305.csv) · [MP4](evidence/round2/m2-eval/episode-305.mp4) |
| [M2 306](evidence/round2/m2-eval/episode-306.json) | 229 | ✓ / ✓ / ✓ / ✓ | 8.67 | 37.8 | 93.9 | 1.000 | 33.16 | 0.508 | 完成 | [CSV](evidence/round2/m2-eval/episode-306.csv) · [MP4](evidence/round2/m2-eval/episode-306.mp4) |
| [M2 307](evidence/round2/m2-eval/episode-307.json) | 360 | ✓ / × / ✓ / × | 14.85 | 0.0 | 3,588.2 | 3.313 | 0.02 | 0.000 | 抓紧 | [CSV](evidence/round2/m2-eval/episode-307.csv) · [MP4](evidence/round2/m2-eval/episode-307.mp4) |
| [M2 308](evidence/round2/m2-eval/episode-308.json) | 232 | ✓ / ✓ / ✓ / ✓ | 6.45 | 35.9 | 102.4 | 1.009 | 33.15 | 0.517 | 完成 | [CSV](evidence/round2/m2-eval/episode-308.csv) · [MP4](evidence/round2/m2-eval/episode-308.mp4) |
| [M2 309](evidence/round2/m2-eval/episode-309.json) | 234 | ✓ / ✓ / ✓ / ✓ | 8.37 | 136.9 | 312.5 | 1.000 | 33.36 | 0.525 | 完成 | [CSV](evidence/round2/m2-eval/episode-309.csv) · [MP4](evidence/round2/m2-eval/episode-309.mp4) |
| [M2 310](evidence/round2/m2-eval/episode-310.json) | 360 | × / × / × / × | 27.67 | 0.0 | 2,998.9 | 1.819 | -0.00 | 0.000 | 到达 | [CSV](evidence/round2/m2-eval/episode-310.csv) · [MP4](evidence/round2/m2-eval/episode-310.mp4) |

M2 的十次复位实测 J2 初值均为 1.00021 rad，首步实际下发 0.98763–0.99022 rad，八次随后完成全流程。两个失败回合均跑满 12 秒。307 最近进入 14.85 mm，左指峰值 3,588.2 N，右指全程 0 N。把手达到 45.00°、锁舌达到 16.01 mm，铰链最高仅 0.053°。310 的 TCP 最近距离 27.67 mm，左指峰值 2,998.9 N，右指全程 0 N，把手最高 24.10°、锁舌最多 8.57 mm。最后一个物理子步的 TCP 距离分别为 478.31 mm、520.56 mm。两种失败均有单侧接触记录。[307 双视角录像](evidence/round2/m2-eval/episode-307.mp4) · [310 双视角录像](evidence/round2/m2-eval/episode-310.mp4)

| 评测范围 | 各回合单指峰值的最低 / 中位 / P95 / 最高（N） | ≥1 kN 的回合 |
| --- | ---: | ---: |
| M1 全部 5 次 | 255.7 / 320.0 / 5,275.1 / 6,438.3 | 1/5 |
| M2 全部 10 次 | 62.6 / 252.4 / 3,323.0 / 3,588.2 | 2/10 |
| M2 稳定开门的 8 次 | 62.6 / 153.7 / 798.6 / 825.0 | 0/8 |

M2 的八次开门末态铰链范围为 32.14°–34.04°。八次终止时把手仍有 15.58°–45.00°，六轴峰速最高 1.131 rad/s。M1 与 M2 的训练规模、种子时间参数化和评测站位均有差异。4/5 与 8/10 各自描述此批真实复位，不能据此单独归因于数据增广或重定时。原始 JSON、CSV、双视角 MP4 均已逐回合读回，15 段完整解码共 3,686 帧，得分由 14,684 个物理采样点重新计算。[M1 总表](evidence/round2/m1-eval/results.json) · [M2 总表](evidence/round2/m2-eval/results.json)

[固定 4,000 步 M1 权重](../experiments/act_dp_rl/checkpoints/round2-m1.pt) · [固定 8,000 步 M2 权重](../experiments/act_dp_rl/checkpoints/round2-m2.pt) · [M1 训练集、参数与损失](../experiments/act_dp_rl/round2/m1-training.json) · [M2 训练集、参数与损失](../experiments/act_dp_rl/round2/m2-training.json)

在 `exp/01-act-dp-rl` 仓库根目录使用本机锁定解释器。训练入口要求新的输出目录。

```bash
py="$PWD/generated/redesign_20261129_172901/act-locked/bin/python"
export PYTHONPATH="$PWD/src:$PWD:$PWD/generated/clean_round1/python"
data="$PWD/generated/clean_round2"
out="$PWD/generated/round2-policy-repro"
mkdir -p "$out"
"$py" -m experiments.act_dp_rl.train --data "$data" --experiment m1 --steps 4000 --output "$out/m1"
"$py" -m experiments.act_dp_rl.train --data "$data" --experiment m2 --steps 8000 --output "$out/m2"
```

从已留存的最终权重复现闭环时，在第一终端启动对应策略，在仓库根目录的第二终端运行评测。每次选择同一组 `name` 与 `layout`，M1 使用 `m1 nominal`，M2 使用 `m2 unseen`，评测结果写入新目录。

```bash
# 第一终端，沿用上段的 py、PYTHONPATH 和 out
name=m2
"$py" -m experiments.act_dp_rl.serve --checkpoint "experiments/act_dp_rl/checkpoints/round2-$name.pt" --socket "$out/$name.sock"
# 第二终端
name=m2
layout=unseen
bash dependencies/run_container.sh --output "$PWD/generated/round2-policy-repro" --exec /isaac-sim/python.sh scripts/04_eval_policy.py --socket "/outputs/$name.sock" --stations "$layout" --output "/outputs/$name-eval"
```

## Round 3：混合特权 RL 教师 + 在线视觉 DAgger + 物理/视觉 DR + Diffusion Policy 四方法对比

本轮在 `exp/01-act-dp-rl` 上保持所有受保护路径与 Round 1/2 冻结权重零改动，新增实现并实测了混合特权 RL 教师（闭环解析 DLS-IK 接近/抓握/解锁 + Full-DR PPO 拉门）、在线教师接管视觉 DAgger + 全 DR 学生、以及与 Round 2 M2 ACT 完全同数据的 Diffusion Policy，并在三套 10 回合 CPU PhysX 套件（共 120 组 120 Hz 原始轨迹全量复算校验）上完成配对评测。[完整 120 回合复算汇总](evidence/round3/benchmark_complete.json) · [教师验收](evidence/round3/teacher_best.json) · [DAgger 选优与消融](evidence/round3/dagger_selection.json) · [DAgger 延迟](evidence/round3/dagger_latency.json) · [DP 训练统计](evidence/round3/dp_training.json) · [DP 延迟](evidence/round3/dp_latency.json)

### 套件定义、训练分布边界与防泄露说明

- `unseen_dev`（`configs/workcell/unseen.json`，10 站位，标称物理与外观，`±25 mm / ±4°`，**`0/10` 超出 Round 2 训练站位盒**）：开发/选优套件。
- `dr_unseen_dev`（`experiments/act_dp_rl/dr_unseen.json`，seed `20261211`，10 组全物理+视觉 DR，`±30 mm / ±5°`，**`6/10` 超出 Round 2 的 `±25 mm / ±4°` 训练盒**）：开发/选优套件（教师曾针对其中 3 组失败样本做过拧锁步长调参，视觉学生亦按该套件选出 `v1`，因此不作为盲测结论）。
- **`dr_blind`（`experiments/act_dp_rl/dr_blind.json`，seed `20261299`，10 组全物理+视觉 DR，`±30 mm / ±5°`，`7/10` 超出 Round 2 的 `±25 mm / ±4°` 训练盒）**：**完全未触碰的单次盲测集**；四套权重、控制器与执行视界在运行前全部冻结，零调参、零重选。

物理 DR 覆盖 `handle_stiffness_scale ∈ [0.5, 1.8]`、`handle_damping_scale ∈ [0.5, 2.0]`、`hinge_damping_scale ∈ [0.4, 2.5]`、`hinge_stiffness_abs ∈ [0.0, 0.25]`、`panel_mass_scale ∈ [0.7, 1.4]`（同步缩放门板惯量）、以及 16 档预建 `friction_scale ∈ [0.6, 1.4]`；视觉 DR 覆盖 USD `PanelLook`（4 档）、`KnobFinish`（4 档）与方向光/环境光强度、色温 RGB、方位角和俯仰角。**训练分布差异**：Round 2 M2 ACT 与 Diffusion Policy 均仅使用 105 条无 DR、标称外观/物理、`±25 mm / ±4°` 离线轨迹；M3 DAgger `v1` 使用 102 条全物理+视觉 DR、`±30 mm / ±5°` 教师轨迹 + 17 条在线接管恢复后缀，并含 `K=4` 本体历史与光度增强。

### 四方法三套件配对 CPU PhysX 实测结果

所有指标均由 120 Hz CSV / NPZ 逐子步重算，并与各 JSON 结果完全一致。URDF 限位超界统计下发到 `joint1..joint6` 的指令超出 `assets/arx_r5a/urdf/r5a.urdf` 上下限 `> 0.001 rad` 的回合数与最大超量。注：`DAgger v1` 的开发套件（`unseen_dev`、`dr_unseen_dev`）于 CPU 服务评测，盲测 `dr_blind` 于 `cuda:0` 服务评测（同一 FP32 冻结权重）。

| 套件（角色） | 策略 | 官方开门 | 全里程碑开门 | 到达 / 抓握 / 解锁 | 超速 (`>5 rad/s`) | 单指峰值中位 / 最大 (N) | `<600 N` 开门 | URDF 限位超界 (最大超量 rad) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `unseen_dev`（开发/选优） | Frozen Round 2 M2 ACT | 8/10 | 8/10 | 9 / 8 / 9 | 0 | 252.4 / 3,588.2 | 6 | 2 (0.2033) |
| `unseen_dev`（开发/选优） | Diffusion Policy (105 源) | 6/10 | 5/10 | 8 / 8 / 5 | 2 | 2,095.8 / 24,941.1 | 2 | 0 (0.0000) |
| `unseen_dev`（开发/选优） | M2 混合特权教师（IK+PPO） | **10/10** | **10/10** | 10 / 10 / 10 | 0 | **147.5 / 182.4** | **10** | 0 (0.0000) |
| `unseen_dev`（开发/选优） | M3 在线视觉 DAgger + DR (`v1`) | 8/10 | 8/10 | 9 / 9 / 8 | 0 | 1,994.5 / 16,196.4 | 1 | 1 (0.2605) |
| `dr_unseen_dev`（开发/选优） | Frozen Round 2 M2 ACT | 1/10 | 1/10 | 5 / 3 / 2 | 1 | 862.0 / 5,158.8 | 0 | 7 (0.1777) |
| `dr_unseen_dev`（开发/选优） | Diffusion Policy (105 源) | 2/10 | 1/10 | 4 / 6 / 3 | 1 | 1,890.3 / 18,879.9 | 0 | 6 (0.5092) |
| `dr_unseen_dev`（开发/选优） | M2 混合特权教师（IK+PPO） | **9/10** | **9/10** | 10 / 10 / 9 | 0 | **143.2 / 161.2** | **9** | 0 (0.0000) |
| `dr_unseen_dev`（开发/选优） | M3 在线视觉 DAgger + DR (`v1`) | **7/10** | **7/10** | 10 / 10 / 7 | 0 | 646.0 / 32,204.5 | 3 | 2 (0.2813) |
| **`dr_blind`（完全盲测）** | Frozen Round 2 M2 ACT | 3/10 | 3/10 | 8 / 8 / 5 | 1 | 835.9 / 11,087.0 | 2 | 6 (0.2906) |
| **`dr_blind`（完全盲测）** | Diffusion Policy (105 源) | 0/10 | 0/10 | 4 / 5 / 8 | 1 | 6,785.7 / 16,254.8 | 0 | 5 (0.5089) |
| **`dr_blind`（完全盲测）** | M2 混合特权教师（IK+PPO） | **9/10** | **9/10** | 10 / 10 / 9 | 0 | **163.3 / 3,409.2** | **7** | 0 (0.0000) |
| **`dr_blind`（完全盲测）** | M3 在线视觉 DAgger + DR (`v1`) | **6/10** | **6/10** | 10 / 10 / 8 | 0 | 793.3 / 10,594.9 | 1 | 4 (0.3462) |

### 关键实验结论与已知限制

1. **严格分两层解读对比结果（区分同数据算法对比与系统级 DR 管线对比）**：
   - **同数据离线模仿对比（ACT vs DP，均在 Round 2 105 条标称数据、`±25 mm / ±4°` 训练）**：在分布内 `unseen_dev` 上，ACT（`8/10`，`0` 超速，中位峰力 `252.4 N`，`6/8` 成功回合 `<600 N`）明显稳于当前配置的 DP（`6/10`，全里程碑仅 `5/10`，`2` 超速，中位峰力 `2,095.8 N`，单次去噪 P95 `33.20 ms` / 均摊 `4.15 ms/步`）。DP 采用 `n_action_steps=8` 开环执行 267 ms 放大了接触撞击；其中 `306`（`unseen_dev`）与 `20261215`（`dr_unseen_dev`）在把手 `<43.5°` 时强行拉开，凸显补充 `full_milestone_open` 的必要性。
   - **系统级 DR 泛化对比（无 DR 离线模仿 vs Full-DR 在线蒸馏管线）**：在 20 组全 DR 测试（`dr_unseen_dev + dr_blind`，站位 `±30 mm / ±5°` 中 `13/20` 超出 Round 2 训练盒）上，无 DR 的 ACT 与 DP 分别跌至 `4/20`（20%）与 `2/20`（10%），而 Full-DR 混合特权教师保持 `18/20`（90%），纯视觉蒸馏的 DAgger + DR 学生 `v1` 保持 **`13/20`（65%，到达/抓握 `20/20`，`0/30` 超速；盲测 `dr_blind` 为 `6/10` vs ACT `3/10`）**。该优势反映的是“全物理+视觉 DR 与在线教师接管蒸馏”的系统级泛化增益，不能直接归因为同数据条件下的纯算法胜负；且单套仅 `n=10`（单回合即 10%），不对 1–2 回合的离散波动做过度解读。
2. **混合特权教师的真实构成与物理边界**：
   - 教师（[rl_env.py](../experiments/act_dp_rl/rl_env.py) `HybridTeacher`）并非端到端纯 RL：从全部 30 组 NPZ 轨迹复算，闭环解析 DLS-IK（预抓对准、直线接近、双指闭爪以及读取特权 `stiffness/friction` 调速的 `-48°` 解锁扭转）占全程控制步的 **74.4%（`unseen_dev`，`157.9/212.5` 步）、78.8%（`dr_unseen_dev`，`194.1/241.6` 步）和 75.7%（`dr_blind`，`180.3/236.2` 步）**，仅解锁后的拉门与保持段（21.2%–25.6%）由 Full-DR PPO（`link4_dr`）驱动。
   - 教师在 `dr_unseen_dev` 与 `dr_blind` 各失败的 1 回合（`20261211` `k_h/fric=2.34`、`20261302` `k_h/fric=2.55`）均为高弹簧刚度/低摩擦比下解析扭转打滑未达解锁角（最大把手角仅 `40.3°` / `36.1°`，单指峰值约 `50 N`）；`dr_blind` 另有 2 组成功回合（`20261301`、`20261304`）出现 `3.38–3.41 kN` 瞬时峰值（`sub600 = 7/9`），说明低力特性在盲测分布下仍存在局部尖峰。
3. **在线视觉 DAgger 的工程发现与未过闸项**：
   - 相比初版被动 `beta=0` 标注 GRU（因未执行回退标签与 `±4 px` 几何抖动退化至 `5/10` / `1/10`），改用完整 `7×7` 空间 token + `K=4` 本体历史 + `H=16` CVAE + 在线教师接管（仅接纳 `<500 N` 教师执行后缀）后，`v1` 达到 `unseen_dev 8/10`、`dr_unseen_dev 7/10`、`dr_blind 6/10`（单请求端到端 CUDA RPC P95 `6.88 ms`；进程内 `batch_1` / `batch_4` 前向 P95 `4.70 / 6.01 ms`）。
   - 执行视界消融证伪了短视界猜测：同一 `v1` 权重在 `H=1` 与 `H=2` 下均跌至 `0/10 unseen`、`1/10 DR`（失去 `TemporalEnsemble(0.01)` 平滑后反复触发近把手后退），证明 `H=16` 时序集成对闭环稳定性不可或缺。
   - **未过闸项与接触力根因**：`v1` **未通过**预定的 `<250 N` 中位 / `<600 N` 峰值接触力门禁（`unseen_dev` 仅 `1/8`、`dr_unseen_dev` `3/7`、`dr_blind` `1/6` 成功开门低于 `600 N`），且视觉策略均存在超出 URDF 关节限位的目标指令（教师全程 `0/30`）。逐帧核查全部 30 组 `v1` 120 Hz CSV 表明：高力尖峰的主导模式发生在**张爪接近旋钮边缘阶段（`g_cmd = 0.028 m`, `d = 16.3–31.6 mm`, `hinge ≈ 0°`, `tick 291–348`）**——包括 `dr_blind` 中 `5/6` 次成功开门——源于 16 步时序集成滞后带来的毫米级侧向擦撞，再顺势滑入完成抓握。扩充清洁教师池至 155 条的 `v3` 将 `unseen` 到达/抓握推至 `10/10`，但因继承教师 `d→0 mm` 轴向贴合目标，在 `d = 1.3–2.3 mm` 处触发单子步指根接触跳变导致 5 次速度中止（`7/10` / `7/10`）。
4. **独立盲审发现与修复**：
   - 修复 [dagger_scene.py](../experiments/act_dp_rl/dagger_scene.py) 中 USD 变体切换置于 `assert` 内导致 `python -O` 下静默失效的缺陷，改为无条件 `SetVariantSelection` + `GetVariantSelection` 回读校验。
   - 修复 [eval_dr.py](../experiments/act_dp_rl/eval_dr.py) 在策略返回非有限值引起 RPC 断连时中断整套评测与向已关闭连接发 `end` 的缺陷，区分记录 `nonfinite` 与 `rpc_disconnect`。
   - 补齐 `dr_blind.json` 单次盲测与全量 URDF 限位超界、全里程碑开门和 `<600 N` 开门统计；新增边界回归单测 [test_rl_dagger_dp.py](../tests/test_rl_dagger_dp.py)（6 项新增 + 10 项基线，`.venv/bin/pytest -q` `16/16` 通过）。

### Round 3 复现命令索引

以下命令从仓库根目录执行，使用新输出目录 `out`（避免触发 `eval_dr.py` 的新目录防覆盖保护）：

```bash
out="$PWD/generated/round3-repro"
mkdir -p "$out/runtime"
host="$PWD/generated/redesign_20261129_172901/act-locked/bin/python"
export PYTHONPATH="$PWD/src:$PWD:$PWD/generated/clean_round1/python"

# 1. 混合特权教师评估（单次盲测集）
bash dependencies/run_container.sh --output "$out" --exec /isaac-sim/python.sh \
  -m experiments.act_dp_rl.rl_teacher eval-trials \
  --checkpoint /workspaces/arx/generated/round3_rl_dagger/teacher/best_teacher.pt \
  --trials /workspaces/arx/experiments/act_dp_rl/dr_blind.json --label eval_dr_blind_teacher --output /outputs

# 2. 在线视觉 DAgger 学生盲测（终端 A 启服务，终端 B 跑评测）
# 终端 A
"$host" -m experiments.act_dp_rl.dagger_serve --checkpoint generated/round3_rl_dagger/dagger_v2/best_student.pt \
  --socket "$out/runtime/dagger.sock" --device cuda:0 --exec-horizon 16
# 终端 B
bash dependencies/run_container.sh --output "$out" --exec /isaac-sim/python.sh \
  -m experiments.act_dp_rl.eval_dr --trials /workspaces/arx/experiments/act_dp_rl/dr_blind.json \
  --socket /outputs/runtime/dagger.sock --output /outputs/eval_dr_blind_dagger_v1

# 3. Diffusion Policy（训练 + 服务 + 盲测；标称 unseen 评测将 eval_dr 换为 scripts/04_eval_policy.py --stations unseen）
"$host" -m experiments.act_dp_rl.dp_train --data generated/clean_round2 --output "$out/dp"
# 终端 A
"$host" -m experiments.act_dp_rl.dp_serve --checkpoint "$out/dp/dp_m2.pt" \
  --socket "$out/runtime/dp.sock" --device cuda:0
# 终端 B
bash dependencies/run_container.sh --output "$out" --exec /isaac-sim/python.sh \
  -m experiments.act_dp_rl.eval_dr --trials /workspaces/arx/experiments/act_dp_rl/dr_blind.json \
  --socket /outputs/runtime/dp.sock --output /outputs/eval_dr_blind_dp

# 4. 全套边界单测（16/16）
.venv/bin/pytest -q
```
