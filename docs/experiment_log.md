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
