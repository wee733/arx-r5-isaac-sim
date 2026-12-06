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
