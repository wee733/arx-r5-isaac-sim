# 开门数据流水线总览

目标：用高保真门资产和 ARX R5A 搭建场景，由 AI 代理驱动机械臂录制成功开门示范，
用 SkillGen / Isaac Lab Mimic 增广出大量可用轨迹，最后导出给 GR00T N1.7 微调。

```text
阶段 1 场景        阶段 2 专家示范            阶段 3 增广                  阶段 4 数据集
door.usda ──► scene.usd ──► episode.json ──► seed.hdf5 ──► generated.hdf5 ──► LeRobot v2.1
 + arx_sim.usd   (摆位)      trajectory.npz   (审核+转换)    result.json        + 官方 N1.7 验收
                             wrist/overview.mp4              wrist.mp4          ──► 微调（未开始）
```

## 代码布局

| 位置 | 内容 | 解释器 |
|---|---|---|
| `arx_door/` | 流水线库，按阶段分包，无 ROS 依赖 | 按模块而定 |
| `arx_door/contract.py` | 行为族（`edge_regrasp` / `knob_hold_open`）、成功判定、关节↔位姿映射 | 任意 |
| `arx_door/scene/` | 工作台摆位采样、相机遮挡几何、USD 资产复制与重定位 | 任意 / pxr |
| `arx_door/demos/` | 示范读取与校验、代理审核、种子 HDF5 转换与身份绑定 | Isaac venv |
| `arx_door/skillgen/` | Isaac Lab Mimic 环境、MDP、生成器、cuMotion 规划、批次布局、campaign 串行运行与复核 | Isaac venv（`batch` `campaign` `physics_profile` 无需 AppLauncher） |
| `arx_door/quality.py` | 生成尝试的物理 / 运动 / 视频质量门槛与汇总 | Isaac venv |
| `arx_door/runtime.py` | 固定运行配置、解释器选择、干净环境、ARX 模型与 FFmpeg 定位 | 仅标准库 |
| `arx_door/paths.py` | 各阶段脚本路径（脚本之间以子进程互相调用） | 仅标准库 |
| `scripts/door/<阶段>/` | 命令行入口：`setup` `scene` `demos` `skillgen` `dataset` `planner` `diagnostics` | 见各脚本 |
| `configs/runtime/` `configs/scene/` `configs/dataset/` | 运行配置、门场景参数、N1.7 模态配置；`configs/door_augmentation_plan.json` 因已有队列记录其绝对路径而保持原位 | — |
| `dependencies/` | 外部源码 `.repos`、上游补丁、Python 依赖锁定 | — |
| `tests/<阶段>/` | 流水线测试（`scene` `demos` `skillgen` `dataset` `shared`），公共夹具在 `tests/helpers.py`；`scripts/door/run_tests.sh` 按解释器分组运行 | Isaac venv / GR00T 数据 venv |
| `arx_r5_isaac_sim_bringup/` | ROS 2 bringup、AprilTag 与 VLA 采集（独立子系统），以及门/机器人资产；启动脚本在 `scripts/ros/` `scripts/vla/` | ROS Python |

`scripts/run_door_skillgen.sh` 是旧路径的转发器：已有 campaign 队列在 argv 中记录了它，
因此保留。门板纹理仍位于 `arx_r5_isaac_sim_bringup/assets/door/`，因为已录制场景按该
路径后缀引用纹理（见 `arx_door/scene/usd_assets.py`）。

## 运行环境

| 环境 | 创建 | 用途 |
|---|---|---|
| `generated/runtime/isaac61/.venv`（或 `isaac51`） | `scripts/door/setup/setup_door_runtime.py` | 阶段 1–3 仿真 |
| `generated/runtime/cumotion/.venv` | `scripts/door/setup/setup_cumotion_runtime.py` | 独立 cuMotion 规划进程 |
| `generated/runtime/groot_data/.venv` + `groot_n17_source` | `scripts/door/setup/setup_groot_data_runtime.py` | 阶段 4 导出与官方 loader 验收 |

仿真进程不得继承 ROS 的 `PYTHONPATH` / `LD_LIBRARY_PATH`；各入口脚本会清理或拒绝。

## 各阶段入口

1. **场景**：`scripts/door/scene/prepare_door_skillgen_scene.py` 从已验证场景生成指定门角、
   半径、外观的试验场景；`export_door_cuboids.py` 导出规划用碰撞盒。
2. **专家示范**：`scripts/door/demos/run_door_expert.py` 启动 `door_teach_session.py`
   （暂停物理的本地 HTTP 示教服务，见下）并运行脚本化专家 `collect_door_upright.py`，
   结束后编码视频。`review_door_seed.py` 做代理审核，`convert_door_skillgen_seed.py`
   转成 SkillGen 种子 HDF5。
3. **增广**：`scripts/run_door_skillgen.sh`（→ `scripts/door/skillgen/run_batch.sh`）运行一个批次；
   `build_door_augmentation_queue.py` + `run_door_augmentation_campaign.py` /
   `run_door_holdout_campaign.py` 批量推进并逐批审核；`review_door_augmentation.py` 汇总质量。
4. **数据集**：`scripts/door/dataset/run_dataset_tool.sh export_door_lerobot.py --split candidate|holdout`
   导出，`run_dataset_tool.sh validate_door_n17.py` 用固定 commit 的官方 loader 验收。
   训练集与留出集分开导出；任务文本按行为族自动区分。

## 代理如何驱动机械臂

`door_teach_session.py` 在 `127.0.0.1:<port>`（默认 8877）提供无鉴权 HTTP 接口，只应在本机
使用。每个 POST 是一个 JSON 操作，物理只在操作执行期间前进：

| op | 说明 |
|---|---|
| `observe` | 返回关节、门三关节、指尖接触力、相机间隙、关键位姿与本次截图路径 |
| `begin` / `end` | 开始 / 结束一条录制（`end` 写出 `trajectory.npz` 与 `episode.json`） |
| `joints` / `hold` | 关节插值运动（限速 0.6 rad/s），含夹爪 0–0.044 m |
| `pose` | 笛卡尔目标 + 局部 IK（不做碰撞检查，只用于接触阶段） |
| `trajectory` | 回放 cuMotion 规划结果（自由空间转移） |
| `snapshot` / `shutdown` | 保存当前场景 / 结束服务 |

每个物理步检查相机间隙 ≥0.01 m、非手指接触 ≤2 N，违反即中止。
`collect_door_upright.py` 是当前的脚本化专家；`door_teach_client.py` 可手动发送单个操作。

## 验证

```bash
scripts/door/run_tests.sh            # sim + dataset 两组
scripts/door/run_tests.sh dataset    # 仅阶段 4
```

真实端到端核验（2026-10-12）：A005 种子在 Isaac Sim 6.1 上生成 1 条 1882 帧成功轨迹
（相机逐帧误差 <1e-7 m），导出并通过官方 N1.7 loader 验收：
`generated/door_datasets/restructure_smoke_A005_20261012/`。

## 尚未完成

- 用 121 条已接收轨迹（101 candidate + 20 holdout）分别导出训练 / 留出数据集并验收。
- GR00T N1.7 微调与开环 / 闭环评估：需官方完整 GPU 环境、`nvidia/GR00T-N1.7-3B`
  权重和 ≥40 GB 显存；本机 24 GB 只适合数据验收。
- 新专家与回放的人工审核仍为 pending；导出器记录但不阻止。
