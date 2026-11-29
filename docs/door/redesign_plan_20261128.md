# ARX / B2+ARX 开门项目：整体架构优化、AutoData Fork 决策与代码重构方案

> **版本**：v2.2，2026-11-29。以 11 月 28 日的架构总纲为基础，按闭环记录、固定版 AutoData、门 USD 和 ARX 实机辨识记录修订。  
> **本轮交付**：实施方案。第一周验证控制与专家，第二周验证连续站位数据和轻量策略。第八节目录树是后续迁移目标，执行顺序以第九节为准。

---

## 目录

1. [实施决策](#一实施决策)
2. [当前项目混乱度与双分支历史审计](#二当前项目混乱度与双分支历史审计)
3. [实验事实与待验证假设](#三实验事实与待验证假设)
4. [开源代码、Submodule 与运行时依赖全景清单](#四开源代码submodule-与运行时依赖全景清单)
5. [核心架构决策：大规模使用 NVIDIA AutoData，要不要 Fork？](#五核心架构决策大规模使用-nvidia-autodata要不要-fork)
6. [技术链路具体修改意见（控制 / 数据 / LLM / Sim-DAgger / Real2Sim / 策略）](#六技术链路具体修改意见控制--数据--llm--sim-dagger--real2sim--策略)
7. [可扩展、可开源的 OpenUSD SimReady 资产架构设计](#七可扩展可开源的-openusd-simready-资产架构设计)
8. [项目代码结构与文件级重构方案](#八项目代码结构与文件级重构方案)
9. [分阶段落地路线与硬性验收门控](#九分阶段落地路线与硬性验收门控)

---

## 一、实施决策

固定基座、单扇圆旋钮门、PhysX 是前两周的实验范围。保留现有入口供对照，新增逻辑放入 `src/door_stack/` 的最小子集。复用已有环境、记录器和评估逻辑，专门记录固定与浮动实现的差异，避免从两种基座的结果直接推断控制改进。

1. **先定位失败发生在哪一步。** 用配对复位比较原控制、位置目标限速/平滑以及独立的 15 Hz 变频实验。保留原 120 Hz 臂速判据，同时报告双指抓稳、解锁、拉门和恢复。
2. **随后检验连续站位覆盖。** 第一个抓偏恢复案例通过后，用自由空间 cuRobo 接近和连续接触专家采集 200–500 条。用同一轻量策略比较同一固定基座下窄分布与连续覆盖数据，并在预留站位闭环测试。
3. **让实验决定重构范围。** 先验证 start/term 索引、接触交接和标签接口。24 环境规划池、多门型、LLM、全量搬迁和大模型训练按实际瓶颈推进。

---

## 二、当前项目混乱度与双分支历史审计

### 2.1 双分支与未提交工作区演化账本

| 层级 | Commit / 状态 | 实际内容 | 暴露的架构问题 |
|---|---|---|---|
| `codex/autodata` | `f988b23`（10/18） | 固定立柱 ARX + 刚接入 `third_party/AutoData` | 仅跑通 5 条窄范围试产（96.66% 复用 K001）；未做闭环验证；旧 `v2` 计划半途而废。 |
| `main` | `a3af4d4`（10/21，领先 2 个大提交） | 浮动 B2+ARX + 无人院 3DGS 24-env + 72 条增广 + GR00T N1.7 10k 权重 | **未解决固定基座 0/4 闭环失败就跨级上四足+3DGS+全参 3B**；留出 G04/G05 没做闭环即发权重。 |
| 当前未提交工作区 | 10–11 月的修改与新增文件 | GR00T 续训、MolmoAct2、视觉语言条件轨迹头 VL1 等 | GR00T 与 Molmo 在已报告的留出试验中未通过；VL1 在 G02 附近五个复位通过两个。纯像素轨迹头是单独对照。LingBot 留出开环位置误差 41.72 mm，原生逆变换报错，留出闭环无回执。 |

### 2.2 仓库“代码混乱度”精准诊断（25,194 行，5 代同堂）

1. **同一职责存在 3–5 套分裂实现（严重违反单一真相源）**：
   - **专家采集（4 套）**：`scripts/door/demos/door_teach_session.py`（548 行）、`run_door_expert.py`（368 行）、`scripts/door/autodata/collect_expert.py`（317 行）、`collect_b2arx_expert.py`（**625 行**，单个 `main()` 塞进了专家采集、AutoData 生成、位姿回放、关节回放、数值回放、视觉预览、规划器探针 7 种模式！）。
   - **LeRobot 导出（4 套）**：`export_door_lerobot.py`（690 行）、`export_autodata_lerobot.py`、`export_b2arx_lerobot.py`、`export_b2arx_feedback.py`。
   - **策略推理与闭环评估（2 套完全不兼容）**：旧 `scripts/door/policy/{rollout,evaluate,server,client_bridge}.py`（按 `joint_pos` 7D + ZMQ/RPC 写死）vs 新 `b2arx_eef_rollout.py` + `b2arx_eef_worker.py`（按 `EEF` 13D/7D + `AF_UNIX` `multiprocessing.connection` 写死）。
   - **无人院场景处理（11 个碎片化脚本）**：`prepare_wurenyuan_{center,gaussian,shared}.py`、`crop_wurenyuan_nurec.py`、`convert_wurenyuan_particlefield.py`、`prepare_shared_visual_instances.py`、`record_wurenyuan_arena.py` 以及 `scripts/wurenyuan/{capture,compare,plot_maps,tilt_comparison}.py`。
   - **两个不相关的项目塞在同一个仓库里**：ROS 2 Jazzy / MoveIt / cuMotion / AprilTag 桌面抓放（`arx_r5_isaac_sim_bringup/`、`scripts/ros/`、`scripts/model/audit_model.py` 1,146 行、`dependencies/patches/isaac_ros_*.patch` 1,023 行）与 Isaac Sim 6.1 / Lab 3.0 / AutoData / VLA 开门学习共用一个根目录，导致 README、CI、Python 依赖和心智模型严重撕裂。

2. **11 处高危运行时 Monkey-Patch 审计（代码脆弱性的最大来源）**：

| # | 位置 | 运行时篡改目标 | 被迫 Patch 的原因 |
|---|---|---|---|
| 1 | `arx_door/autodata/b2arx_shared_scene.py:24` | `isaaclab.cloner.grid_transforms` | 固定版 Lab 仅支持标量 spacing，需自定义 8×3 矩形阵列 |
| 2 | `arx_door/autodata/planner.py:103` 等 3 处 | `curobo.util.usd_helper._WARP_AVAILABLE = False` | Warp 1.16 网格三角化崩溃，强切 CPU 回退 |
| 3 | `arx_door/autodata/b2arx_planner.py:16` | `warp.torch = SimpleNamespace(...)` | cuRobo v1 访问旧 Warp 命名空间 |
| 4 | `arx_door/autodata/b2arx_planner.py:101` | `curobo.util.usd_helper.get_cube_attrs` | 地面缩放继承自父节点，cuRobo 原生 Cube 读取器漏算 |
| 5 | `arx_door/autodata/b2arx_planner.py:158-159` | `CuroboPlanner._refresh_base_frame_transform` & `update_world` | 上游规划器不支持浮动安装座实时系 + 关节物体逐 Link 同步 |
| 6 | `arx_door/autodata/planner.py:121` | `CuroboPlanner.plan_motion` | 上游首帧前规划失败无限死循环重置，需强制 fail-fast |
| 7 | `arx_door/autodata/b2arx_generation.py:117` & `shared_generation.py:202` | `SkillGen.plan_subtask_trajectory` | 上游不暴露当前步是 motion 段还是 skill 段 |
| 8 | `shared_generation.py:295`、`b2arx_eef_rollout.py:80` 等 **5 处重复** | `env.scene.update` & `env.action_manager.apply_action` | 缺少标准 120 Hz 子步观测与执行器采样 Hook |
| 9 | `scripts/door/training/launch_b2arx_full.py:25,40,110-111` | GR00T `build_processor` / `Gr00tTrainer.__init__` / `_create_model` / `experiment.run` | 绕过 HF Hub 离线检查、注入梯度探针和早停保存 |
| 10 | `scripts/door/training/finetune_b2arx_feedback.py:27` | 二次覆写 GR00T `experiment.run` | 强塞 1:1 纠偏数据集混合比例 |
| 11 | `arx_door/autodata/shared_generation.py`（整文件 451 行） | 绕过官方 `scripts/generate_dataset.py` | 上游不支持 24-env 共享 cuRobo 池 + 4 对相机分时复用，被迫重写调度循环 |

---

## 三、实验事实与待验证假设

| 已观察到的结果 | 能据此决定的实验 |
|---|---|
| 56 集训练来自 8 个源站位，源周围 XY 各扰动至多 6 mm。G04/G05 已用于开发诊断。 | 按源和几何区域预留新测试集，配对比较稀疏与连续采样。未见站位成功率由闭环测定。 |
| 49 条闭环回执中 9 条成功、40 条失败，29 条失败记录了臂速超限（29/40）。G04 专家按旧标准通过，峰值 0.759 rad/s；Molmo 两次跑满仍未抓稳。 | 按模型、复位和阶段分别记录首次失败及物理事件。超限后的反事实结果未知。 |
| 每步目标位移中位数 0.73 mm；GR00T 的 3–4 mm 是相对专家的开环预测误差。目标与实测末端的位置差还包括跟踪误差。 | 固定观测、改变采样种子测方差；分阶段测偏差和跟踪延迟；穿透需用接触几何单独测量。上述量不能直接相除得到扩散信噪比。 |
| GR00T 3.14B 参数全解冻。原版在切换窗口 11/16 全程提前闭爪，纠偏续训后为 16/16；固定状态、换为更早的图像后，原版在 16/16 窗口保持打开。 | 视觉主干遗忘与本体捷径均为假设。固定数据、训练预算与评估条件，逐项比较冻结/全参、LoRA 和 State Dropout；按到位前误闭、到位后漏闭和抓稳后滑脱计数。 |
| 当前门动力学标为未测；历史反馈集主要覆盖自由空间接近。约束在开缝后持续持握，详情见第六节。 | 优先测腕部近景、抓偏与锁舌回缩。用物理事件验证专家可从受扰状态恢复，再扩充机制和外观。 |

[逐次闭环记录](../../generated/reviews/20261118_b2arx_vla_finetune/closed-loop-trials.json) · [模型、分组与对照](../../generated/reviews/20261118_b2arx_vla_finetune/README.md) · [开环指标与换图实验](../../generated/reviews/20261118_b2arx_sdg_vla/README.md) · [目标运动统计](../../generated/reviews/20261118_b2arx_vla_finetune/train-command-motion.json)

---

## 四、开源代码、Submodule 与运行时依赖全景清单

为了让整个项目的“哪些是开源、哪些是自研、分别运行在什么隔离环境”彻底清晰，整理全景依赖账本如下：

| 开源项目 / 依赖 | 当前引入方式与位置 | 实际用途 | 当前存在的问题 | 重构后的管理方式 |
|---|---|---|---|---|
| **NVIDIA `isaac-sim/AutoData`** (`953cd37`) | Git submodule：`third_party/AutoData` + `dependencies/autodata.lock.json` | 核心轨迹增广框架（`DataGenerator` / `SkillGen` / `DataGenInfoPool` / `CuroboPlanner`） | 强守只读导致外部 11 处 monkey-patch + 重写 451 行循环；存在 6 项引擎级短板 | 保留当前 pin；最小闭环确认需要修改的通用接口后，用小型 Fork 固定提交 |
| **NVIDIA `IsaacLab-Arena`** (`c7edf3a9`) & **`IsaacLab`** (`91a0906f`) | 嵌套在 `third_party/AutoData/submodules/` 内 | 仿真环境框架、Arena 任务/变体接口、PhysX / 传感器 / 控制器 | `cloner.grid_transforms` 不支持非方形网格被 monkey-patch | 随 AutoData Fork 保持只读上游，固定 SHA |
| **NVIDIA `Isaac Sim 6.1.0`** | Docker 基础镜像 `nvcr.io/nvidia/isaac-sim:6.1.0` + `autodata-early-runtime-constraints.patch` | 物理仿真（PhysX）、RTX 渲染、NuRec / 3DGS 粒子场渲染 | 补丁外部维护，镜像构建略繁琐 | 补丁并入你的 AutoData Fork Dockerfile，构建唯一标准仿真镜像 |
| **NVIDIA `cuRobo`** | 编译安装在 AutoData Docker 镜像内 | SkillGen 自由空间避障运动规划 | 与 Warp 1.16 API 冲突、Cube 缩放 bug、默认多环境显存爆炸 | 兼容性修复与共享 Workspace 池收口进 AutoData Fork 的 `curobo_planner.py` |
| **NVIDIA `Isaac-GR00T`** (`dac54b3` / `d2b7e75`) | 服务器/本地独立 venv（`generated/runtime/groot_policy/source`） | GR00T N1.7-3B VLA 微调与推理服务 | `launch_b2arx_full.py` 大量 monkey-patch 其内部类；离线加载触发 Hub 请求 | 保持独立训练/推理环境；仅通过**薄封装 + 统一 Policy RPC**对接，弃用内部 monkey-patch |
| **HuggingFace `LeRobot`** | 独立数据/训练环境 | 数据格式标准（v2.1/v3.0）+ ACT / Diffusion Policy / MolmoAct2 | 当前同时存在 v2.1 与 v3.0 两套转换 + 4 套导出器 | **统一唯一数据导出契约**；同时作为 **Phase 1 ACT/DP 金丝雀基线**的官方训练框架 |
| **`Robbyant/lingbot-vla`** / **`allenai/MolmoAct2`** | 服务器独立训练环境 | 对比实验 VLA 底座 | LingBot 存在 `reverse_pad_and_concat` 逆归一化维度 bug；代码散落 `scripts/door/training/` | 移入 `training/optional_backends/`，按统一 Policy RPC 协议按需接入 |
| **NVIDIA `Cosmos-Transfer` / `NuRec`**（演进引入） | 离线独立 GPU 容器（与仿真解耦） | 3DGS 资产重建 & 仿真视频照片级视觉风格迁移 | 目前仅静态加载了无人院 3DGS，未用于近景门/把手视觉域桥接 | 作为离线后处理模块接入 `src/door_stack/data/visual_aug.py` |
| **ROS 2 / `isaac_ros_manipulation` / `cuMotion` / `topic_based_ros2_control`** | `arx_r5_isaac_sim_bringup/` + `dependencies/isaac_ros.repos` + 3 个大 patch（1,023 行） | 早期 Sim 5.1 + ROS 2 Jazzy AprilTag 桌面抓放 | **与当前 Sim 6.1 + AutoData + VLA 开门主线完全无关**，严重污染仓库结构 | **物理剥离到独立分支/独立仓库，或整体收口进 `legacy/ros_cumotion_bringup/`** |

---

## 五、核心架构决策：大规模使用 NVIDIA AutoData，要不要 Fork？

### 5.1 三种路线的第一性原理权衡

| 方案 | 优点 | 致命缺点 | 结论 |
|---|---|---|---|
| 方案 A：保留只读 Submodule | 可复现现有基线，先复用公开接口 | 再增加运行时覆写会扩大维护范围 | 作为前两周基线；新增逻辑放独立包。 |
| **方案 B：抛弃 AutoData，自己重写一套生成框架** | 完全自主可控 | `autodata_core`（1,600 行）+ `curobo_planner`（2,026 行）+ `datastream`（420 行）写得非常专业，重写一遍耗时 1–2 个月且失去 NVIDIA 生态更新红利。 | ❌ **否决**（重复造轮子） |
| **方案 C：Soft Fork `isaac-sim/AutoData`（推荐）** | 既吃透 NVIDIA 优秀引擎底座，又用**极小、干净、可 rebase 的通用改动**彻底消灭 monkey-patch，释放全部多子任务与并发能力。 | 需要遵守严格的“**Fork 零业务污染**”纪律，定期 `rebase upstream/main`。 | ✅ **强烈推荐** |

### 5.2 固定版本的缺陷与候选扩展

按实验需求独立验收以下条目。start/term 错索引是可单测的缺陷；共享规划池、钩子和多段重定向属于扩展。涉及 Lab、cuRobo 和 GR00T 的问题按实际依赖归属处理。

1. **物体参考系**。当前 Datastream 读取 articulation 根位姿。若数据生成需要把手参考，源示范和在线环境都要提供同一时刻、同一参考系的把手刚体位姿及刚体到抓点的固定变换。读取子 Link 能提供段首重定向；逐步跟踪需要接触专家在执行时更新目标。
2. **缺口 2（上游 Bug）**：`autodata_core/pool.py#L156,166` 在 `use_skillgen=True` 时，误用 `subtask_term_signal` 的名字去索引 `subtask_start_signals`。
   - **Fork 改进**：正确使用 `subtask.subtask_start_signal` 索引起始信号、用 `subtask.subtask_term_signal` 索引终止信号（并可提 PR 回馈 NVIDIA 上游）。
3. **缺口 3**：`autodata_interfaces/motion_planners/curobo/curobo_planner.py#L677-725` 仅按物体 Root 同步刚体位姿，无法同步铰链物体的移动子 Link，也缺乏多环境共享 cuRobo Workspace 池（24 env 爆显存）和 Warp 1.16 兼容修复。
   - **Fork 改进**：原生增加 `linkwise_sync` 模式、`SharedCuroboPool`（O(1) 显存串行规划、24 env 并发仿真）、以及可配置的 `max_consecutive_plan_failures`（取代 `plan_motion` monkey-patch）。
4. **缺口 4**：`autodata_core/algorithms.py#L193-256`（`SkillGen`）不返回当前步的语义元数据（处于 `motion` 还是 `skill`、来自哪个 `source_demo` 与 `source_frame`），且 `scripts/generate_dataset.py` 缺少 `pre_step` / `post_step` / `camera_bank` 生命周期钩子。
   - 补丁应提供带 env、source、frame、phase 和时间戳的记录上下文；物理子步采样与控制步前后记录分别验收。
5. **执行扰动与监督动作**。在业务专家中先验证第 6.3 节的数据契约；有第二个调用方需要时，再向生成器提取通用记录接口。单一 `record_clean_action` 标志无法说明标签由哪个状态生成。
6. **缺口 6**：Dockerfile 依赖约束与容器构建补丁（`autodata-early-runtime-constraints.patch`）。
   - **Fork 改进**：直接作为 Fork 里的一个干净 commit 维护。

### 5.3 Soft Fork 的“黄金边界契约”（决定长期可维护性）

> **铁律：Fork 只改“所有机器人都受益的通用机制”，主仓只写“ARX / B2 / 门 / 无人院 / Real2Sim 的具体业务”。**

| 归属 | 允许放的内容 | 严禁放的内容 |
|---|---|---|
| AutoData Fork（拟建） | 通用引擎修复与对应单测；每项独立提交、独立回放 | ARX/B2 关节名、门验收门槛、GR00T 训练代码 |
| 主仓 | 当前精确版本由 gitlink 与依赖锁记录；业务环境、反馈专家、物理验收和数据导出留在主仓 | 新增运行时 monkey-patch |

---

## 六、技术链路具体修改意见（控制 / 数据 / LLM / Sim-DAgger / Real2Sim / 策略）

### 6.1 位置控制、物理后端与验收

**前两周采用路线 A，保留 Isaac Sim 6.1 / PhysX。** 已有 ARX 采集链是 50 Hz 位置目标、1 kHz EMA（默认 α=0.05）、每毫秒调用 `setJointPositions`；100 Hz 记录原始/平滑命令、关节位置、电机侧速度和电流。先核对本机型号、固件、负载和实际滤波配置。若只有 100 Hz 日志，优先使用已记录的 post-EMA 命令，并注明重建 1 kHz 路径的时间分辨率。50 Hz 描述历史辨识激励，15/30 Hz 描述本次策略输出，适配器需明确重采样、保持和延迟。位置与电流反馈本身不能提供已标定的关节力矩或末端六维力。[ARX 采集链](../../../arx_actuator_identification/README.md#1-collect-on-the-robot)

复用真实 step/chirp CSV 和时间戳，在本项目 PhysX 配置中辨识等效响应。选择原始命令时复现 EMA，选择 post-EMA 命令时直接回放，防止二次滤波。拟合与验收轨迹分开；每关节报告相对当前基线的跟踪误差、延迟和饱和。缺少激励覆盖的力矩限幅标为未辨识。既有 Newton/MJWarp 结果依赖显式 IdealPD、偏置、`frictionloss`、每关节 `solimp` 和 5 ms 仿真步；历史阶跃通过 11/12，总体验收未过。**路线 B** 作为后续独立实验，需要重新验证锁舌 Mimic、双指接触、碰撞读数和开门回放，再比较两个后端。[辨识模型及复现条件](../../../arx_actuator_identification/README.md#using-the-result-in-isaac-lab--newton)

固定基座已有 DLS IK，浮动 B2 明确配置臂增益 2000/100。先复用 DLS，对位置命令施加可复放的限速和平滑，记录命令与实际响应。导纳另作实验，须先确定可用且已标定的反馈；特权门角和接触真值可供专家和评估器使用，不进入部署策略。[固定基座配置](../../arx_door/envs/door.py) · [B2 配置](../../arx_door/envs/b2arx.py)

所有对照保留原 120 Hz 臂速峰值门槛 1.0 rad/s、碰撞和净空判据，按基座区分适用项；固定臂也要提供对应的逐子步臂速记录。另报超限持续时间和首次超限时的物理阶段。旧严格任务从首次开至 10° 才要求连续双指持握；恢复任务单列首次抓偏、重新抓稳、解锁和最终开门。独立的恢复运行可继续执行允许的松爪事件，仍遵守同一安全停止条件。严格指标的首次失败继续记录。[物理验收](../../arx_door/envs/acceptance.py) · [在线终止规则](../../scripts/door/policy/b2arx_eef_rollout.py)

### 6.2 节拍和动作契约

物理与安全采样维持 120 Hz。30 Hz 基线每个目标对应 4 个物理步；15 Hz 对照对应 8 个物理步。按秒约定动作块时长、重规划和成功保持时间。重规划周期同为约 0.267 s 时，分别执行 8 步和 4 步；若匹配旧模型 16 步预测的约 0.533 s 时域，15 Hz 应预测 8 步。原成功保持 1 s 分别为 30 和 15 帧。策略闭环运行还需记录采图至动作下发的端到端延迟。专家执行速度作为另一自变量，保留相同动作时序比较控制器。

将频率贯穿环境约束、相机与状态时间戳、记录器子步数、LeRobot 视频与元数据、策略执行器和评估器；从导出物解码动作并独立回放，核对动作前观测与动作后诊断。原生频率回放通过后再做变频。双帧视觉、去除关节角、State Dropout、夹爪滞回及切换窗口采样逐项比较；先核对部署可观测性，再决定最终状态契约。[记录器](../../arx_door/envs/recorders.py) · [导出器](../../scripts/door/dataset/export_b2arx_lerobot.py)

### 6.3 自由空间与接触段、执行扰动与标签

cuRobo 规划到预抓位，交给连续反馈专家完成靠近、抓紧、拧转和拉门。物理阶段可逐帧标注。固定版 SkillGen 在每个新子任务前都会规划 transit，拆分带载接触段有卸掉预紧的风险。已有 10 条源均只记录 `object_pose/door` 和同名 `knob_interaction` 起止信号；每环境仅选一个 demo。未来若启用多源，先隔离训练/验证/测试源，补齐每段的起止事件和参考位姿，核验随机偏移最坏情况下仍无重叠。小样本证明跨段保持接触且有多个合格候选，再试 `nn_k > 1`。[SkillGen](../../third_party/AutoData/autodata_core/algorithms.py) · [单源调度](../../arx_door/autodata/shared_generation.py)

每条样本保留同一环境、时刻、安装座参考系下的 `obs_pre`、`executed_action`、`expert_recovery_action` 及 `post_physics`。第三项由专家观察该次动作前的实际状态给出；若执行扰动发生在 t，专家在 t+1 的实际偏离状态上给出对应纠偏动作。训练只抽取有专家标签的样本，回放读取实际执行动作。平移按米采样；旋转在声明的局部或世界坐标系内用 SO(3) 小旋转复合、按角度设尺度。保留理想路点和扰动用于审计。当前适配器给 XYZ 与四元数分量直接叠同一标量噪声，记录器又用执行值写目标并按无噪源逐步校验；两条路径须分别验证后再启用扰动。[适配器](../../third_party/AutoData/autodata_interfaces/embodiments/absolute_pose_embodiment_adapter.py) · [现有生成记录](../../arx_door/autodata/shared_generation.py)

### 6.4 连续站位、轻量策略与后续扩展

先在实测可达的距离、横向偏移和 yaw 联合空间采样，保留被 IK、碰撞或专家拒绝的站位及原因，检查通过样本是否重新聚成少数点。训练、开发和最终测试预先划定几何区域和源示范，所有增广后代继承划分。第二周用 ACT 或 Diffusion Policy 中的一种做配对闭环，保持训练预算、相机和门物理一致。独立检验几何覆盖后，再逐项引入相机/物理随机化、接触恢复混合、LLM 场景生成、冻结或 LoRA 的 GR00T。LLM 限于已通过机构物理测试的配置。真机标定、示教和 B2 浮动验证分别记录。

---

## 七、可扩展、可开源的 OpenUSD SimReady 资产架构设计

### 7.1 结论：极其合理，但必须避开“双份真相源”陷阱

把资产（机器人、门、场景）做成**与算法完全解耦、符合 NVIDIA / OpenUSD 规范、可独立开源扩展的资产包**，不仅是完全合理的，更是支撑整个“LLM 元数据 + AutoData 多样化增广 + 社区复用”的底层基石。

核对当前仓库 `assets/` 全部四类资产的真实整理进度（实盘核验）：
- **无人院场景**已有 Hybrid、物理与视觉分层和来源记录。迁移时先核对当前工位、相机到场馆的配准，随后退役旧坐标和裁剪入口。
- **`assets/door/`（❌ 尚未整理，本轮重点重构对象）**：目前是单文件 `door.usda` + `door_visuals.usdc`，将几何、碰撞、关节、驱动、Mimic 约束和材质全揉在一起，且顶部明确标着 `dynamicsStatus = "unmeasured adjustable initial values"`；算法代码里硬编码了 `hinge_joint`、`handle_joint`、`White_glossy_laminate` shader 路径，无法扩展多门型/多把手。
- **`assets/b2arx_robot/` & `assets/arx_r5a/`（⚠️ 半整理状态，需补齐规范与去隐患）**：`b2arx_robot/my_robot/` 已有 USD 子层，但关节默认驱动刚度/阻尼全为 0（被迫在 Python `b2arx.py` 里覆写）且残留 `R5a_ee/visuals` 悬空 prim 警告；`arx_r5a/` 仍是 ROS 2 MoveIt 描述包结构，缺少独立 OpenUSD SimReady 分层与 `asset_spec.yaml`。

**第一性原理下的核心避坑原则（Single Source of Truth）**：
很多工程做“资产 + config 文件”时容易踩坑——把质量、刚度、阻尼、限位全在 YAML 里抄一遍，再用 Python 启动时暴力覆写 USD。结果造成**两份真相源互相打架**，一旦别人脱离你的 Python 代码直接把 USD 拖进 Isaac Sim，物理和外观全错。

正确的解耦边界是**职责彻底切分**：

| 承载载体 | 唯一职责（Single Source of Truth） | 检验标准 |
|---|---|---|
| **OpenUSD 分层（`interface.usda` + `payloads/`）** | 资产**本体的默认物理、几何、材质与变体（VariantSets）**：网格、层级、质量/惯量、关节/Mimic 约束、默认 PhysX 参数、PBR/MDL 材质、语义坐标系（如 `grasp_target`）。 | **零业务代码可运行**：任何人把 `interface.usda` 直接拖进 Isaac Sim / Isaac Lab，不依赖你的 Python 算法，它本身就是物理正确、外观完整、关节可动的独立 SimReady 资产。 |
| **资产声明（`asset_spec.yaml`）** | 语义与 USD 路径映射、单位换算、校准状态、验证过的 DR 范围及来源。 | 新门型由相应机构物理测试与专家闭环验证。 |

### 7.2 遵循 NVIDIA OpenUSD 规范的资产包结构（One Binary Crate, Many USDA Layers）

直接对齐 NVIDIA Isaac Sim 6 官方推荐的 **OpenUSD 分层组合架构（Layered Payload Architecture）**——**二进制 `.usdc` 只存不可读的大体积网格，其余层级全部用可 Git diff、可读可调的 `.usda` 拆分**，并建议把资产整体独立成**可单独开源的资产仓（例如 `arx-door-simready-assets`，通过 Git LFS / HuggingFace 分发）**，主算法仓仅通过 `assets.lock.json` 或环境变量 `DOOR_ASSETS_ROOT` 引用：

```text
arx-door-simready-assets/                      # 【独立可开源资产库，与算法仓物理隔离】
├── README.md                                  # 资产目录总览、坐标系约定（Z-up, meters）、验证命令
├── catalog.yaml                               # 资产总索引（供算法与 LLM 发现可用资产）
├── tools/
│   └── validate_asset.py                      # 独立 OpenUSD/PhysX 质检脚本（相对路径/悬空引用/物理自检）
│
├── robots/
│   ├── arx_r5a_fixed/                         # 固定基座 ARX R5A（完全同构布局）
│   └── b2arx_floating/                        # 浮动基座 B2 + ARX R5A
│       ├── interface.usda                     # 唯一入口：组合 base + instances + materials + Physics
│       ├── asset_spec.yaml                    # 语义映射（eef_link/mount_link/camera_mounts/arm_joints/leg_joints）+ 可调增益范围
│       ├── LICENSE                            # 该资产独立许可声明（与算法代码 Apache-2.0 隔离）
│       ├── README.md
│       ├── urdf_xrdf/                         # 供 cuRobo/运动学使用的干净 URDF + XRDF
│       └── payloads/
│           ├── base.usda                      # 骨架层级、坐标系、标准安装点（R5a / WristCameraMount / EgoCameraMount）
│           ├── geometries.usdc                # 纯二进制网格（高体积，不手改）
│           ├── instances.usda                 # 网格实例化引用 + 碰撞近似选择（convexDecomposition）
│           ├── materials.usda                 # MDL / UsdPreviewSurface 材质绑定（支持无头 RL 跳过加载！）
│           ├── Textures/                      # 全部使用 @./Textures/... 相对路径
│           ├── robot.usda                     # Isaac Robot Schema 元数据
│           └── Physics/
│               ├── physics.usda               # 引擎中立物理：质量、质心、惯量、关节限位、Mimic
│               ├── physx.usda                 # Sublayer physics.usda：PhysX 专属调优（solver iter、实测刚度/阻尼）
│               └── newton.usda                # （未来扩展）MuJoCo/Newton 专属调优，不污染本体
│
├── articulated_objects/
│   ├── door_round_knob_v1/                    # 当前圆形旋钮门（从 door.usda 重构而来）
│   │   ├── interface.usda                     # 唯一入口 + VariantSet（如 PanelLook: white/wood/metal, KnobStyle）
│   │   ├── asset_spec.yaml                    # 核心配置文件（见 7.3 节示例）
│   │   ├── LICENSE
│   │   ├── README.md
│   │   └── payloads/
│   │       ├── base.usda                      # Door 层级 + 标准语义 Xform（grasp_target / hinge_frame / panel_front）
│   │       ├── geometries.usdc                # 门框/门板/旋钮/锁舌纯二进制网格
│   │       ├── instances.usda                 # 碰撞体与可视体挂载（开启真实阴影）
│   │       ├── materials.usda                 # 多套 PBR 材质与 VariantSet 定义
│   │       ├── Textures/                      # 相对路径贴图（color / normal / roughness）
│   │       └── Physics/
│   │           ├── physics.usda               # 铰链/把手/锁舌关节、限位、Mimic 方程、质量惯量
│   │           └── physx.usda                 # 默认摩擦、扭簧刚度/阻尼、contactOffset、solver 参数
│   └── door_lever_handle_v1/                  # 【未来无缝扩展】只要按同样规范放进来，算法自动兼容！
│
└── environments/
    └── wurenyuan/                             # ✅ 沿用你已整理好的无人院规范包（零破坏，仅补 asset_spec.yaml）
        ├── Wurenyuan_Hybrid.usda              # 已有：视觉+物理融合入口（sublayer Core_Physics + 3DGS）
        ├── Wurenyuan_Core_Physics.usda        # 已有：纯物理/网格/可移动家具入口
        ├── asset_spec.yaml                    # 【仅新增此薄清单】声明入口、坐标系、可放置工作区、碰撞过滤规则、默认光照基线
        ├── adapters/                          # 已有：hosted_physics.usda, lidar/
        ├── layers/                            # 已有：floors.usdc, scan_edited.usdc, gaussian_background.usda, point_cloud_edited.usdz, hanging_frames.usda
        ├── assets/                            # 已有：NVIDIA SimReady desk_a01, WhiteDesk01..03, BlueBox
        ├── maps/                              # 已有：collision.ply, planning_surface.pcd, fastlio_real*.pcd
        └── README.md / RUNTIME.md / SOURCES.md / validation/ / reproduce/
```

> 无人院正式场馆可直接复用。当前 `campaign_transform()` 仍使用历史变换；将工位迁至正式坐标、核对碰撞和相机投影后再删除旧映射。

> **为什么 NVIDIA 官方强调 Payload 懒加载与物理分引擎层？**  
> 1. **无头 RL / 批量规划加速**：当不需要视觉渲染（如纯物理预检、RL 教师训练）时，Isaac Lab 可直接跳过 `materials.usda` 与 `Textures/` payload，启动时间与显存大幅下降；  
> 2. 后端专属层可以独立维护，Newton/MJWarp 的锁舌 Mimic、接触和驱动需单独迁移验证。

### 7.3 `asset_spec.yaml` 契约示例（算法与 LLM 共同读取的唯一接口）

以 `articulated_objects/door_round_knob_v1/asset_spec.yaml` 为例，展示算法、DR 引擎与 LLM 如何完全摆脱硬编码：

```yaml
schema_version: "door-asset-spec/v1"
asset:
  id: "door_round_knob_v1"
  category: "articulated_door"
  mechanism: "round_knob_latch"          # round_knob_latch | lever_handle | push_bar
  entry_usd: "./interface.usda"          # 一律相对路径
  default_prim: "/Door"
  provenance: "See assets/door/README.md; dynamics are unmeasured initial values"

# 1. 语义接口映射：算法只认逻辑名，绝不硬编码 USD 内部路径
semantics:
  joints:
    hinge: "hinge_joint"
    actuator: "handle_joint"
    latch: "latch_joint"
  frames:
    grasp_target: "door_handle/grasp_target"   # 供 AutoData object_ref & 专家直接定位
    hinge_origin: "door_panel"
    panel_front_normal_local: [0.0, 1.0, 0.0]
  contact_groups:
    grasp_bodies: ["door_handle"]
    panel_bodies: ["door_panel"]
    frame_bodies: ["root"]
  mechanism_constraints:
    handle_limit_attr: "/Door/handle_joint.physics:upperLimit"  # deg
    latch_limit_attr: "/Door/latch_joint.physics:upperLimit"   # m
    gearing_attr: "/Door/latch_joint.physxMimicJoint:rotX:gearing"
    reference_joint_rel: "/Door/latch_joint.physxMimicJoint:rotX:referenceJoint"
  acceptance_semantics:
    unlock_actuator_angle_deg: 43.5
    unlock_latch_retract_m: 0.0154
    open_hinge_angle_deg: 29.0

# 2. 可调参数与 DR 边界：算法 DR 与 LLM 元数据生成器只能在此合法区间内采样
tunables:
  physics:
    hinge_damping:
      usd_attr: "/Door/hinge_joint.drive:angular:physics:damping"
      input_unit: "N*m*s/rad"
      usd_unit: "N*m*s/deg"
      input_to_usd_scale: 0.017453292519943295  # π/180
      calibration: "unmeasured_initial"
    handle_spring_stiffness:
      usd_attr: "/Door/handle_joint.drive:angular:physics:stiffness"
      input_unit: "N*m/rad"
      usd_unit: "N*m/deg"
      input_to_usd_scale: 0.017453292519943295
      calibration: "unmeasured_initial"
  appearance:
    usd_variants:
      PanelLook: ["white_laminate", "warm_wood", "matte_gray", "brushed_metal"]
      KnobFinish: ["satin_steel", "brass", "dark_matte"]
    shader_params:
      panel_albedo_gain:
        target_tag: "panel_front_color"        # 绑定语义 tag，不再写死 White_glossy_laminate
        # 外观变化范围是候选实验条件
        dr_range: [0.85, 1.15]
      panel_roughness_scale:
        target_tag: "panel_front_surface"
        dr_range: [0.75, 1.30]
```

当前资产把手上限 45°、锁舌行程上限 16 mm，Mimic 将两者耦合。机构配置需同时解析把手限位、Mimic 参考轴与传动比、锁舌行程和脱扣事件。每种候选机制先验证锁住时拉门保持关闭，随后按配置拧动、验证实测锁舌退出，最后检查门可打开。固定随机种子覆盖随机化范围端点；无法脱扣的配置在采数前拒绝。每度角阻尼写入值 = 每弧度值 × π/180，例如 0.1 N·m·s/rad 对应约 0.00174533 N·m·s/deg。资产默认值由 USD 读取；调整 DR 范围须记录测量或实验依据。[门 USD](../../assets/door/door.usda) · [资产来源](../../assets/door/README.md)

相对引用、独立加载、物理与碰撞验收分别检查。许可证按原始网格、贴图和场馆来源核对，示例不赋予新许可。

---

## 八、项目代码结构与文件级重构方案

### 8.1 核心设计原则

1. **按架构职责分层，不按“某天某次实验的名字”建目录**（消灭 `b2arx_*`、`wurenyuan_*`、`v2_*` 平铺爆炸）。
2. **资产与算法物理彻底解耦**：资产按第七节独立为 SimReady OpenUSD 资产库，主仓 `src/door_stack/sim/asset_loader.py` 通过 `asset_spec.yaml` 动态加载任意机器人/门/场馆资产，**零硬编码 Prim/Joint/Shader 路径**。
3. **纯数据/控制契约零 Isaac 依赖**：`contracts/` 和 `control/` 纯 Python/NumPy/SciPy，可在仿真容器、训练服务器、真机工控机三端直接 import 共用。
4. **脚本极薄化**：`scripts/` 下只保留按流水线顺序编号的 **8 个薄 CLI 入口**（每文件 < 80 行），所有逻辑沉淀到 `src/door_stack/` 并配单元测试。
5. **仿真、训练、真机三域通过清晰接口解耦**：
   - 仿真/真机 ↔ 策略模型：统一 `PolicyRPC`（`obs_dict -> action_chunk`）；
   - 仿真/真机 → 数据集：统一 `LeRobot` 单一格式导出器；
   - 主仓 ↔ AutoData：统一 `Soft Fork` 插件接口，零 monkey-patch。

### 8.2 重构后的目标目录树与模块职责

```text
arx-door-real2sim/                      # 重构后的清晰主仓（或在 main 上开 feat/arch-v2 分支演进）
├── third_party/
│   └── AutoData/                       # Git submodule -> 指向你的 Soft Fork (wee733/AutoData)
│
├── configs/                            # 【唯一声明式配置真相源】
│   ├── contracts/
│   │   ├── arx_fixed.yaml              # 固定基座位置命令、时间契约及对照实验参数
│   │   └── b2arx_floating.yaml         # 浮动基座控制契约（继承 arx_fixed + 底盘晃动参数）
│   ├── real2sim/
│   │   ├── arx_r5a_sysid.yaml          # 真机 ARX 刚度/阻尼/延迟/夹爪实测与 DR 范围
│   │   ├── door_real_sysid.yaml        # 真门尺寸/扭簧/阻尼/摩擦实测与 DR 范围
│   │   └── cameras_calibrated.yaml     # 真机双相机标定内参/外参 + 仿真外参 DR 范围
│   ├── metadata/
│   │   ├── scenario_schema.yaml        # LLM 生成场景/门/恢复剧本的约束 Schema
│   │   └── scenarios/                  # LLM 批量生成并通过预检的场景配置集合
│   ├── autodata/
│   │   ├── embodiments/                # arx_fixed.yaml, b2arx_floating.yaml
│   │   ├── tasks/                      # 自由空间接近与连续接触；后续按实测决定是否拆段
│   │   └── env_profiles/               # door_curobo_shared.yaml
│   └── policies/
│       ├── dp_canary.yaml              # Diffusion Policy / ACT 金丝雀配置
│       ├── groot_n17_lora.yaml         # GR00T N1.7（冻结 VLM / LoRA / Co-training）配置
│       └── wam_candidate.yaml          # WAM / 其他 VLA 可选配置
│
├── src/door_stack/                     # 【唯一核心 Python 包】（替代混乱的 arx_door/）
│   ├── contracts/                      # Layer 1: 纯契约层（零 Isaac/Torch 强耦合，三端共用）
│   │   ├── asset_spec.py               # OpenUSD SimReady asset_spec.yaml 加载与校验（零硬编码）
│   │   ├── control.py                  # 坐标系、物理步长、目标周期与重规划秒数
│   │   ├── pose_codec.py               # 唯一 SE(3) / rotvec / quat_xyzw 编解码与数值测试
│   │   ├── metadata.py                 # LLM 场景元数据 Schema 校验
│   │   └── policy_rpc.py               # 唯一策略推理 RPC 协议（Server/Client 基类）
│   │
│   ├── control/                        # Layer 2: Sim/Real 同构控制层（仿真评估与真机共用！）
│   │   ├── compliant_ik.py             # 位置接口的 IK、命令限速；经反馈标定再试导纳
│   │   ├── chunk_smoother.py           # Temporal Ensembling / RTC 拼接 + 速度/加速度限幅
│   │   └── gripper_gate.py             # 平滑夹爪斜坡与推理端滞回门控
│   │
│   ├── sim/                            # Layer 3: Isaac Lab 仿真环境层（由 asset_spec 驱动）
│   │   ├── asset_loader.py             # 统一加载 OpenUSD interface.usda + 绑定语义/变体/可调属性
│   │   ├── env_door.py                 # 唯一 Arena 门环境（按 asset_spec 自动适配 fixed/floating 与任意门型）
│   │   ├── camera_rig.py               # 腕部/机身相机挂载 + 内外参随机化 + 多环境复用
│   │   ├── physics_dr.py               # 按 asset_spec.tunables 自动执行门/臂/底盘/材质统一 DR
│   │   └── acceptance.py               # 按 asset_spec.semantics 判定的合理化分层物理验收
│   │
│   ├── teacher/                        # Layer 4: LLM 元数据 + 特权专家 + Sim-DAgger
│   │   ├── llm_metadata.py             # 调用 LLM 生成场景元数据 + IK/碰撞可达性预检
│   │   ├── feedback_expert.py          # 连续接触与经验证的抓偏恢复
│   │   └── sim_dagger.py               # 策略 Rollout -> 失败检测 -> 专家接管 -> 恢复片段入库
│   │
│   ├── autodata_plugin/                # Layer 5: 极薄的 AutoData Fork 插件（<250 行，零 monkey-patch）
│   │   ├── register.py                 # 注册 env_door 与 cuRobo 规划器
│   │   └── hooks.py                    # 挂载 Fork 原生 pre_step / post_step / camera_bank 回调
│   │
│   ├── data/                           # Layer 6: 唯一数据管线层
│   │   ├── exporter.py                 # 按采集契约导出时间戳、观测与专家监督标签
│   │   ├── auditor.py                  # 检查切换时序、跨源泄漏、各阶段误差与视觉对齐
│   │   └── visual_aug.py               # 离线视觉增强（色彩/模糊 + 可选 Cosmos-Transfer 入口）
│   │
│   ├── eval/                           # Layer 7: 统一仿真闭环评估层
│   │   ├── runner.py                   # 唯一闭环评测主循环（调 control/ + policy_rpc）
│   │   └── report.py                   # 分阶段失败归因（approach/grasp/unlock/pull/slip）与视频导出
│   │
│   └── real/                           # Layer 8: 真机部署与 Real2Sim 标定层
│       ├── sysid.py                    # 真机 ARX 延迟/刚度与门力矩快速辨识
│       ├── hand_eye_check.py           # 真机双相机外参标定校验
│       ├── teleop_record.py            # 真机遥操作 + 人工纠偏采集（直出统一 LeRobot）
│       └── deploy.py                   # 真机闭环部署（直接复用 control/ + policy_rpc）
│
├── training/                           # 【策略训练独立区】（按模型分插件，不进仿真容器）
│   ├── common/                         # 统一数据混合器（Sim + DAgger + Real Co-training）& RPC 包装
│   ├── lerobot_dp_act/                 # 金丝雀基线：Diffusion Policy / ACT（LeRobot 原生）
│   ├── groot_n17/                      # GR00T N1.7（冻结 VLM / LoRA / State Dropout）
│   └── optional_vla_wam/               # WAM / π0.5 / LingBot / MolmoAct2 可插拔后端
│
├── scripts/                            # 【8 个薄 CLI 入口，一眼看懂全流程】
│   ├── 01_generate_metadata.py         # LLM 生成并预检场景元数据
│   ├── 02_collect_seeds.py             # 采集初始种子
│   ├── 03_run_autodata.py              # 启动 AutoData Fork 批量增广
│   ├── 04_run_sim_dagger.py            # 执行 Sim-DAgger 在线纠偏飞轮
│   ├── 05_export_and_audit.py          # 统一导出 LeRobot + 跑数据健康审计
│   ├── 06_serve_policy.py              # 启动任意策略 RPC 服务（--backend dp|act|groot|wam）
│   ├── 07_eval_sim.py                  # 运行统一仿真闭环评测（输出归因报告）
│   └── 08_deploy_real.py               # 真机部署入口
│
├── dependencies/                       # 精简依赖锁（autodata.lock.json、assets.lock.json、verify_pins.py、bootstrap.sh）
├── tests/                              # 与 src/door_stack/ 一一对应的单元与契约测试
├── assets/                             # 仅保留轻量测试 fixture 或指向独立开源资产仓的挂载点/submodule
├── docs/                               # 架构总纲、Real2Sim 标定手册、实验报告
└── legacy/                             # 【隔离归档区】老 ROS2 bringup 与历史一次性实验脚本
```

### 8.3 现有文件 → 目标架构的精确处置映射表

| 现有路径 / 模块 | 代码量 | 处置动作 | 迁入目标 / 处置理由 |
|---|---|---|---|
| `arx_door/envs/{door,b2arx,b2arx_stability,acceptance,physics,mdp,assets,recorders,compat}.py` | ~2,100 行 | 分步抽取 | 保留原配置与判据用于对照；经固定基座/浮动基座各自验证后迁移。 |
| `arx_door/autodata/{b2arx_generation,b2arx_planner,shared_generation,planner}.py` | ~940 行 | **上移引擎 + 瘦身插件** | 通用能力（子 Link 跟踪、逐 Link 碰撞同步、共享 cuRobo 池、Warp 兼容、生命周期 Hook）**迁入 `wee733/AutoData` Fork**；业务注册压缩至 `src/door_stack/autodata_plugin/`（< 250 行）。 |
| `arx_door/autodata/{b2arx_pose_codec,source,b2arx_frames}.py` | ~300 行 | **提炼保留** | 统一收口到 `src/door_stack/contracts/pose_codec.py`。 |
| `arx_door/autodata/{wurenyuan,b2arx_shared_scene,b2arx_variations}.py` + 11 个无人院碎片脚本 | ~1,400 行 | **整合重构** | 合并为 `src/door_stack/sim/scenes/venue_3dgs.py` + `physics_dr.py`；删除冗余的一次性裁剪/预览脚本。 |
| `collect_b2arx_expert.py`、`collect_expert.py` | ~942 行 | 新专家由独立包实现 | 原采集脚本提供基线，首个经验证的抓偏案例驱动新专家接口。 |
| 现有门任务和 B2 导出器 | ~1,300 行 | 逐步统一 | 以带时间戳的执行/监督数据契约为依据，用独立回放验证。 |
| `scripts/door/policy/{rollout,evaluate,server,client_bridge,b2arx_eef_rollout,b2arx_eef_worker}.py` | ~1,200 行 | **两套合一** | 统一为 `contracts/policy_rpc.py` + `eval/runner.py` + `control/chunk_smoother.py`（所有模型共用一套 RPC 与评估器）。 |
| `scripts/door/policy/{b2arx_trajectory_head,b2arx_retrieval}.py`、`scripts/door/training/finetune_b2arx_{contact,feedback}.py` | ~450 行 | **移入 `legacy/` 归档** | 属于 11 月诊断性临时绕路补丁（核回归轨迹头、1:1 暴力续训、GR00T 内部 monkey-patch），不再进入主链路。 |
| `scripts/door/training/{launch_b2arx_full,finetune_b2arx_molmo,prepare_b2arx_molmo,b2arx_relative_actions}.py` | ~400 行 | **迁入 `training/`** | 清洗掉 monkey-patch 后归入 `training/groot_n17/` 与 `training/optional_vla_wam/`。 |
| `arx_door/demos/`、`quality.py`、旧专家与规划入口 | ~3,200 行 | 验证后归档 | 先核对活动调用方与数据验收依赖，再迁移。 |
| `arx_r5_isaac_sim_bringup/`、`scripts/ros/`、`scripts/vla/`、`scripts/model/audit_model.py`（1,146 行）、`dependencies/patches/isaac_ros_*.patch` | ~3,000+ 行 | **拆仓或移入 `legacy/ros_bringup/`** | 与当前开门 VLA 项目完全无关的 ROS 2 + Sim 5.1 AprilTag 工程，剥离后主仓代码量直接减半。 |
| `assets/wurenyuan` | 已有规范场景包（~955 MB） | **直接保留 + 补薄 `asset_spec.yaml`** | 已具备完整分层（`Hybrid`/`Core_Physics`/`layers/`/`maps/`/`adapters/`）；**只清理主仓内针对 10 月旧版本的兼容桥接代码与 7 个历史裁剪脚本**。 |
| `assets/{door,arx_r5a,b2arx_robot}` | 门与机器人资产 | **按第七节 OpenUSD 规范重组** | 重点重构尚未整理的 `door/`（拆 `interface.usda` + `payloads/` + `Physics/` + `VariantSet` + `asset_spec.yaml`），同步修复 `b2arx_robot/` 零驱动增益与 `R5a_ee` 悬空引用、为 `arx_r5a/` 补齐独立 OpenUSD 分层。 |

> **瘦身效果预估**：剔除重复实现、历史遗留与 ROS 耦合后，主仓核心可维护代码将从 **25,194 行（160+ 文件）** 收敛到 **~4,500–6,000 行（~35 个职责清晰的高内聚模块）**，维护复杂度下降一个数量级。

---

## 九、分阶段落地路线与硬性验收门控

### 开工前：冻结可以重跑的基线

从现有工作区保存实际代码差异、新增文件清单、版本 pin、配置、源示范索引、回放命令和实验回执；对选定文档和测试逐项纳入版本管理。当前 `.gitignore` 广泛忽略 `/docs/` 和 `/tests/`，仅记录 main 的 SHA 无法恢复本次上下文。G04 专家成功、同条件策略抓握失败可作旧 B2 路径正负对照；固定基座需用自身环境建立基线。预先冻结开发与最终测试的源、站位、复位和采样种子。

### 第一周：固定基座 + 单门，验证控制与专家

| 配对条件 | 唯一主要变化 | 共用条件 |
|---|---|---|
| A 原控制，30 Hz | 参照组 | 同一专家或冻结策略、复位、扰动、门、严格门槛 |
| B 位置限速/平滑，30 Hz | A→B 比较整套目标整形；需要区分两者时再单独消融 | 与 A 相同，记录整形前后目标和 120 Hz 实测 |
| C 采用 B 的控制，15 Hz | B→C 只改采样节拍 | 匹配预测时域、重规划间隔、成功保持秒数；使用同一物理轨迹或按各自频率可执行的等价输入 |

首批只在 `src/door_stack/` 下实现本实验用到的控制、专家和评估接口，通过薄入口调用现有环境。验收包括从复位到靠近、闭爪、解锁及开门的导出动作独立回放、正常任务的严格成功率，以及至少一个可重复的“抓偏→专家重新对准→双指抓稳→解锁→开门”案例。逐条件报告分子/分母、首次失败阶段、峰值臂速、超限时长、碰撞和净空。正常任务和恢复任务单独计数。若降速使超限减少但解锁更差，保留原控制并据事件记录定位；进入采集的是回放与恢复均已通过的配置。

### 第二周：连续工作空间采集 200–500 条，轻量策略闭环

1. 自由空间接近和连续接触专家保持不变，先按少量站位核对可达性、抓点坐标系、相机归属和四项记录字段；检查恢复标签在受扰状态上确实改变。再扩到 200–500 条，报告尝试、拒绝、通过数以及通过样本的空间分布。
2. 窄覆盖对照也用本轮固定基座、同一专家和控制器采集；历史浮动 B2 数据作为外部参照。选定 ACT 或 Diffusion Policy，在相同算力、训练样本量及控制条件下比较窄覆盖与连续覆盖；另报使用全部数据的结果。恢复样本比例作为独立变量。G04/G05 只作历史开发对照；最终测试区在训练和选模型期间封存。
3. 预先约定开发门槛（可沿用 20 个未见站位、严格成功 ≥75%）。用相同成功判据一次性评价封存集；报告每站位的独立重复、种子、成功数/总数及不确定性。初次抓稳、解锁、开门、恢复、超限分项显示。大模型以轻量基线在封存条件下的结果为参照。

### 后续：依据瓶颈投入 Fork、资产、VLA 与真机

先为需用的 Fork 修复建立失败用例和接触段回放。扩到共享场馆和 24 环境时，先验证 cuRobo 能感知共享障碍，并用像素可识别的环境标记独立检查相机复用。更换无人院坐标前重投影工位、机器人和相机，再清理旧变换。多门型逐项过第七节的机构测试。架构迁移、LLM、Sim-DAgger 轮数和大模型预算随这些证据确定。

精标定和真机数据混合在确认硬件接口、实验安全边界和仿真对照后进行。原定仿真 85%、真机 10 个站位中 7 个成功可保留为后期开发目标，需随条件列出实测分母；B2 浮动另做配对验证。若评估 Newton/MJWarp 路线，单列物理后端与门机构迁移结果。
