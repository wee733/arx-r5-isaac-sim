# ARX 开门 SkillGen：迁移、恢复与分批运行

本手册是恢复入口。目标是在固定 Isaac 运行环境中，用已批准示教种子生成真实物理
开门轨迹与同步视频。先恢复原位运行，再逐步扩大位置范围；当前阶段暂不开展 LeRobot
导出或 GR00T 微调。详细数据契约见 [SkillGen 使用说明](door/door_skillgen_usage.md)。

## 先辨认历史结果与当前环境

2026-10-02 初始迁移盘点：仓库 `groot_date_generate` 分支保留一条用户批准种子
`upright02/candidate_006`（1,955 帧）、九条 camera v2 增广记录（18,608 帧），位置角为
0、0.5、1、1.5、2、2.5、3、3.5、5°。它们均来自同一条种子；这不是独立泛化评估。
迁移样本清单在 [door_migration_samples.json](../configs/door_migration_samples.json)。

已有 `n17_wrist_camera_v2_smoke_20260916` 仅含一条、2,058 帧；其 2026-09-16 N1.7
官方 CPU loader 验收记录仍在，但没有模型训练或 checkpoint 证据。旧 `seventh_batch`
缺少相机 v2 证据；早期相机异常和负角度失败记录只在历史文档有说明，未全部随此次
精选样本迁移。不能从留下的九条成功反推原始生成成功率。

本轮恢复后的集合独立保存：**101 条候选 + 20 条独立保留验证**，121 条不同物理轨迹、
198,887 帧、约 110.5 分钟；物理、双视频与实际阶段画面检查完成，来源和轨迹没有
划分泄漏。实际入口为 `generated/door_quality/final_dataset_manifest_20261002.json`；
两划分的完成／恢复回执分别在 `candidate_completion_20261002/` 和
`holdout_campaign20_completed_candidates_20261002/`，均位于 `generated/door_quality/`。
旧结果、失败和版本诊断保留在各自目录，不混入这个集合。human review 仍 pending，
达到的是本项目首次仿真微调实验的工程门槛；尚未导出 LeRobot 或启动 GR00T。

| 用途 | Isaac / Python / PyTorch | 状态依据 |
| --- | --- | --- |
| 旧数据生成环境 | Sim 5.1、Python 3.11、Torch 2.7；Lab `f4aa17f…` | [原机环境快照](migration-environment.json)；历史物理结果 |
| 当前迁移目标 | Sim 6.1、Lab 3.0.0 `9bae4fda…`、Python 3.12、Torch 2.11 | A005 已通过原位物理回放、逐帧相机及双视频验收；旧种子仍有入口限制 |
| 原生 cuMotion worker | Python 3.12；独立官方 native wheel 环境 | [规划运行配置](../configs/cumotion_runtime.json)；与 Sim 进程隔离 |

不能直接把旧 Python 3.11 包或 ROS 的动态库路径注入 Sim 6.1。安装了 Sim / Lab 或
跑过 Cartpole，也不等于开门任务已经恢复。每次新批次都保存实际 Python、Sim、Lab
版本和源代码 revision；旧产物与旧验收记录保持原样。

## 恢复源码和保留的文件

在新机器上克隆用户项目分支，下载 LFS 实体后执行一次迁移检查：

```bash
git clone --branch groot_date_generate https://github.com/wee733/arx-r5-isaac-sim.git
cd arx-r5-isaac-sim
git lfs pull
python3 scripts/door/setup/check_migration.py
```

检查会报出缺失文件、外部软链接及仍未下载的 LFS pointer。已存在但尚未提交的文档、
源码和必要样本只提示随迁移备份，不误判为缺失；`.gitignore` 不会让必要样本免检。
`generated/` 默认忽略，新批次及其日志、失败产物需要单独备份整个目录。

外部机器人描述、MoveIt 和 ROS 依赖按 [dependencies/ros.repos](../dependencies/ros.repos)、
[dependencies/isaac_ros.repos](../dependencies/isaac_ros.repos) 恢复固定版本。规划 URDF
由统一入口发现相邻 `arx-r5-moveit` 或现机的 `B2ARX_Train_12DOF` 描述库，
也可以设置 `ARX_DESCRIPTION_DIR` 并显式传包内的 `--urdf`；显式目录无效立即报错。
IK 与 native worker 必须使用同一个 URDF/XRDF 包，任意另一个 URDF 会在 Kit 启动前拒绝，
避免只有笛卡尔求解器换模型而碰撞规划仍用默认模型。
不要把原机目录名当作依赖；现机另有已安装 Lab 时，不用
`dependencies/skillgen.repos` 覆盖它，该清单用于复现历史版本。

## 建立项目隔离环境

先安装目标版本的官方 Isaac Sim / Lab，再为本项目建立小型 overlay；全局环境和
已安装 Lab 保持独立。以下 `--isaac-lab-root` 换成实际 Lab 目录即可：

```bash
python3 scripts/door/setup/setup_door_runtime.py \
  --isaac-lab-root /path/to/IsaacLab --profile isaac61
python3 scripts/door/setup/setup_cumotion_runtime.py --wheel /path/to/official-cp312-wheel.whl
```

Sim overlay 在 `generated/runtime/isaac61/.venv`，项目本地选择记录为
`generated/runtime/local.json`。cuMotion worker 在 `generated/runtime/cumotion/.venv`，
独立记录 `runtime.json`；已有合适规划环境可以设置 `CUMOTION_PYTHON`，不需要重新安装。
恢复脚本只接受配置固定的版本，未发现匹配 wheel 时明确报错，不偷偷换版本。

使用 `scripts/door/setup/setup_isaac51_runtime.sh` 可从官方包源重建独立旧栈；它按
[旧栈依赖](../dependencies/python/isaac51-door-requirements.txt) 和
[约束](../dependencies/python/isaac51-door-constraints.txt) 安装，并保留默认新版选择。
本机已恢复的独立旧栈：`generated/runtime/isaac51/.venv` 与
`generated/runtime/isaac51-source`，没有依赖当前全局 Sim 6.1 环境。两套初始化已通过，
完整回放状态以 trial 报告为准。旧栈依赖记录在其 `runtime.json`、`requirements.txt`、
`constraints.txt` 和 `install-commands.txt`，202 个包的 `uv pip check` 通过。Lab 2.3.2
完整安装元数据的 Starlette 下界与 Sim 5.1 的 FastAPI 上界冲突，因此本项目保留 Sim
的 Starlette 0.45.3 并通过 `.pth` 注册固定的 Lab 源码，仅验收开门采集所需模块。
可选 RL/teleop 环境不包含在这项验收内。

已有匹配 Sim 环境但 Python 不在 Lab 的 `.venv` 中时，可以显式注册，同时保留当前默认：

```bash
python3 scripts/door/setup/setup_door_runtime.py --profile isaac51 \
  --isaac-lab-root generated/runtime/isaac51-source \
  --source-python generated/runtime/isaac51/.venv/bin/python --keep-default
ISAAC_SIM_PYTHON="$PWD/generated/runtime/isaac51/.venv/bin/python" \
  scripts/run_door_skillgen.sh --output-root generated/door_skillgen/isaac51_run01 \
  --angles 0 --trial-seeds 0 --split diagnostic
```

`setup_door_runtime.py` 核对源 Python 的 Sim、Torch 和 Python minor 后才注册。
每个栈的 `selection.json` 保存选择信息；`--keep-default` 不修改 `local.json`。
两套 SDK 的四元数、控制接口、接触力布局及 PhysX 配置由统一适配层处理。
旧 Core API 在两套 Sim 中仍使用 wxyz，Lab 3 的 xyzw 不可套用到 Core 示教 API。

运行需要 FFmpeg/FFprobe 工具及可见 NVIDIA GPU。Ubuntu 上缺少视频工具时，setup
在项目 `generated/runtime/tools` 中解压安装，不修改系统软件；runtime 自动选择该路径。
在未 `source /opt/ros/...` 的干净终端运行 batch。项目 runtime 根据所选 Python
发现实际 Isaac 根目录、Lab Mimic 源码和 USD 库，兼容旧 `omni.usd.libs` 与当前布局。
批次入口会自动加入项目 Python 包，不要求从特定工作目录运行。

## 明确区分运行版本与物理配置

两套 SDK 的 API 兼容不代表接触物理相同。实际源 Core 示教使用 CPU PhysX、
MBP 和 CCD；Lab 默认在 CUDA 上使用 GPU PhysX、GPU broadphase 并关闭 CCD。
Lab 的 bounce 与 friction correlation 参数也覆盖了源的默认值。相同的 USD 与
关节目标因此仍可能得到不同解锁结果，不能把门最后打开当成已完成旋钮解锁。

batch 和 generator 新增 `--physics-profile lab_default|source_cpu`：

| 配置 | 物理设备与设置 | 使用范围 |
| --- | --- | --- |
| `lab_default`（默认） | 保留既有 Lab 设置 | 当前 101+20 数据采用此配置；成功仍逐条验收 |
| `source_cpu` | CPU、MBP、CCD、TGS、120 Hz，匹配已审核 Core/Sim5.1 源配置 | 独立的源兼容回放；RTX 渲染和 cuMotion 仍可用 GPU |

`source_cpu` 在 Kit 启动前选择物理设备。源明确写入的设置优先；未写入的值固定为
已审核的 Core/Sim5.1 默认值，不能借用回放 SDK 的默认值冒充源设置。其基准包括
friction correlation 0.025 m、offset 0.04 m、bounce 0 m/s 和 external forces every
iteration=false；不改变接触材质、碰撞几何、驱动、夹爪力或验收门槛。
它保留源重力，并在 reset 后检查实际设备、live PhysxSceneAPI、上述参数、120 Hz
和原物理材质绑定，任何不匹配都会拒绝。Lab 新建的 scene-default 材质仍保留并记录。
实际审计存入 `result.json` 的 `generation_config.actual_physics_runtime`。

恢复身份包含物理配置；旧批次缺少此字段时解释为 `lab_default`。切换 profile 必须
使用新的输出根，不能继续旧批次或覆盖其失败结果。此配置不承诺跨 SDK 数值一致，
也不是自动推断任意录制版本的通用转换器。代码已在两 ABI 各通过 51 项针对性测试；
同源边界物理验收单独记录在 `generated/door_quality/source_cpu_same_source_diagnostics_20261002/`。

同一真实 D51 源、+30°／0.65 m、继承蓝色外观的 `source_cpu` 回放已在两版本完成
严格物理和完整双视频验收：5.1 为 2102 帧、最终门角 34.0416°；6.1 为 2098 帧、
33.9594°。两版现场参数审计均匹配，62 个原物理材质绑定保留。6.1 的旋钮角度
余量仅 0.0357°，这是该样本通过，尚未证明扰动下的稳健性。此前 5.1 `lab_default`
解锁不足的失败保留，不能将不同物理配置的验收互相代用；这些版本诊断不计入主 121 条。

## 分阶段生成与恢复

先用一条原位 trial 恢复完整“规划 → 物理 → 相机同步 → 文件”链路，使用全新输出根。
下面的 shell 变量只用于方便复制命令：

```bash
door_python="$PWD/generated/runtime/isaac61/.venv/bin/python"
"$door_python" scripts/door/skillgen/run_door_skillgen_batch.py \
  --output-root generated/door_skillgen/isaac61_original_run01 \
  --source-scene generated/door_teaching/refactor61_A05_20261002/scene.usd \
  --input-file generated/door_skillgen/seed/candidate_A005.hdf5 \
  --seed-dir generated/door_teaching/refactor61_A05_20261002/candidate_A005 \
  --allow-agent-reviewed-seeds --angles 0 --trial-seeds 0 --split diagnostic
```

该命令显式使用新版 A005。不传来源时仍默认旧 `candidate_006`；该默认用于旧栈
复现，已知不能直接在 6.1 换抓成功。原位结果稳定后再做小范围候选批次。
使用 A005 时，下面的分批命令也要附上同样的 source-scene/input-file/seed-dir/opt-in
四项；这里保留默认旧种子的历史批次形式。一次仅启动一个 Sim 进程，`--max-trials` 限制
本次执行数量；第二条命令继续同一个计划：

```bash
"$door_python" scripts/door/skillgen/run_door_skillgen_batch.py \
  --output-root generated/door_skillgen/isaac61_position_run01 \
  --angles 0 0.5 1 1.5 2 2.5 3 3.5 5 --trial-seeds 0 1 \
  --split candidate --max-trials 3
"$door_python" scripts/door/skillgen/run_door_skillgen_batch.py \
  --output-root generated/door_skillgen/isaac61_position_run01 \
  --angles 0 0.5 1 1.5 2 2.5 3 3.5 5 --trial-seeds 0 1 \
  --split candidate --max-trials 3 --resume
```

`--resume` 要求原始输入种子、角度、RNG seed、场景、规划参数和 split 一致。
还会核对 Sim/Lab profile、Lab 源码 revision、Python minor、Torch 和 NumPy；不能将
旧 Sim 5.1 的同一批次接到 Sim 6.1。报告保留批次最初的 runtime，新增 trial 各自记录
本次实际环境，不覆盖前次运行证据。
已记录的成功或失败都跳过；未记录但已经存在的 trial 目录按中断失败保留，不覆盖或
偷偷重跑。修改计划、重试失败或扩大范围，使用新的输出根。

多条不同示教可以重复传成对的 `--input-file` 与 `--seed-dir`；HDF5 文件名 stem 必须
不同。每个 HDF5 对应自己的已批准示教目录，不能复制同一个示教文件来冒充新种子：

```bash
"$door_python" scripts/door/skillgen/run_door_skillgen_batch.py \
  --output-root generated/door_skillgen/multiple_seeds_run01 \
  --input-file /data/seed_a.hdf5 --seed-dir /data/approved_a \
  --input-file /data/seed_b.hdf5 --seed-dir /data/approved_b \
  --angles 0 3 --trial-seeds 0 7 --split candidate --max-trials 2
```

RNG seed 通过 `--trial-seed` 真正传入生成器，并记录在 trial 身份中。同一输入 seed
换 RNG 不保证产生不同轨迹，仍需实物结果判断多样性。`--split candidate/holdout/diagnostic`
只标识当前采集用途，不会生成训练集；同源近重复片段不能因换 split 变成独立评估样本。
位置或种子 holdout 需另设全新批次，并按 source/位置保持隔离。

`--radius-m` 是可选的真实 placement 维度。默认沿用每个源的 radius；显式正值
只改 trial 配置副本，例如 `--radius-m .63`，并随真实 robot/BaseSupport 位置重新
导出 cuboids。源专家 metadata 和 HDF5 仍保留原半径与审核身份，门与相机挂载、
碰撞几何尺寸不改。scene.json 保存实际配置，batch 配置保存显式半径；resume
拒绝更改或撤销半径。CPU IK 证明可达不等于新半径已通过物理回放。

### 场景资产迁移与渲染调度

场景准备和专家 runner 都在源 USD 的副本上处理本地资源；原 USD、示教 JSON
及历史录像不改。仅当缺失路径明确包含 `arx_r5_isaac_sim_bringup/assets/`，且当前
项目内同一完整后缀文件确实存在，才执行迁移。现有有效路径保留，远程 URI 与 SDK
MDL 仍由原解析器处理；未知缺失本地文件明确失败，不按文件名模糊搜索。
新 `scene.json/asset_resolution` 保存实际 source、destination、重定位前后路径和
检查数量。专家 flatten 还检查已组合的引用层，避免模型资源丢失后静默继续。

默认 `--render-schedule pre_action` 在 gym 环境初始化后关闭周期性冗余渲染，
只保留动作前同步相机的显式渲染；`--render-schedule legacy` 保留历史调度。
2026-10-02 两版本完整 A005 A/B 均成功并通过质量验收：6.1 的 1893 帧动作、状态、
门角、接触、时间戳与相机位姿逐值一致；5.1 的 1902 帧物理字段逐值一致，相机矩阵
最大差异 2.87e-7，公开时钟仍为 physics 1/120 s、render 1/30 s。
证据分别见 `generated/door_quality/isaac61_render_schedule_comparison_20261002.json`
和 `generated/door_quality/isaac51_render_schedule_comparison_20261002.json`。
当前共享 GPU 工作负载下，新调度约 283 / 279 秒，原调度约 305 / 306 秒，改善约 8%；
这不是独占 GPU 性能基准。后续真实外观变体仍逐条执行物理与新渲染。

### 物理渲染的外观变体

`--visual-seeds` 与轨迹 RNG seed 独立。默认仅 `0`，不做任何外观编辑；非零值可复现地
改变门板颜色、既有环境光强度和色温、Ground 背景颜色，并在已有墙面时改变墙面颜色。
例如，在完整原位运行稳定后，每个位置分别执行原外观与两个新外观：

```bash
"$door_python" scripts/door/skillgen/run_door_skillgen_batch.py \
  --output-root generated/door_skillgen/appearance_run01 \
  --angles 0 3 --trial-seeds 0 --visual-seeds 0 1 2 \
  --split candidate --max-trials 2
```

原外观沿用原有目录；非零变体进入 `visual_seed_1/`、`visual_seed_2/` 等独立目录。
多示教或多个轨迹 RNG 时，这些目录位于各自 source/RNG 目录下。每条都重新生成 USD、
调用规划器、执行真实物理和渲染新视频，不能复制旧视频或以颜色处理替代物理验收。
`scene.json/appearance` 记录选定颜色、光强、色温及实际修改目标，batch 报告保留该
元信息并按 visual seed 汇总；resume 也会核对外观变体计划。

外观处理仅编辑已有视觉 shader、视觉材质绑定和灯光。门把手及机器人的材质、相机、
关节、质量、摩擦、尺寸和碰撞几何不参与随机化；亮度在源灯光的 80%～120%，色温
在 4,300～7,300 K，采用中等亮度的蓝、绿、砂、红、灰、象牙色门板。
当前迁移场景没有墙，`wall_targets` 为空；不会为了墙色随机化新增挡板或几何。
这一准备路径已覆盖离线重现与不改变物理/相机的回归验证，实际 GPU 渲染和新变体的
开门成功仍需读新 trial 结果和回放验收。外观近重复样本须跟随同源划分，避免评估泄漏。

## 读结果与安排下一批

`batch_results.json` 原子更新，包含完整计划、已尝试数、待执行数、成功/失败数，
并按角度、来源 seed 和 RNG seed 汇总。每条 trial 保存环境 provenance、过程返回码、
失败阶段和原因。每个目录保留 `prepare.log`、`generation.log`，以及实际生成的场景、
规划诊断、HDF5、腕部和 overview 视频；设置或进程失败也保留目录及日志。

Sim 返回非零即记为失败，即使退出前写了 `success: true`；返回零仍要看物理结果和
文件验收。通过记录要求 camera v2、Fabric 开启、相机逐帧覆盖及误差在阈值内。
数值验收之后集中抽看接触、换抓、拉门阶段画面。负角度历史失败在侧抓入口 IK，
先增加不同抓姿种子或调整可达姿态，再扩大到 ±15°、±30°，不要降低成功门槛来凑数。

当前运行证据和验收范围由实际 `result.json` / `batch_results.json` 记录；这些记录
不会替代用户回放审核、GR00T 训练或实机验收。本轮恢复后先继续 SkillGen 增广，
LeRobot 导出与 GR00T 微调留到数据采集阶段稳定后再处理。

## 2026-10-02 旧示教跨版本复现

旧源 `candidate_006` 已在隔离的 Sim 5.1 / Lab 2.3.2 环境完整物理复现：
`generated/door_skillgen/isaac51_full_baseline_20261002/angle_p000_0/result.json`
记录成功、2058 帧、最终门角 32.373°。接入实测双指位置的 native 规划后，
`generated/door_skillgen/isaac51_measured_gripper_baseline_20261002/angle_p000_0`
也完整通过，2099 帧、32.366°；两路视频真实解码与全程物理复查通过。换抓使用原入口、裁剪 0 点；严格 IK 可解时
不会因关节余量低于 fallback 的 0.02 rad 而改旧轨迹。视频仍需结合用户回放验收。

同一源在当前 Sim 6.1 原位流程已知不能直接复用：门释放后的物理状态不同，原侧抓
入口先严格 IK 失败；仅在全开、源 phase/实测力证明无接触的 approach 前缀内选择
第 33 个 waypoint 后，IK 通过但 native cuMotion 拒绝目标场景碰撞。
`isaac61_replay_fixed_20261002/angle_p000_0` 的失败、视频、HDF5 和规划响应均保留。
这不是开门成功，也不是可通过放宽 IK 或删除障碍解决的验收结果。

`generated/door_quality/isaac61_original_entrance_collision_diagnosis_20261002.json`
集中检查了全部 58 个严格 IK 余量 ≥0.02 rad 的源非接触候选：无自碰、均在原限位内，
但闭爪与实测全开模型下都为 0/58 场景碰撞通过。临时 standoff 或切向偏移即使自身
可达，也不能把已碰撞的源终点宣称为全程 native collision-free；CPU 短线候选仅作
诊断证据，不进入生成路径。当前优先用不同抓姿 yaw 的新专家源恢复 6.1 完整链路，
再决定旧源是否值得进一步适配。运行审计区分入口 IK 选择与 cuMotion 连接结果，保留
native status、reason 和目标碰撞明细；规划连接成功前不应用轨迹裁剪。

## 2026-10-02 新版专家与回放状态

Sim 6.1 的新专家 A004 使用高 1.01 m、yaw 160°、pregrasp 0.20 m、retreat 0.08 m、
edge X 0.74 m，沿用 60 N / 3000 / mimic 0。实物位于
`generated/door_teaching/refactor61_A04_20261002/candidate_A004`：1673 帧，最终约
30.5946°，agent review 的数值、视频解码与画面证据通过，human review 仍 pending。
它不是用户批准种子，转换与生成需显式 `--allow-agent-reviewed-seeds`。

`generated/door_skillgen/isaac61_candidate_A004_baseline_20261002/angle_p000_0/result.json`
保留了独立真实回放：1803 帧，换抓入口无需裁剪且 native 规划成功，最终门角
28.6546°，因未达到 29° 门槛记为 `physical_acceptance/door_angle_below_threshold`。
入口恢复不等于整个开门增广已经通过，原失败视频和 HDF5 保留。

A005 在同一行为族与同一抓姿下把专家目标提高到 33°，实物在
`generated/door_teaching/refactor61_A05_20261002/candidate_A005`：1763 帧，最终约
33.64°，agent review 通过、human review pending。该采集为重锚后的角度损失预留
余量。它的两套原位独立回放均已成功：

| 运行 | 帧数 | 最终门角（result） | 实物与验收报告 |
| --- | --- | --- | --- |
| Sim 6.1 / Lab 3.0 | 1893 | 31.7145° | `generated/door_skillgen/isaac61_candidate_A005_baseline_20261002/angle_p000_0`；`generated/door_quality/isaac61_candidate_A005_baseline_20261002.json` |
| Sim 5.1 / Lab 2.3 | 1902 | 35.3075° | `generated/door_skillgen/isaac51_candidate_A005_baseline_20261002/angle_p000_0`；`generated/door_quality/isaac51_candidate_A005_baseline_20261002.json` |

两套 camera v2 逐帧覆盖、双 MP4 全帧解码及数值质量均通过，非手指接触为 0 N；
最小相机间距约 14.5 mm。质量报告保存的是末个 pre-action 帧，result 是最后一次
物理 step 后状态，因此末角的小差异属于采样边界。两个 SDK 的帧数和最终门角明显
不同，不能据此声称逐值等价。当前证据仍为单源、原位、原外观，不证明 ±30°泛化。

后续材质排查发现这些 A005 及 K001 旧场景的六张门板纹理指向已不存在的迁移前
目录，因此门板呈黑色。以上成功和质量结果说明数值与视频解码门槛通过，不能作为
最终视觉训练批准。`generated/door_quality/door_surface_output_inspection_20261002.json`
保存实际绑定与缺失路径证据；新复制路径已通过真实 A005 的六张纹理解析及
模型／physics／相机不变检查；修复后新版四种真实外观、+30°门边换抓和
−30°持续握旋钮都已完成完整回放与画面审核，旧版砂色旋钮回放也已通过。
旧黑门板视频仍只作为诊断和历史证据。

单条专家通过 `scripts/door/demos/run_door_expert.py` 采集到全新目录。默认
`--behavior-family edge_regrasp` 保持旋钮开缝后换抓门边的动作；旧 A004/A005 缺少
family 字段时按该族解释。显式 `knob_hold_open` 是持续夹旋钮的新行为族，gap 后
不松手、不退离、不换抓；其 phase 与物理验收独立，不能把旋钮接触冒名为门边抓持。
新 runner 的默认门边参数使用 A005 已实测配置：高度 1.01 m、yaw 160°、X .740 m、
pregrasp .20 m、retreat .08 m、目标 33°；夹爪为 60 N / 3000 N/m / rigid mimic。
例如，用初始关闭的 A005 场景录制新的候选：

```bash
python3 scripts/door/demos/run_door_expert.py \
  --simulation-python generated/runtime/isaac61/.venv/bin/python \
  --scene generated/door_teaching/refactor61_A05_20261002/scene.usd \
  --output-root /data/door_expert_NEW --name candidate_NEW
```

例如在已准备好的负角度场景上录制候选，具体可达性与成功仍须实际采集验收：

```bash
python3 scripts/door/demos/run_door_expert.py \
  --simulation-python generated/runtime/isaac61/.venv/bin/python \
  --scene /data/door_minus20/scene.usd \
  --output-root generated/door_teaching/knob_minus20_run01 --name candidate_K001 \
  --behavior-family knob_hold_open --final-angle 33
```

专家 runner 校验独立 teacher 会话，结束后先关闭自有进程组再编码 wrist、overview
与 review 视频。非零 collector、teacher 提前退出、缺失轨迹或视频均不能记为成功；
中断、日志与部分 episode 保留。`review.mp4` 仅供查看，不会自动赋予人工批准。

### 有限队列和增量审核

先依据 CPU 筛选和实际 pilot 回执建立有限队列；缺失或尚未审核的 pilot 不自动视为成功。
本轮使用 `generated/door_quality/placement_allocation_100_20_20261002.json` 与
`candidate_pilot_resolutions_20261002.json`，对应两种行为、100 个不同角度／半径组合，
每个组合只安排一种外观，不用同一轨迹的四种颜色凑 100 条。

```bash
generated/runtime/isaac61/.venv/bin/python scripts/door/skillgen/build_door_augmentation_queue.py \
  --allocation generated/door_quality/placement_allocation_100_20_20261002.json \
  --pilot-resolutions generated/door_quality/candidate_pilot_resolutions_20261002.json \
  --queue-id MY_FRESH_QUEUE --output /data/MY_QUEUE.json
generated/runtime/isaac61/.venv/bin/python scripts/door/skillgen/run_door_augmentation_campaign.py \
  --queue /data/MY_QUEUE.json --output-root /data/MY_CAMPAIGN
```

每批只启动一个 Sim，完成后对新行执行真实视频和物理审核；已审核行只有在父进程结果、
来源、配置和文件状态保持一致时才复用。`--resume` 继续原 campaign 输出根和原队列；
生成失败或已存在但没有报告的目录完整保留，重试使用新根。同类失败连续五次会停止，
需先诊断再选择新组合。`progress.json` 保存实际合格计数和当前日志，
`campaign_quality.json` 保存来源、唯一轨迹、行为、外观和角度覆盖。

要在当前批次退出后让渡 GPU，在 campaign 根创建 `pause_after_batch` 文件；
恢复时仍使用原参数和 `--resume`。另一个训练进程不属于此 campaign，不参与清理。
阶段画面另行实际目视复核，人类批准状态保持 pending。

预分配的 20 条 holdout 使用独立串行入口，复用相同物理与视频审核：

```bash
generated/runtime/isaac61/.venv/bin/python scripts/door/skillgen/run_door_holdout_campaign.py \
  --queue generated/door_quality/fresh_holdout20_queue_20261002.json \
  --output-root /data/MY_HOLDOUT_CAMPAIGN \
  --candidate-campaign /data/MY_READY_CANDIDATE_CAMPAIGN --prepare-only
# 候选至少 100 条不同轨迹完成、候选进程退出后，用相同参数继续：
generated/runtime/isaac61/.venv/bin/python scripts/door/skillgen/run_door_holdout_campaign.py \
  --queue generated/door_quality/fresh_holdout20_queue_20261002.json \
  --output-root /data/MY_HOLDOUT_CAMPAIGN \
  --candidate-campaign /data/MY_READY_CANDIDATE_CAMPAIGN --resume
```

`--prepare-only` 核对来源、队列与已有证据，不启动仿真。实际运行要求候选报告已完成、
至少 100 条当前版本的唯一合格轨迹、没有 active 批次且候选进程已退出。每次仍保留完整
五角度计划，临时限制一条新 trial，结束后立即验收并缓存；未报告的既有目录也占一次
配额。`heldout_quality.json` 单列保留集，`combined_quality.json` 用已验候选缓存检查
跨集合的来源和数值轨迹重复。四条录制只按两条数值来源、两个独立性组统计。
候选原计划出现失败时，先用新队列补足；原失败与原输出完整保留。候选 campaign 引用
属于 holdout 的固定配置，补足后更换引用应新建 holdout 输出根。

本轮已实际验证恢复：holdout 第十条之前，批次父进程发生一次 SIGSEGV，
没有创建物理 trial 目录或写新结果。崩溃 argv、返回码与状态另存为
`startup_crash_001_004{,_process}.json`，确认自有子进程已退出后，原参数 `--resume`
完成剩余 11 条；前九条没有重跑、重解码或重算来源 hash。20 条全通过，恢复后的
driver 正常退出、自有 Sim／native worker 已清理。若既有目录没有报告，则沿用
保留并失败的规则，不用这种启动前恢复替代真实失败记录。

新的连续解锁指令仅在采集新专家时显式启用 `--unlock-command-continuity`，默认关闭；
入口和证据见 [解锁反馈说明](door/door-unlock-feedback.md)。已有源、候选和保留集不重写。
