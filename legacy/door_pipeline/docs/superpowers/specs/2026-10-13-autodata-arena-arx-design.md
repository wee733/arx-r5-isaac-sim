# ARX 开门迁移至 AutoData + Arena 设计

日期：2026-10-13（Asia/Shanghai）。状态：用户评审要求已核实并纳入；用户授权修正后实施。尚无 AutoData／Arena 的新任务运行证据。

## 目标与范围

用户要求把当前创新分支的数据生成主框架完整迁移至 NVIDIA AutoData，并实际使用 Isaac Lab-Arena 组织任务和多环境仿真。当前分支为 `codex/autodata`，工作区已有用户未提交改动，迁移不得覆盖其索引或文件。

交付目标是一个真正由 Arena 构建、AutoData 驱动的 ARX 开门任务，以及四套独立的 ARX＋门工作单元同时步进、分别复位和记录数据的网格视图。16 个环境是后续扩规模目标，以资源测量和同一物理质量门槛决定是否可用；不预先宣称支持。

多个工作单元是多个独立单臂环境，适用原生 SkillGen。单个环境内的多臂协作不属于此次迁移。此次也不包含 GR00T 训练、OSC/RMPflow 控制器替换或真机执行。

## 已确认的起点

- 当前项目直接继承 Isaac Lab Mimic 的环境和生成器；没有接入 AutoData 或 Arena。场景使用固定 `/R5a`、`/World/Door` 和全局相机路径，配置强制 `num_envs=1`。
- 原有状态／动作是六个手臂关节弧度＋joint7 夹爪米制位置；joint8 是被动 mimic。末端是 `link6`，旋钮参考点包含原有 67 mm 偏移。
- 已有种子、USD 资产、带种子的 FK/IK、动态碰撞几何、cuMotion 接口与严格物理／视频 QC 可以复用。
- 首轮选用 `generated/door_teaching/fresh_experts_20261013_005036/seeds/candidate_N13_K001.hdf5` 的 `knob_hold_open`；后续再迁移 A005 `edge_regrasp`。原种子文件和既有数据集保留。
- 今日单旋钮训练／留出数据已经通过官方 N1.7 loader；这不构成 Arena、AutoData 或多环境的运行证据，人工审核状态仍须随数据保留。

## 方案选择

1. **采用：Arena 外部领域组件＋官方 AutoData 生成核心。** Scene、Embodiment、Task 由 Arena 构建；AutoData 持有选源、片段变换、调度、生成与 HDF5 工具。项目只实现 ARX／铰链门所需的适配与 QC。
2. 只把 AutoData 接到旧 Mimic 环境：接通较快，但仍绕开用户希望体验的 Arena，且固定场景路径阻止真实多环境复制，因此不采用。
3. 修改 AutoData／Arena 核心或复制一套生成循环：增加维护分叉，不采用。

“完整迁移”的验收要求：新主入口必须实例化官方 `autodata_core.DataGenerator` 和 `SkillGen`，通过官方环境接口批量步进；不得调用旧 `generate_door_skillgen.py`，不得使用 `isaaclab_mimic.datagen.*` 作为新生成核心。Arena 自身的依赖及内部环境实现不受这一领域代码规则限制。

## 固定运行栈

本轮临时参考源码位于 `/tmp/arx-autodata-design-20261013`，只用于阅读，不是安装后的运行项目。

| 项目 | 核实的提交 |
|---|---|
| AutoData | `e4174016eaab21d6aac38aaae8acd3d8173ded72` |
| 它的 Arena gitlink | `c7edf3a9d5d8276565208f72422f8f8a0806d6cf` |
| Arena 的 Lab gitlink | `91a0906f93802eb859192dcb0bca879f891e92d6` |

以实际 gitlink 和锁文件为依据；官网／README 中此前的 Arena `481f5a`、Lab `28a386` 不是本次源码的锁定组合。现有本地 Lab `9bae4fd` 和 `generated/runtime/isaac61` 不原地升级。

运行方式采用独立官方 AutoData cuRobo Docker 环境：Sim 6.1、Python 3.12、Arena 锁定依赖。复用下载缓存及只读原始资产，不复用 ROS、NuRec 或旧 Python 环境。新依赖与运行产物归入 `generated/runtime/autodata/`、`generated/door_autodata/`；不进入既有数据批次。

本机为 RTX 5090 D v2，24,455 MiB 显存，约 32 GB 物理 RAM。评审修订时显存已用约 11.8 GB、RAM 可用约 9.4 GB、swap 8 GB 已满，且尚无 AutoData／Sim 6.1 Docker 镜像。资源快照仅代表测量时刻；运行前重新核对，内存紧张时不强行启动仿真、不停止其他用户任务。保持 `replicate_physics=False`，资产和传感器内存随副本增长；先测单环境，再测四环境。

上游 `AGENTS.md` 和 `autodata-generate-datasets/SKILL.md` 要求用户手动启动容器，并禁止改动 submodule 或现有 `autodata` conda 环境。项目提供外部启动 wrapper，使用官方 Dockerfile 构建镜像；不修改上游脚本或 submodule。AutoData 固定源码挂到 `/workspaces/autodata`，项目只读挂到 `/workspaces/arx`，输出目录单独读写挂载；显式挂载 URDF 所在资产根为 `/assets/arx_model`，并在配置中使用容器路径，不能依赖 symlink 指向未挂载的宿主路径。wrapper 生成确切启动命令，依照上游手动启动要求处理运行阶段。

## 架构与职责

```mermaid
flowchart LR
    A[Arena Scene: 门与工作台] --> B[ArenaEnvBuilder]
    C[ARX Embodiment: 关节与传感器] --> B
    D[Door Task: 阶段与实时成功条件] --> B
    B --> E[独立 env_0 至 env_3]
    F[任务 YAML 与种子 HDF5] --> G[官方 AutoData DataGenerator + SkillGen]
    E --> H[ARX adapter + DoorDatastream]
    H --> G
    I[显式 ARX planner backend] --> G
    G --> J[官方批量动作队列与 env.step]
    J --> E
    E --> K[逐环境 RGB／状态／动作／物理 QC]
```

拟新增代码集中于 `arx_door/autodata/`，其中 `arena/` 放 Arena 领域组件；配置放 `configs/autodata/`，入口放 `scripts/door/autodata/`。迁移完成后 README 的推荐入口指向新链路；旧入口只作为明确标注的历史对照，不删除原始产物。

| 单元 | 职责与接口 |
|---|---|
| `arena/embodiment.py` | ARX 机器人、六关节位置 action、米制夹爪、观测、相机和接触传感器；通过 Arena Embodiment 的配置接口组合，不返回旧 `DoorSkillGenEnv` 类。 |
| `arena/scene.py` | 组合机器人、门、工作台、背景与灯光；使用环境命名空间和 grid origins，向 builder 提供可复制资产。 |
| `arena/task.py` | Arena Task／TaskProgress 配置、复位、领域原子成功与诊断；TaskProgress 仅供阶段显示，不作为 AutoData 的成功计数来源。 |
| `embodiment_adapter.py` | 注册 ARX 单臂 adapter；实现 EEF pose 读取、目标 pose→7D action、action→目标 pose、夹爪 passthrough；复用原有有种子 FK/IK。 |
| `datastream.py` | 覆写 `get_object_poses()` 读取门 articulation 内的 knob／panel，转换环境局部坐标；默认实现只遍历 rigid objects。提供每环境机器人状态、碰撞作用域和实际两指状态。 |
| `planner.py` | 通过官方可插拔规划器接口提供 `update_world_and_plan_motion()`、`get_planned_poses()`；ARX 模型和碰撞世界必须显式构造，未知任务不得回退 Franka。 |
| `recorders.py`／`quality.py` | 合并 Arena 组合出的 recorder terms 与领域项，再通过 `setup_env_config(recorder_cfg=...)` 注入；调用／适配现有物理 QC，输出逐 episode 结果及来源记录。 |
| `configs/autodata/` | `knob_hold_open`、`edge_regrasp` 任务描述，ARX embodiment 描述与环境 variations；手动起止信号的已有种子由官方 pool 读取，不依赖 `--auto` 补出 SkillGen 起点。 |

生成器、种子池、动作队列与批量 stepping 采用官方实现。新入口显式构造和注册领域组件、指定新 Arena 环境 ID、加载种子及调用官方驱动。官方 `scripts/generate_dataset.py` 内的 `setup_async_generation`、`run_data_generator`、`build_datastream` 是 CLI 胶水，且 `_build_motion_planners` 写死 cuRobo；项目可重写这一入口胶水以接入自定义组件，`env_loop` 与 `DataGenerator` 必须直接 import 官方实现。不让旧 HDF5 metadata 选择回旧任务。

Arena 使用 `ArenaEnvBuilderCfg(mimic=False, solve_relations=False)` 和 `build_registered()`，得到的环境 ID、配置及 `env_kwargs` 接到 `setup_env_config()` 与 `gym.make()`；运行类为普通 `IsaacLabArenaManagerBasedRLEnv`。不继承 Arena Mimic 环境、不建立 `MimicEnvCfg.subtask_configs`；AutoData task YAML 是唯一子任务定义。ARX 的转换与状态读取只走 EmbodimentAdapter／Datastream。机器人 scene key 固定为 `robot`。

种子导入验证 `obs/datagen_info` 的 EEF／object／target poses、子任务起止信号及 action passthrough；如需字段或坐标转换，只生成带来源记录的新副本，不修改原始 HDF5。

### 规划器与动作边界

首轮通过官方 `MotionPlannerBase` 实现新 ARX planner adapter，复用已验的原生 cuMotion worker、请求编码和领域几何；不直接导入继承旧 Mimic planner 接口的 `DoorCuMotionPlanner`。新 adapter 从 Datastream 读取状态，保留独立进程边界、关节顺序和两指实际位置；在 AutoData 容器中明确验证其 CUDA 13 运行库和执行路径，依赖不满足时显式失败。若这一部署边界不可满足，改用官方 cuRobo 后端及显式 ARX robot profile，并把规划器更换记为独立对照，不能静默切换。

官方 cuRobo profile 的模型来源为既有 ARX URDF／XRDF；必须明确 base_link、link6、TCP、关节限位、碰撞球、自碰撞忽略关系、实际 joint7／joint8 状态和环境局部碰撞世界。不得套用 Franka 的 7D delta-pose adapter 或二值夹爪数值。

planner 明确接收 `expected_attached_object`、`env_id`、`step_size`、`enable_retiming`。CPU 物理下 Datastream 张量在 CPU，CUDA planner 的输入显式转设备，输出关节／EEF 序列显式转回环境设备，不隐式混用。

官方 SkillGen 的转换仅取得 `get_planned_poses()`，且 `MultiWaypoint.execute()` 不传递 `Waypoint.joint_seed`。因此项目的薄 SkillGen 扩展覆盖 `_convert_planned_trajectory_to_waypoints()`，通过保留的 passthrough metadata 同时发送每步已规划关节值。ARX adapter 在规划段直接执行对应六关节绝对目标，校验 FK 与 waypoint pose 在 0.5 mm／0.005 rad 内、关节限位和时间顺序，不再次 IK。metadata 不进入 7D action／HDF5 动作通道。操纵片段仍用有种子 IK。首版所有 `action_noise`、`motion_noise_scale` 为 0；以后动作噪声只能作为显式命名的实验，采用六关节弧度噪声，夹爪不加噪声，规划段始终拒绝非零噪声。

门板、旋钮和门闩始终是独立铰链／滑动机构，不把它们刚性附着到夹爪。执行通过原有接触力推动机构，不能用门关节目标、物体位姿写入或辅助关节制造成功。

`knob_hold_open` 首轮使用上述薄 SkillGen 扩展；`edge_regrasp` 再通过官方 `plan_subtask_trajectory()` 扩展点迁移一次性门板重新锚定、可达入口检查与碰撞纠正。复用官方片段处理和调度，不复制生成循环。状态按环境、EEF 和子任务隔离。

## 多环境资产与控制契约

- 将原始场景中的机器人、门和工作台导出为可重定位资产副本，放到 `/World/envs/env_i/` 下。修正 articulation root、关节 body 关系、mimic 关系和材质引用；原始 USD 不修改。保留质量／惯量／摩擦、驱动限值和 joint8 被动零增益。
- Scene 使用当前 Lab 的克隆配置及 `env_origins`。环境之间启用碰撞隔离，环境内部的门、夹爪、工作台碰撞仍然有效；共用地面作为全局碰撞对象明确声明。
- adapter、Datastream 和规划器统一使用环境局部 pose；机器人根姿态与关节命令转换不得重复加减 env origin。目标／实际状态都记录环境编号。
- 每环境 reset 仅改变自己的机器人、门状态、阶段缓存和录制缓冲。AutoData 数据生成模式不启用 Arena 的 episode limit 自动 replacement；复位由官方 AutoData 环境接口协调，避免两个生命周期同时接管 reset／step。
- 官方 `setup_env_config()` 提取 success 后会清空环境 terminations。生成期间通过领域指标逐步记录失握、碰撞和超时，最终由领域 QC 拒绝该 attempt；不能依赖 Arena 的 failure／timeout termination 自动结束生成。需要安全中止时必须走官方环境接口协调当前 attempt 的结束与复位，不能直接在 callback 中复位某个环境。
- 控制保持 120 Hz 物理、30 Hz action。Arena 在组合后覆盖 `sim.physics`，因此 `source_cpu` 通过 `env_cfg_callback` 注入，并以 `ArenaEnvBuilderCfg(device='cpu', disable_fabric=False)` 保证后续 `parse_env_cfg` 不覆盖 CPU device。独立断言 1/120 dt、decimation=4、MBP／CCD／TGS 等参数；启动后检查 live USD PhysX scene。四环境保持同一 profile。GPU dynamics 的 `lab_default` 为独立实验。
- 四环境由官方 action queue 组 batch 后一次 `env.step()` 推进。首版规划调用可能串行；报告总吞吐与规划耗时，不宣称四倍加速或规划器并发。

## 相机、质量与产物

每个环境各有独立腕部 Camera prim，使用实际 `link6 × 既有 mount transform` 逐帧同步；首版保持 640×480、30 Hz 和 pre-action 图像／动作对齐。Arena rig 显式调用 `set_use_tiled_camera(False)`（默认为 tiled），按 Camera 输出的 batch index 绑定 env_id，不把单张图广播给各 episode。以后显式采用 TiledCamera 时另验 tile／env 映射。

另外提供一个网格总览，显示四套机械臂和门的真实运动。训练输入仍是各环境自己的腕 RGB；总览不是训练相机。总览录制是可选显示产物，不影响物理质量计数。

新数据采用 K001 严格审核口径：最终门角 **严格大于 29°**、全程相机间隙至少 1 cm、全程非预期机械臂接触不超过 **2 N**（K001 的配置值，旧在线判定的 40 N 仅为宽松上限，不用于新数据接受），并保留解锁／门闩、握持和阶段证据。`knob_hold_open` 要求双指接触力范数至少 3 N、力向量相反及原有连续接触规则；`edge_regrasp` 还要求双指沿门板法向分量相反且各至少 3 N。adapter／QC 使用同一严格配置，不改动历史入口的阈值。

Arena CompletionCriteria 只显示阶段进度；`setup_env_config()` 提取的 `success_term` 显式替换为领域原子谓词，使用上述严格配置，不能从 TaskProgress 取值。AutoData 对每步 success 作 OR 锁存；薄算法扩展给**最终子任务的最后一个执行 waypoint**加 metadata 标记，adapter 按 env_id 记录终态资格。领域 success 只在这一步执行后为真，同时满足当前门角／双指条件和逐步累计的全程质量条件。

入口调用官方 `generate(export_demo=False)`，返回后 finalizer 再复核终态、全程指标与相机同步证据，经 recorder 公共接口设置领域接受标签后导出。统计明确区分 `official_generation_success` 与 `domain_qc_accepted`，停止计数使用领域接受结果或明确配置的attempt预算，不把官方锁存值解释为QC保证。首版 `guarantee_success=false`，避免失败任务无限重试；离线QC继续复核，不静默掩盖两者差异。

任务 YAML 设置 `keep_failed: true`。官方规划失败会提前 return，可能不走 recorder export；入口胶水为每个 attempt 保存失败 manifest，记录规划请求／原因，已有 action 时以失败标志导出 recorder 中的部分轨迹，无 action 时明确记录空轨迹，不制造 HDF5。故“全部失败”包含失败 manifest，而不仅是最终导出的失败 episode。

产物统一放在 `generated/door_autodata/<run_id>/`：输入／运行配置、依赖与 physics profile、source identity、逐环境 episode HDF5／视频／诊断、逐 episode QC 和聚合结果。记录 env_id、episode_id、随机化值、命令／实际状态及时间戳；train／holdout 来源独立，既有数据不合并或覆盖。LeRobot 导出复用领域导出器适配新的 HDF5 schema，明确映射 `processed_actions`、`obs/joint_pos`、帧时间戳、`camera_verification` 和物理审核 sidecar，保持 7D 状态／动作和单腕契约。

## 集中验收与交付顺序

1. **运行栈与资产节点**：按实际 gitlink 构建官方独立环境；确认 CUDA 规划器实际调用、Arena 正式构造路径、原始种子的官方 pool 解析。集中检查资产关节关系、action codec 的 FK/IK 一致性与夹爪单位、环境局部坐标、相机 mount。库可导入不等于任务完成。
2. **单环境物理节点**：在 Arena 构建的 ARX 环境中，由 AutoData 原生 SkillGen 从 K001 生成新轨迹；通过现有物理／视频／相机同步 QC。保留全部失败及原因。再迁移 edge_regrasp 并按同样门槛验收。
3. **四环境节点**：真实创建四套资产；验证单环境 reset 不改变其他环境状态、碰撞 scope 独立、四个腕相机来源不同，四个环境均记录真实规划和动作。保存网格总览及逐环境 QC，并比较 1→4 的成功轨迹数、吞吐、规划耗时和峰值 VRAM／RAM。
4. **扩规模与文档**：资源和质量允许时尝试 16 环境，否则报告测得的限制。整理新入口的安装、任务 YAML、Arena 组件、生成／回放／验收命令，更新项目推荐流程。正式数据仍区分自动 QC 和人工审核状态。

检查集中在上述关键节点；不逐文件运行 smoke，不以大量 hash 校验替代物理／数据证据。不写入生产数据，不创建 commit／PR，不修改已有分支的用户索引。

## 参考与当前交付状态

- [AutoData 当前生成核心](https://github.com/isaac-sim/AutoData/blob/e4174016eaab21d6aac38aaae8acd3d8173ded72/autodata_core/data_generator.py)
- [官方 SkillGen／算法扩展接口](https://github.com/isaac-sim/AutoData/blob/e4174016eaab21d6aac38aaae8acd3d8173ded72/autodata_core/algorithms.py)
- [官方批量环境接口](https://github.com/isaac-sim/AutoData/blob/e4174016eaab21d6aac38aaae8acd3d8173ded72/autodata_interfaces/env/isaaclab_env_interface.py)
- [Arena 场景／机器人／任务组合](https://github.com/isaac-sim/IsaacLab-Arena/tree/c7edf3a9d5d8276565208f72422f8f8a0806d6cf/isaaclab_arena)
- [机器人适配接口](https://isaac-sim.github.io/AutoData/main/pages/concepts/embodiments.html)
- [官方规划器扩展接口](https://isaac-sim.github.io/AutoData/main/pages/advanced/motion_planners.html)

设计依据用户评审修订，随后进入实施计划与迁移。真实运行、生成、吞吐和多环境物理验收分别记录；设计修订不构成运行证据。
