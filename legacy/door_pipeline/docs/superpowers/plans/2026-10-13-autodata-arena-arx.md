# AutoData Arena ARX Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 用官方 AutoData 核心和普通 Arena 环境接入 ARX 开门，并准备单环境到四环境的真实验收入口。

**Architecture:** 外部项目组件负责 Arena 场景、ARX adapter、领域 Datastream 和薄 SkillGen hook。官方生成循环与批量 stepping 直接导入；领域成功在最后一个动作执行后检查，规划段直接保留已规划关节命令。

**Tech Stack:** AutoData e417401、Arena c7edf3a、Lab91a0906；Python3.12、Sim6.1、PyTorch、PhysX CPU、原生 cuMotion 独立 worker。

**Spec:** [设计](../specs/2026-10-13-autodata-arena-arx-design.md)。用户明确授权前三项修正后开始实施；不再增加计划批准轮次。不 commit、安装全局 skill、改上游 submodule 或启动用户其他任务。

## Global Constraints

- Arena `mimic=False`、`solve_relations=False`、scene key `robot`；task YAML 唯一子任务定义。
- 120Hz 物理、30Hz action；source_cpu builder device=cpu 与 callback 同时约束，env-local 坐标。
- 7D action 为 joint1..6 弧度和 joint7 米；joint8 被动 mimic。
- 规划段传递精确关节目标，FK校验0.5mm／0.005rad；首版全部动作噪声0。
- 新 AutoData 接受口径 final door angle >29deg、全程 arm<=2N、camera>=0.01m、双指>=3N及行为族接触规则。旧数据门槛不修改。
- `keep_failed: true`；提前规划失败也保存 manifest，存在动作时导出部分失败轨迹。
- 容器由用户手动启动；依赖未就绪时交付确切命令和实际预检结果，不能称物理迁移验收完成。

## Review Focus

- env1+ 的 pose 与动态障碍不得混入env0原点。
- 曾成功后失握不得增加官方成功计数；只有最后执行动作有成功资格。
- parser/device覆盖不得把CPU物理切回CUDA。
- 原始seed起止信号、米制夹爪以及plannermetadata不得污染7D动作。
- 不存在的模型、满swap、无运行容器必须明确失败，不能静默使用旧入口。

### Task 1: ARX动作与规划接入

**Files:** 创建 `arx_door/autodata/{__init__,adapter,datastream,planner,algorithm}.py`；测试 `tests/autodata/test_contracts.py`。

**Interfaces:** `ArxAdapter(urdf_path)`实现官方EmbodimentAdapter；`DoorDatastream(...)`继承官方Datastream；`DoorPlanner(datastream,worker_command,env_id)`继承官方MotionPlannerBase；`DoorSkillGen(motion_planners)`继承官方SkillGenAlgorithm。

- [ ] 写并运行有意义的失败用例：规划目标关节穿过FK→pose链后保持原分支，env1局部坐标正确，metadata不增加action维度；终态标记只允许最后skill waypoint。
- [ ] 实现adapter的局部基座变换、直接joint passthrough校验和无噪声策略；按env隔离缓存。planner复用worker协议，接受官方kw参数并记录失败原因。
- [ ] 运行集中契约测试，包括非有限／越界joint、FK不匹配、规划噪声拒绝。

### Task 2: Arena领域组件与质量口径

**Files:** 创建 `arx_door/autodata/arena/{__init__,factory,assets}.py`、`arx_door/autodata/{acceptance,recorders}.py`；测试 `tests/autodata/test_acceptance.py`。

**Interfaces:** `build_arena_environment(asset_manifest,num_envs,profile)`返回 `(env_id,cfg,env_kwargs)`；`prepare_assets(scene_path,output_dir)`返回可挂载manifest；`domain_success(env)`供官方success_term使用。

- [ ] 写并运行失败用例：>29边界、2N全程超限、gap后失握即拒绝、终态资格false即不成功。
- [ ] Arena非Mimic组合机器人、可复制门／背景、普通相机、现有actions/observations；callback覆盖控制频率和CPU profile；合并官方ActionState recorder与Arena terms及领域诊断。
- [ ] 提取独立可重定位USD副本并验证relationships与本地资源；原资产不修改。累计实时QC按env隔离，reset指定env。
- [ ] 运行集中领域测试和静态资产检查；只把配置检查标为静态。

### Task 3: 官方生成入口和独立容器入口

**Files:** 创建 `scripts/door/autodata/{generate,prepare,preflight}.py`、`scripts/door/autodata/run_container.sh`、`configs/autodata/knob_hold_open.yaml`。

**Interfaces:** `generate.py --assets --input --output --num-envs --trials`调用官方DataGenerator与env_loop；每attempt写manifest；外部wrapper映射AutoData、项目、输出和URDF资产根。

- [ ] 添加seed/schema与dependency预检，输出固定版本、当前显存/RAM/swap、缺失项和运行命令。
- [ ] 实现AppLauncher先启动、后导入Arena/AutoData；普通Arena注册→setup_env_config→gym.make；pool加载后构造planner与薄algorithm；原生env_loop batch。
- [ ] 实现带最大attempt预算的统计、keep_failed、异常/部分轨迹清理，避免guarantee_success无限重试。
- [ ] 验证CLI、配置与挂载映射；没有正式容器时只运行host纯契约测试，不绕过上游运行约束。

### Task 4: 实际预检、独立审阅与运行验收

**Files:** `docs/superpowers/plans/2026-10-13-autodata-arena-arx-progress.md`记录证据；新入口README。

- [ ] 集中跑契约／阈值／设备与静态检查；独立审阅官方接口兼容性。
- [ ] 在允许的容器已启动时执行单环境生成、真实物理／视频QC和官方HDF5验证；失败修复后再执行四环境隔离／reset／相机／吞吐检查。
- [ ] 条件允许才尝试16环境。否则保存运行阻碍与确切命令；不把未跑的仿真标为完成。
- [ ] 新入口文档标注静态、纯测试和真实物理证据各自状态；旧推荐入口仅在新物理节点通过后更换。
