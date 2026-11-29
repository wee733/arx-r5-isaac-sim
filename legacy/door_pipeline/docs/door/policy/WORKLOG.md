# GR00T 策略评估工作记录

## 目标与边界

使用已取回的 job 4075 / checkpoint-10000，完成本机 GPU 加载和真实观测推理，
随后进行 ARX 开门物理闭环 rollout。复用已完成的 job 4127 全 20 条开环评估。
不更新权重、不改训练集、不控制实机。保留当前工作树和已暂存的目录整理。

## 功能与技能

| 功能 | 官方依据 / 技能 | 本项目入口 |
|---|---|---|
| 模型加载、观测和动作协议 | 固定 d2b7e75 的 Policy API；i4h-workflow-validate 的加载/契约门槛 | 独立 ARX 任务，不冒称 i4h Workflow |
| 闭环执行 | Isaac Lab 环境、官方 GR00T PolicyServer/PolicyClient | 原门环境，无 SkillGen/planner 代替模型动作 |
| 场景变化 | isaaclab-randomizing-with-events；Arena Variations 的构建/运行时区分 | 场景预处理生成确定性位置和外观配置 |
| 物理、图像与结果验收 | isaac-sim-orchestrator、isaac-sim-validator | 保持 source_cpu、120Hz physics / 30Hz control、腕相机安装 |

Arena 快速示例使用 N1.6 DROID。本轮先在项目原有 Isaac Lab 环境中接 N1.7
Policy API，避免把尚未验证的 Arena/AutoData 环境迁移混入模型评估。
当前不是 Arena Experiment Runner 验收。

## 目录设计

- `arx_door/policy/`：观测/动作协议、场景与记录辅助。
- `scripts/door/policy/`：安装、推理服务、GPU 验收、闭环执行入口。
- `configs/policy/`：模型和固定/随机化评估配置。
- `generated/runtime/groot_policy/`：独立 GR00T 源码、Python、HF 缓存。
- `generated/door_policy/models/`：原模型的软链接，不复制或搬动历史结果。
- `generated/door_policy/datasets/`：原数据的软链接。
- `generated/door_policy/runs/`：每次运行单独目录，失败也保留结果。
- `docs/door/policy/`：本操作手册、计划和结果说明。

## 执行计划

- [x] 核对 GPU、工作树、完成训练与已有开环评估。
- [x] 准备独立且固定版本的 GR00T GPU 环境和必要基础缓存。
- [x] 核对观测 RGB/state/language、绝对动作解码与有效 16 步 horizon。
- [x] 执行本机加载和有真实观测输入的推理验收。
- [x] 执行一个固定场景完整闭环，记录命令、实际状态、接触与双路录像。
- [x] 基准无接口问题后执行小范围场景变化；保留失败并汇总成功率。
- [x] 集中运行协议测试、检查结果与视频、更新操作入口和实际状态。

## 已发现

- GPU：RTX 5090 D v2，约 24GB，开始时已用约 1.5GB。
- 训练：4075 已完成 10000 步；本地两个权重分片齐全。
- 已有服务端 4127 开环评估：20 条 / 26903 帧。本轮不重复全部离线评估。
- 原 `groot_data` 是 CPU 数据环境，不安装模型推理依赖到其中。
- 本地缺 Cosmos-Reason2-2B 基础缓存；优先复用训练机已获授权的缓存。

## 验证原则

关键接口集中测试一次；运行时新错误修复后才重试。不进行重复全盘 hash。
模型可加载、动作输出有效、完成 rollout、物理成功分别记录。

## 实施与验证

- 新环境由官方锁文件安装，使用 torch 2.9.0+cu128；首次全量安装的可选 TensorRT
  大库多次超时，改用 `--no-install-package` 排除三个 TensorRT 包，保留官方源码
  和锁文件。当前仅验收 PyTorch 推理，不宣称完成 TensorRT 导出/加速。
- Cosmos 基础缓存通过用户已授权的 HF 访问取回固定 revision；缓存目录不含 token。
- 本地 GPU 真实 holdout 三帧推理通过，输出 16×7；首调用约 0.86s，后续约 0.05s。
  保存的训练归一化与实际 processor 一致，无 holdout 统计注入。
- 第一次场景启动时，另一项 SkiingDog 训练从 0.6GiB 增至约 14.4GiB；RTX OOM。
  仅停止本评估进程并保留失败记录。用户随后明确授权停止该训练，SIGINT 后进程退出，
  再重启模型服务和仿真。没有恢复/重新启动那项训练。
- 早期一次试验执行 987 步后模型预测 joint5 超限；修正评估结果分类，将可预期的
  越限拒绝记作任务失败终止，保留接口错误为 error。未放宽关节限位。
- 正式四场景均已完成：基准 1555 步接触限制、左摆位 1294 步预测限位、右摆位
  1379 步预测限位、绿色外观 447 步预测限位；成功 0/4，均未建立合格的旋钮抓握。
- 两路录像逐条全量解码计帧，与轨迹长度一致；已查看四场景的起/中/末双视角截图。
  这属于 assistant 抽帧语义复核，不标记为用户 human review。
- 只读独立代码审查未发现 shape/单位/重复加 state 问题；发现并修正窗口关闭误计完成、
  零步越限 episode 无法报告两项边界。零步报告新增实际 CLI 回归测试。
- 集中验证：6 个关键协议/报告测试通过，新增源码 Ruff 检查、shell 语法及 diff
  whitespace 检查通过。未重跑无关数据生成/ROS 整套测试。
- 自动随机场景 seed=20261015，实际抽到 angle=-15.4282867°、radius=0.5969844m、
  visual_seed=4；真实生成红色场景并完成 1140 步，预测限位停止。正式合计 0/5。
- 总计 5815 个执行步、10 路完整视频均与数组帧数匹配；随机场景起/中/末双视角也已查看。
- 总入口 `generated/door_policy/README.md`，汇总 `evaluation_manifest.json`；所有本次
  模型/仿真/客户端已关闭，训练保持用户授权的停止状态。

## 后续诊断重点

当前离线误差不能推出闭环能力。画面显示模型能够接近旋钮，但没有形成合格双指
抓握，随后动作偏离。下一步应对齐抓握入口附近的实际轨迹、预测命令、示范和腕图，
确认失败来自哪里，再决定是否补充恢复示范或修改训练。当前模型不进入实机执行。
