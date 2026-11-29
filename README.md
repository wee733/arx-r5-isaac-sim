# ARX R5A / B2+ARX 开门实验

固定基座 ARX R5A、单扇旋钮门与 Isaac Sim 6.1 / PhysX 构成本轮闭环基线。臂速按实际 120 Hz 物理状态验收，位置命令在机械臂安装座坐标系中表达。策略输入使用双相机 RGB 和 13 维本体状态。门角、锁舌和接触力供专家与物理评测使用。

[总设计 v2.2](docs/door/redesign_plan_20261128.md) · [首轮实测报告](docs/door/redesign_results_20261129.md) · [五站探针与在线接管](docs/door/agile_dagger_20261130.md) · [资产入口与来源](assets/README.md) · [English](README.en.md)

![固定臂 0476 的策略抓偏与反馈专家接管](pictures/door_takeover_0476.jpg)

图中为训练区一次真实仿真接管。策略提前闭爪，反馈专家重新对准、抓稳、解锁，末门角达到 32.0°。未见站位的策略成功率由独立闭环评估给出。

## 本地入口

在 Python 3.12 环境中执行 `python -m pip install -e .` 安装主包。物理运行镜像和嵌套依赖版本见 `dependencies/autodata.lock.json`。数据导出环境需安装 `.[data]`，ACT 和 GR00T 各自使用训练环境。

| 顺序 | 入口 | 输入与产物 |
| --- | --- | --- |
| 01 | `scripts/01_generate_metadata.py` | 从工作空间配置冻结互斥区域、源 ID 和复位种子 |
| 02 | `scripts/02_collect_seeds.py` | cuRobo 预抓、反馈接触专家、同步观测与物理子步 |
| 03 | `scripts/03_run_autodata.py` | 从验收过的训练源做 AutoData 重定向与独立回放 |
| 04 | `scripts/04_run_sim_dagger.py` | 施加可复现抓偏、记录受扰状态下的专家纠偏 |
| 05 | `scripts/05_export_and_audit.py` | 校验来源、时序与动作回放，导出监督片段和对应视频 |
| 06 | `scripts/06_serve_policy.py` | ACT、GR00T 或已安装策略适配器的 Unix socket 推理服务 |
| 07 | `scripts/07_eval_sim.py` | 指定站位和复位的物理闭环、逐步记录、视频与回执 |
| 08 | `scripts/08_deploy_real.py` | 对带时间戳的硬件观测做影子推理，保存策略动作块 |

`assets/workcells/fixed/manifest.json` 声明固定臂工位。资产关节、碰撞和驱动由对应 `interface.usda` 定义。LeRobot 的 `action` 是动作前观测对应的专家监督，`executed_action` 是物理系统实际接收的动作。人为抓偏中缺少有效监督的帧在原始回放中保留，训练片段在这些帧处断开。

```bash
python scripts/01_generate_metadata.py --config configs/metadata/workspace.yaml --output stations.json
python -m pytest -q tests/door_stack
```

实测参数、命令、拒绝记录与原始证据见实测报告。大模型训练入口在 `training/groot_n17/`，同步和提交前复核数据包、开发集与封存集的金丝雀回执。历史 ROS 2、Sim 5.1、示范采集及诊断性续训材料在 `legacy/`。
