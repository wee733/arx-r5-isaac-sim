# 开门数据的质量与增广入口

`configs/door_augmentation_plan.json` 保存工程目标和验收阈值；
`scripts/door/skillgen/review_door_augmentation.py` 只读检查真实 HDF5、视频及来源划分。
报告写到独立目录，不修改历史样本，也不做 LeRobot 导出或 GR00T 训练。

## 可用数据与微调准备

“可用”要求物理成功，并能从 HDF5 重算抓旋钮、解锁、带接触拉缝、
最终接触、相机间距和非手指接触等证据。`edge_regrasp` 要求终态对向门边夹力，
`knob_hold_open` 要求持续旋钮双指接触；验收按显式行为族选择。动作和状态必须是有限的
7D 数据，逐帧腕部安装位姿、30 Hz 时间序列与记录声明要齐全。
两路 MP4 必须实际解码，帧数与 HDF5 一致；腕部抽取起始、抓取、解锁、
拉缝、换抓和终态图像，检查空帧和纹理信息，并汇总动作跨度、停顿比例。

每条轨迹只对读入的动作和状态做一次规范化数值指纹，识别相同轨迹。
换文件名或 RNG seed 不会使复制品变成独立成功示范。相同轨迹且相同外观的
复制品拒绝计数；真实重新渲染、具备应用证据的不同外观可作为不同观察样本，
但不会提高 `candidate_unique_trajectories` 或独立 holdout 数量。同一轨迹跨
candidate/holdout 的情况单独判定为泄漏。此流程不反复计算大文件 SHA。

“准备好讨论一次微调实验”还要求：

- 至少 **100 条**质量合格的候选观察样本，以及至少 100 条不同物理轨迹；
  以 **200 条**候选样本为目标。
- 至少两组经审核的不同抓姿或路径行为；单一成功种子的后代不足以证明行为覆盖。
- 至少四种真正应用、可追溯的渲染外观，并逐步覆盖双向 **±30°**目标。
- 至少 **20 条独立 holdout**，来源记录和独立性组都与候选集合分开。
- 至少 100 条候选有当前 Isaac 版本 profile 的实测记录。

以上数字是本项目决定何时尝试微调的工程建议，**不是 NVIDIA 官方要求，
也不保证泛化**。报告始终保留 `generalization_verified=false`；泛化需要后续
独立的策略闭环评测。

原种子与新增专家必须真实录制并审核。新增来源写入 plan 的 `sources`，
记录 `behavior_group`、`independence_group`、`reviewed_distinct_behavior` 和
预先指定的 `assigned_split`。同一来源／独立性组的后代全部留在同一划分，
不能生成后随机 shuffle 出 holdout。

本项目的新视觉变体使用 `visual_seed` 与 `appearance`：result 和 scene.json
必须一致；非零种子的 appearance 使用 `arx-door-appearance-v1` schema，
包含实际修改的 `door_shader_targets`、`lights`、颜色和光照参数。
评审交叉检查应用目标、强度变化和色温证据。种子编号本身不计为外观差异，
不同种子却应用相同参数仍属于同一外观。显式 `visual_variant` 元信息仅作为
外部工作流兼容入口；只有命名或参数声明不足以计入外观覆盖。

## 使用

历史样本：

```bash
generated/runtime/isaac61/.venv/bin/python scripts/door/skillgen/review_door_augmentation.py \
  --manifest configs/door_migration_samples.json \
  --output generated/door_quality/historical_9_20261002.json --thumbnails
```

新批次或合并候选／holdout 评审：

```bash
generated/runtime/isaac61/.venv/bin/python scripts/door/skillgen/review_door_augmentation.py \
  --batch-report generated/door_skillgen/MY_BATCH/batch_results.json \
  --batch-report generated/door_skillgen/MY_HOLDOUT/batch_results.json \
  --output generated/door_quality/MY_REVIEW.json --thumbnails
```

也可重复传 `--attempt-dir`。`--skip-videos` 只适合诊断，会明确判定数据可用性
尚未验证。库接口 `quality.review_collection()` 可直接接在批次完成后。
FFmpeg/FFprobe 优先使用系统工具，或复用项目 runtime 的本地工具。

使用 `--batch-report` 时，评审同时读取父进程保存的过程结果；即使目录内
`result.json` 声称物理成功，batch 已记录非零退出、中断或设置失败仍会拒绝。
目录、来源、split、RNG、帧数或物理执行声明冲突也会拒绝，原 result 不改。
单独 `--attempt-dir` 若没有真实退出码，报告明确 `process_evidence.exit_verified=false`，
不会把缺失返回码当成 0。

独立 holdout 复用 batch 输入边界已经验证的 NPZ `source_sha256`，不新增文件 hash。
同一专家改名、重标独立性组后生成不同轨迹，仍不能跨 candidate/holdout；
绑定须与 batch 的 input_file/seed_dir、来源族和 registry 文件配对。
没有 binding 的历史样本仍可读数值与视频、可保留候选数量，但不能增加独立 holdout
计数；候选来源身份不完整时，holdout 与其不重合也保持未验证。
报告分别保存 `independent_holdout_unique_trajectories`、独立来源数量与组，
同一 held-out 专家的多条后代不是多次独立专家采集。

同一行为族的新独立专家可用于 held-out source 评估。若要声称未见位置评估，
还须在采集前隔离其初始 placement，并独立安排后代的角度／半径／外观；
当前来源与轨迹独立性检查不会自动证明几何分布未重合。

## 当前检查结果与观察边界

新增候选集合已完成 **101 条不同物理轨迹**，全部来自当前 `isaac61` profile，
合计 **166,206 帧 / 92.337 分钟**；A005 门边换抓 50 条、K001 持续抓旋钮 51 条。
白、蓝、绿、砂色四种实际外观的数量分别为 26、25、25、25，角度 −30°至 +30°，
七个要求的角度区间都已覆盖。99 条主批次与两条此前真实执行的不同试验组成这一
集合，两条补充试验各有完整物理、视频和图像审核，未靠复制外观增加物理轨迹数。
原批次的一条解锁不足保留为失败，不计入 101；完成集合是新的零 GPU 批次入口，
复用已完成的逐条审核证据，不重复物理执行、全视频解码或大文件 hash。
完成回执和恢复命令见 `generated/door_quality/candidate_completion_20261002/`。
预分配的 20 条独立保留验证现已全部实际执行并验收，物理失败为 0；候选与保留
121 条阶段画面均已实际复核，视觉问题与待看数量为 0。

| 划分 | 不同物理轨迹 | 30 Hz 帧数 | 分钟 | 独立来源组 |
| --- | ---: | ---: | ---: | ---: |
| candidate | 101 | 166,206 | 92.337 | 2 |
| holdout | 20 | 32,681 | 18.156 | 2 |
| 合计 | 121 | 198,887 | 110.493 | 4 |

最终入口 `generated/door_quality/final_dataset_manifest_20261002.json` 按轨迹列出
HDF5、两路 MP4、来源绑定、版本、物理与实际图像审核证据。合并报告在
`generated/door_quality/holdout_campaign20_completed_candidates_20261002/combined_quality.json`：
所有工程准备项为 true、缺项为空，来源与轨迹均无划分泄漏。原候选的一条物理失败、
九条同源历史记录和版本诊断没有混入集合。保留队列有一次试验启动前 SIGSEGV，
尚未创建轨迹；崩溃另存后原队列恢复，前九条缓存未重生成，恢复后全部通过。
这些数字支持首次仿真微调实验；200 条扩展目标尚未达到，human review 保持 pending，
策略和真实机器泛化仍未验证。

2026-10-02 对迁移的九条历史样本实物检查：九条均通过；18 路视频真实解码的
帧数与 HDF5 一致，合计 18,608 帧。记录显示相机最小间距约 18.8 mm，
非手指接触为 0 N；命令停顿约 6.6–6.8%，最长约 0.97 秒。
这些样本都来自 `candidate_006`，仅覆盖 0 至 +5°、一种外观，没有独立 holdout，
历史 result 也未保存当时的 Isaac profile。因此报告明确微调准备未满足。

相机安装验证与 MP4 帧数不能独立证明每张图像和状态的时间同步；当前证据是
录制代码的 pre-action 声明、逐帧相机位姿和诊断时间序列。图像统计能发现
黑屏／空帧，但不能自动判定旋钮、夹爪或门边在每个阶段是否足够可见。
阶段拼图显示终态腕部视野主要是近处门板和门框，应在扩大数据前目视复核。

## 新专家的几何筛选

`scripts/door/diagnostics/diagnose_door_kinematics.py` 只使用 CPU、URDF FK 和原限位 IK。
它对接触阶段采样首／中／尾，并检查拟议门边抓姿；不会执行碰撞规划或物理，
也不会改审批信息。IK 能解只能作为下一次真实录制的候选，不能批准示范。

```bash
generated/runtime/isaac61/.venv/bin/python scripts/door/diagnostics/diagnose_door_kinematics.py \
  --failed-trial generated/door_skillgen/isaac61_full_baseline_20261002/angle_p000_0 \
  --output generated/door_quality/door_offline_kinematics_20261002.json
```

原 `candidate_006` 的门边高度为 1.01 m、局部 yaw 165°、pregrasp 距离约
0.18 m。源入口 `joint5=-1.56606` rad，距 URDF 下界 `-1.57` 只有约
0.00394 rad。迁移后的失败记录中，门在换抓期间回落至约 12.08°；旧成功记录
则继续打开至约 16.78°。新刷新目标触及腕部限位；panel 的 roll/pitch 与
非正交误差都很小，去掉 roll/pitch 或换初始 IK 分支仍未解决。
这说明原抓姿对门漂移的几何余量不足，不能靠放宽求解阈值修复。

早期纯 IK 提案已由实际采集检验：A002 的 0.05 m 退离仍发生 native 起点球碰撞；
A03 的 yaw 150°入口虽能规划，却只形成单指推门。它们保留为失败诊断，不能继续
作为推荐专家参数。对应有限网格证据仍在 `isaac61_A02_native_entry_grid_20261002.json`
和 `isaac61_A03_edge_grid_20261002.json`；IK 或自由空间规划成功不等于双指接触成功。

后续 yaw 160°、edge X=0.740 m、门边高度 1.01 m、pregrasp 0.20 m、retreat 0.08 m
已由 A004/A005 实际录制证明能形成对向门边夹持。A004 为 1673 帧、最终约 30.5946°，
agent review 通过，但独立 SkillGen 回放 1803 帧后最终只有 28.6546°，未过 29°门槛；
该失败保留，不能计作成功增广。

当前已完整通过原位回放的新增来源是 **A005**：同一抓姿、33°专家目标，1763 帧、
最终约 33.64°。它仍属于 `edge_regrasp`，agent review 通过、human review pending。
同源回放及质量实物：

| SDK | 回放帧数 | 最后物理状态门角 | 质量报告 |
| --- | --- | --- | --- |
| Sim 6.1 / Lab 3.0 | 1893 | 31.7145° | `generated/door_quality/isaac61_candidate_A005_baseline_20261002.json` |
| Sim 5.1 / Lab 2.3 | 1902 | 35.3075° | `generated/door_quality/isaac51_candidate_A005_baseline_20261002.json` |

两个报告各认定一条合格轨迹，逐帧 camera v2、双视频真实解码和数值证据通过，
非手指接触 0 N、相机最小间距约 14.5 mm。报告的终态取最后 pre-action 帧，
与 result 的 post-step 终态略有差别。跨 SDK 的门角与帧数不同，不能当作完全相同的
物理轨迹。两条也属于同源，不能借换 SDK 拆分成独立 holdout。

随后发现 A005/K001 旧 USD 的六张门板纹理仍指向迁移前目录，门板呈黑色。
这些报告中的 `quality_usable` 是当时数值与视频解码检查的结论，不足以批准最终
视觉训练。修复入口只在场景副本中精确重定位项目资产，并把实际路径记录到
`scene.json/asset_resolution`；未知缺失资源明确失败。历史视频与报告保留，
新的物理渲染、材质可见性回放审核完成前，不把这些旧黑门板视频当作视觉训练验收完成。

`pre_action` 与 `legacy` 渲染调度已完成两版本全轨迹 A/B：6.1 相机与全部物理字段
逐值一致，5.1 物理字段逐值一致、相机矩阵最大误差 2.87e-7，两路视频验收通过。
这一结论验证时间同步和记录调度，不会抵消上述材质缺失问题。

负角度 yaw 125°门边方案仍只有有限 CPU/网格证据，尚不能批准来源或推荐开门成功。
新 `knob_hold_open` 采用另一行为族：持续夹旋钮到终态，省去松手、退离和门边换抓。
该族须用真实 `pull_door_by_knob` phase 与旋钮接触验收，不能沿用“门边对向夹持”标签；
base -20°的 K001 已录制 1362 帧、终态约 32.96°；其 SkillGen 回放在 6.1 与 5.1
均为 1341 帧、终态约 32.9816° / 32.9810°。拉缝到终态逐帧双指接触通过，
双视频完整解码通过；它是新增 `knob_hold_open` 行为族，agent review 通过、human
review pending。旧录制的门板纹理限制与 A005 相同，新外观候选需用修复后的场景重生成。
迁移纹理修复后，6.1 的四条新物理试验分别覆盖 A005 原位、A005 +30°/.63 m、
K001 −30°/.59 m、K001 −10°/.63 m；同步视频和阶段实图已经审核，四种外观真实生效。
5.1 的 K001 −20°砂色外观也已完成全轨迹验收，33 个数值数据集与旧基线逐值一致。
纹理路径与外观编辑没有改变原来的 82 个碰撞体、62 个物理材质绑定或 7 个物理材质。

独立验证来源在录制前指定为 holdout。已审核的新 E001 和 K001 来源均真实执行
专家并新录制，其初始位置与训练来源不同，E001/K001/E003/K003 四个记录标签的
预分配 20 个后代已全部实际增广执行并验收。E003 与 E001、K003 与 K001 的数值
来源各自相同，因此独立来源身份与组仍各为 **2**，不能宣称四组新专家。
另两个位置的解锁角度未达门槛；49°工具转角反而出现传扭滑脱，失败完整保留，
不继续盲目加角、不放宽物理验收，也不把同一次录像换名作为新来源。
正常解锁路径与实验恢复的实际反馈、滑脱早停和一次追加检查导致的卸载问题，
见 [解锁反馈说明](door-unlock-feedback.md)。恢复后的新录制与已有验证来源数值相同，
因此只作为回归及不同外观证据；来源身份和独立性组归入同一个已验证来源。
100 条预分配候选摆位已实际完成，99 条通过、一条解锁不足；补充两条此前真实执行
且不同的已审核轨迹后，完成候选集合为 101 条。实时保留验证数量应读取 campaign
质量报告，尚未执行的组合不计入可用数据。
预分配 holdout 的执行入口是 `scripts/door/skillgen/run_door_holdout_campaign.py`；它等候选至少
100 条唯一合格轨迹完成且进程退出后才启动。准备回执中的 CPU 筛选和来源录制不计为
已完成的增广。实际新结果逐条验收，缓存与候选合并检查 source 和 trajectory 泄漏，
来源别名不增加独立来源数；阶段画面另由实际图像复核确认。运行方法见
[迁移与批量执行](../migration.md)。

录制时应明确沿用原专家的 60 N、3000 N/m 夹爪设置与 rigid mimic，而不是
无意使用 `door_teach_session.py` 的 40 N、2000 N/m 默认值。
`load_seed()` 默认只接受 `quality_status=user_approved_seed`。自动审核的新专家
应如实保存 `agent_reviewed_seed`、物理和视觉审核证据，并通过显式支持该状态
的转换模式接入；不能把新录制标成用户已批准。

## 旧种子在 6.1 的规划边界

`isaac61_replay_fixed_20261002` 的第 3 次换抓规划返回
`INVALID_TARGET_CSPACE_POSITION`。隔离 native inspector 确认目标在原 URDF
限位内、没有自碰，拒绝原因是碰撞球与门板／门边立柱交叠。原来源中 58 个
开放且无接触、严格 IK 与 margin ≥0.02 rad 的入口候选全部被场景碰撞拒绝。
这不能用后移入口、换同一末端姿态的 IK 分支或放松阈值解决。

碰撞球是保守包络：其中 link6 前端球外沿到局部 x=0.182 m，而原 link6
STL 最大 x=0.084 m。CPU 对原目标的 STL 三角形与门板 cuboid 表面检查未发现
相交；这仅解释规划包络可能保守，不能替代 PhysX 安全验证，也不能据此删减
球、门板或碰撞余量。原失败完整保留，下一步优先采用不同 yaw 的独立专家。

`scripts/door/diagnostics/diagnose_cumotion_target.py` 可只运行原始 native inspector，比较
XRDF 默认夹爪与真实开度，不启动 Isaac 或轨迹优化器：

```bash
env -u PYTHONPATH -u LD_LIBRARY_PATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
  generated/runtime/cumotion/.venv/bin/python -s scripts/door/diagnostics/diagnose_cumotion_target.py \
  --request generated/door_skillgen/isaac61_replay_fixed_20261002/angle_p000_0/cumotion/plan_0003.request.json \
  --output generated/door_quality/target_inspection.json
```

新规划请求透传实测 joint7/joint8。Native 只将 joint7 设为固定辅助坐标，
joint8 保留原 URDF mimic；两指差超过 0.1 mm、越限或来源不明明确拒绝。
每个结果记录观测、实际规划值与夹爪在该 arm-only plan 中固定的假设。
历史无此字段的请求明确标记 `legacy_xrdf_default`。5.1 成功基线的第 3 次
请求以 0.044 m 实测开放值重新碰撞规划成功，原球与全部 cuboid 保持不变。
