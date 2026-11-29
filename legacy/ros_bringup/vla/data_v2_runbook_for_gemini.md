# 数据 v2 生产执行手册（交给 Gemini 执行）

目标：在本机生成第一版数据 v2，打包成全量微调用的训练包。中间不修改任何代码。
总耗时约 9 小时，绝大部分是第 3 步的无人值守生成。

所有命令都从仓库根目录 `/home/lbz/workspace/arx-r5-isaac-sim` 运行。

---

## 0. 规则（必须遵守）

1. **不改代码，不改配置**。下面这些文件只读，不能修改：
   - `configs/skillgen/v2_first_success_plan.json`
   - `configs/skillgen/data_v2.json`
   - `scripts/`、`arx_door/` 下的所有文件

   遇到报错就停下，按第 8 节汇报，不要尝试修复。
2. **不删除、不移动** `generated/` 下已有的任何目录。失败的试验会被批处理自动记录，不要删掉重跑。
3. **不降低任何门槛**：物理验收、`--max-transition-overshoot`、计划中的 `acceptance` 数值都不能改。
4. 中断（Ctrl-C、断电、关终端）是安全的：重新运行同一条命令即可续跑。
5. 每一步都把命令的最后输出原样记录下来，第 8 节汇报时要用。

---

## 1. 环境检查（约 1 分钟）

```bash
nvidia-smi --query-gpu=memory.used,memory.free --format=csv
df -h /home/lbz | tail -1
python3 scripts/door/skillgen/run_v2_plan.py status
```

- GPU 空闲显存 ≥ 6 GB，磁盘空闲 ≥ 20 GB。
- 如果 GPU 被其他程序占满，先问用户。之前 `skiing_dog` 进程占用过约 14 GB。
- `status` 应显示 5 个批次。全新开始时，每批 attempted 都是 0。如果不是 0，说明之前跑过，直接续跑即可。

---

## 2. 小批试跑（约 15 分钟）

每批先跑 2 条，用来确认整条链路正常：

```bash
python3 scripts/door/skillgen/run_v2_plan.py run --max-trials 2
```

结束时会自动打印 `status`。**继续的条件**：10 条里至少 7 条 success，并且出现过至少 1 条 recovery。

如果不满足：
- 停下，按第 8 节汇报。
- 汇报中附上 `status` 输出里失败原因最多的两行。
- 再附上任一失败试验目录中 `generation.log` 的最后 30 行。试验目录在 `generated/door_skillgen/v2_first_success/<批次>/source_*/trial_seed_*/visual_seed_*/angle_*`。

---

## 3. 全量生产（约 8 小时，无人值守）

```bash
nohup python3 scripts/door/skillgen/run_v2_plan.py run > generated/door_skillgen/v2_first_success.log 2>&1 &
```

进度查看（随时可以运行）：

```bash
python3 scripts/door/skillgen/run_v2_plan.py status
tail -3 generated/door_skillgen/v2_first_success.log
```

- 共 360 条：训练 320 条（K001 种子，4 个半径 × 20 个角度 × 4 种外观），holdout 40 条（K003 种子）。
- 单条约 80 秒。
- 进程意外退出时，重新运行上面的 `nohup` 命令即可续跑。
- **完成标志**：`status` 中每批 attempted 等于 planned。
- **预期**：训练 success ≥ 240 条，recovery 约占 success 的一半。

---

## 4. 专家回放检查（约 10 分钟）

把生成的轨迹原样送进**策略评估用的同一个仿真环境**里回放，确认评估环境与生成环境一致：

```bash
python3 scripts/door/policy/replay_check.py \
  generated/door_skillgen/v2_first_success/train_r0597/batch_results.json \
  --limit 4 --output generated/door_policy/runs/replay_check_v2_first_success
```

- **通过标准**：最后一行是 `"all_passed": true`。
- 如果失败，停下汇报，并附上 `generated/door_policy/runs/replay_check_v2_first_success/summary.json`。这说明评估环境有问题，数据再好也无法得到成功的闭环。

---

## 5. 视觉抽检（由 Gemini 亲自看图，约 30 分钟）

### 5.1 生成接触表

每个训练批次抽每 10 条成功试验中的 1 条，holdout 抽每 5 条中的 1 条，合计约 35 条：

```bash
for b in train_r0590 train_r0597 train_r0603 train_r0610; do
  bash scripts/door/vlm/run_review.sh generated/door_skillgen/v2_first_success/$b/batch_results.json --every 10 --dry-run
done
bash scripts/door/vlm/run_review.sh generated/door_skillgen/v2_first_success/holdout_r0598/batch_results.json --every 5 --dry-run
find generated/door_skillgen/v2_first_success -name vlm_contact_sheet.jpg | sort
```

### 5.2 怎么看一张接触表

每张接触表是一个 JPG，按时间顺序排列关键帧。每格左上角标注三项信息：帧号、相机、阶段。

- **相机**：
  - `wrist`：腕部相机，装在夹爪上
  - `ego`：机身相机，固定在机械臂基座上方，朝前上方看
  - `overview`：外部总览，只用于审核，不参与训练
- **阶段**：approach → grasp → unlock → open

逐张检查以下问题：

| 检查项 | 正常 | 异常时记为 |
| :--- | :--- | :--- |
| approach 阶段夹爪 | 张开，从远处移向圆形门把 | `gripper_closed_early`（半空中合拢） |
| grasp 阶段 | 两指包住门把 | `missed_grasp` |
| unlock 阶段 | 门把相对夹爪转过约 45° | `knob_not_turned` |
| open 阶段最后一帧 | overview 中门明显打开（约 30°），夹爪仍握着门把 | `door_not_pulled` / `grasp_slipped` |
| 全程 | 手指或手臂不穿过门板，画面不黑屏、不闪烁 | 在 `visual_defects` 里写明（如 `finger penetrates door`、`black frame`） |
| ego 画面 | 能看到门和门把；后期机械臂挡住部分画面是正常的 | 全程看不到门把时记 `camera_view_blocked` |

### 5.3 记录结果

把结论写进 `generated/door_skillgen/v2_first_success/visual_review.json`，格式如下：

```json
{
  "reviewer": "gemini",
  "reviewed": 35,
  "items": [
    {"trial": "<试验目录>", "verdict": "pass", "failure_mode": "none",
     "visual_defects": [], "note": ""}
  ]
}
```

- `verdict` 取 `pass` / `fail` / `uncertain` 之一。
- `failure_mode` 只能用这些值：`none`、`approach_misaligned`、`gripper_closed_early`、`missed_grasp`、`grasp_slipped`、`knob_not_turned`、`door_not_pulled`、`collision_with_door`、`joint_limit_or_singularity`、`camera_view_blocked`、`rendering_artifact`、`other`。
- 视觉结论**不能覆盖**物理验收，也不要据此删除任何数据，只需记录。
- 如果 `fail` 或 `visual_defects` 非空的条数超过抽检数的 10%，在汇报中单独列出，由用户决定是否继续。

---

## 6. 打包训练包（约 20 分钟）

```bash
bash scripts/door/dataset/run_dataset_tool.sh build_v2_bundle.py \
  --output generated/door_policy/bundles/v2_first_success
```

这一步会依次完成：
1. 分别导出 train 和 holdout，包含双视角、阶段语言、恢复裁剪和绕行过滤。
2. 用官方 N1.7 加载器校验。
3. 审计阶段提示器。
4. 检查计划中的验收数值。
5. 生成 `generated/door_policy/bundles/v2_first_success.tar.zst`。

- **成功标志**：打印 `"status": "ready"` 和 archive 路径。
- 如果打印 `BUNDLE REFUSED`：
  - 停下汇报。
  - 附上 `generated/door_policy/bundles/v2_first_success/build_report.json` 中的 `error` 和 `problems` 字段。
  - **不要**改门槛重试。

---

## 7. 交给服务器

把 `generated/door_policy/bundles/v2_first_success.tar.zst` 交给用户，由用户上传到训练服务器。

服务器上的操作见包内 `README.md`：全量微调，四个模块全部训练，脚本是 `scripts/train_v2_full_n17.sbatch`。

---

## 8. 汇报模板（每次停下或全部完成时）

```text
完成到第 N 步 / 在第 N 步停下
1. run_v2_plan.py status 的完整输出
2. replay_check 最后一行（如果已执行）
3. 视觉抽检：抽检 X 条，pass X / fail X / uncertain X；异常条目列表
4. build_v2_bundle 输出（status、train、holdout 三段）或 build_report.json 的 error/problems
5. 训练包路径与大小（ls -lh）
6. 其他异常的原样输出（不要转述）
```
