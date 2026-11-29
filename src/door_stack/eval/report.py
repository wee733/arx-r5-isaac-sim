"""Write station comparisons and portable evidence paths from scored, verified rollouts."""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4
from door_stack.eval.stage_metrics import first_task_failure

GROUPS = {
    "narrow": "窄覆盖（等量）",
    "continuous": "连续覆盖（等量）",
    "all": "全部训练数据",
    "diagnostic": "训练区诊断",
}
SPLITS = {"development": "开发集", "sealed": "封存测试集", "training": "训练区诊断"}
STAGES = {
    "first_close_succeeded": "首次闭爪即抓稳",
    "grasp": "双指抓稳",
    "unlock": "解锁",
    "gap": "形成门缝",
    "open_above_29": "末门角超过 29°",
    "missed_off_target": "出现抓偏未抓稳",
    "recovered_after_off_target_close": "抓偏后重抓成功",
    "any_overspeed": "出现臂速超限",
}
PHASES = {
    "approach": "接近",
    "grasp": "抓握",
    "unlock": "解锁",
    "pull": "拉门",
    "hold": "保持",
    "slip": "滑脱",
    "support": "支撑",
}


def write_report(output, split, scores, trials):
    """Each trial pairs a verified matrix row with its actual host trial directory."""
    videos = []
    by_site = defaultdict(list)
    for group, entries in trials.items():
        for row, directory in entries:
            base = Path(os.path.relpath(directory, output))
            record = {
                "group": group,
                **{
                    key: row[key]
                    for key in (
                        "split",
                        "station_id",
                        "station_offset",
                        "reset_seed",
                        "condition",
                        "embodiment",
                        "checkpoint",
                        "strict",
                        "frames",
                        "peak_arm_rad_s",
                        "seconds_above_limit",
                        "hold_s",
                        "evidence_sha256",
                    )
                },
                "first_failure": first_task_failure(row["physical"], row["first_failure"]),
                "stop_event": row["first_failure"],
                "physical": row["physical"],
                "video": (base / "rollout.mp4").as_posix(),
                "physical_trace": (base / "physical.npz").as_posix(),
                "receipt": (base / "result.json").as_posix(),
            }
            videos.append(record)
            by_site[group, row["station_id"]].append(record)

    def table_row(values):
        return "| " + " | ".join(values) + " |"

    groups = list(scores)
    header = [GROUPS[group] for group in groups]
    rule = table_row(["---"] * (1 + len(groups)))
    lines = [f"# {SPLITS[split]}闭环评估", ""]
    if split == "training":
        lines.extend([f"本报告仅包含 {len(videos)} 个训练站位诊断回合。", ""])
    lines.extend(
        [
            "各项按回合计数，分母为对应组的实际评测回合数。",
            "",
            table_row(["结果", *header]),
            rule,
            table_row(
                [
                    "严格成功",
                    *[
                        f"{s['success']}/{s['attempts']}（{s['fraction']:.1%}）"
                        for s in scores.values()
                    ],
                ]
            ),
        ]
    )
    for key, label in STAGES.items():
        lines.append(
            table_row([label, *[f"{s['stages'][key]}/{s['attempts']}" for s in scores.values()]])
        )
    lines.extend(
        [
            "",
            "## 逐站严格成功与首次失败",
            "",
            (
                "括号内为该站位严格成功率的 95% Wilson 区间。失败按首次失败阶段计数。"
                "先开缝后解锁计为解锁阶段失败。回合索引另列实际停机原因。点击种子可打开双相机录像。"
            ),
            "",
            table_row(["站位", *header]),
            rule,
        ]
    )
    for station in scores[groups[0]]["stations"]:
        cells = [station]
        for group in groups:
            score = scores[group]
            passed, total = score["stations"][station]
            low, high = score["station_wilson95"][station]
            entries = sorted(by_site[group, station], key=lambda r: r["reset_seed"])
            failures = Counter(r["first_failure"]["phase"] for r in entries if not r["strict"])
            causes = "、".join(f"{PHASES[phase]} {count}" for phase, count in failures.items())
            links = " · ".join(
                f"[{entry['reset_seed']}]({quote(entry['video'])})" for entry in entries
            )
            cells.append(
                f"{passed}/{total}（{low:.1%}–{high:.1%}）<br>"
                f"首次失败{(' · ' + causes) if causes else ' 0 次'}<br>录像 {links}"
            )
        lines.append(table_row(cells))
    index = f"{split}-videos.json"
    lines.extend(
        ["", f"录像与物理轨迹的路径均相对本报告目录。[逐回合记录与 SHA-256]({index})", ""]
    )
    contents = {
        index: json.dumps({"split": split, "trials": videos}, indent=2, allow_nan=False) + "\n",
        f"{split}-report.md": "\n".join(lines),
    }
    for name, content in contents.items():
        target = output / name
        temporary = target.with_name(f".{name}-{uuid4().hex}.partial")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(target)
