# 历史实现索引

此目录保留 v2.2 改造前的源码、配置、脚本和历史说明，以便对照实验和排查旧数据。当前入口在主仓 `scripts/01…08`。旧说明含当时的绝对路径与依赖版本；要重跑当时的命令，可在单独检出原提交后应用开工快照中的原始改动。

| 目录 | 保留的材料 |
| --- | --- |
| `door_pipeline/` | 早期固定臂/浮动臂环境、手写专家、导出、策略评估及对应测试文档 |
| `november/` | 核回归轨迹头、检索诊断和纠偏续训实验 |
| `wurenyuan/` | 旧坐标桥接、裁剪、场景整理与回放工具 |
| `robot_conversions/` | 分层前的整机转换产物 |
| `ros_bringup/` | ROS 2、Isaac Sim 5.1、cuMotion、AprilTag 及桌面抓放 |

[本机开工快照](../generated/redesign_20261129_172901/snapshot/) · [本轮总报告](../docs/door/redesign_results_20261129.md)
