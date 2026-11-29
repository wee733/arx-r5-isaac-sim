# 无人院 RTX 雷达采集与实测对比

用 Isaac Sim 6.2 的 Python 执行以下命令。默认加载共享目录的物理网格、Hesai XT32 配置和居中测站。相机外观使用的高斯背景另由混合场景提供。

```bash
python scripts/wurenyuan/capture.py --output /tmp/current-venue-scan
python scripts/wurenyuan/compare.py --out /tmp/current-venue-scan
```

第一条命令生成逐站 PCD、合并 PCD 和位姿记录。第二条以 10 厘米体素比较本次回波与两份 FAST-LIO 实采记录，输出双向距离统计和叠图。真实点云保留采集时物体的位置。对比时按现有配准计算距离。另加 `--hall-tilt-25` 并指定单独的输出目录，即可对十二个主馆站位仰扫；`tilt_comparison.py` 可比较两次采集。

输入路径可用 `WURENYUAN_ASSET_ROOT` 指定。离线规划使用的 `maps/planning_surface.pcd` 是静态表面采样。以上采集命令通过 RTX 渲染产品和传感器回波生成另一份点云。
