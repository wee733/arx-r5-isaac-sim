# 开门实验日志

## 2026-12-06 首轮

环境为本地 RTX 5090、Isaac Sim 6.1、PhysX CPU、双路 RTX RGB 和 cuRobo CUDA。物理频率 120 Hz，控制频率 30 Hz。配置见 [fixed.yaml](../configs/workcell/fixed.yaml) 和 [pool.yaml](../configs/autodata/pool.yaml)。实验记录按实际运行追加。

```bash
run=generated/clean_round1
bash dependencies/run_container.sh --output "$run" --exec /isaac-sim/python.sh scripts/01_collect_planner_seeds.py --output /outputs/seeds
bash dependencies/run_container.sh --output "$run" --exec /isaac-sim/python.sh scripts/02_amplify_with_autodata.py --seeds /outputs/seeds --output /outputs/skillgen
```
