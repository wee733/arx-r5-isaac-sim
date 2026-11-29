# AutoData Fork 与门任务增广

主仓的 Git 子模块固定 NVIDIA AutoData 的独立开发分支。分支包含源信号、位姿扰动、逐步记录、障碍物同步、像素验证和构建环境的通用修复。门模型、抓偏恢复与训练工位约束由主仓的 `src/door_stack` 提供。

## 恢复与运行环境

在干净的父仓库根目录运行以下命令。Fork 的完整 Git 历史随 `dependencies/autodata-fork.bundle` 交付。首次初始化 Arena 和 Isaac Lab 需要对应上游仓库，已有本地镜像可用 Git 的 `url.<local>.insteadOf` 映射。源示例另用 `--with-lfs` 下载。镜像从头构建需要 NVIDIA 基础镜像与 Dockerfile 中的依赖源。

```bash
bash dependencies/bootstrap.sh
python3 dependencies/verify_pins.py --require-checkout --strict-clean
bash tools/run_container.sh --build-only
bash tools/run_container.sh --exec /isaac-sim/python.sh -c 'import autodata_core, door_stack; print(autodata_core.__file__, door_stack.__file__)'
```

`dependencies/autodata.lock.json` 固定 Fork、Arena、Lab 和镜像标签。每次提升 Fork 版本都应更新 bundle、lock 与父仓库 gitlink，并重建镜像。门业务插件使用官方 `--external_callback door_stack.autodata_plugin.register:register` 注册 Gym 和 cuRobo 配置。通用生成器接受 `--step_hooks module:factory` 加载本次观测的专家和 PhysX 读数。

## 从已验收的训练源生成新工位

02 生成独立的源目录，含 `episode.h5`、`wire_actions.npy`、`result.json`、`replay.json` 与 `replay.npz`。03 要求控制门控中 `controller` 与输入录制一致，`source_hdf5_sha256` 绑定该源，`normal_replay` 与 `recovery_replay` 指向两次独立回放的 JSON（相对于 gate 文件）；两个对应的 `*_passed` 值均为真。03 校验原始轨迹中的控制条件、速度、开角、恢复幅度、动作文件格式、SHA 和解码值，再通过 AutoData 的数据池、源选择和门参考系变换获得目标预抓位。此后由同一反馈专家接触、解锁、拉门与保持。

在 shell 中将路径设置为容器可读路径，输出放在 `/outputs` 或 `--output` 挂载目录。目标必须是另一个预登记训练工位。

```bash
bash tools/run_container.sh --output "$OUTPUT_ROOT" --exec /isaac-sim/python.sh \
  /workspaces/arx/scripts/03_run_autodata.py --gate "$GATE" --source "$SOURCE/episode.h5" \
  --stations "$STATIONS" --manifest "$MANIFEST" --source-id "$TARGET" --seed "$SEED" \
  --output "/outputs/augmented-$TARGET"
```

03 保存在 `source.json` 中的源审计、`source.hdf5` 中的数值注释与 `commands.json` 中的子进程参数。目标 `candidate/episode.h5` 中 `source_id` 和 `station_offset` 是目标身份与实测配置，`parent_sources_json` 和 `parent_episode_sha256` 对应原始示范。生成后新进程执行七维模型输入解码并独立物理回放。输出和失败诊断均保留。只有严格回放通过且经数据审计的片段才能进入 LeRobot 导出。

本次本机验证命令、Junit、离线恢复日志与真实 RTX 探针在 `generated/redesign_20261129_172901/autodata/`。
