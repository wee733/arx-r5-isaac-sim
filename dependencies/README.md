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

批采在输出根缓存一份已验证的数值源。每个新进程从原始文件重新核对控制、父源和两类独立回放，随后校验数值注释的 SHA。多环境官方生成器读取 cuRobo profile 的 `shared_pool_size`，按环境绑定世界障碍和安装基座，并在工作空间交还前复制该环境的轨迹。B2 共享场馆回调用四对 RTX 产品为 24 个工位分时采集 wrist/ego 图像，记录每行的预期位姿、渲染器位姿和实际归属于该环境的像素数。

正式采集使用冻结镜像 `arx-autodata:a001a3eb1fa9-sim6.1-curobo`。交付镜像 `arx-autodata:983434ebb680-sim6.1-curobo` 由 Fork Dockerfile 从锁定的 NVIDIA Isaac Sim 6.1 基础镜像构建。CUDA 工具链与 cuRobo 原生编译层复用 BuildKit 缓存。镜像内通过 353 项 Fork 测试和 5 项插件测试，并完成双工位共享 cuRobo 工作空间规划、24 工位 56 次像素读回，以及对既有合格七维动作的独立物理回放。具体镜像 ID、加载的 GPU 动态库、两个运行环境的逐轴误差及原始收据见 `generated/redesign_20261129_172901/autodata/source_image_result.json`，完整命令见同目录的 `commands.json`。

## 按冻结批表生成训练轨迹

从已冻结训练顺序选取一组行写入 JSON 数组，每行完整保留 `source_id`、`seed`、`disturbance_m`、`coverage`。批表与源文件都要放在容器可读目录，输出根可跨批复用。以下命令一次执行采集、另一个进程的独立动作解码回放和统一数据审计。

```bash
bash tools/run_container.sh --output "$OUTPUT_ROOT" --exec /isaac-sim/python.sh \
  /workspaces/arx/scripts/03_run_autodata.py --gate "$GATE" --source "$SOURCE/episode.h5" \
  --stations "$STATIONS" --manifest /workspaces/arx/assets/workcells/fixed/manifest.json \
  --batch-plan "$BATCH_PLAN" --output /outputs/campaign
```

输出的每个工位目录保留 `episode.h5`、`result.json` 和通过采集后的 `wire_actions.npy`、`replay.json`、`replay.npz`。已完成的工位按既有元数据、来源和摘要继续验证。采集硬错误会中断批次，物理拒绝保留原始证据。每个批表的完整命令、通过和拒绝计数、工位分布及父源摘要写入 `campaign/batch_receipts/<批表 SHA-256>/{commands,audit}.json`。
