# Isaac Sim 运行环境

本实验使用 Isaac Sim 6.1、Isaac Lab、PhysX 和 cuRobo。AutoData、Arena、Lab 的提交和本地运行镜像名见 [autodata.lock.json](autodata.lock.json)。共享规划池来自 [AutoData soft fork](../third_party/AutoData)。

`bash dependencies/bootstrap.sh` 从随仓库分发的 bundle 初始化 AutoData，并按子模块指针检出 Arena 和 Lab。下载资产用 `git lfs pull`。容器内项目挂在 `/workspaces/arx`，实验输出在 `/outputs`，无人院共享资产从项目的本地符号链接只读挂载。

在新的 GPU 主机上，用 fork 的 Dockerfile 构建上面记录的镜像。项目已有镜像的运行示例见[实验日志](../docs/experiment_log.md)。
