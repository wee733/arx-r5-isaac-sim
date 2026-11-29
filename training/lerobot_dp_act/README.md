# 固定臂 ACT 配对实验

实验读取通过独立七维动作回放的 LeRobot v2.1 数据。每个时间步使用双相机图像与 13 维状态预测安装座坐标系中的绝对 XYZ、旋转向量和夹爪位置。采用 LeRobot 0.4.4 的 ACT、ResNet18、两层 Transformer 编码器，预测 16 个 30 Hz 动作，每次执行前 8 步。

从仓库根目录运行。以下变量分别指向本次运行目录和装有 LeRobot 0.4.4、PyTorch、torchvision、PyAV、PyArrow、OpenCV、safetensors 与本仓包的 Python。执行命令的宿主环境需要安装 `.[data]`。

```bash
python -m door_stack.data.coverage --campaign "$RUN/teacher/campaign" \
  --stations "$RUN/station-split.json" --order "$RUN/training-order.json" \
  --output "$RUN/coverage" --train-lists

python -m training.lerobot_dp_act.experiment --train-lists "$RUN/coverage/train-lists.json" \
  --stations "$RUN/station-split.json" --output "$RUN/canary" --act-python "$ACT_PYTHON"
```

窄覆盖与连续覆盖按正常/恢复分类匹配源数量、可采样帧数、优化器更新与随机种子。全部数据另训一组。先完成开发区的逐站位三重复。全量 ACT 达到预注册成功率才打开封存区。源码、权重、数据身份以及结果按条件落盘；逐回合保留双视图录像、120 Hz 臂速、开门事件与首次失败阶段。服务器使用 `all/dataset`、初始站位 JSON 和 `canary.json` 复核放行。
