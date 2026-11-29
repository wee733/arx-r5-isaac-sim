# 可选 MolmoAct2 策略

在单独的 LeRobot 环境检出代码提交 `712d75a8ae62b1ddb9219992ad10c118241eb13a`，按官方说明使用 `uv sync --locked --extra molmoact2` 安装。数据转换在独立副本上运行。模型直接预测当前安装座中的绝对末端位姿及手指位置，兼容本轮 PolicyRPC 动作契约。[官方训练接口](https://github.com/huggingface/lerobot/blob/712d75a8ae62b1ddb9219992ad10c118241eb13a/docs/source/molmoact2.mdx)

```bash
python -m training.optional_vla_wam.molmo --dataset "$DATASET" --stations "$STATIONS" --canary-report "$CANARY" \
  --weights "$MOLMO_HF_WEIGHTS" --output "$RUN" --horizon 16 --steps 10000 --gpus 2
python scripts/06_serve_policy.py --backend wam --factory training.optional_vla_wam.molmo:load \
  --checkpoint "$RUN/model/checkpoints/last/pretrained_model" --socket "$SOCKET" --horizon 16
```

训练需本机门控通过，并具备 MolmoAct2 离线基础权重。首轮服务器训练数组选用 GR00T。通过 06 启动策略后，所有后端使用相同 07 闭环评估入口。
