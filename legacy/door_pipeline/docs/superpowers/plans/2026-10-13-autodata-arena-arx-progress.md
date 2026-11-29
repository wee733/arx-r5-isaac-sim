# AutoData ARX 实施进度 — 2026-10-13

计划：[2026-10-13-autodata-arena-arx.md](2026-10-13-autodata-arena-arx.md)。当前分支 `codex/autodata`；没有 commit、push、依赖安装或新容器启动。

用户本轮授权：前三项设计修正后开始实施。设计已改为非 Mimic Arena、最终化接受口径、规划关节 passthrough，并补齐 physics callback、ProxyArray／XYZW、实际夹爪碰撞模型、只读参考源码挂载与 CLI 胶水边界。

## 已完成的实现与检查

- Task 1 接入代码：真实官方 EmbodimentAdapter、Datastream、MotionPlannerBase 和 SkillGen subclass；精确关节目标与冻结实测夹爪、设备／env局部坐标、0噪声、终态资格。正式 cuRobo 接口仍有6项待容器验证。
- Task 2 接入代码：普通 Arena builder、可复制 USD、每env Camera/contact、领域累计QC与独立reset。Factory尚未实际调用；不能把源码接口复核当作Arena构造成功。
- Task 3 入口代码：直接导入官方 DataGenerator/env_loop，`generate(export_demo=False)`后finalize；统一停止future避免batch少槽等待；失败manifest、actions-only轨迹定义、公开demo_ids、HDF5对应关系、导出错误传播。外部容器wrapper提供固定源码首次bootstrap和手动启动命令。
- 静态 K001 资产包：`generated/door_autodata/assets_k001_20261013_final/manifest.json`。保留602个robot/door physics／PhysX／drive属性，6个纹理转相对路径；mimic／joint／material target可解析。对应源场景导出64个规划cuboids。
- K001 source预检：1360帧7D动作，knob起点406、终止信号1359；只证明schema和信号，不证明新运行物理。
- 独立审阅发现并修复：只读runtime挂载与entrypoint冲突、结束时batch停滞、reset-only伪episode、取消时导出错误吞掉、QC sidecar与HDF5无法对应。额外加固冻结实测夹爪与source first-grip不同的契约。

集中验证命令：

```bash
PYTHONPATH=/tmp/arx-autodata-design-20261013:/home/lbz/workspace/arx-r5-isaac-sim \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
generated/runtime/isaac61/.venv/bin/python -m pytest tests/autodata -q
python3 -m compileall -q arx_door/autodata scripts/door/autodata
bash -n scripts/door/autodata/run_container.sh
```

结果：**62 passed、6 skipped**；编译／shell语法检查通过。跳过项为正式planner接口依赖cuRobo容器，没有用假的基类补齐。纯测试中使用真实AutoData类和真实CPU ProxyArray，但没有physics stepping／CUDA solving。

## 仍需运行的节点

- 官方固定Arena／Lab源码尚未初始化到运行目录，Docker cuRobo镜像尚无。预检产物：`generated/door_autodata/preflight_20261013.json`。
- 依照上游容器手动启动要求，用户运行 `scripts/door/autodata/README.md` 的单个bootstrap/start命令。随后才在正式容器验证native CUDA13 worker与单环境真实生成。
- 单环境源profile、抓持／解锁／接触、相机录制、官方HDF5验收；失败保留原因，不降低2N/>29门槛制造成功。
- 四环境复位与碰撞隔离、不同腕图来源、网格总览和吞吐／峰值资源测量。
- edge_regrasp迁移、16环境规模评估与LeRobot新schema导出在单环境物理节点后继续。

当前没有新生成的正式数据、物理成功episode、四机械臂录像或吞吐结果。历史主README推荐流程不切换；原staged diff仍保持，执行期间两个主README有其它更新，未回退它们。
