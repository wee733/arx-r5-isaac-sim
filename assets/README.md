# 开门仿真资产

| 资产 | 入口 | 约定 |
|---|---|---|
| 固定基座 ARX R5A | [interface.usda](arx_r5a/interface.usda) · [asset_spec.yaml](arx_r5a/asset_spec.yaml) | 六臂关节、主动指与被动 Mimic 指。cuRobo 使用同包的 URDF 和 XRDF。 |
| 浮动 B2 + ARX | [interface.usda](b2arx_robot/interface.usda) · [asset_spec.yaml](b2arx_robot/asset_spec.yaml) | 浮动基座、12 个腿关节、6 个臂关节与两指。无几何的末端坐标系保留为空 Xform。 |
| 单扇圆旋钮门 | [interface.usda](door/interface.usda) · [asset_spec.yaml](door/asset_spec.yaml) | 旋钮行程 45°，锁舌行程 16 mm；结构与初始标定见 [门说明](door/README.md)。 |
| 无人院共享场馆 | [部署用规范](wurenyuan_asset_spec.yaml) · [工位配准](../configs/sim/wurenyuan_rect24.yaml) | 正式米制、Z 向上、场地中心坐标。Wurenyuan_Hybrid.usda 提供 NuRec 外观、地面和家具，adapters/hosted_physics.usda 供已有物理世界的宿主加载。 |
| 工位与照明 | [固定工位](workcells/fixed/manifest.json) · [浮动工位](workcells/floating/manifest.json) | 固定基座支撑、浮动机器人的接触地面、初始位姿与相机参数。浮动配对使用实际站稳后测得的安装座平面偏移。 |

本仓机器人和门通过相对 payload 引用几何、材质、实例与物理层。上游 URDF、网格和描述包仍在各自目录。历史整机转换件在 [legacy/robot_conversions](../legacy/robot_conversions)。机器人驱动单位及未辨识项在各资产规范中列出。

## 安装与检查

```bash
git lfs install
git lfs pull --include='assets/arx_r5a/**,assets/b2arx_robot/**,assets/door/**,assets/workcells/**'
```

整套无人院场馆来自[共享场馆发布](https://drive.google.com/drive/folders/1-QB0QXFAqlmKsxtB3ZyUw5BY12UhybPL)。本机符号链接为 `assets/wurenyuan`，其他安装位置可设置 `WURENYUAN_ASSET_ROOT`。将薄规范安装在正式场馆目录，保留原目录结构与 USD 内容。

```bash
export WURENYUAN_ASSET_ROOT="$(realpath assets/wurenyuan)"
install -m 644 assets/wurenyuan_asset_spec.yaml "$WURENYUAN_ASSET_ROOT/asset_spec.yaml"
mkdir -p generated/asset_qc
bash tools/run_container.sh --output generated/asset_qc --exec /isaac-sim/python.sh \
  tools/validate_asset.py assets/{door,arx_r5a,b2arx_robot}/asset_spec.yaml \
  "$WURENYUAN_ASSET_ROOT/asset_spec.yaml" --report /outputs/validate.json
```

校验逐层解析相对依赖、检查内部引用和资产语义，随后独立加载每个包并执行 120 Hz PhysX 步进，从 PhysX 回读各刚体位姿。场馆资产可用 [door_stack.sim.scenes.venue_3dgs](../src/door_stack/sim/scenes/venue_3dgs.py) 绑定到预注册工位。

ARX 资产来源和许可证见 [package.xml](arx_r5a/package.xml)。第三方网格、贴图和场馆沿用各自的授权。
