# B2 + ARX

Load `interface.usda` using the semantic bindings in `asset_spec.yaml`. The default prim is `/my_robot`. Both fingers are independently driven. The tool frame `R5a_ee` is intentionally meshless, as specified by the source URDF.

The position drives reproduce the active simulated leg, arm and finger actuator settings. Revolute gains were converted from Nm/rad and Nm s/rad to Nm/deg and Nm s/deg. The stiffness and damping values describe an initial simulated plant. No torque measurements were used.

The source URDF and its DAE/STL files are included here. The original converter output is archived at tag `archive/pre-clean-v22` under `legacy/robot_conversions/b2arx/` in the repository.
