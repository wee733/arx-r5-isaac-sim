# Fixed-base ARX R5A

Load `interface.usda` using the semantic bindings in `asset_spec.yaml`. The package reproduces the composed robot used by the fixed-base October 18 PhysX baseline, including its placement interface, original simulated joint drive values, passive second-finger Mimic constraint and wrist camera on link6. The task configuration owns the robot placement.

The model uses Isaac Sim's standard OmniPBR MDL library. The URDF, XRDF, mesh files and ROS description package are the project source inputs. The position drive defaults remain uncalibrated.
