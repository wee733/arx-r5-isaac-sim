# Third-party notices

Paths to historical model weights and ROS bringup below refer to the snapshot at `archive/pre-clean-v22`. The current branch distributes the assets and their original notices.

## Fine-tuned GR00T model

`models/groot-n17-b2arx-door/` contains derivative weights fine-tuned from
NVIDIA's `nvidia/GR00T-N1.7-3B`. Model weights remain subject to the complete
NVIDIA license distributed in that directory, including its non-commercial
research/evaluation restriction. They are not covered by the integration
code's Apache-2.0 license. See the model README for provenance and limitations.

Most original integration code in this repository is licensed under
Apache-2.0 as stated in the top-level `LICENSE` file. The robot descriptions,
meshes and door assets used for training-data generation are included under
`assets/`; their inclusion does not relicense third-party geometry or textures
under Apache-2.0. See `assets/README.md` for scope and provenance. NVIDIA Isaac Sim
software and NVIDIA Isaac ROS binaries are not redistributed.

## ARX R5A configuration

The following files are adaptations of configuration from
[`Isaac_Ros_CuMotion_ArxR5a`](https://github.com/wee733/Isaac_Ros_CuMotion_ArxR5a)
at commit `c85c2c7c84bb630f30f87904bebebbd83dddd2db`:

- `arx_r5_isaac_sim_bringup/urdf/r5a.isaac_sim.ros2_control.xacro`
- `arx_r5_isaac_sim_bringup/urdf/r5a.isaac_sim.urdf.xacro`
- `arx_r5_isaac_sim_bringup/config/initial_positions.yaml`
- `arx_r5_isaac_sim_bringup/config/moveit_controllers.yaml`
- `arx_r5_isaac_sim_bringup/config/ros2_controllers.yaml`

Those files retain the ARXrobotics/wee733 copyright and are distributed under
BSD-3-Clause. The complete terms are in `LICENSES/BSD-3-Clause.txt`.

The local ARX description snapshot, including geometry, SRDF, XRDF and cuMotion
URDF, is included in `assets/arx_r5a/`. The ROS bringup can still consume the
external description package configured in its environment.

## NVIDIA and MoveIt

`arx_r5_isaac_sim_bringup/launch/arx_r5a_isaac_sim.launch.py` is adapted from
NVIDIA's Isaac ROS cuMotion Isaac Sim launch example. Its source header retains
the NVIDIA Apache-2.0 notice and the complete Willow Garage/PickNik
BSD-3-Clause notice inherited from the MoveIt tutorial source.

The integration follows NVIDIA's versioned
[cuMotion MoveIt with Isaac Sim tutorial](https://nvidia-isaac-ros.github.io/v/release-4.5/concepts/manipulation/cumotion_moveit/tutorial_isaac_sim.html)
and the Isaac Sim 5.1 ROS 2 MoveIt sample architecture. Isaac Sim, Isaac ROS
cuMotion, ROS 2, MoveIt, and `topic_based_ros2_control` retain their respective
licenses.

`dependencies/ros.repos` pins but does not redistribute PickNik Robotics'
`topic_based_ros2_control`; its source remains under its upstream BSD-3-Clause
license when imported into a workspace.
