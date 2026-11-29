# ARX R5A cuMotion Simulation for Isaac Sim

[![CI](https://github.com/wee733/arx-r5-isaac-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/wee733/arx-r5-isaac-sim/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
![Isaac Sim 5.1 / 6.1](https://img.shields.io/badge/Isaac_Sim-5.1%20%7C%206.1-76B900?logo=nvidia&logoColor=white)
![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros&logoColor=white)
![cuMotion GPU Planning](https://img.shields.io/badge/cuMotion-GPU_Planning-76B900)
![AutoData Door Data](https://img.shields.io/badge/AutoData-Door_Data-0078D4)

<p align="center">
  <img src="pictures/arx.png" alt="ARX R5A simulation shown in RViz and Isaac Sim 5.1" width="100%">
</p>

*ARX R5A simulation shown in RViz and Isaac Sim 5.1.*

[中文](README.md) · [AprilTag pick-and-place demo](docs/ros/apriltag-pick-place-demo.md) ·
[Architecture](docs/ros/architecture.md) · [Model validation](docs/ros/model-validation.md)

**AutoData: [pinned dependencies and layout](dependencies/README.md) → [generation guide](scripts/door/autodata/README.md).**
Door-data augmentation runs AutoData's official generator from the `third_party/AutoData` submodule.
This repository only supplies the extension points it asks for: the door environment (`arx_door/envs/`),
extensions (`arx_door/autodata/`) and descriptor YAMLs (`configs/autodata/`). Three rounds of 24 environments
in a shared, uncropped 3DGS + mesh scene yielded 62 accepted and independently replayed augmentations.
Together with 10 expert seeds, the dataset contains 72 episodes (56 train / 16 held out by source).
The [final GR00T N1.7 model](models/groot-n17-b2arx-door/README.md) is stored with Git LFS after
10,000 steps of full-model fine-tuning. Policy closed-loop evaluation remains pending.
See the [training and release guide](scripts/door/training/README.md).
Robot and door assets in `assets/` (`arx_r5a/` arm, `b2arx_robot/` B2 with arm, `door/`)
are versioned, including URDF/XRDF, USD layers, meshes and door textures. See the
[asset download guide](assets/README.md). The Wurenyuan simulation entries use the shared final venue mounted at `assets/wurenyuan/`. Historical demonstrations and training runs remain in `generated/`.

**新电脑迁移请先阅读 [迁移与恢复手册](docs/migration.md)。**

This repository is the simulation companion to
[`Isaac_Ros_CuMotion_ArxR5a`](https://github.com/wee733/Isaac_Ros_CuMotion_ArxR5a).
It connects an ARX R5A articulation in Isaac Sim 5.1 to MoveIt 2 and NVIDIA
cuMotion through `ros2_control`. RViz uses the MoveIt cuMotion planning
plugin; the automatic pick-and-place tree calls the cuMotion action directly
and uses MoveIt for trajectory execution:

```text
cuMotion / MoveIt FollowJointTrajectory
  -> ros2_control TopicBasedSystem
  -> /isaac_joint_commands
  -> Isaac Sim articulation
  -> /isaac_joint_states
  -> ros2_control / MoveIt
```

Earlier simulation runs validated the base control loop: cuMotion
**Plan / Execute** succeeds in RViz, both the manipulator
`FollowJointTrajectory` and gripper `GripperCommand` actions return
`SUCCEEDED`, and joint states continuously return from Isaac Sim to MoveIt.
Camera publishing, TF, and AprilTag perception are verified on the authored
USD. The only eye-to-hand entry is the ZED X fixed in front of ARX; the D455 is
attached to `link6` and is the eye-in-hand entry. On 2026-07-24, `/R5a` was
permanently authored at `(-0.4, 0.0, 0.37) m`, placing the current source at
approximately `base_link (0.741, -0.180, -0.169) m`. This new workcell pose
still requires a fresh end-to-end cuMotion pick-and-place acceptance run. The
2026-07-23 `INVERSE_KINEMATICS_FAILURE` was measured with the previous robot
root pose.

The tested baseline is Ubuntu 24.04, ROS 2 Jazzy, Isaac ROS 4.5, cuMotion 4.5,
and Isaac Sim 5.1.0 installed in a conda environment named `isaaclab`.

`joint1` through `joint6` form the `manipulator` planning group. `joint7` is
the commanded gripper-controller joint. `joint8` is not an independent
controller DOF; TopicBasedSystem mirrors the `joint7` position into the eighth
transport command so both articulation fingers receive a drive target.

## Door-opening process examples

These phase sheets show two door-opening behaviors from Isaac Sim 6.1
PhysX replays recorded on 2026-10-02, using wrist and overview views.
Human review of the corresponding demonstrations remains pending.

<!-- Source: generated/door_skillgen/validated61_texture_edge0_20261002/angle_p000_0/semantic_review/completion_extra_phase_sheet.jpg -->
![Wrist and overview phase sheet for door-edge regrasp](pictures/door-edge-regrasp.jpg)

*Door-edge regrasp: approach → knob grasp → unlock → initial opening → transfer to the door edge → final opening.*

<!-- Source: generated/door_skillgen/validated61_geometry_knob_m30_20261002/visual_seed_2/angle_m030_0/semantic_review/completion_extra_phase_sheet.jpg -->
![Wrist and overview phase sheet for continuous knob grasp](pictures/door-knob-hold.jpg)

*Continuous knob grasp with a green door at −30°: grasp, unlock, initial opening, and final opening while holding the knob.*

## Repository responsibilities

| Repository | Responsibility |
|---|---|
| NVIDIA `isaac_ros_manipulation` | Upstream messages/actions, object selection, the Multi-Object Pick-and-Place behavior-tree implementation, cuMotion/MoveIt integration, and reusable manipulation servers. |
| `isaac_ros_manipulation_arx_r5a` | Connects the upstream workflow to ARX R5A bringup and provides the AprilTag object server and robot adapters. Its model dependency comes from [`Isaac_Ros_CuMotion_ArxR5a`](https://github.com/wee733/Isaac_Ros_CuMotion_ArxR5a). |
| This `arx-r5-isaac-sim` repository | Owns only the Isaac Sim workcell, RGB-D camera, ROS 2 bridge, TopicBasedSystem loop, and simulation-specific parameters that must not alter the real-robot configuration. |

URDF, SRDF, XRDF, meshes, and MoveIt configuration remain in the ARX model
repository. The upstream behavior-tree implementation, standard action types,
and cuMotion interfaces are unchanged; this repository only overrides grasp
and approach/retract parameters for the tabletop geometry.

## Prerequisites and source layout

You need an NVIDIA GPU, a working Isaac ROS 4.5 environment, `conda`, and the
`isaaclab` environment containing the Isaac Sim Python package. Verify the
latter in a clean host terminal:

```bash
conda activate isaaclab
python -c 'import isaacsim; print(isaacsim.__file__)'
```

The commands below match the layout used for the verified run:

```text
~/workspace/
├── isaac_ros_source/
│   ├── install/                         # NVIDIA Isaac ROS manipulation overlay
│   ├── arx-r5-isaac-sim/
│   ├── isaac_ros_manipulation_arx_r5a/ # ARX manipulation overlay
│   ├── topic_based_ros2_control/
│   └── isaac_ros_manipulation/arx-r5-moveit/
└── arx_r5_sim_ws/
    ├── build/
    ├── install/
    └── log/
```

The ARX meshes, URDF, SRDF, XRDF, and MoveIt configuration stay in the
`arx-r5-moveit` checkout instead of being duplicated here. Existing checkouts
can be kept; the commands below create any missing repositories and pin the
ARX adapter, model, and TopicBasedSystem revisions used for the verified run:

```bash
export ISAAC_ROS_SRC="$HOME/workspace/isaac_ros_source"
export SIM_REPO="$ISAAC_ROS_SRC/arx-r5-isaac-sim"
export ARX_MANIP_REPO="$ISAAC_ROS_SRC/isaac_ros_manipulation_arx_r5a"
export ARX_REPO="$ISAAC_ROS_SRC/isaac_ros_manipulation/arx-r5-moveit"
export TOPIC_SRC="$ISAAC_ROS_SRC/topic_based_ros2_control"

mkdir -p "$ISAAC_ROS_SRC/isaac_ros_manipulation"
[[ -d "$SIM_REPO/.git" ]] || \
  git clone https://github.com/wee733/arx-r5-isaac-sim.git "$SIM_REPO"
[[ -d "$ARX_MANIP_REPO/.git" ]] || \
  git clone https://github.com/wee733/isaac_ros_manipulation_arx_r5a.git "$ARX_MANIP_REPO"
[[ -d "$ARX_REPO/.git" ]] || \
  git clone https://github.com/wee733/Isaac_Ros_CuMotion_ArxR5a.git "$ARX_REPO"
[[ -d "$TOPIC_SRC/.git" ]] || \
  git clone https://github.com/PickNikRobotics/topic_based_ros2_control.git "$TOPIC_SRC"

git -C "$ARX_MANIP_REPO" checkout 37ccc2dfa928a1bb66da6b83934c351990734dbe
git -C "$ARX_REPO" checkout v0.3.0
git -C "$TOPIC_SRC" checkout 6bd8d55e1c4ad3188770fe5c8b93b942bcede4a2
```

For another checkout layout, only the source variables below need to change.

## Build

Enter the Isaac ROS environment first:

```bash
isaac-ros activate
```

Then run the following commands inside the shell opened by `isaac-ros`:

```bash
source /opt/ros/jazzy/setup.bash

export ISAAC_ROS_SRC="$HOME/workspace/isaac_ros_source"
export ARX_MANIP_REPO="$ISAAC_ROS_SRC/isaac_ros_manipulation_arx_r5a"
export ARX_SIM_WS="$HOME/workspace/arx_r5_sim_ws"
export TOPIC_SRC="$ISAAC_ROS_SRC/topic_based_ros2_control"
export ARX_MOVEIT="$ISAAC_ROS_SRC/isaac_ros_manipulation/arx-r5-moveit"
export ARX_DESC="$ARX_MOVEIT/isaac_ros_manipulation_arx_r5a_robot_description"
export SIM_REPO="$ISAAC_ROS_SRC/arx-r5-isaac-sim"
export SIM_SRC="$SIM_REPO/arx_r5_isaac_sim_bringup"

# The upstream Isaac ROS manipulation workspace must already be built.
source "$ISAAC_ROS_SRC/install/setup.bash"

cd "$ARX_MANIP_REPO"
colcon build \
  --symlink-install \
  --packages-up-to isaac_ros_manipulation_arx_r5a_bringup
source install/setup.bash

mkdir -p "$ARX_SIM_WS"
cd "$ARX_SIM_WS"
colcon build \
  --symlink-install \
  --cmake-clean-cache \
  --allow-overriding isaac_ros_manipulation_arx_r5a_robot_description \
  --base-paths "$TOPIC_SRC" "$ARX_DESC" "$SIM_SRC" \
  --packages-up-to arx_r5_isaac_sim_bringup \
  --cmake-args -DBUILD_TESTING=OFF

source install/setup.bash

ros2 pkg prefix isaac_ros_manipulation_arx_r5a_bringup
ros2 pkg prefix topic_based_ros2_control
ros2 pkg prefix isaac_ros_manipulation_arx_r5a_robot_description
ros2 pkg prefix arx_r5_isaac_sim_bringup
```

The adapter build should finish two packages, and the simulation build should
finish three packages. The deprecation
warning from `topic_based_ros2_control` and the setuptools message about
listing Git files are non-blocking. Keep `-DBUILD_TESTING=OFF`; otherwise that
upstream package requests the optional `ros_testing` dependency.
`--cmake-clean-cache` also removes cache left by a previous failed configure.
`--allow-overriding` explicitly selects the local description pinned to
`v0.3.0` over any package with the same name in the Isaac ROS underlay.
The ARX bringup prefix should resolve under `$ARX_MANIP_REPO/install`; the
other three package-prefix checks should resolve under `$ARX_SIM_WS/install`.

### AprilTag demo runtime dependencies

Install these packages for the Jazzy/Isaac ROS shell. They do not belong in
the conda `isaaclab` environment:

```bash
sudo apt update
sudo apt install \
  ros-jazzy-isaac-ros-apriltag \
  ros-jazzy-isaac-ros-cumotion-object-attachment \
  ros-jazzy-py-trees \
  ros-jazzy-py-trees-ros
```

An unpacked ROS overlay under `/tmp` was used during dependency diagnosis.
Such an overlay has no durable setup contract and may disappear after a reboot
or cleanup; it is not a reproducible installation. Use the packages above or
an equivalent source-built workspace, then validate from a fresh shell.

## Run

Use two terminals. Start Isaac Sim first, wait for the robot articulation and
ROS topics to be created, and then start MoveIt/cuMotion. Both terminals must
use `ROS_DOMAIN_ID=25` and `RMW_IMPLEMENTATION=rmw_fastrtps_cpp` unless both
values are deliberately overridden together.

### Terminal 1: Isaac Sim in conda `isaaclab`

Open a **new host terminal**, activate only conda `isaaclab`, and run only
Isaac Sim there. Do not source `/opt/ros/jazzy`, and do not start this process
inside the Isaac ROS shell: Isaac Sim 5.1 uses Python 3.11, whereas system
Jazzy can inject Python 3.12 modules into `PYTHONPATH`.

If `~/.bashrc` sources ROS automatically, `conda activate` does not undo those
exports. Start a shell without startup files first:

```bash
bash --noprofile --norc
source /home/lbz/miniforge3/etc/profile.d/conda.sh
conda activate isaaclab
unset PYTHONPATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH
unset ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION LD_LIBRARY_PATH
```

```bash
conda activate isaaclab

export ISAAC_ROS_SRC="$HOME/workspace/isaac_ros_source"
export SIM_REPO="$ISAAC_ROS_SRC/arx-r5-isaac-sim"
export ARX_MOVEIT="$ISAAC_ROS_SRC/isaac_ros_manipulation/arx-r5-moveit"
export ARX_DESC="$ARX_MOVEIT/isaac_ros_manipulation_arx_r5a_robot_description"
export ISAAC_SIM_PYTHON="$CONDA_PREFIX/bin/python"
export ARX_R5_DESCRIPTION_SHARE="$ARX_DESC"
export ROS_DOMAIN_ID=25
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

"$ISAAC_SIM_PYTHON" -c 'import isaacsim; print(isaacsim.__file__)'
cd "$SIM_REPO"
./scripts/ros/run_isaac_sim.sh
```

The script locates the Isaac Sim installation from the selected Python and
adds its bundled Jazzy ROS bridge libraries automatically. A healthy startup
reports `/R5a/root_joint`, joints `joint1` through `joint8`, and the
`/isaac_joint_states` and `/isaac_joint_commands` topics.

For a headless session, add `--headless`:

```bash
./scripts/ros/run_isaac_sim.sh --headless
```

### Terminal 2: cuMotion, MoveIt, ros2_control, and RViz

Open another terminal, do not activate conda `isaaclab`, and enter the Isaac
ROS environment:

```bash
isaac-ros activate
```

Then run inside that shell:

```bash
source /opt/ros/jazzy/setup.bash

export ARX_SIM_WS="$HOME/workspace/arx_r5_sim_ws"
export ROS_DOMAIN_ID=25
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

source "$ARX_SIM_WS/install/setup.bash"
ros2 launch arx_r5_isaac_sim_bringup \
  arx_r5a_isaac_sim.launch.py \
  start_cumotion:=True \
  start_rviz:=True
```

Wait until the joint-state broadcaster, manipulator controller, and gripper
controller are active and MoveIt reports that planning can begin.

## Plan and execute in RViz

In the **MotionPlanning** panel, select:

- Planning Group: `manipulator`
- Planning Pipeline: `isaac_ros_cumotion`
- Planner ID: `cuMotion`

Move the interactive end-effector marker to a reachable pose, click **Plan**,
then click **Execute**. The motion should appear in Isaac Sim while joint
states continuously return to MoveIt.

## Authored-USD dual-camera manipulation demo

The committed `assets/scenes/arx_sim.usd` provides two mutually exclusive
perception entries. Both reuse the same Isaac ROS manipulation servers,
upstream Multi-Object Pick-and-Place behavior tree, cuMotion, MoveIt, and
ros2_control after perception.

The LFS asset is the current authored workcell USD (SHA-256
`864be889853dd6829d3100352599b31a1fdb55ec41d7172d871dcf0511ebbcbc`). Its
`/R5a` root translation is permanently stored as `[-0.4, 0.0, 0.37]`; the ZED
X mount translation relative to `base_link` remains `[0.28, 0.0, -0.02]`.
Runtime treats this file as a read-only source layer and writes temporary
physics patches into an anonymous session layer.

| Mode | Mount | Image | Rectified intermediate | cuAprilTag raw | Manipulation input |
|---|---|---|---|---|---|
| ZED X eye-to-hand | Fixed to authored `base_link` (in front of ARX) | `/zed_x/left/image_raw` | `/zed_x/apriltag/image_rect`, `/zed_x/apriltag/camera_info_rect` | `/zed_x/tag_detections_raw` | `/zed_x/tag_detections` |
| D455 eye-in-hand | Fixed to the moving `link6` | `/d455/color/image_raw` | `/d455/apriltag/image_rect`, `/d455/apriltag/camera_info_rect` | `/d455/tag_detections_raw` | `/d455/tag_detections` |

The ZED X position and orientation come exactly from the USD scene you authored
in Isaac Sim. It is in front of the ARX workcell. The current root pose is
permanently stored in the asset; runtime does not move the camera, reorient the
robot, or override `/R5a`.

Both modes use the official
`nvidia::isaac_ros::apriltag::AprilTagNode` with the CUDA/cuAprilTag backend.
Its original IDs, corners, and poses remain available on the profile's
`*_raw` topic. Small planar tags can produce an ambiguous low-pixel PnP pose,
so a simulation-side pose refiner re-solves the official corners with the
exact-stamp rectified image, CameraInfo, `cornerSubPix`, and OpenCV
IPPE_SQUARE. It converts only a small ROI around the four corners, preserves
the ID, corners, frame, and original timestamp, and publishes the result on
the non-raw manipulation topic. A missing/invalid matching image, failed
solve, or reprojection error above `2 px` drops that detection from the
refined stream instead of interleaving a native pose. The official output
remains intact on `*_raw`. The downstream ARX object adapter then uses that
unchanged image timestamp to transform the pose into `base_link`.

Both simulator wrappers directly use the permanently authored
`/R5a = [-0.4, 0.0, 0.37]`. There is no runtime robot-root override or alternate
front-demo layout. ZED, D455, objects, targets, and the rest of the environment
retain their authored USD relationships. Runtime changes are confined to the
anonymous USD session layer: physics, materials, collision settings, and
camera projection attributes needed by the ROS bridge. They never modify
`assets/scenes/arx_sim.usd`. Camera vertical aperture is normalized in that
session layer to match the selected output size.

The authored profiles load the tabletop and four legs as five static collision
objects through the official cuMotion Static Planning Scene Server. Isaac ROS
4.5's `.scene` parser hard-codes their headers to `world`, although this file's
numeric poses are intentionally expressed in `base_link`. The raw message is
therefore isolated on `/cumotion/static_planning_scene_raw`; the ARX frame
adapter publishes the normalized canonical scene on `/planning_scene`, which
is the topic consumed by MoveIt and the behavior tree.

The placement goal is not a hard-coded world pose. At each tag 1 detection's
own timestamp, the goal client obtains the camera TF and applies the
tag-relative `link6_offset_in_tag: [0, 0, -0.315]`. Of that distance, `205 mm`
is the top-grasp distance from `link6` to the block center, `75 mm` is the block
half-height, and the remaining `35 mm` is clearance above the detected plane.
The diagnostic sequence was `-0.280 m`/`0 mm`, then `-0.295 m`/`15 mm` which
still failed, followed by `-0.315 m`/`35 mm`, which passed the earlier local
clearance diagnostic. That result is not an end-to-end acceptance of the new
permanent root pose. The explicit engineering budget is the Object Attachment
`max_overshoot` of `10 mm`, the
XRDF attached-object buffer of `2 mm`, a `10 mm` PnP depth-error allowance,
and a `5 mm` safety margin: `27 mm` total with `8 mm` remaining. A lower goal
can therefore have a valid kinematic IK solution while cuMotion correctly
returns `INVERSE_KINEMATICS_FAILURE` for collision with the static tabletop.

Tag 1 must provide five consecutive exact-time samples transformed into
`base_link`. The client takes a component-wise median and requires the maximum
pairwise Euclidean spread across the full window to be at most `10 mm`, so a
`20 mm` depth swing is rejected. Target loss or a simulation-clock rewind
clears the window. `drop_pose_ttl_sec` defaults to `0.5 s`,
`drop_pose_max_translation_spread_m` to `0.01 m`, and the object-server cache
TTL is `2.0 s`.

Because the upstream tree continuously calls `/get_objects`, authored mode
admits discovery only inside the `base_link` source zone
`[0.65, -0.30, -0.25] .. [0.85, -0.08, -0.10] m`. This prevents a placed block
from starting a second cycle. It gates only `/get_objects`; it does not alter
the active task's `/get_object_pose` cache or freshness semantics.

### ZED X: fixed eye-to-hand

Terminal 1, in a clean conda `isaaclab` environment:

```bash
conda activate isaaclab
export ROS_DOMAIN_ID=25
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
cd "$HOME/workspace/isaac_ros_source/arx-r5-isaac-sim"
./scripts/ros/run_zedx_sim.sh
```

Terminal 2, inside the `(isaac-ros)` shell; disable automatic motion on the
first run:

```bash
export ROS_DOMAIN_ID=25
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
cd "$HOME/workspace/isaac_ros_source/arx-r5-isaac-sim"
./scripts/ros/run_zedx_demo.sh auto_start:=False
```

Read-only acceptance check:

```bash
./scripts/ros/check_ros_graph.sh --zedx
```

The authored USD has verified ZED X image, CameraInfo, TF, and official CUDA
cuAprilTag perception, with the camera remaining in front of ARX. After the
permanent root move, the source ground truth is approximately
`base_link (0.741, -0.180, -0.169) m`; cuMotion, contact, attachment, transport,
and placement must be accepted again. The old
`base_link (0.892, -0.180, -0.173) m` pose returned
`INVERSE_KINEMATICS_FAILURE` on 2026-07-23 and does not establish reachability
for the current asset.

### D455: wrist-mounted eye-in-hand

Stop the previous Isaac Sim process first so exactly one node publishes
`/clock`. Terminal 1:

```bash
conda activate isaaclab
export ROS_DOMAIN_ID=25
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
cd "$HOME/workspace/isaac_ros_source/arx-r5-isaac-sim"
./scripts/ros/run_d455_sim.sh
```

Terminal 2, inside the `(isaac-ros)` shell:

```bash
export ROS_DOMAIN_ID=25
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
cd "$HOME/workspace/isaac_ros_source/arx-r5-isaac-sim"
./scripts/ros/run_d455_demo.sh auto_start:=False
```

`run_d455_sim.sh` initializes the arm at a retained D455 startup joint seed:
`[-1.3919817209, 1.8859872818, 0.5746622086, -0.6957563162, -0.6273930669, -1.9993159771, 0.044, 0.044]`,
ordered as `joint1..joint8`. It keeps the Isaac Sim and ros2_control startup
states consistent. This seed has not yet completed end-to-end acceptance with
the new permanent robot-root pose; the previous root pose's
`INVERSE_KINEMATICS_FAILURE` must not be reused as the current conclusion.
ros2_control uses the corresponding eight startup values, with `joint8` equal
to `joint7`.
TopicBasedSystem continues to mirror the `joint7` command into `joint8`; no
controller exposes it as a second gripper DOF.
`link6 -> d455_color_optical_frame` is a fixed mount edge,
while `base_link -> link6` changes with `/joint_states`. Both the source object
and destination tag asynchronously wait for the exact-time TF at each
detection's original timestamp; neither falls back to the latest wrist pose.

This per-frame dynamic TF lookup provides timestamp-correct perception; it is
not continuous visual servoing. The adapter filters and caches a stable pose in
`base_link`. Once the behavior tree starts, cuMotion plans and executes against
that pose rather than continuously replanning from every camera frame while
the arm moves.

Read-only acceptance check:

```bash
./scripts/ros/check_ros_graph.sh --d455
```

After perception, TF, controllers, and planning services pass inspection,
remove `auto_start:=False` to send one automatic pick-and-place task. Do not
mix the ZED simulator command with the D455 ROS script or start both
manipulation graphs at once.

Authored demos default to `quiesce_on_terminal:=True`. Once the official action
reaches a terminal result, the wrapper pauses only the behavior-tree timer;
the action server and executor remain alive so the result is delivered, while
the tree no longer repeats discovery at 100 Hz. Set
`quiesce_on_terminal:=False` to retain upstream continuous ticking, or restart
the ROS demo for another one-shot task.

## Verify the ROS bridge and controllers

Run these commands in Terminal 2 while both launch processes are active:

```bash
export ISAAC_ROS_SRC="$HOME/workspace/isaac_ros_source"
export SIM_REPO="$ISAAC_ROS_SRC/arx-r5-isaac-sim"
export ROS_DOMAIN_ID=25
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp

"$SIM_REPO/scripts/ros/check_ros_graph.sh"
ros2 topic hz /isaac_joint_states
ros2 topic hz /isaac_joint_commands
ros2 topic echo /isaac_joint_states --once
```

The check succeeds only when the expected topics and actions exist and these
controllers are `active`:

- `joint_state_broadcaster`
- `manipulator_controller`
- `gripper_controller`

The script is a read-only health check; it does not plan or move the robot.
`/isaac_joint_states` should publish continuously, while
`/isaac_joint_commands` normally has traffic only during trajectory
execution. No rate output before clicking **Execute** is therefore expected.

## Common messages

| Message or symptom | Meaning / action |
|---|---|
| `listing git files failed - pretending there aren't any` | A non-blocking setuptools file-listing message with external `--base-paths`; the package is fine if it finishes. |
| `TopicBasedSystem::on_init ... deprecated` | An upstream Jazzy compatibility warning that does not prevent execution. |
| `ros_testing` cannot be found | The full `-DBUILD_TESTING=OFF` argument did not reach CMake; rerun the complete build command without splitting a path across lines. |
| `PYTHONPATH contains Python 3.12` | The Isaac Sim terminal was polluted by system Jazzy. Open a clean terminal and activate only `conda isaaclab`; if `~/.bashrc` sources `/opt/ros/jazzy/setup.bash`, move that command to the ROS terminal instead. |
| `LD_LIBRARY_PATH contains a ROS installation` | The Isaac Sim terminal inherited ROS shared-library paths. In a clean Isaac Sim shell, run `unset LD_LIBRARY_PATH` before starting the scene. |
| `No 3D sensor plugin(s) defined for octomap updates` | Expected for the current stage because Nvblox/ESDF is not enabled. |

## Repository structure

```text
arx-r5-isaac-sim/
├── arx_r5_isaac_sim_bringup/  # ROS package, launch, control, and simulation code
├── arx_door/                   # Door-opening data pipeline library (see docs/pipeline.md)
├── scripts/
│   ├── ros/                    # Isaac Sim launcher, camera demos, ROS graph health check
│   ├── vla/                    # VLA scene authoring, collection, and reset
│   ├── model/                  # URDF/XRDF model audit
│   └── door/                   # Door pipeline commands, one folder per stage
├── configs/                    # Runtime, scene, and dataset configuration
├── dependencies/               # Pinned .repos files, upstream patches, Python locks
├── tests/                      # Door pipeline tests, one folder per stage
├── pictures/                   # Project images
└── docs/                       # Pipeline, migration, and door/ros/vla notes
```

See [architecture.md](docs/ros/architecture.md) for the interface design and
[model-validation.md](docs/ros/model-validation.md) for the known geometry, TCP,
collision-mesh, and XRDF coverage limitations.

## Current scope

This release provides a fixed-base execution loop and two mutually exclusive
authored-camera profiles: the ZED X fixed to `base_link` in front of ARX as the
only eye-to-hand entry, and the wrist-mounted D455 as the eye-in-hand entry.
Their static `.scene` adds the tabletop and four legs as five
objects on canonical `/planning_scene`. Because `read_esdf_world=False` and
`add_ground_plane=False`, there is still no dynamic Nvblox ESDF, separate
ground plane, or coverage for other visible scene obstacles.

AprilTag replaces the SAM/FoundationPose perception front end, while object
selection, behavior-tree actions, cuMotion, MoveIt, and ros2_control retain the
same interface chain. In authored profiles, the source object pose comes from
bounded IPPE refinement of the official cuAprilTag corners, exact-time TF, and
the configured tag-to-object transform; the official native result remains on
`*_raw`. The destination-tag client turns its detection into a task-specific
drop pose with TF from the same image timestamp. Its `35 mm` placement
clearance is also defined along the detected tag normal, not as a hard-coded
world destination. These are simulation pose/task adapters, not a new tag
detector. The D455 path is timestamp-correct but is not continuous visual
servoing.

In the authored USD, the red block waits as a collidable kinematic rigid body.
The `joint7` linear drive has a finite maximum force of `8 N` by default,
adjustable with `--gripper-drive-max-force`. TopicBasedSystem sends the same
position target to `joint7` and `joint8`, avoiding load-induced finger
divergence when relying only on the PhysX mimic; `joint8` remains outside the
controller DOF set. Attachment requires all three conditions:
the gripper aperture and `grasp_frame` distance are within their thresholds,
and the block maintains bilateral PhysX contact with `link7` and `link8` for
consecutive physics steps. The default is `3` steps and is adjustable with
`--grasp-contact-steps`. The block then becomes dynamic and a FixedJoint to
`link6` stabilizes transport; opening the gripper deletes the joint. This is
not a purely friction-generated grasp. cuMotion Object Attachment separately
maintains the planning-scene attachment. ZED X and D455 have verified camera,
TF, and AprilTag perception. The current permanent root pose places the source
at `base_link (0.741, -0.180, -0.169) m`, and authored end-to-end acceptance
must be rerun. The 2026-07-23 `INVERSE_KINEMATICS_FAILURE` belongs to the old
root pose. Nvblox/ESDF, calibrated physical
grasping, real TCP/camera extrinsics, collision geometry, and emergency-stop
validation remain required before real hardware use. Simulation success does
not guarantee hardware success.

This is a community integration, not an official ARX Robotics or NVIDIA
release. Original integration code is Apache-2.0 licensed; derived files keep
their upstream notices. See [NOTICE.md](NOTICE.md) for details.
