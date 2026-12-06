from pathlib import Path

import h5py
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def export(paths, output, action_space):
    paths = sorted(paths)
    if not paths:
        raise ValueError("no input episodes")
    features = {k: {"dtype": "float32", "shape": (n,), "names": None}
                for k, n in (("observation.state", 20), ("action", 7), ("action_joint", 7), ("action_eef", 7))}
    for name in ("wrist", "ego"):
        features["observation.images." + name] = {"dtype": "video", "shape": (480, 640, 3),
                                                 "names": ["height", "width", "channels"]}
    dataset = LeRobotDataset.create("local/arx-door", 30, features, root=Path(output),
                                    robot_type="arx_r5a", vcodec="h264", streaming_encoding=True, encoder_threads=2)
    for path in paths:
        with h5py.File(path) as f:
            if not f.attrs["success"]:
                continue
            for i in range(len(f["action_joint"])):
                frame = {k: f[k][i] for k in ("action_joint", "action_eef")}
                frame.update({"action": frame[{"joint_pos": "action_joint", "eef_pose": "action_eef"}[action_space]],
                              "observation.state": f["obs/state"][i], "task": "Unlock and open the hinged door."})
                for name in ("wrist", "ego"):
                    frame["observation.images." + name] = f[f"obs/{name}_rgb"][i]
                dataset.add_frame(frame)
            dataset.save_episode()
    dataset.finalize()
