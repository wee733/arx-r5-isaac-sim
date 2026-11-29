"""Collect one settled revolution of NVIDIA's RTX XT32 from each fixed pose."""

import argparse
import json
import os
import sys
from scipy.spatial.transform import Rotation
import traceback
from pathlib import Path
import numpy as np

ASSET_ROOT = Path(os.environ.get("WURENYUAN_ASSET_ROOT", Path(__file__).resolve().parents[2] / "assets/wurenyuan"))
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--profile", type=Path, default=ASSET_ROOT / "adapters/lidar/Hesai_XT32_SD10.usda")
p.add_argument("--mesh", type=Path, default=ASSET_ROOT / "Wurenyuan_Core_Physics.usda")
p.add_argument("--poses", type=Path, default=ASSET_ROOT / "adapters/lidar/stations.json")
p.add_argument("--hall-tilt-25", action="store_true", help="Scan only the twelve hall stations, pitched up by 25 degrees.")
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
(a.output / "station_scans").mkdir(exist_ok=True)
raw_stations = json.loads(a.poses.read_text())["stations"]
for st in raw_stations:
    st.setdefault("tag", "hall")
if a.hall_tilt_25:
    raw_stations = [st for st in raw_stations if st["tag"] == "hall"]
sys.argv[1:] = []
from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "renderer": "RaytracedLighting",
        "width": 320,
        "height": 240,
        "active_gpu": 0,
        "multi_gpu": False,
        "enable_motion_bvh": True,
        "extra_args": ["--/app/asyncRendering=false", "--/app/asyncRenderingLowLatency=false"],
    }
)
import omni.usd
from pxr import Gf, UsdGeom, Usd, Sdf
import omni.replicator.core as rep
import omni.timeline
from omni.replicator.core import Writer
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor, parse_generic_model_output_data


def emit(*v):
    print("CAPTURE", *v, flush=True)


def save_pcd(path, data, view=(0, 0, 0, 1, 0, 0, 0)):
    n = len(data)
    header = f"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\nVIEWPOINT {' '.join(map(str, view))}\nPOINTS {n}\nDATA binary\n".encode(
        "ascii"
    )
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        f.write(header)
        np.ascontiguousarray(data, dtype="<f4").tofile(f)
    temp.replace(path)


frames = []
errors = []


class WurenyuanWriter(Writer):
    def __init__(self):
        self.data_structure = "renderProduct"
        self.annotators = [rep.annotators.get("GenericModelOutput")]

    def write(self, data):
        try:
            for rp in data.get("renderProducts", {}).values():
                raw = rp.get("GenericModelOutput")
                if isinstance(raw, dict):
                    raw = raw.get("data")
                if raw is None:
                    continue
                g = parse_generic_model_output_data(raw)
                if g.numElements == 0:
                    continue
                frames.append(
                    dict(
                        timestamp_ns=int(g.timestampNs),
                        start_pos=list(g.frameStart.posM),
                        end_pos=list(g.frameEnd.posM),
                        start_rot=list(g.frameStart.orientation),
                        end_rot=list(g.frameEnd.orientation),
                        coordinates=g.elementsCoordsType.name,
                        frame=g.frameOfReference.name,
                        x=np.array(g.x, copy=True),
                        y=np.array(g.y, copy=True),
                        z=np.array(g.z, copy=True),
                        intensity=np.array(g.scalar, copy=True),
                        flags=np.array(g.flags, copy=True),
                        time_offsets_ns=np.array(g.timeOffsetNs, copy=True),
                    )
                )
                del frames[:-5]
        except Exception:
            if not errors:
                errors.append(traceback.format_exc())


def main():
    omni.usd.get_context().new_stage()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(root.GetPrim())
    scene = UsdGeom.Xform.Define(stage, "/World/Reconstruction").GetPrim()
    scene.GetReferences().AddReference(str(a.mesh.resolve()))
    meshes = [UsdGeom.Mesh(pr) for pr in stage.Traverse(Usd.TraverseInstanceProxies())
              if pr.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(pr).ComputeVisibility() != UsdGeom.Tokens.invisible
              and UsdGeom.Imageable(pr).ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)]
    if not meshes:
        raise ValueError(f"No visible reconstruction meshes in {a.mesh}")
    count = sum(sum(max(n - 2, 0) for n in mesh.GetFaceVertexCountsAttr().Get()) for mesh in meshes)
    emit("scene", a.mesh, len(meshes), "visible meshes")
    sensor_prim = stage.DefinePrim("/World/Sensor", "OmniLidar")
    sensor_prim.GetReferences().AddReference(str(a.profile.resolve()))
    lidar = Lidar(
        "/World/Sensor", tick_rate=10.0, accumulate_outputs=True, aux_output_level="BASIC"
    )
    sensor = LidarSensor(lidar, annotators=[])
    rep.WriterRegistry.register(WurenyuanWriter)
    sensor.attach_writer("WurenyuanWriter")
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_time_codes_per_second(60)
    timeline.play()
    for _ in range(20):
        app.update()
    emit("initial", len(frames), errors)
    all_returns = []
    manifest = {
        "sensor": "NVIDIA RTX OmniLidar, HESAI XT32 SD10",
        "simulation_version": __import__("importlib.metadata", fromlist=["version"]).version(
            "isaacsim"
        ),
        "asset_url": "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Sensors/HESAI/XT32_SD10/Hesai_XT32_SD10.usda",
        "source_scene": a.mesh.name,
        "mesh_prims": [str(mesh.GetPath()) for mesh in meshes],
        "triangles": count,
        "pcd_frame": "Final Wurenyuan, court-centred, metres, Z up",
        "pose_source": "simulator ground truth at independently placed static sensor stations",
        "GMO_source": "RTX render product GenericModelOutput, event-driven writer, sensor spherical returns",
        "conditions": "Visible geometry of the final mesh scene, including floor and furniture. Receiver and material parameters not fitted to the real sensor. No noise applied after render; RTX profile governs emitted return properties.",
        "stations": [],
        "profile": {},
    }
    for k in [
        "numberOfChannels",
        "numberOfEmitters",
        "nearRangeM",
        "farRangeM",
        "rangeAccuracyM",
        "maxReturns",
        "patternFiringRateHz",
        "scanRateBaseHz",
        "scanType",
        "accumulateOutputs",
        "rotationDirection",
        "intensityProcessing",
        "skipDroppingInvalidPoints",
        "azimuthErrorStd",
    ]:
        manifest["profile"][k] = sensor_prim.GetAttribute("omni:sensor:Core:" + k).Get()
    manifest["profile"]["tickRate"] = sensor_prim.GetAttribute("omni:sensor:tickRate").Get()
    manifest["profile"]["elevationDeg"] = list(
        sensor_prim.GetAttribute("omni:sensor:Core:emitterState:s001:elevationDeg").Get()
    )
    for station in raw_stations:
        pos = np.asarray(station["position_m"], dtype="f8")
        rotation = Rotation.from_quat(station["orientation_wxyz"], scalar_first=True)
        if a.hall_tilt_25:
            rotation = rotation * Rotation.from_euler("Y", -25, degrees=True)
        quat = rotation.as_quat(scalar_first=True).tolist()
        lidar.set_world_poses(positions=pos[None, :], orientations=[quat])
        start = frames[-1]["timestamp_ns"] if frames else -1
        seen = set()
        frame = None
        for step in range(300):
            app.update()
            if errors:
                raise RuntimeError(errors[0])
            if frames:
                latest = frames[-1]
                if latest["timestamp_ns"] > start:
                    seen.add(latest["timestamp_ns"])
                if len(seen) >= 5:
                    frame = latest
                    break
        if frame is None:
            raise RuntimeError(f"no unique stable frames for {station}; seen={len(seen)}")
        emit(
            "frame",
            station["index"],
            {k: v for k, v in frame.items() if not isinstance(v, np.ndarray)},
            "shape",
            frame["x"].shape,
            "flags",
            np.unique(frame["flags"], return_counts=True),
        )
        assert frame["coordinates"] == "SPHERICAL" and frame["frame"] == "SENSOR"
        assert (
            np.linalg.norm(np.asarray(frame["start_pos"]) - pos) < 0.003
            and np.linalg.norm(np.asarray(frame["end_pos"]) - pos) < 0.003
        )
        observed_start = Rotation.from_quat(frame["start_rot"])
        observed_end = Rotation.from_quat(frame["end_rot"])
        assert (
            max(
                (rotation.inv() * observed_start).magnitude(),
                (rotation.inv() * observed_end).magnitude(),
            )
            < 2e-5
        )
        az, el = np.deg2rad(frame["x"].astype("f8")), np.deg2rad(frame["y"].astype("f8"))
        ranges = frame["z"]
        valid = (
            np.isfinite(az)
            & np.isfinite(el)
            & np.isfinite(ranges)
            & np.isfinite(frame["intensity"])
            & (ranges >= manifest["profile"]["nearRangeM"])
            & (ranges <= manifest["profile"]["farRangeM"])
        )
        if np.any(frame["flags"] & 64):
            valid &= (frame["flags"] & 64) != 0
        az, el, ranges = az[valid], el[valid], ranges[valid]
        x = ranges * np.cos(el) * np.cos(az)
        y = ranges * np.cos(el) * np.sin(az)
        z = ranges * np.sin(el)
        world_xyz = observed_end.apply(np.column_stack((x, y, z))) + np.asarray(frame["end_pos"])
        xyzi = np.column_stack((world_xyz, frame["intensity"][valid])).astype("<f4")
        assert len(xyzi) > 0 and np.isfinite(xyzi).all()
        name = f"station_scans/{station['index']:02d}_{station['tag']}.pcd"
        save_pcd(a.output / name, xyzi, [*pos, *quat])
        offset = sum(len(v) for v in all_returns)
        all_returns.append(xyzi)
        stat = dict(station)
        stat.update(
            position_world_m=pos.tolist(),
            orientation_wxyz=quat,
            scan_file=name,
            point_offset=offset,
            points=len(xyzi),
            GMO_elements=int(len(valid)),
            GMO_flag_counts={
                str(k): int(v) for k, v in zip(*np.unique(frame["flags"], return_counts=True))
            },
            scan_timestamp_ns=frame["timestamp_ns"],
            GMO_start_pos=frame["start_pos"],
            GMO_end_pos=frame["end_pos"],
            GMO_start_orientation=frame["start_rot"],
            GMO_end_orientation=frame["end_rot"],
            scan_time_offset_ns_limits=[
                int(np.min(frame["time_offsets_ns"])),
                int(np.max(frame["time_offsets_ns"])),
            ],
            azimuth_range_deg=np.rad2deg([az.min(), az.max()]).tolist(),
            range_m_quantiles=np.quantile(ranges, [0, 0.5, 0.95, 1]).tolist(),
            intensity_quantiles=np.quantile(xyzi[:, 3], [0, 0.5, 0.95, 1]).tolist(),
            settled_unique_scans=len(seen),
        )
        manifest["stations"].append(stat)
        emit("saved", name, len(xyzi))
    result = np.concatenate(all_returns)
    save_pcd(a.output / ("isaac_rtx_tilt25.pcd" if a.hall_tilt_25 else "isaac_rtx_mesh_scan.pcd"), result)
    manifest.update(
        experiment=("hall_tilt_25" if a.hall_tilt_25 else "level"),
        world_transform="GMO reported end quaternion (xyzw) and origin; measured start and end poses checked against commands.",
        total_points=len(result),
        emitter_samples_per_360=int(32 * 20000 / 10),
        validity_rule="Only finite nonzero in-range RTX returns (and GMO VALID bit when populated); no surface interpolation or map downsampling. Counts are return records; model can produce up to two echoes.",
    )
    (a.output / "scan_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    emit("complete", len(result))
    timeline.stop()


try:
    main()
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
app.close()
