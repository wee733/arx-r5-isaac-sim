"""Multiplex frozen wrist and ego RTX views in the floating-base workcell."""
import time

import numpy as np

from door_stack.sim.acceptance import as_numpy
from door_stack.sim.recorders import _body_pose, _expected_camera_pose, _pose


class CameraBank:
    """Own the render products and obtain each readback at its predicted mount pose."""

    def __init__(self, env, stage, wrist_cfg, ego_cfg, pairs):
        import carb
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom

        self.env = env
        self.pairs = pairs
        self.frame = 0
        self.slots = []
        self.intrinsics = {}
        carb.settings.get_settings().set("/rtx/post/aa/op", 0)
        mount = ego_cfg.offset
        self.ego_local = _pose(np.asarray([mount.pos]), np.asarray([mount.rot]))[0]
        world_to_usd_camera_axes = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
        self.ego_local[:3, :3] = self.ego_local[:3, :3] @ world_to_usd_camera_axes

        for slot in range(pairs):
            views = {}
            for view, config in (("wrist", wrist_cfg), ("ego", ego_cfg)):
                spawn = config.spawn
                width, height = config.width, config.height
                aperture = spawn.vertical_aperture
                if aperture is None:
                    aperture = spawn.horizontal_aperture * height / width
                camera = UsdGeom.Camera.Define(stage, f"/World/TrainingCapture/{view}_{slot}")
                camera.CreateFocalLengthAttr(spawn.focal_length)
                camera.CreateHorizontalApertureAttr(spawn.horizontal_aperture)
                camera.CreateVerticalApertureAttr(aperture)
                camera.CreateClippingRangeAttr(Gf.Vec2f(*spawn.clipping_range))
                camera.CreateHorizontalApertureOffsetAttr(spawn.horizontal_aperture_offset or 0.)
                camera.CreateVerticalApertureOffsetAttr(spawn.vertical_aperture_offset or 0.)
                transform = camera.AddTransformOp()
                product = rep.create.render_product(str(camera.GetPath()), (width, height))
                rgb = rep.AnnotatorRegistry.get_annotator("rgb")
                params = rep.AnnotatorRegistry.get_annotator("CameraParams")
                instances = rep.AnnotatorRegistry.get_annotator(
                    "instance_id_segmentation_fast", init_params={"colorize": False})
                for annotator in (rgb, params, instances):
                    annotator.attach([product])
                views[view] = (transform, product, rgb, params, instances)
                self.intrinsics[view] = dict(focal_length=spawn.focal_length,
                                             horizontal_aperture=spawn.horizontal_aperture,
                                             vertical_aperture=aperture, resolution=[width, height])
            self.slots.append(views)

    def physical_snapshot(self):
        arrays = []
        for asset in self.env.scene.articulations.values():
            arrays.extend((as_numpy(asset.data.root_state_w).ravel(), as_numpy(asset.data.joint_pos).ravel(),
                           as_numpy(asset.data.joint_vel).ravel()))
        return np.concatenate(arrays)

    def capture(self, ids):
        from autodata_utils.camera_identity import verify_instance_view
        from pxr import Gf

        expected = {"wrist": _expected_camera_pose(self.env),
                    "ego": _body_pose(self.env, "robot", "chassis") @ self.ego_local}
        actual = {view: np.full_like(pose, np.nan) for view, pose in expected.items()}
        images = {i: {} for i in ids}
        pixels = {i: {} for i in ids}
        before = self.physical_snapshot()
        for begin in range(0, len(ids), self.pairs):
            group = ids[begin:begin+self.pairs]
            pending = {}
            for slot, i in enumerate(group):
                for view, (transform, _, rgb, params, ids_annotator) in self.slots[slot].items():
                    transform.Set(Gf.Matrix4d(expected[view][i].T.tolist()))
                    pending[i, view] = (rgb, params, ids_annotator)
            deadline = time.monotonic() + (120. if self.frame == 0 else 30.)
            unavailable = {}
            while pending:
                self.env.sim.render()
                for (i, view), (rgb, params, ids_annotator) in list(pending.items()):
                    frame = np.asarray(rgb.get_data())
                    width, height = self.intrinsics[view]["resolution"]
                    if not (frame.ndim == 3 and frame.shape[:2] == (height, width)
                            and frame.shape[-1] >= 3 and frame.dtype == np.uint8):
                        unavailable[i, view] = f"RGB readback {frame.shape}, {frame.dtype}"
                        continue
                    image = frame[..., :3]
                    if not np.ptp(image):
                        unavailable[i, view] = "uniform RGB image"
                        continue
                    camera_params, instances = params.get_data(), ids_annotator.get_data()
                    if not camera_params or not instances:
                        unavailable[i, view] = "waiting for renderer camera/instance annotations"
                        continue
                    try:
                        measured, count = verify_instance_view(image, camera_params, instances,
                                                               expected[view][i], str(self.env.scene.env_prim_paths[i]))
                    except ValueError as error:
                        unavailable[i, view] = str(error)
                        continue
                    actual[view][i] = measured
                    pixels[i][view] = count
                    images[i][view] = image.copy()
                    del pending[i, view]
                if pending and time.monotonic() > deadline:
                    failures = {key: unavailable[key] for key in pending}
                    raise RuntimeError(f"Camera bank failed to verify frozen render products: {failures}")
        if not np.array_equal(before, self.physical_snapshot()):
            raise RuntimeError("Physics advanced during multiplexed capture")
        self.frame += 1
        return images, actual, expected["wrist"], expected["ego"], pixels


def camera_bank_recorder_cfg(*, wrist_cfg, ego_cfg, pairs=4):
    """Configure an Isaac Lab pre-step recorder for a shared, stationary camera bank."""
    import omni.usd
    import torch
    from isaaclab.managers.manager_term_cfg import RecorderTermCfg
    from isaaclab.managers.recorder_manager import RecorderTerm
    from isaaclab.utils import configclass

    class CameraBankRecorder(RecorderTerm):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.bank = CameraBank(env, omni.usd.get_context().get_stage(), wrist_cfg, ego_cfg, pairs)

        def record_pre_step(self):
            ids = range(self._env.num_envs)
            images, actual, wrist, ego, pixels = self.bank.capture(ids)
            record = {}
            for view, expected in (("wrist", wrist), ("ego", ego)):
                record[view] = {
                    "rgb": torch.from_numpy(np.stack([images[i][view] for i in ids])),
                    "expected_world_from_camera": torch.from_numpy(expected.copy()),
                    "renderer_world_from_camera": torch.from_numpy(actual[view].copy()),
                    "identity_pixels": torch.tensor([pixels[i][view] for i in ids]),
                    "frame_id": torch.full((len(ids),), self.bank.frame),
                }
            return "obs/camera_bank", record

    @configclass
    class CameraBankRecorderCfg(RecorderTermCfg):
        class_type = CameraBankRecorder

    return CameraBankRecorderCfg()
