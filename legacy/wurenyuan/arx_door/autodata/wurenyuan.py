"""Embed the centered Wurenyuan release in a door-task stage (metres, Z up)."""
import os
from pathlib import Path

import numpy as np

from . import PROJECT_ROOT


def asset_path(name):
    root = Path(os.environ.get('WURENYUAN_ASSET_ROOT', PROJECT_ROOT / 'assets/wurenyuan'))
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f'{path} (set WURENYUAN_ASSET_ROOT to the mounted Wurenyuan release)')
    return path.absolute()


HYBRID = 'Wurenyuan_Hybrid.usda'
MESH = 'Wurenyuan_Core_Physics.usda'
GAUSSIAN = 'layers/gaussian_background.usda'
PACKED = 'layers/point_cloud_edited.usdz'


def yaw_matrix(degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


# XY registration of the current field center in the October door task. Derived
# from their two registrations of the same survey. Keep the new level floor at Z=0.
FINAL_TO_OCTOBER_CENTER = yaw_matrix(14.2999264185)
FINAL_TO_OCTOBER_CENTER[:2, 3] = (4.9764362806, 1.2084200565)
# Inverse of the original mesh-local to final metric registration. The earliest
# variation JSONs recorded a raw mesh transform instead of a task placement.
FINAL_TO_RAW_MESH = np.array([
    [.9624999100, -.2495590806, -.1063681744, 24.9607588704],
    [.2467410215, .9682927089, -.0390908956, 1.2520977235],
    [.1127510157, .0113795915, .9935581077, 1.4751792783],
    [0, 0, 0, 1],
])


def variation_placement(spec):
    matrix = np.asarray(spec.get('scene_transform', np.eye(4)), dtype=float)
    source = Path(spec.get('scene_asset', '')).name
    if spec.get('scene_frame') == 'field_center':
        return matrix
    if source in {'wurenyuan_center.usdc', 'wurenyuan_particlefield_center.usdc',
                  'wurenyuan_gaussian_center.usda', 'wurenyuan_native_center.usda'}:
        return matrix @ FINAL_TO_OCTOBER_CENTER
    if spec.get('scene_frame') == 'raw_mesh' or 'placement_evidence' in spec or source == 'rec_mesh4_28.usd':
        return matrix @ FINAL_TO_RAW_MESH
    return matrix


def embed(stage, prim_path, source, transform, *, visual_only):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    venue = UsdGeom.Xform.Define(stage, prim_path)
    venue.GetPrim().GetReferences().AddReference(str(source))
    venue.MakeMatrixXform().Set(Gf.Matrix4d(np.asarray(transform).T.tolist()))
    for name in ('Physics', 'Lighting', 'Cameras'):
        stage.OverridePrim(venue.GetPath().AppendChild(name)).SetActive(False)
    if visual_only:
        for prim in Usd.PrimRange(venue.GetPrim()):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    else:
        # The existing door-task ground and its foot contact sensor supply the
        # central plane. Keep the authored aisle supports, transitions and furniture.
        stage.OverridePrim(prim_path + '/CoreFloor/FlatCollider').SetActive(False)
    return venue.GetPrim()


def grid_origins(columns=8, rows=3, spacing_x=3.6, spacing_y=5.4):
    return np.array([[-(i-(columns-1)/2)*spacing_x, (j-(rows-1)/2)*spacing_y, 0.]
                     for i in range(columns) for j in range(rows)])


def grid_layout(columns=8, rows=3, spacing_x=3.6, spacing_y=5.4):
    origins = grid_origins(columns, rows, spacing_x, spacing_y)
    bounds = np.array([[-1.3, -2.2, .15], [1.3, 1., 2.3]])
    return dict(num_envs=len(origins), columns=columns, rows=rows, spacing_m=min(spacing_x, spacing_y),
                spacing_xy_m=[spacing_x, spacing_y], env_origins=origins.tolist(),
                background_translation=[-1., 0., 0.], background_yaw_deg=-13.,
                task_local_bounds=bounds.tolist(),
                occupied_rectangle_m=(np.ptp(origins[:, :2], axis=0)+np.ptp(bounds[:, :2], axis=0)).tolist())


def campaign_transform(layout):
    return yaw_matrix(layout.get('background_yaw_deg', -13.)) @ FINAL_TO_OCTOBER_CENTER


def write_campaign_stage(output, layout, source=None, gaussian=None):
    """Compose task-owned light presets separately from the released venue."""
    from pxr import Gf, Usd, UsdGeom, UsdLux

    source = asset_path(HYBRID) if source is None else Path(source).absolute()
    stage = Usd.Stage.CreateNew(str(output))
    world = UsdGeom.Xform.Define(stage, '/Wurenyuan')
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    venue_stage = Usd.Stage.Open(str(source))
    for path in ('/World/Furniture/BlueBox', '/World/PhotographicBackground', '/World/HangingFrames/mesh'):
        if not venue_stage.GetPrimAtPath(path):
            raise ValueError(f'{source} is missing {path} from the final Wurenyuan scene')
    stage.GetRootLayer().customLayerData = {**venue_stage.GetRootLayer().customLayerData, 'wurenyuanDoorTask': True}
    embed(stage, '/Wurenyuan/Aligned', source, campaign_transform(layout), visual_only=False)
    if gaussian is not None:
        from pxr import Sdf
        layer = stage.GetPrimAtPath('/Wurenyuan/Aligned/PhotographicBackground')
        layer.GetReferences().SetReferences([Sdf.Reference(str(gaussian_source(gaussian)))])

    root = '/Wurenyuan/Lighting'
    stage.DefinePrim(root, 'Scope')
    dome = UsdLux.DomeLight.Define(stage, root + '/Dome')
    dome.CreateIntensityAttr(666.)
    key = UsdLux.DistantLight.Define(stage, root + '/Key')
    key.CreateIntensityAttr(842.)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(-50, 0, 20))
    lamps = [dome, key]
    shift = np.asarray(layout['background_translation'])
    for i, origin in enumerate(layout['env_origins']):
        lamp = UsdLux.RectLight.Define(stage, f'{root}/Fill_{i:02d}')
        lamp.CreateWidthAttr(3.)
        lamp.CreateHeightAttr(3.)
        lamp.CreateIntensityAttr(925.)
        UsdGeom.Xformable(lamp).AddTranslateOp().Set(Gf.Vec3d(*(origin-shift+[0,-.5,3.8])))
        lamps.append(lamp)
    for lamp in lamps:
        lamp.CreateEnableColorTemperatureAttr(True)
        lamp.CreateColorTemperatureAttr(5500.)
        UsdLux.LightAPI(lamp).GetShadowLinkCollectionAPI().CreateIncludeRootAttr(False)
    stage.GetRootLayer().Save()
    return Path(output)


def gaussian_source(requested):
    """Translate old render presets to the edited field, retaining explicit custom fields."""
    path = Path(requested)
    historical = {'wurenyuan_particlefield_center.usdc', 'wurenyuan_gaussian_center.usda',
                  'wurenyuan_native_center.usda', 'wurenyuan_native_full.usda', 'point_cloud.usdz'}
    if path.name in historical:
        from pxr import Sdf
        layer = Sdf.Layer.FindOrOpen(str(path)) if path.is_file() else None
        if not layer or not layer.customLayerData.get('wurenyuanFieldCentered'):
            return asset_path(GAUSSIAN)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.absolute()


def setup_gaussian_rendering(stage):
    """Use the installed Isaac render helper, including the lean AutoData image."""
    try:
        from isaacsim.replicator.nurec_utils.rendering_setup import setup_for_rendering
    except ModuleNotFoundError as exc:
        if exc.name not in ('isaacsim', 'isaacsim.replicator', 'isaacsim.replicator.nurec_utils',
                            'isaacsim.replicator.nurec_utils.rendering_setup'):
            raise
        # NVIDIA ships this helper as a standalone module. Enabling the entire
        # extension in the 6.1 image also requests the unrelated PSNR ML archive.
        from importlib.util import module_from_spec, spec_from_file_location
        import omni.kit.app
        manager = omni.kit.app.get_app().get_extension_manager()
        name = 'isaacsim.replicator.nurec_utils'
        roots = [Path(e['path']) for e in manager.get_extensions()
                 if e.get('id', '').startswith(name+'-') and e.get('path')]
        if 'ISAAC_SIM_PYTHON' in os.environ:
            roots.append(Path(os.environ['ISAAC_SIM_PYTHON']).parent/'exts'/name)
        helper = Path('isaacsim/replicator/nurec_utils/rendering_setup.py')
        file = next((root/helper for root in roots if (root/helper).is_file()), None)
        if file is None:
            raise RuntimeError(f'Cannot locate the installed NVIDIA {helper}') from exc
        module_spec = spec_from_file_location('wurenyuan_isaac_rendering_setup', file)
        module = module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        setup_for_rendering = module.setup_for_rendering
    return setup_for_rendering(stage)


def gaussian_registration():
    from pxr import Usd, UsdGeom

    source = asset_path(GAUSSIAN)
    stage = Usd.Stage.Open(str(source))
    root = stage.GetDefaultPrim()
    volume = next(p for p in stage.Traverse() if p.GetTypeName() == 'Volume')
    cache = UsdGeom.XformCache()
    return dict(scene_frame='field_center', source=str(source),
                gaussian_root_to_center=np.asarray(cache.GetLocalToWorldTransform(root)).T.tolist(),
                field_to_center=np.asarray(cache.GetLocalToWorldTransform(volume)).T.tolist(),
                requested_center_bounds_m=[[-15., -12., -.225], [15., 12., 11.975]])
