"""Live, explicit rendering diagnostics for the shared-scene preview."""
def apply(stage, command):
    import carb
    from pxr import UsdGeom, UsdLux, UsdUtils, Sdf, Gf
    settings = carb.settings.get_settings()
    fabric_notices=None
    if command.get('enable_fabric_edits'):
        import usdrt
        from isaaclab.cloner._fabric_notices import get_bindings
        bindings=get_bindings()
        fid=usdrt.Usd.Stage.Attach(UsdUtils.StageCache.Get().GetId(stage).ToLongInt()).GetFabricId().id
        fabric_notices={'was_enabled':bindings.is_enabled(fid)}
        bindings.set_enable(fid,True)
        fabric_notices['enabled']=bindings.is_enabled(fid)
    aligned = '/World/SharedReconstruction/Aligned'
    # Historical presets requested an underlay for their incomplete floor.
    # The released hybrid already supplies the complete visible playing surface.
    if command.get('clear_scene_partitions'):
        for prim in stage.Traverse():
            for name in ('primvars:omni:scenePartition','omni:scenePartition'):
                if prim.HasAttribute(name):
                    prim.RemoveProperty(name)
    if command.get('test_local_light'):
        lamp=UsdLux.SphereLight.Define(stage,'/World/DiagnosticLight')
        lamp.CreateIntensityAttr(10000.);lamp.CreateRadiusAttr(.25)
        xf=UsdGeom.Xformable(lamp);xf.ClearXformOpOrder();xf.AddTranslateOp().Set(Gf.Vec3d(6.4,-1.,3.))
    if 'crop_max_local_z' in command:
        for prim in stage.Traverse():
            attr=prim.GetAttribute('omni:nurec:crop:maxBounds')
            if attr and attr.Get() is not None:
                value=attr.Get();attr.Set(Gf.Vec3f(value[0],value[1],float(command['crop_max_local_z'])))
    if 'light_exposure' in command:
        for prim in stage.Traverse():
            if str(prim.GetPath()).startswith(('/World/SharedLighting','/World/SharedReconstruction/Lighting')) and prim.HasAPI(UsdLux.LightAPI):
                UsdLux.LightAPI(prim).CreateExposureAttr(float(command['light_exposure']))
    if command.get('exclude_reference_mesh'):
        UsdGeom.Imageable(stage.GetPrimAtPath(aligned+'/Survey/Surface')).MakeInvisible()
    if command.get('collision_purpose_guide'):
        for path in ('/World/ground',aligned+'/Survey/Collision'):
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).CreatePurposeAttr('guide')
    camera=UsdGeom.Camera.Get(stage,'/World/ArenaOverview')
    if 'projection' in command:
        camera.CreateProjectionAttr(command['projection'])
    if 'horizontal_aperture' in command:
        camera.CreateHorizontalApertureAttr(float(command['horizontal_aperture']))
        camera.CreateVerticalApertureAttr(float(command['horizontal_aperture'])*1080/1920)
    if command.get('hide_collision_visuals'):
        for prim in stage.Traverse():
            path=str(prim.GetPath())
            if prim.IsA(UsdGeom.Gprim) and (path.startswith('/World/ground') or
                    path == aligned+'/Survey/Collision'):
                UsdGeom.Imageable(prim).MakeInvisible()
                for key, value in {'isMatteObject':False,'doNotCastShadows':True,
                                   'invisibleToSecondaryRays':True}.items():
                    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(key,Sdf.ValueTypeNames.Bool).Set(value)
    for key, value in command.get('settings', {}).items():
        if not key.startswith('/rtx/'):
            raise ValueError('Only RTX rendering settings are accepted')
        settings.set(key, value)
    for path, visible in command.get('visibility', {}).items():
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise ValueError(path)
        imageable = UsdGeom.Imageable(prim)
        imageable.MakeVisible() if visible else imageable.MakeInvisible()
    for path, value in command.get('light_intensity', {}).items():
        light = stage.GetPrimAtPath(path)
        if not light or not light.IsActive():
            name = path.rsplit('/', 1)[-1]
            if path.startswith('/World/SharedLighting/'):
                name = name.replace('Ceiling_', 'Fill_')
            elif '/Workcell/' in path and name in ('DistantLight','EnvironmentLight'):
                name = 'Key' if name == 'DistantLight' else 'Dome'
            light = stage.GetPrimAtPath('/World/SharedReconstruction/Lighting/'+name)
        if not light or not light.HasAPI(UsdLux.LightAPI):
            raise ValueError(f'Unknown light in preview preset: {path}')
        UsdLux.LightAPI(light).GetIntensityAttr().Set(float(value))
    if 'light_shadows' in command:
        for prim in stage.Traverse():
            if prim.HasAPI(UsdLux.LightAPI):
                UsdLux.LightAPI(prim).GetShadowLinkCollectionAPI().CreateIncludeRootAttr(
                    bool(command['light_shadows']))
    for prim in stage.Traverse():
        if prim.GetTypeName() == 'ParticleField3DGaussianSplat':
            for key, value in command.get('field_primvars', {}).items():
                UsdGeom.PrimvarsAPI(prim).CreatePrimvar(key, Sdf.ValueTypeNames.Bool).Set(bool(value))
    keys = ['/rtx/rendermode', '/rtx/ambientOcclusion/enabled',
            '/rtx/post/tonemap/op', '/rtx/post/histogram/enabled',
            '/rtx/matteObject/enabled', '/rtx/directLighting/enabled']
    report = {key: settings.get(key) for key in keys}
    report['fabric_notices']=fabric_notices
    report['background_world_transform'] = [list(row) for row in UsdGeom.Xformable(
        stage.GetPrimAtPath('/World/SharedReconstruction')).ComputeLocalToWorldTransform(0)]
    report['aligned_world_transform'] = [list(row) for row in UsdGeom.Xformable(
        stage.GetPrimAtPath('/World/SharedReconstruction/Aligned')).ComputeLocalToWorldTransform(0)]
    report['gaussian_fields']=[{'path':str(p.GetPath()),'type':str(p.GetTypeName())} for p in stage.Traverse()
                              if p.GetTypeName() in ('ParticleField3DGaussianSplat','OmniNuRecFieldAsset')]
    return report
