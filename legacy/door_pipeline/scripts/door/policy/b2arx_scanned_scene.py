"""Restore a Wurenyuan campaign room, material and light preset for single-environment evaluation."""
import json
from pathlib import Path


def configure(cfg, manifest_path, output):
    import numpy as np
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sim import UsdFileCfg
    from pxr import Sdf
    from isaaclab.managers import EventTermCfg
    from arx_door.autodata.b2arx_shared_scene import randomize_panel_appearance
    import carb
    spec = json.loads(manifest_path.read_text())
    from arx_door.autodata.b2arx_shared_scene import write_visual_instance
    from door_stack.sim.scenes.venue_3dgs import grid_layout, write_campaign_stage
    portable = output/'scanned_usd'
    portable.mkdir(exist_ok=True)
    for key in ('robot', 'door', 'workcell'):
        spawn = getattr(cfg.scene, key).spawn
        target = portable/(key+'.usda')
        write_visual_instance(key, Path(spawn.usd_path), target)
        spawn.usd_path = str(target)
    layout = grid_layout()
    scene = write_campaign_stage(portable/'wurenyuan_shared.usdc', layout)
    cfg.scene.ground.spawn.visible = False
    translation = -np.asarray(layout['env_origins'][spec['slot']])
    cfg.scene.shared_reconstruction = AssetBaseCfg(prim_path='/World/SharedReconstruction',
            spawn=UsdFileCfg(usd_path=str(scene)), collision_group=-1,
            init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(translation)))
    cfg.events.panel_appearance = EventTermCfg(func=randomize_panel_appearance,mode='startup',
            params={'seed':spec['seed'], 'source_env_ids':[spec['slot']]})
    settings = carb.settings.get_settings()
    settings.set('/rtx/scenePartitioning/showAllPartitionsByDefault', True)
    layer = Sdf.Layer.FindOrOpen(str(scene))
    for key,value in layer.customLayerData.get('renderSettings',{}).items():
        if key != 'rtx:rendermode':
            settings.set('/'+key.replace(':','/'),value)
    return spec


def activate(env, stage, spec):
    import numpy as np
    import torch
    import warp as wp
    from pxr import UsdGeom
    from door_stack.sim.scenes.venue_3dgs import setup_gaussian_rendering
    from arx_door.autodata.shared_preview import apply
    from arx_door.autodata.b2arx_shared_scene import configure_shared_lighting
    configure_shared_lighting(stage, np.zeros((1,3)))
    ok, nurec, _, problems = setup_gaussian_rendering(stage)
    if not ok or not nurec:
        raise RuntimeError(f'Gaussian field unavailable: {problems}')
    UsdGeom.Camera.Define(stage, '/World/ArenaOverview')
    report = apply(stage, spec['render_control'])
    if len(report['gaussian_fields']) != 2:
        raise ValueError('Expected two authored NuRec fields')
    view = env.scene['robot'].root_view
    target = wp.to_torch(view.get_material_properties()).clone()
    values = torch.as_tensor(spec['robot_materials'],device=target.device,dtype=target.dtype)
    if target[0].shape != values.shape:
        raise ValueError('Robot material shape changed')
    target[0] = values
    view.set_material_properties(wp.from_torch(target.contiguous()), wp.array([0], dtype=wp.int32, device='cpu'))
    np.testing.assert_allclose(wp.to_torch(view.get_material_properties())[0].cpu(),values.cpu(),atol=2e-6,rtol=0)
    return dict(slot=spec['slot'], round=spec['round'], appearance=env._shared_scene_appearance,
                light=spec['lighting'], render=report, input_materials_verified=True)
