#!/usr/bin/env python3
"""Export a centered, cropped visual reference to the final edited Gaussian field."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from pxr import Gf, Usd, UsdGeom, Sdf

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from arx_door.autodata.wurenyuan import gaussian_registration

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--registration', type=Path, help='legacy mesh-registration input; final mesh and field share coordinates')
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
report = gaussian_registration()
stage = Usd.Stage.CreateNew(str(a.output/'wurenyuan_gaussian_center.usda'))
world = UsdGeom.Xform.Define(stage, '/Wurenyuan')
stage.SetDefaultPrim(world.GetPrim())
UsdGeom.SetStageMetersPerUnit(stage, 1.)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
field = UsdGeom.Xform.Define(stage, '/Wurenyuan/Gaussian')
field.GetPrim().GetReferences().AddReference(report['source'])
bounds = report['requested_center_bounds_m']
corners = np.array(list(itertools.product(*zip(*bounds))))
inverse = np.linalg.inv(report['field_to_center'])
local = corners @ inverse[:3,:3].T + inverse[:3,3]
volume = stage.GetPrimAtPath('/Wurenyuan/Gaussian/gauss')
for name, values in [('minBounds', local.min(axis=0)), ('maxBounds', local.max(axis=0))]:
    volume.GetAttribute('omni:nurec:crop:'+name).Set(Gf.Vec3f(*values))
stage.GetRootLayer().customLayerData = {**Sdf.Layer.FindOrOpen(report['source']).customLayerData, 'wurenyuanFieldCentered': True}
stage.GetRootLayer().Save()
report['native_field_crop_bounds'] = [local.min(axis=0).tolist(), local.max(axis=0).tolist()]
(a.output/'registration.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
