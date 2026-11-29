#!/usr/bin/env python3
"""Expose the final centered mesh as a visual background for the door task."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from arx_door.autodata.wurenyuan import MESH, asset_path, embed

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
source = asset_path(MESH)
stage = Usd.Stage.CreateNew(str(a.output/'wurenyuan_center.usdc'))
world = UsdGeom.Xform.Define(stage, '/Wurenyuan')
stage.SetDefaultPrim(world.GetPrim())
UsdGeom.SetStageMetersPerUnit(stage, 1.)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
embed(stage, '/Wurenyuan/Reconstruction', source, np.eye(4), visual_only=True)
stage.GetRootLayer().Save()
report = dict(source=str(source), scene_frame='field_center', source_to_center=np.eye(4).tolist(),
              scope='Full final mesh and furniture in the field-centered frame, visual background only')
(a.output/'registration.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
