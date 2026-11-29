#!/usr/bin/env python3
"""Compose the released Wurenyuan venue and validate the door-task grid clearance."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from arx_door.autodata.wurenyuan import HYBRID, asset_path, campaign_transform, grid_layout, write_campaign_stage

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--columns', type=int, default=8)
p.add_argument('--rows', type=int, default=3)
p.add_argument('--spacing-x', type=float, default=3.6)
p.add_argument('--spacing-y', type=float, default=5.4)
p.add_argument('--gaussian-asset', type=Path, help='Optional field-centered Gaussian layer. Historical field paths use the edited release.')
a = p.parse_args()
if min(a.columns, a.rows, a.spacing_x, a.spacing_y) <= 0:
    p.error('grid dimensions and spacing must be positive')
layout = grid_layout(a.columns, a.rows, a.spacing_x, a.spacing_y)
origins = np.asarray(layout['env_origins'])
bounds = np.asarray(layout['task_local_bounds'])
matrix = campaign_transform(layout)
matrix[:3, 3] += layout['background_translation']
source = asset_path(HYBRID)
stage = Usd.Stage.Open(str(source))
overlap = np.zeros(len(origins), dtype=int)
def count_intersections(low, high):
    for i, origin in enumerate(origins):
        overlap[i] += np.count_nonzero(np.all((high >= origin+bounds[0]) & (low <= origin+bounds[1]), axis=1))
xforms = UsdGeom.XformCache()
for path in ('/World/Survey/Collision', '/World/HangingFrames/mesh'):
    mesh = UsdGeom.Mesh.Get(stage, path)
    world = matrix @ np.asarray(xforms.GetLocalToWorldTransform(mesh.GetPrim())).T
    vertices = np.asarray(mesh.GetPointsAttr().Get()) @ world[:3, :3].T + world[:3, 3]
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    for start in range(0, len(faces), 100000):
        points = vertices[faces[start:start+100000]]
        low, high = points.min(axis=1), points.max(axis=1)
        heights = (high[:, 2] >= bounds[0, 2]) & (low[:, 2] <= bounds[1, 2])
        count_intersections(low[heights], high[heights])
cache = UsdGeom.BBoxCache(0, ['default', 'render', 'proxy'])
for prop in stage.GetPrimAtPath('/World/Furniture').GetChildren():
    field_box = cache.ComputeWorldBound(prop).ComputeAlignedRange()
    corners = np.array([list(field_box.GetCorner(i)) for i in range(8)])
    points = corners @ matrix[:3,:3].T + matrix[:3,3]
    count_intersections(points.min(axis=0)[None,:], points.max(axis=0)[None,:])
if overlap.any():
    raise ValueError(f'Door-task grid intersects reconstructed obstacles: {overlap.tolist()}')
layout['overlapping_triangle_aabbs'] = overlap.tolist()
a.output.mkdir(parents=True, exist_ok=True)
write_campaign_stage(a.output/'wurenyuan_shared.usdc', layout, gaussian=a.gaussian_asset)
(a.output.parent/'layout.json').write_text(json.dumps(layout, indent=2))
report = dict(venue_source=str(source), gaussian_instances=1, mesh_instances=1,
              venue_to_task=matrix.tolist(), ground_contact='existing door-task plane in the central field')
(a.output/'shared_scene.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
