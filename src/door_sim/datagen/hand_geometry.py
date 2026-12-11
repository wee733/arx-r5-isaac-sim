"""Conservative cuRobo covers of the actual palm and finger collision meshes."""
import itertools

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull


def box_cover(points, max_cell):
    lower, upper = points.min(axis=0), points.max(axis=0)
    counts = np.maximum(1, np.ceil((upper-lower)/max_cell).astype(int))
    cell = (upper-lower)/counts
    radius = float(np.linalg.norm(cell)/2)
    return [dict(center=(lower+(np.asarray(i)+.5)*cell).tolist(), radius=radius)
            for i in itertools.product(*(range(n) for n in counts))]



def finger_cover(points):
    """Cover each convex CAD component with boxes bounded by exact plane/edge intersections."""
    triangles = points[ConvexHull(points).simplices]
    start = triangles.reshape(-1, 3)
    end = np.roll(triangles, 1, axis=1).reshape(-1, 3)

    def section(x):
        crosses = (start[:, 0]-x)*(end[:, 0]-x) < 0
        a, b = start[crosses], end[crosses]
        return a + ((x-a[:, 0])/(b[:, 0]-a[:, 0]))[:, None]*(b-a)

    x0, x1 = points[:, 0].min(), points[:, 0].max()
    cuts = np.r_[np.arange(x0, x1, .004), x1]
    spheres = []
    for left, right in zip(cuts[:-1], cuts[1:], strict=True):
        inside = points[(points[:, 0] >= left) & (points[:, 0] <= right)]
        slab = np.vstack([inside, section(left), section(right)])
        cell = [.005, .022, .0035] if right > .027 else [.02, .024, .025]
        spheres.extend(box_cover(slab, cell))
    return spheres

def hand_spheres(usd):
    stage = Usd.Stage.Open(usd)
    cache = UsdGeom.XformCache()
    result = {}
    for name in ("link6", "link7", "link8"):
        body = stage.GetDefaultPrim().GetChild(name)
        collider, = [p for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI)]
        mesh, = [UsdGeom.Mesh(p) for p in Usd.PrimRange(collider, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
        transform = np.asarray(cache.ComputeRelativeTransform(mesh.GetPrim(), body)[0]).T
        vertices = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3].T + transform[:3, 3]
        if name == "link6":
            result[name] = box_cover(vertices, .032)
            continue
        # Each disconnected CAD component, including its entire convex hull, fits in its box.
        # Small tangential tiles keep the spherical overhang at the inner pad face below 1 mm.
        points, vertex_id = np.unique(vertices, axis=0, return_inverse=True)
        faces = vertex_id[np.asarray(mesh.GetFaceVertexIndicesAttr().Get())].reshape(-1, 3)
        edges = coo_matrix((np.ones(faces.size), (faces.ravel(), np.roll(faces, 1, axis=1).ravel())),
                           shape=(len(points), len(points)))
        n, label = connected_components(edges, directed=False)
        result[name] = [s for component in range(n)
                        for s in finger_cover(points[label == component])]
    return result
