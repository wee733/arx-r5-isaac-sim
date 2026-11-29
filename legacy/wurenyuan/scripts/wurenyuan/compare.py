"""Compare real and RTX maps in their existing common metric frame."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

DEFAULT_MAPS = Path(os.environ.get("WURENYUAN_ASSET_ROOT", Path(__file__).resolve().parents[2] / "assets/wurenyuan")) / "maps"
VOXEL = .10
REAL_FILE = 'fastlio_real.pcd'
SHORT_FILE = 'fastlio_real_annex.pcd'
SIM_FILE = 'isaac_rtx_mesh_scan.pcd'


def load_points(path):
    with path.open('rb') as stream:
        header = {}
        while len(line := stream.readline(8192)):
            parts = line.decode('ascii').strip().split()
            if not parts or parts[0].startswith('#'):
                continue
            header[parts[0]] = parts[1:]
            if parts[0] == 'DATA':
                break
        if header['DATA'] != ['binary']:
            raise ValueError('Expected binary PCD')
        fields = header['FIELDS']
        formats = [('<' + {'F': 'f', 'I': 'i', 'U': 'u'}[kind] + n) for kind, n in zip(header['TYPE'], header['SIZE'])]
        counts = [int(v) for v in header.get('COUNT', ['1']*len(fields))]
        dtype = np.dtype([(f, fmt) if n == 1 else (f, fmt, (n,)) for f,fmt,n in zip(fields, formats, counts)])
        n = int(header['POINTS'][0])
        if path.stat().st_size != stream.tell() + n * dtype.itemsize:
            raise ValueError(f'Unexpected PCD payload length in {path}')
        rows = np.memmap(path, dtype=dtype, mode='r', offset=stream.tell(), shape=(n,))
        xyz = np.column_stack([rows[axis] for axis in 'xyz'])
    if not np.isfinite(xyz).all():
        raise ValueError('Unexpected nonfinite accepted coordinates')
    return xyz


def voxel_centroids(points):
    cells = np.floor(points.astype('f8') / VOXEL).astype(np.int32)
    cells -= cells.min(axis=0)
    size = cells.max(axis=0).astype('i8') + 1
    keys = (cells[:,0].astype('i8') * size[1] + cells[:,1]) * size[2] + cells[:,2]
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return np.stack([np.bincount(inv,weights=points[:,j])/counts for j in range(3)],axis=1).astype('f4')


def stat(d):
    if not len(d):
        return {'source_voxels': 0}
    return dict(source_voxels=len(d), median_m=float(np.median(d)), p90_m=float(np.quantile(d,.9)),
                within_0p10_m=float(np.mean(d<=.10)), within_0p25_m=float(np.mean(d<=.25)),
                within_0p50_m=float(np.mean(d<=.50)), within_1p00_m=float(np.mean(d<=1)))


def split(points, tf):
    # Convert to original real scanner map, then orient axes as the pre-existing footprint.
    xyz = (points - tf[:3,3]) @ tf[:3,:3]
    t = np.deg2rad(2)
    u = xyz[:,0] * np.cos(t) + xyz[:,1]*np.sin(t)
    v = -xyz[:,0] * np.sin(t) + xyz[:,1]*np.cos(t)
    hall = (u>-28)&(u<36)&(v>-41)&(v<-12)
    blocks = np.floor((xyz[:,:2]+[3.28,1.96])/8).astype('i8')
    withheld = (7*blocks[:,0]+3*blocks[:,1])%5==0
    return hall, withheld


def directed_stats(pts, d, tf):
    hall, withheld = split(pts, tf)
    return dict(all=stat(d), hall=stat(d[hall]), outside_hall=stat(d[~hall]),
                prior_registration_holdout=stat(d[withheld]), hall_prior_registration_holdout=stat(d[hall&withheld]),
                hall_height_bands={name:stat(d[hall & mask]) for name,mask in
                                    [('z_below_0m',pts[:,2]<0),('z_0_to_6m',(pts[:,2]>=0)&(pts[:,2]<6)),('z_above_or_equal_6m',pts[:,2]>=6)]})


def run(source, out, scan_path, manifest_path):
    provenance = {}
    clouds = []
    for name, key in [(REAL_FILE, 'real'), (SHORT_FILE, 'short')]:
        xyz = load_points(source / name)
        cloud = voxel_centroids(xyz)
        clouds.append(cloud)
        provenance[key] = dict(file=name, full_resolution_points=len(xyz), occupied_voxels=len(cloud))
    real, small = clouds
    raw_sim = load_points(scan_path)
    sim = voxel_centroids(raw_sim)
    n_sim = len(raw_sim)
    del raw_sim
    tf = np.asarray(json.loads((source / 'frames.json').read_text())['fastlio_main_raw_to_final'])
    scan = json.loads(manifest_path.read_text())
    real_tree, sim_tree = cKDTree(real), cKDTree(sim)
    ds_real = sim_tree.query(real,workers=4)[0]
    ds_sim = real_tree.query(sim,workers=4)[0]
    ds_short = sim_tree.query(small,workers=4)[0]
    report = {
        'frame': 'Final court-centred Wurenyuan; metres, Z up. No additional alignment fitted in this comparison.',
        'simulated_map':{'file':scan_path.name,'full_resolution_points':n_sim,'occupied_voxels':len(sim),
                         'scan_manifest':manifest_path.name},
        'real_main':provenance['real'], 'real_annex_short_scan':provenance['short'],
        'method':{'voxel_size_m':VOXEL,'voxel_grid_origin_world_m':[0,0,0],
                  'metric':'Separately compute one mean XYZ per occupied voxel for both maps. For each source centroid, measure full 3D Euclidean distance to the nearest target centroid in the entire target map using an exact KD tree. Each occupied source voxel has equal weight.',
                  'region':'Hall footprint from the existing real-to-mesh registration. In raw main scan axes rotated clockwise 2 degrees, -28<u<36 and -41<v<-12 m. All other source voxels form outside_hall. Target is never cropped to a region.',
                  'holdout':'Supplementary results use the 8 m XY cells withheld from the previous real-to-mesh registration; tests select cells using the original real raw coordinates. Both map files are evaluated as delivered.',
                  'interpretation':'Distances include differences in static surfaces, sample spacing, viewpoint, occlusion and capture coverage. Point-to-point distance is not a range-error or an odometry-error measurement. Real intensity is not cross-calibrated to the simulated material response.'},
        'real_to_sim':directed_stats(real,ds_real,tf),
        'sim_to_real':directed_stats(sim,ds_sim,tf),
        'real_short_to_sim':stat(ds_short),
    }
    (out/'point_cloud_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    from plot_maps import draw
    draw(real,sim,ds_real,ds_sim,tf,scan,out)
    print(json.dumps({k:v for k,v in report.items() if k in ['simulated_map','real_to_sim','sim_to_real','real_short_to_sim']},indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--real-dir', type=Path, default=DEFAULT_MAPS)
    ap.add_argument('--out', type=Path, required=True, help="Directory containing a completed level capture")
    ap.add_argument('--scan', type=Path)
    ap.add_argument('--manifest', type=Path)
    args = ap.parse_args()
    run(args.real_dir, args.out, args.scan or args.out / SIM_FILE, args.manifest or args.out / 'scan_manifest.json')
