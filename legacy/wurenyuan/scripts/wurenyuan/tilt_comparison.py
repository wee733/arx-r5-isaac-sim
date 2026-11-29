"""Compare equal station passes and combined throughput at fixed world registration."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from compare import load_points, voxel_centroids, split, stat, REAL_FILE, SHORT_FILE


def read(stem):
    return json.loads(stem.read_text())


def hall_rows(cloud, meta):
    data=[]
    stations=[]
    for s in meta['stations']:
        if 'annex' in s['tag']:
            continue
        start=s['point_offset']
        data.append(cloud[start:start+s['points']])
        stations.append(s)
    return np.concatenate(data),stations


def comparison(target,real,small,regions):
    vox=voxel_centroids(target)
    tree=cKDTree(vox)
    d=tree.query(real,workers=4)[0]
    ds=tree.query(small,workers=4)[0]
    return dict(simulated_returns=len(target),simulated_occupied_voxels=len(vox),
                real_main_to_sim={n:stat(d[mask]) for n,mask in regions.items()},
                real_short_annex_to_sim=stat(ds))


def run(real_dir, out, tilt_dir):
    base=read(out/'scan_manifest.json')
    tilted=read(tilt_dir/'scan_manifest.json')
    baseline=load_points(out/'isaac_rtx_mesh_scan.pcd')
    tilt=load_points(tilt_dir/'isaac_rtx_tilt25.pcd')
    base_hall,bs=hall_rows(baseline,base)
    tilt_hall,ts=hall_rows(tilt,tilted)
    assert len(bs)==len(ts)==12 and len(tilt_hall)==len(tilt)
    assert tilted["experiment"] == "hall_tilt_25" and base["experiment"] == "level"
    from scipy.spatial.transform import Rotation
    pitch = Rotation.from_euler("Y", -25, degrees=True)
    for b,t in zip(bs,ts):
        assert b['index']==t['index']
        assert np.array_equal(b['position_world_m'],t['position_world_m'])
        level = Rotation.from_quat(b["orientation_wxyz"], scalar_first=True)
        angled = Rotation.from_quat(t["orientation_wxyz"], scalar_first=True)
        assert ((level * pitch).inv() * angled).magnitude() < 1e-5
    # All four cases use same unmodified real XYZ and world lattice.
    real=voxel_centroids(load_points(real_dir/REAL_FILE))
    small=voxel_centroids(load_points(real_dir/SHORT_FILE))
    tf=np.asarray(read(real_dir/'frames.json')['fastlio_main_raw_to_final'])
    hall,held=split(real,tf)
    regions={'all':np.ones(len(real),bool),'hall':hall,'outside_hall':~hall,
             'hall_upper_z_ge_6m':hall&(real[:,2]>=6),
             'hall_mid_z_0_to_6m':hall&(real[:,2]>=0)&(real[:,2]<6),
             'hall_low_z_below_0m':hall&(real[:,2]<0),
             'hall_upper_prior_registration_holdout':hall&held&(real[:,2]>=6)}
    cases={}
    for key,raw,w in [('hall_level_only',base_hall,12),('hall_tilt_only',tilt_hall,12),
                      ('baseline_level_including_annex',baseline,13),
                      ('baseline_plus_hall_tilt',np.vstack([baseline,tilt]),25)]:
        cases[key]={'sweeps':w,**comparison(raw,real,small,regions)}
    existing=read(out/'point_cloud_comparison.json')
    verified=cases['baseline_level_including_annex']['real_main_to_sim']
    for prev,now in [('all','all'),('hall','hall'),('outside_hall','outside_hall')]:
        assert existing['real_to_sim'][prev]==verified[now]
    def change(before,after):
        a,b=(cases[k] for k in (before,after))
        def diff(x,y):
            return dict(median_change_m=y['median_m']-x['median_m'],
                        within_25cm_change_percentage_points=100*(y['within_0p25_m']-x['within_0p25_m']))
        diffs={n:diff(a['real_main_to_sim'][n],b['real_main_to_sim'][n]) for n in regions}
        diffs['short_annex']=diff(a['real_short_annex_to_sim'],b['real_short_annex_to_sim'])
        return diffs
    out_report={'frame':'Final court-centred Wurenyuan world; metres Z up, no additional fit.',
                'metric':'Exact 3D nearest target centroid for each occupied 10 cm real source voxel. Same global grid origin [0,0,0], density equalization, same source points and main hall footprint as baseline point_cloud_comparison.json. No range cutoff in reported median or percentiles. Each aggregate is voxelized once across all its raw returns.',
                'level_manifest':'scan_manifest.json','tilt_manifest':os.path.relpath(tilt_dir/'scan_manifest.json',out),
                'matched_station_indices':[s['index'] for s in bs],'identical_xyz_and_yaw_checked':True,
                'upper_hall_definition':'Earlier fixed main hall footprint and world Z >= 6 m; includes roof supports and ceiling.',
                'cases':cases,
                'tilt_only_minus_level_only_same_12_locations':change('hall_level_only','hall_tilt_only'),
                'level_plus_tilt_minus_original_13_level_sweeps':change('baseline_level_including_annex','baseline_plus_hall_tilt'),
                'scope':'The 12-vs-12 comparison holds sweep count, station positions and yaw constant and changes sensor pitch. Different pointing directions can yield different numbers of valid returns. The 25-vs-13 comparison varies both pointing and acquisition budget. Annex probe remains level in the pooled case. Real capture model, route and timestamps are unknown.'}
    dest=out/'tilt_coverage_comparison.json'
    dest.write_text(json.dumps(out_report,indent=2)+'\n')
    for key,v in cases.items():
        print(key,'returns',v['simulated_returns'])
        for k in ['all','hall','hall_upper_z_ge_6m','hall_mid_z_0_to_6m']:
            x=v['real_main_to_sim'][k];print(k,round(x['median_m'],4),round(100*x['within_0p25_m'],2))
        x=v['real_short_annex_to_sim'];print('short',round(x['median_m'],4),round(100*x['within_0p25_m'],2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('real_dir',type=Path);ap.add_argument('out',type=Path);ap.add_argument('tilt_dir',type=Path)
    a=ap.parse_args();run(a.real_dir,a.out,a.tilt_dir)
