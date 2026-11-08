"""Fit relative connected occupancy motifs using training radar frames only."""
from dataclasses import asdict
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radar_diffusion.data import RadarFrameDataset
from radar_diffusion.evaluation_protocol import stratified_indices
from radar_diffusion.sampling_grid import SamplingGrid,grid_profile
from radar_diffusion.grid_occupancy import cells,extract_motif
from radar_diffusion.velocity import file_digest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True);p.add_argument('--output',required=True)
    p.add_argument('--grid-profile',choices=('debug-current','training-audit'),required=True)
    p.add_argument('--origin',type=float,nargs=3)
    p.add_argument('--scene-origins',help='Optional JSON: training sequence name -> CSV origin [x,y,z]')
    p.add_argument('--max-frames',type=int,default=512);p.add_argument('--patches-per-frame',type=int,default=8)
    p.add_argument('--max-patch-points',type=int,default=16);p.add_argument('--max-grid-residual-m',type=float,default=.002)
    p.add_argument('--seed',type=int,default=20261108)
    a=p.parse_args(argv)
    if (a.max_frames<0 or a.patches_per_frame<1 or not 2<=a.max_patch_points<=128
            or not np.isfinite(a.max_grid_residual_m) or a.max_grid_residual_m<=0):p.error('Invalid limits')
    out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    ds=RadarFrameDataset(a.cache,'train',memory_sequences=1)
    if set(ds.names)&set(ds.index['splits'].get('val',[])+ds.index['splits'].get('test',[])):
        raise ValueError('Train and held-out sequence names overlap')
    config=grid_profile(a.grid_profile,a.origin);grid=SamplingGrid(config)
    origins=json.loads(Path(a.scene_origins).read_text()) if a.scene_origins else {}
    selected=stratified_indices(ds,a.max_frames,a.seed);rng=np.random.default_rng(a.seed)
    motifs=[];ranges=[];accepted=[];skipped=[]
    for i in tqdm(selected,desc='Fit train occupancy motifs',unit='frame'):
        item=ds[i];name=item['sequence'];fid=item['frame_index']
        local_grid=SamplingGrid(grid_profile(a.grid_profile,origins[name])) if name in origins else grid
        points=item['points'].numpy().astype(float)*ds.index['normalization']['xyz_scale']+item['center'].numpy()
        reason=None
        if not len(points):reason='empty'
        else:
            diagnostic=local_grid.project(points)
            if (diagnostic['behind_sensor'].any() or diagnostic['outside_range'].any()
                    or np.percentile(diagnostic['displacement_m'],95)>a.max_grid_residual_m):
                reason='grid origin/configuration mismatch; not silently fitting held-out or per-frame origins'
        if reason:skipped.append(dict(sequence=name,frame=fid,reason=reason));continue
        native=cells(local_grid,points)
        for anchor in rng.choice(len(points),min(a.patches_per_frame,len(points)),replace=False):
            motifs.append(extract_motif(native,int(anchor),a.max_patch_points,rng))
            ranges.append(native[anchor,0]*config.range_step_m)
        accepted.append(dict(sequence=name,frame=fid))
    if not motifs:raise ValueError('No matched training frames; check scene origins and configuration')
    offsets=np.zeros((len(motifs),a.max_patch_points,3),np.int16)
    for i,m in enumerate(motifs):offsets[i,:len(m)]=m
    lengths=np.array([len(m) for m in motifs],np.int16)
    metadata=dict(version='grid_occupancy_motifs_v1',fit_split='train',grid=asdict(config),
        arguments=vars(a),scene_origins=origins,cache_index_sha256=file_digest(Path(a.cache)/'index.json'),
        accepted_frames=accepted,skipped_frames=skipped,
        limits='Bounded local connected motifs, not complete cluster size distribution or RF physics; no absolute GT positions stored')
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as stream:np.savez_compressed(stream,offsets=offsets,lengths=lengths,
        ranges=np.asarray(ranges),metadata=np.asarray(json.dumps(metadata)))
    print(json.dumps(dict(output=str(out),training_frames=len(accepted),skipped_frames=len(skipped),
        motifs=len(motifs),multi_point_motif_fraction=float(np.mean(lengths>1)),mean_motif_points=float(lengths.mean())),indent=2))
    return 0


if __name__=='__main__':raise SystemExit(main())
