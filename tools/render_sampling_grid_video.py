"""Replay saved XYZ through a sensor sampling lattice; never rerun XYZ diffusion."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radar_diffusion.data import RadarFrameDataset,collate_frames,world_to_relative
from radar_diffusion.sampling_grid import SamplingGrid,grid_profile
from radar_diffusion.grid_occupancy import OccupancyBank,occupancy_descriptor,occupancy_error
from radar_diffusion.train import load_model_checkpoint,model_geometry_kwargs,resolve_device
from radar_diffusion.velocity import file_digest,load_velocity_branch
from radar_diffusion.evaluation_protocol import condition_seed
from radar_diffusion.metrics import evaluate_cloud_pair,summarize_metric_rows,CHAMFER_TAIL_KEYS,REFERENCE_DENSITY_KEYS
from radar_diffusion.video_render import (render_video,resolve_ffmpeg,_validate_data,
                                          VELOCITY_GREEN_DARK_PALETTE_NAME,
                                          VELOCITY_GREEN_PALETTE_NAME, VELOCITY_PALETTE_NAME)
from tools.render_sequence_video import pack_clouds,select_saved_frames,select_clip,predict_velocity
from tools.visualize_generation import _validate_checkpoint_cache


def nearest_vertex_distance(points, vertices):
    from scipy.spatial import cKDTree
    values = np.asarray(points, dtype=np.float64)
    if not len(values):
        return np.empty(0, dtype=np.float64)
    return cKDTree(np.asarray(vertices, dtype=np.float64)).query(values)[0]


def geometric_velocity_pair(data, frame, raw, projected, radar):
    """Unrestricted nearest-SMPL-vertex velocity and distance; no training."""
    from radar_diffusion.geometric_velocity import nearest_radial_velocity

    vertices = np.asarray(data['smpl_vertices'])
    timestamps = np.asarray(data['timestamps'])
    frame_ids = np.asarray(data['frame_indices'])
    previous, current = max(0, frame - 1), max(1, frame)
    empty = [np.full(len(values), np.nan) for values in (raw, projected)]
    empty_distance = [np.full(len(values), np.nan) for values in (raw, projected)]
    if frame_ids[current] - frame_ids[previous] != 1:
        return empty, empty_distance
    delta_time = float(timestamps[current] - timestamps[previous])
    if not np.isfinite(delta_time) or delta_time <= 0:
        return empty, empty_distance
    velocity = (vertices[current] - vertices[previous]) / delta_time
    result, distances = [], []
    for values in (raw, projected):
        predicted = nearest_radial_velocity(
            values, vertices[current], velocity, np.asarray(radar, dtype=np.float64),
            max_distance_m=None, positive_direction='toward')
        result.append(predicted['velocity'])
        distances.append(nearest_vertex_distance(values, vertices[current]))
    return result, distances


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,help='Saved learned-V video NPZ, with measured GT V')
    p.add_argument('--output',required=True,help='New MP4 prefix; also saves NPZ/JSON/preview')
    p.add_argument('--grid-profile',choices=('debug-current','training-audit'),required=True)
    p.add_argument('--origin',type=float,nargs=3,help='Scene origin in final CSV coordinates; overrides profile')
    p.add_argument('--occupancy-bank',help='Train-only relative motif NPZ; enables correlated occupancy resampling')
    p.add_argument('--resample-max-move',type=float,default=.12,help='Maximum assignment move for accepted multi-point motifs')
    p.add_argument('--velocity-source',choices=('recompute','preserve','geometric','hybrid'),default='recompute',
                   help='recompute: learned; geometric: unrestricted nearest SMPL vertex; hybrid: near geometric, far learned')
    p.add_argument('--hybrid-radius',type=float,default=.15,
                   help='Hybrid near/far threshold in meters (default .15)')
    p.add_argument('--cache');p.add_argument('--xyz-checkpoint');p.add_argument('--velocity-checkpoint')
    p.add_argument('--allow-velocity-parent-mismatch',action='store_true',
                   help='Allow a V4 XYZ checkpoint with a V3-trained velocity branch; qualitative only')
    p.add_argument('--velocity-palette',choices=(VELOCITY_PALETTE_NAME,VELOCITY_GREEN_PALETTE_NAME,
                                                 VELOCITY_GREEN_DARK_PALETTE_NAME),
                   default=VELOCITY_PALETTE_NAME)
    p.add_argument('--velocity-output',choices=('mean','sample'),default='mean')
    p.add_argument('--quantize-v',action='store_true',help='Apply Doppler quantization to projected panel only')
    p.add_argument('--source-panel',type=int,choices=(0,1),default=1,
                   help='Saved generated slot: learned-V archives have true generated XYZ in slot 1')
    p.add_argument('--start-frame',type=int);p.add_argument('--frames',type=int)
    p.add_argument('--seed',type=int,default=20261107);p.add_argument('--device',default='auto')
    p.add_argument('--velocity-limit',type=float,default=2.);p.add_argument('--fps',type=float)
    p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=720)
    p.add_argument('--ffmpeg');p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--progress-position',type=int,default=0)
    a=p.parse_args(argv)
    if (a.frames is not None and a.frames<1) or a.cpu_threads<1:p.error('Frames/threads must be positive')
    if not np.isfinite(a.velocity_limit) or a.velocity_limit<=0:p.error('Invalid velocity color limit')
    if a.velocity_source in ('recompute','hybrid') and not all((a.cache,a.xyz_checkpoint,a.velocity_checkpoint)):
        p.error(f'{a.velocity_source} requires cache, xyz-checkpoint, velocity-checkpoint')
    if a.velocity_source=='geometric' and a.velocity_checkpoint:
        p.error('geometric velocity does not use --velocity-checkpoint')
    if not np.isfinite(a.hybrid_radius) or a.hybrid_radius<=0:
        p.error('hybrid-radius must be positive')
    output=Path(a.output)
    if output.suffix.lower()!='.mp4':p.error('Output must end in .mp4')
    if any(output.with_suffix(s).exists() for s in ('.mp4','.npz','.json','.preview.png')):
        raise FileExistsError('Use a new output prefix')
    encoder=resolve_ffmpeg(a.ffmpeg)
    torch.set_num_threads(a.cpu_threads)
    with np.load(a.input,allow_pickle=False) as z:data={k:z[k] for k in z.files}
    data=select_saved_frames(data,a.start_frame,a.frames)
    _validate_data(data)
    if 'gt_velocity_toward_mps' not in data or 'generated_velocity_toward_mps' not in data:
        p.error('Input must contain saved measured and predicted V arrays')
    original=json.loads(str(data['metadata']))
    grid=SamplingGrid(grid_profile(a.grid_profile,a.origin))
    bank=OccupancyBank.load(a.occupancy_bank) if a.occupancy_bank else None
    if bank:
        bank.check_grid(grid)
        trained={r['sequence'] for r in bank.metadata.get('accepted_frames',[])}
        if original['split'] in ('val','test') and original['sequence'] in trained:
            raise ValueError('Target held-out sequence was used in the occupancy bank')
    device=resolve_device(a.device);model=branch=None;indices=None;loaded_hash=None;vp=None
    if a.velocity_source in ('recompute','hybrid'):
        loaded_hash=file_digest(a.velocity_checkpoint)
        model,cp,norm=load_model_checkpoint(a.xyz_checkpoint,device)
        branch,vp=load_velocity_branch(a.velocity_checkpoint,a.xyz_checkpoint,device,
                                       require_xyz_match=not a.allow_velocity_parent_mismatch)
        if file_digest(a.velocity_checkpoint)!=loaded_hash:raise ValueError('V checkpoint changed while loading')
        if original.get('xyz_checkpoint_sha256')!=file_digest(a.xyz_checkpoint):
            raise ValueError('Source XYZ checkpoint differs from the saved archive')
        ds=RadarFrameDataset(a.cache,original['split'],include_velocity=True)
        _validate_checkpoint_cache(model,cp,norm,ds.index)
        indices,_,times=select_clip(ds,original['sequence'],int(data['frame_indices'][0]),len(data['frame_indices']))
        if not np.allclose(times,data['timestamps'],atol=1e-6,rtol=0):raise ValueError('Cache timestamps differ')
    clouds=[];velocities=[];shifts=[];resampled_shifts=[];gt_shifts=[];outside=[];behind=[];degenerate=[];captions=[]
    spatial={'raw':[],'projected':[]}
    if bank:spatial['projection_only']=[]
    occupancy=[];resampling=[];occupancy_rows={'projection_only':[],'resampled':[]}
    hybrid_near=hybrid_far=0
    for i in tqdm(range(len(data['frame_indices'])),desc='Project saved XYZ + predict V',unit='frame',
                  position=a.progress_position,dynamic_ncols=True):
        slot=2*i+a.source_panel;lo,hi=data['generated_offsets'][slot:slot+2]
        raw=data['generated_points'][lo:hi].astype(float)
        result=grid.project(raw);projected=result['points']
        projection_only=projected.copy();output_shift=result['displacement_m']
        if bank:
            resampled=bank.resample(grid,raw,seed=condition_seed(a.seed,
                f"{original['sequence']}:{int(data['frame_indices'][i])}:occupancy",0),max_move_m=a.resample_max_move)
            projected=resampled['points'];output_shift=resampled['displacement_m']
            resampling.append({k:v for k,v in resampled.items() if k not in ('points','displacement_m')})
        g0,g1=data['gt_offsets'][i:i+2];truth=data['gt_points'][g0:g1]
        gt_shifts.extend(grid.project(truth)['displacement_m'].tolist())
        if bank:
            occupancy.append(dict(frame=int(data['frame_indices'][i]),
                projection_only=occupancy_descriptor(grid,projection_only),
                resampled=occupancy_descriptor(grid,projected),gt=occupancy_descriptor(grid,truth)))
            for name in occupancy_rows:
                error=occupancy_error(occupancy[-1][name],occupancy[-1]['gt'])
                occupancy_rows[name].append(dict(condition_id=int(data['frame_indices'][i]),**error))
        if branch:
            item=ds[indices[i]]
            if item['frame_index']!=int(data['frame_indices'][i]):raise ValueError('Frame IDs differ')
            check=item['points'].numpy()*norm['xyz_scale']+item['center'].numpy()
            if check.shape!=truth.shape or not np.allclose(check,truth,atol=1e-5,rtol=0):
                raise ValueError('GT row order differs from source cache')
            batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in collate_frames([item]).items()}
            with torch.no_grad():encoded=model._prepare_condition(batch['features'],**model_geometry_kwargs(batch))
            pair=[]
            for coords in (raw,projected):
                relative=world_to_relative(coords,item['center'].numpy(),norm['xyz_scale']).astype(np.float32)
                # Common random seed: V differences reflect coordinates, not an extra RNG draw.
                seed=condition_seed(a.seed,f"{original['sequence']}:{item['frame_index']}:grid-V",0)
                pair.append(predict_velocity(branch,torch.from_numpy(relative).to(device),encoded,
                                             batch['surface_features'],device,seed,a.velocity_output))
        elif a.velocity_source=='geometric':
            pair,_=geometric_velocity_pair(data,i,raw,projected,original['radar_position_m'])
        else:
            pair=[data['generated_velocity_toward_mps'][lo:hi].copy() for _ in range(2)]
        if a.velocity_source=='hybrid':
            geo_pair,geo_distance=geometric_velocity_pair(
                data,i,raw,projected,original['radar_position_m'])
            hybrid=[]
            for learned,geometric,distance in zip(pair,geo_pair,geo_distance):
                near=(np.isfinite(distance) & (distance<=a.hybrid_radius)
                      & np.isfinite(geometric))
                hybrid.append(np.where(near,geometric,learned))
                hybrid_near+=int(near.sum());hybrid_far+=int((~near).sum())
            pair=hybrid
        if a.quantize_v:pair[1]=grid.quantize_velocity(pair[1])
        clouds.extend((raw,projected));velocities.extend(pair)
        shifts.extend(result['displacement_m'].tolist())
        if bank:resampled_shifts.extend(output_shift.tolist())
        outside.extend(result['outside_range'].tolist())
        behind.extend(result['behind_sensor'].tolist());degenerate.extend(result['degenerate_sight'].tolist())
        captions.append(f"Grid displacement mean={np.mean(output_shift)*100:.2f} cm" if len(raw) else 'Empty generated cloud')
        for name,coords in (('raw',raw),('projected',projected)):
            row=evaluate_cloud_pair(coords,truth,np.asarray(grid.config.origin_csv_m),np.array([0.,0.,-1.]))
            row['condition_id']=int(data['frame_indices'][i]);spatial[name].append(row)
        if bank:
            row=evaluate_cloud_pair(projection_only,truth,np.asarray(grid.config.origin_csv_m),np.array([0.,0.,-1.]))
            row['condition_id']=int(data['frame_indices'][i]);spatial['projection_only'].append(row)
    points,offsets=pack_clouds(clouds)
    meta={**original,'generated_labels':['Raw generated XYZ','Grid projected XYZ'],
        'source_archive':str(Path(a.input).resolve()),'source_archive_sha256':file_digest(a.input),
        'source_panel':a.source_panel,'sampling_grid_profile':a.grid_profile,'sampling_grid':asdict(grid.config),
        'grid_sampling_seed':a.seed,
        'model_condition_radar_position_m':original['radar_position_m'],
        'radar_position_m':list(grid.config.origin_csv_m),'velocity_source':a.velocity_source,
        'grid_velocity_output':('hybrid: near geometric, far learned'
            if a.velocity_source=='hybrid' else
            (a.velocity_output if branch else
             ('geometric nearest vertex (unrestricted)' if a.velocity_source=='geometric'
              else 'preserved source V'))),
        'grid_velocity_checkpoint_sha256':loaded_hash,'grid_velocity_epoch':vp['epoch'] if branch else None,
        'velocity_parent_mismatch':bool(a.allow_velocity_parent_mismatch),
        'velocity_parent_xyz_sha256':vp.get('xyz_checkpoint_sha256') if vp else None,
        'xyz_checkpoint_sha256':file_digest(a.xyz_checkpoint) if branch else original.get('xyz_checkpoint_sha256'),
        'geometric_velocity_radius_m':None,
        'geometric_velocity_radar_position_m':(original.get('radar_position_m')
            if a.velocity_source in ('geometric','hybrid') else None),
        'geometric_velocity_source':('full SMPL mesh vertices, frame difference'
            if a.velocity_source in ('geometric','hybrid') else None),
        'hybrid_radius_m':a.hybrid_radius if a.velocity_source=='hybrid' else None,
        'hybrid_near_points':hybrid_near if a.velocity_source=='hybrid' else None,
        'hybrid_far_points':hybrid_far if a.velocity_source=='hybrid' else None,
        'hybrid_near_fraction':(hybrid_near/(hybrid_near+hybrid_far)
            if a.velocity_source=='hybrid' and (hybrid_near+hybrid_far) else None),
        'velocity_palette':a.velocity_palette,
        'quantize_v':a.quantize_v,'grid_experiment':'Same raw XYZ; no diffusion rerun, no dropping, merging or jitter'}
    if bank:
        meta.update(generated_labels=['Raw generated XYZ','Occupancy resampled XYZ'],
            occupancy_bank_sha256=file_digest(a.occupancy_bank),occupancy_fit_split=bank.metadata['fit_split'],
            resample_max_move_m=a.resample_max_move,grid_experiment='Correlated local occupancy motifs sampled from train-only bank; no GT target used for resampling')
    saved={k:data[k] for k in ('frame_indices','timestamps','smpl_vertices','smpl_joints','smpl_faces','gt_points','gt_offsets','gt_velocity_toward_mps')}
    saved.update(generated_points=points,generated_offsets=offsets,
        generated_velocity_toward_mps=np.concatenate(velocities),metadata=np.asarray(json.dumps(meta)))
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.with_suffix('.npz').open('xb') as stream:np.savez_compressed(stream,**saved)
    if a.velocity_source=='hybrid':
        sources=('Measured V','Hybrid V','Grid + hybrid V')
        note=(f'GT measured V | raw generated XYZ + hybrid V (<= {a.hybrid_radius:g} m geometric, '
              f'far learned) | occupancy resampled XYZ + same hybrid V; V3 branch on V4, qualitative')
    elif branch:
        mode=a.velocity_output
        sources=('Measured V',f'Learned {mode} V',f'Grid + {mode} V')
        note=('GT | raw generated XYZ | correlated occupancy resampling; fixed N, train-only motifs'
              if bank else 'GT | same raw generated XYZ | sampling-grid projected XYZ; no pointwise GT V labels for generated points')
    elif a.velocity_source=='geometric':
        sources=('Measured V','Geometric V','Grid + geometric V')
        note=('GT measured V | raw generated XYZ + unrestricted nearest-vertex geometric V | '
              'occupancy resampled XYZ + same geometric V; no training')
    else:
        sources=('Measured V','Preserved V','Grid + preserved V')
        note=('GT | raw generated XYZ | correlated occupancy resampling; fixed N, train-only motifs'
              if bank else 'GT | same raw generated XYZ | sampling-grid projected XYZ; preserved source V')
    result=render_video(saved,output,radial_velocity=True,gt_csv_velocity=saved['gt_velocity_toward_mps'],
        gt_csv_sign='toward',predicted_velocity_toward_mps=saved['generated_velocity_toward_mps'],
        velocity_sources=sources,velocity_limit_mps=a.velocity_limit,
        velocity_palette=a.velocity_palette,
        fps=a.fps,width=a.width,height=a.height,ffmpeg=encoder,frame_annotations=captions,progress_position=a.progress_position,
        velocity_comparison_note=note)
    def stats(x):
        return dict(mean=float(np.mean(x)),p95=float(np.percentile(x,95)),maximum=float(np.max(x))) if len(x) else None
    summary=dict(projection_displacement_m=stats(shifts),gt_grid_residual_m=stats(gt_shifts),
        points=len(shifts),outside_range_points=int(sum(outside)),behind_sensor_points=int(sum(behind)),
        degenerate_sight_points=int(sum(degenerate)),count_preserved=True,
        gt_grid_note='Diagnostic only; origin is not fitted to the selected GT. High residual may indicate another scene calibration.')
    if bank:
        summary.update(resampled_displacement_m=stats(resampled_shifts),
            motif_assigned_points=sum(r['motif_points'] for r in resampling),
            rearranged_from_projection_points=sum(r['rearranged_from_projection_points'] for r in resampling),
            singleton_fallback_points=sum(r['singleton_fallback_points'] for r in resampling),
            sampled_singleton_points=sum(r['sampled_singleton_points'] for r in resampling))
        if summary['rearranged_from_projection_points']==0:
            print('No additional occupancy rearrangement occurred; inspect bank motifs, local density and fallback limits.',flush=True)
    keys=('chamfer_m',*CHAMFER_TAIL_KEYS,'f1_10cm',*REFERENCE_DENSITY_KEYS)
    report={**meta,**result,'projection_summary':summary,
            'spatial_comparison':{k:summarize_metric_rows(v,keys) for k,v in spatial.items()},
            'occupancy_diagnostics':occupancy,'resampling_diagnostics':resampling,
            'occupancy_comparison':{k:summarize_metric_rows(v,tuple(sorted(v[0].keys()-{'condition_id'})))
                for k,v in occupancy_rows.items() if v}}
    output.with_suffix('.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(output=str(output),**summary),indent=2),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
