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
from radar_diffusion.video_render import render_video,resolve_ffmpeg,_validate_data
from tools.render_sequence_video import pack_clouds,select_saved_frames,select_clip,predict_velocity
from tools.visualize_generation import _validate_checkpoint_cache


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,help='Saved learned-V video NPZ, with measured GT V')
    p.add_argument('--output',required=True,help='New MP4 prefix; also saves NPZ/JSON/preview')
    p.add_argument('--grid-profile',choices=('debug-current','training-audit'),required=True)
    p.add_argument('--origin',type=float,nargs=3,help='Scene origin in final CSV coordinates; overrides profile')
    p.add_argument('--occupancy-bank',help='Train-only relative motif NPZ; enables correlated occupancy resampling')
    p.add_argument('--resample-max-move',type=float,default=.12,help='Maximum assignment move for accepted multi-point motifs')
    p.add_argument('--velocity-source',choices=('recompute','preserve'),default='recompute')
    p.add_argument('--cache');p.add_argument('--xyz-checkpoint');p.add_argument('--velocity-checkpoint')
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
    if a.velocity_source=='recompute' and not all((a.cache,a.xyz_checkpoint,a.velocity_checkpoint)):
        p.error('recompute requires cache, xyz-checkpoint, velocity-checkpoint')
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
    device=resolve_device(a.device);model=branch=None;indices=None;loaded_hash=None
    if a.velocity_source=='recompute':
        loaded_hash=file_digest(a.velocity_checkpoint)
        model,cp,norm=load_model_checkpoint(a.xyz_checkpoint,device)
        branch,vp=load_velocity_branch(a.velocity_checkpoint,a.xyz_checkpoint,device)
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
        else:
            pair=[data['generated_velocity_toward_mps'][lo:hi].copy() for _ in range(2)]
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
        'grid_velocity_output':a.velocity_output if branch else 'preserved source V',
        'grid_velocity_checkpoint_sha256':loaded_hash,'grid_velocity_epoch':vp['epoch'] if branch else None,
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
    mode=a.velocity_output if branch else 'preserved'
    result=render_video(saved,output,radial_velocity=True,gt_csv_velocity=saved['gt_velocity_toward_mps'],
        gt_csv_sign='toward',predicted_velocity_toward_mps=saved['generated_velocity_toward_mps'],
        velocity_sources=('Measured V',f'Learned {mode} V',f'Grid + {mode} V'),velocity_limit_mps=a.velocity_limit,
        fps=a.fps,width=a.width,height=a.height,ffmpeg=encoder,frame_annotations=captions,progress_position=a.progress_position,
        velocity_comparison_note=('GT | raw generated XYZ | correlated occupancy resampling; fixed N, train-only motifs'
            if bank else 'GT | same raw generated XYZ | sampling-grid projected XYZ; no pointwise GT V labels for generated points'))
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
