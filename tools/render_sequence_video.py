"""Render synchronized 3D GT/SMPL and two independent generated-cloud videos."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radar_diffusion.data import RadarFrameDataset,collate_frames,relative_to_world
from radar_diffusion.geometry import SMPLGeometry
from radar_diffusion.evaluation_protocol import condition_seed
from radar_diffusion.train import load_model_checkpoint,make_generator,model_geometry_kwargs,resolve_device
from tools.visualize_generation import _validate_checkpoint_cache


def select_clip(dataset, sequence, start_frame=None, frames=150):
    """Return consecutive accepted frame indices; never compress missing frames."""
    if sequence not in dataset.names:
        raise ValueError(f'Sequence not found in selected split: {sequence}')
    if frames<0:
        raise ValueError('frames must be positive, or 0 for the remaining sequence')
    seq=dataset.names.index(sequence);start=dataset.cumulative[seq-1] if seq else 0
    cached=dataset._load(sequence)
    centers=np.asarray(cached['centers'],dtype=np.int64)
    ids=np.asarray(cached['frame_indices'])[centers]
    if not len(ids):raise ValueError('Sequence has no accepted condition windows')
    first=int(ids[0]) if start_frame is None else int(start_frame)
    matches=np.flatnonzero(ids==first)
    if len(matches)!=1:
        raise ValueError(f'--start-frame {first} is not a uniquely accepted center frame')
    local=int(matches[0]);size=len(ids)-local if frames==0 else frames
    selected=ids[local:local+size]
    if len(selected)!=size or not np.array_equal(selected,np.arange(first,first+size)):
        raise ValueError('Requested interval contains missing/invalid frames or extends beyond the sequence; choose a shorter continuous range')
    row_indices=centers[local:local+size]
    times=np.asarray(cached['timestamps'])[row_indices].astype(np.float64)
    delta=np.diff(times)
    if (not np.isfinite(times).all() or (np.diff(row_indices)!=1).any() or (delta<=0).any()
            or (delta>float(dataset.index.get('max_gap_seconds',.25))).any()):
        raise ValueError('Requested interval has invalid or discontinuous timestamps')
    return list(range(start+local,start+local+size)),row_indices,times


def pack_clouds(clouds):
    offsets=np.zeros(len(clouds)+1,dtype=np.int64)
    offsets[1:]=np.cumsum([len(c) for c in clouds])
    points=np.concatenate(clouds,axis=0).astype(np.float32) if clouds else np.empty((0,3),np.float32)
    return points,offsets


def collect_clip(args):
    device=resolve_device(args.device)
    model,checkpoint,norm=load_model_checkpoint(args.checkpoint,device)
    if args.steps<1 or args.steps>model.config.diffusion_steps:
        raise ValueError('--steps must be between 1 and the model diffusion schedule length')
    dataset=RadarFrameDataset(args.cache,args.split)
    scale,radar,direction,_=_validate_checkpoint_cache(model,checkpoint,norm,dataset.index)
    indices,rows,times=select_clip(dataset,args.sequence,args.start_frame,args.frames)
    body=SMPLGeometry(args.smpl_model)
    geo=checkpoint.get('geometry') or {}
    if geo.get('asset_sha256') and geo['asset_sha256']!=body.metadata['asset_sha256']:
        raise ValueError('SMPL asset differs from checkpoint/cache geometry')
    source=Path(args.data_root)/args.sequence/'smpl/smpl.json'
    source_bytes=source.read_bytes();source_hash=hashlib.sha256(source_bytes).hexdigest()
    expected=dataset.index['sequences'][args.sequence].get('smpl_sha256')
    if expected and expected!=source_hash:
        raise ValueError('SMPL labels changed since geometry preparation')
    frames=json.loads(source_bytes.decode('utf-8-sig'))['frames']
    truth=[];generated=[];vertices=[];joints=[];frame_ids=[];seeds=[];faces=None
    for index,row in tqdm(list(zip(indices,rows)),desc='Generate 2 clouds/frame',unit='frame'):
        item=dataset[index];fid=item['frame_index']
        label=frames[int(row)]
        if int(label['frame_index'])!=fid:
            raise ValueError('SMPL frame order does not match the point-cloud cache')
        _,_,_,th,_,_=body._parse_frame(label)
        if not np.allclose(th,item['center'].numpy(),rtol=0,atol=1e-6):
            raise ValueError('SMPL translation differs from cache world reference')
        mesh=body.world_mesh(label)
        raw=collate_frames([item]);batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in raw.items()}
        truth.append(relative_to_world(item['points'].numpy(),item['center'].numpy(),scale))
        draw_seeds=[]
        for sample_id in (0,1):
            seed=condition_seed(args.seed,f'{args.sequence}:{fid}',sample_id)
            with torch.no_grad():
                result=model.sample(batch['features'],steps=args.steps,
                    generator=make_generator(device,seed),**model_geometry_kwargs(batch))
            cloud=result['points'][0][result['mask'][0]].cpu().numpy()
            if len(cloud)!=int(result['counts'][0]) or not np.isfinite(cloud).all():
                raise ValueError('Invalid generated cloud/mask/count')
            generated.append(relative_to_world(cloud,item['center'].numpy(),scale));draw_seeds.append(seed)
        vertices.append(mesh['vertices']);joints.append(mesh['joints']);faces=mesh['faces']
        frame_ids.append(fid);seeds.append(draw_seeds)
    gt,gt_offsets=pack_clouds(truth);gen,gen_offsets=pack_clouds(generated)
    metadata=dict(sequence=args.sequence,split=args.split,checkpoint=str(args.checkpoint),
        checkpoint_step=checkpoint['step'],architecture=getattr(model.config,'architecture','legacy'),
        weight_source='EMA' if checkpoint.get('ema_state_dict') is not None else 'online',
        seed=args.seed,sampling_steps=args.steps,n_samples=2,per_frame_seeds=seeds,
        radar_position_m=radar.tolist(),radar_direction=direction.tolist(),
        smpl_asset_sha256=body.metadata['asset_sha256'],smpl_labels_sha256=source_hash,
        coordinates='original world meters; same SMPL mesh in all three panels; no cloud alignment',
        temporal_sampling='independent hash-seeded diffusion per frame and sample; no smoothing or temporal generation model',
        alignment_status=dataset.index.get('alignment_status','unknown'),
        count_mode='autonomous model-predicted N; no GT count supplied to generation')
    return dict(frame_indices=np.asarray(frame_ids,np.int64),timestamps=times,
        smpl_vertices=np.stack(vertices),smpl_joints=np.stack(joints),smpl_faces=faces,
        gt_points=gt,gt_offsets=gt_offsets,generated_points=gen,generated_offsets=gen_offsets,
        metadata=np.asarray(json.dumps(metadata)))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache');p.add_argument('--checkpoint');p.add_argument('--data-root')
    p.add_argument('--smpl-model',default='assets/smpl/SMPL_NEUTRAL.pkl')
    p.add_argument('--sequence');p.add_argument('--split',choices=('train','val','test'),default='val')
    p.add_argument('--start-frame',type=int);p.add_argument('--frames',type=int,default=150)
    p.add_argument('--steps',type=int,default=50);p.add_argument('--seed',type=int,default=20261103)
    p.add_argument('--device',default='auto');p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--render-only',help='Previously saved .npz; skip all model/data/SMPL loading')
    p.add_argument('--output',required=True,help='New MP4 path; adjacent .npz and .json also saved')
    p.add_argument('--fps',type=float,help='Playback FPS; default derived from median cached timestamp interval')
    p.add_argument('--camera-elev',type=float,default=20.);p.add_argument('--camera-azim',type=float,default=-65.)
    p.add_argument('--rotate-camera',action='store_true')
    p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=720)
    p.add_argument('--mesh-alpha',type=float,default=.10);p.add_argument('--point-size',type=float,default=10.)
    p.add_argument('--ffmpeg',help='Optional ffmpeg executable path')
    args=p.parse_args(argv)
    if args.cpu_threads<1:p.error('--cpu-threads must be positive')
    if args.width<2 or args.height<2 or args.width%2 or args.height%2:
        p.error('--width and --height must be positive even integers')
    if (not np.isfinite([args.camera_elev,args.camera_azim,args.mesh_alpha,args.point_size]).all()
            or not -90<=args.camera_elev<=90 or not 0<=args.mesh_alpha<=1 or args.point_size<=0):
        p.error('Invalid camera angle, mesh alpha, or point size')
    if args.fps is not None and (not np.isfinite(args.fps) or args.fps<=0):
        p.error('--fps must be finite and positive')
    torch.set_num_threads(args.cpu_threads)
    output=Path(args.output)
    if output.suffix.lower()!='.mp4':p.error('--output must end in .mp4')
    # Keep a failed encoding's NPZ available for inexpensive render-only retries.
    if any(path.exists() for path in [output,output.with_suffix('.json'),output.with_suffix('.preview.png')]):
        raise FileExistsError('Use a new output video filename and sidecar names')
    from radar_diffusion.video_render import render_video,resolve_ffmpeg
    args.ffmpeg=resolve_ffmpeg(args.ffmpeg)
    if args.render_only:
        with np.load(args.render_only,allow_pickle=False) as z:data={k:z[k] for k in z.files}
        data_path=str(Path(args.render_only).resolve())
    else:
        if not all([args.cache,args.checkpoint,args.data_root,args.sequence]):
            p.error('--cache, --checkpoint, --data-root and --sequence are required unless --render-only is used')
        if output.with_suffix('.npz').exists() or output.with_suffix('.json').exists():
            raise FileExistsError('Video sidecar already exists; choose a new output or use --render-only')
        data=collect_clip(args)
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.with_suffix('.npz').open('wb') as stream:np.savez_compressed(stream,**data)
        data_path=str(output.with_suffix('.npz').resolve())
    result=render_video(data,output,fps=args.fps,elev=args.camera_elev,azim=args.camera_azim,
        rotate_camera=args.rotate_camera,width=args.width,height=args.height,
        mesh_alpha=args.mesh_alpha,point_size=args.point_size,ffmpeg=args.ffmpeg)
    metadata={**json.loads(str(data['metadata'])),**result,'data_file':data_path}
    output.with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(dict(output=str(output),frames=len(data['frame_indices']),data_file=data_path)))
    return 0


if __name__=='__main__':raise SystemExit(main())
