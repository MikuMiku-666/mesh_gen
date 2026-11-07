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
from radar_diffusion.data import RadarFrameDataset,collate_frames,read_radar_csv,relative_to_world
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


def mode_name(rho):
    return 'independent' if rho is None else 'noise_rho_' + str(float(rho)).replace('.', 'p')


def mode_label(rho):
    return 'Independent (rho=0)' if rho is None else f'AR(1) rho={rho:g}'


def paired_view(master, rho):
    metadata = json.loads(str(master['metadata']))
    mode_count = int(metadata['n_samples'])
    modes = metadata.get('modes', [])
    if not modes or modes[0] != mode_name(None) or mode_name(rho) not in modes:
        raise ValueError(f'Archive does not contain independent and {mode_name(rho)} sampling modes')
    variant = modes.index(mode_name(rho))
    offsets = master['generated_offsets']
    points = master['generated_points']
    clouds = []
    for frame in range(len(master['frame_indices'])):
        for mode in (0, variant):
            index = frame * mode_count + mode
            clouds.append(points[int(offsets[index]):int(offsets[index + 1])])
    generated, generated_offsets = pack_clouds(clouds)
    metadata.update(n_samples=2, generated_labels=[mode_label(None), mode_label(rho)],
                    comparison_rho=float(rho))
    keys = ('frame_indices', 'timestamps', 'smpl_vertices', 'smpl_joints', 'smpl_faces',
            'gt_points', 'gt_offsets')
    return dict(**{key: master[key] for key in keys}, generated_points=generated,
                generated_offsets=generated_offsets, bounds_points=points,
                metadata=np.asarray(json.dumps(metadata)))


def select_saved_frames(data, start_frame, frames):
    if start_frame is None and not frames:
        return data
    ids = data['frame_indices']
    matches = np.flatnonzero(ids == (ids[0] if start_frame is None else start_frame))
    if len(matches) != 1:
        raise ValueError('--start-frame is not a uniquely saved frame')
    start = int(matches[0])
    end = start + frames if frames else len(ids)
    if end > len(ids):
        raise ValueError('Requested --frames extends beyond the saved clip')
    selected = dict(data)
    for key in ('frame_indices', 'timestamps', 'smpl_vertices', 'smpl_joints'):
        selected[key] = data[key][start:end]
    for key, stride in (('gt', 1), ('generated', 2)):
        offsets = data[f'{key}_offsets'][start * stride:end * stride + 1]
        selected[f'{key}_points'] = data[f'{key}_points'][offsets[0]:offsets[-1]]
        selected[f'{key}_offsets'] = offsets - offsets[0]
    metadata = json.loads(str(data['metadata']))
    if 'per_frame_seeds' in metadata:
        metadata['per_frame_seeds'] = metadata['per_frame_seeds'][start:end]
    selected['metadata'] = np.asarray(json.dumps(metadata))
    return selected


def measured_gt_velocities(data, csv_path):
    attributes, offsets, timestamps, valid, _ = read_radar_csv(Path(csv_path))
    rows = {}
    for row in np.flatnonzero(valid):
        time = timestamps[row]
        rows[time] = None if time in rows else row
    values = []
    for frame, time in enumerate(data['timestamps']):
        row = rows.get(time)
        if row is None:
            raise ValueError(f'GT CSV has no unique row at saved timestamp {time}')
        points = attributes[offsets[row]:offsets[row + 1]]
        start, end = data['gt_offsets'][frame:frame + 2]
        if len(points) != end - start or not np.allclose(
                points[:, :3], data['gt_points'][start:end], rtol=0, atol=1e-5):
            raise ValueError(f'GT CSV XYZ does not match the saved points at timestamp {time}')
        values.append(points[:, 3])
    return np.concatenate(values)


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
    p.add_argument('--start-frame',type=int);p.add_argument('--frames',type=int)
    p.add_argument('--steps',type=int,default=50);p.add_argument('--seed',type=int,default=20261103)
    p.add_argument('--device',default='auto');p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--render-only',help='Previously saved .npz; skip model and SMPL asset loading')
    p.add_argument('--comparison-rho',type=float,help='Select an AR(1) mode from a temporal gallery NPZ')
    p.add_argument('--radial-velocity',action='store_true',help='Color each point by SMPL radial velocity')
    p.add_argument('--velocity-radius',type=float,default=.15,
                   help='Nearest SMPL vertex radius in meters; 0 assigns all distances (default .15)')
    p.add_argument('--gt-radar-csv',help='With --radial-velocity, color GT by measured CSV V (assumed m/s)')
    p.add_argument('--gt-velocity-sign',choices=('away','toward'),default='away',
                   help='Assumed positive direction in CSV V before conversion (default: away)')
    p.add_argument('--output',required=True,help='New MP4 path; adjacent .npz and .json also saved')
    p.add_argument('--fps',type=float,help='Playback FPS; default derived from median cached timestamp interval')
    p.add_argument('--camera-elev',type=float,default=20.);p.add_argument('--camera-azim',type=float,default=-65.)
    p.add_argument('--rotate-camera',action='store_true')
    p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=720)
    p.add_argument('--mesh-alpha',type=float,default=.10);p.add_argument('--point-size',type=float,default=10.)
    p.add_argument('--ffmpeg',help='Optional ffmpeg executable path')
    args=p.parse_args(argv)
    if args.frames is not None and args.frames < 0:p.error('--frames must be nonnegative')
    if args.radial_velocity and args.frames == 1:p.error('--radial-velocity requires at least two frames')
    if args.comparison_rho is not None and not (args.render_only and 0 < args.comparison_rho < 1):
        p.error('--comparison-rho must be between 0 and 1 and requires --render-only')
    if args.gt_radar_csv and not args.radial_velocity:p.error('--gt-radar-csv requires --radial-velocity')
    if not np.isfinite(args.velocity_radius) or args.velocity_radius < 0:
        p.error('--velocity-radius must be finite and nonnegative; use 0 for unrestricted')
    if args.velocity_radius != .15 and not args.radial_velocity:p.error('--velocity-radius requires --radial-velocity')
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
        if args.comparison_rho is not None:
            data = paired_view(data, args.comparison_rho)
        data = select_saved_frames(data, args.start_frame, args.frames)
        data_path=str(Path(args.render_only).resolve())
    else:
        if not all([args.cache,args.checkpoint,args.data_root,args.sequence]):
            p.error('--cache, --checkpoint, --data-root and --sequence are required unless --render-only is used')
        if output.with_suffix('.npz').exists() or output.with_suffix('.json').exists():
            raise FileExistsError('Video sidecar already exists; choose a new output or use --render-only')
        if args.frames is None:
            args.frames = 150
        data=collect_clip(args)
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.with_suffix('.npz').open('wb') as stream:np.savez_compressed(stream,**data)
        data_path=str(output.with_suffix('.npz').resolve())
    gt_velocity = measured_gt_velocities(data, args.gt_radar_csv) if args.gt_radar_csv else None
    result=render_video(data,output,fps=args.fps,elev=args.camera_elev,azim=args.camera_azim,
        rotate_camera=args.rotate_camera,width=args.width,height=args.height,
        mesh_alpha=args.mesh_alpha,point_size=args.point_size,ffmpeg=args.ffmpeg,
        radial_velocity=args.radial_velocity,gt_csv_velocity=gt_velocity,gt_csv_sign=args.gt_velocity_sign,
        velocity_radius_m=args.velocity_radius or None)
    metadata={**json.loads(str(data['metadata'])),**result,'data_file':data_path}
    output.with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(dict(output=str(output),frames=len(data['frame_indices']),data_file=data_path)))
    return 0


if __name__=='__main__':raise SystemExit(main())
