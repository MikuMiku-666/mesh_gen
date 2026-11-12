"""Select an active continuous clip from every held-out sequence and render it.

Selection uses only cached SMPL pose changes, never generated-cloud quality.
The manifest and per-video logs support inspection and safe resume.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import codecs
import hashlib
import json
from pathlib import Path
from queue import Queue
import subprocess
import sys
import time
import threading

import numpy as np
from tqdm import tqdm


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def plan_clips(cache, index, split, length, one_per_action=False, priorities=(), actions=()):
    clips, skipped = [], []
    splits = ('val','test') if split == 'heldout' else (split,)
    sequence_splits = {name:part for part in splits for name in index['splits'][part]}
    for name in tqdm(sorted(sequence_splits),desc='Select continuous clips',unit='sequence'):
        try:
            interval=choose_clip(cache,index['sequences'][name],length,
                                 float(index.get('max_gap_seconds',.25)))
        except ValueError as error:
            skipped.append(dict(sequence=name,reason=str(error)))
            continue
        action=name.split('_move_',1)[1].rsplit('_',1)[0]
        clips.append(dict(sequence=name,action=action,split=sequence_splits[name],**interval,
            output=f'{name}_{interval["start_frame"]}_{interval["end_frame"]}.mp4',status='pending'))
    if actions:
        wanted=set(actions)
        clips=[clip for clip in clips if clip['action'] in wanted]
    if one_per_action:
        chosen={}
        for clip in sorted(clips,key=lambda c:(-c['pose_motion_score'],c['sequence'])):
            chosen.setdefault(clip['action'],clip)
        clips=list(chosen.values())
    order={a:i for i,a in enumerate(priorities)}
    clips.sort(key=lambda c:(order.get(c['action'],len(order)),c['action'],c['sequence']))
    return clips,skipped


def run_logged(command, path, live):
    """Keep child tqdm carriage returns intact; tee all output into its log."""
    decoder=codecs.getincrementaldecoder('utf-8')(errors='replace')
    with path.open('ab') as log, subprocess.Popen(command,stdout=subprocess.PIPE,
                                                 stderr=subprocess.STDOUT) as process:
        try:
            while True:
                chunk=process.stdout.read1(4096)
                if not chunk:break
                log.write(chunk);log.flush()
                if live:
                    sys.stderr.write(decoder.decode(chunk));sys.stderr.flush()
            if live:
                sys.stderr.write(decoder.decode(b'',final=True));sys.stderr.flush()
            return process.wait()
        except BaseException:
            process.terminate();process.wait()
            raise


def choose_clip(cache, entry, length, max_gap):
    with np.load(cache / entry['file'], allow_pickle=False) as z:
        centers = z['centers'].astype(np.int64)
        ids = z['frame_indices'][centers]
        times = z['timestamps'][centers]
        # The first 144 channels encode the 24 SMPL joint rotations in 6D.
        pose = z['features'][centers, :144].astype(np.float64)
    links = ((np.diff(ids) == 1) & (np.diff(centers) == 1)
             & np.isfinite(times[:-1]) & np.isfinite(times[1:])
             & (np.diff(times) > 0) & (np.diff(times) <= max_gap))
    boundaries = np.r_[0, np.flatnonzero(~links) + 1, len(ids)]
    candidates = []
    energy = np.r_[0., np.linalg.norm(np.diff(pose, axis=0), axis=1)]
    prefix = np.r_[0., np.cumsum(energy)]
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if b - a < length:
            continue
        for start in range(int(a), int(b) - length + 1):
            score = float(prefix[start + length] - prefix[start + 1])
            if np.isfinite(score):
                candidates.append((score, -start, start))
    if not candidates:
        raise ValueError(f'No continuous {length}-frame interval: {entry["file"]}')
    score, _, start = max(candidates)
    return dict(start_frame=int(ids[start]), end_frame=int(ids[start + length - 1]),
                frames=length, pose_motion_score=score)


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--compare-cache',help='V4 96-anchor cache for GT / 48 / 96 videos')
    p.add_argument('--compare-checkpoint',help='V4 96-anchor checkpoint for the third panel')
    p.add_argument('--data-root', required=True)
    p.add_argument('--smpl-model', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--split', choices=['train', 'val', 'test', 'heldout'], default='test',
                   help='heldout searches both val and test for eligible clips')
    p.add_argument('--frames', type=int, default=150)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--seed', type=int, default=20261103)
    device_args = p.add_mutually_exclusive_group()
    device_args.add_argument('--device', default='cuda')
    device_args.add_argument('--devices', nargs='+', help='Distribute concurrent sequences across these devices')
    p.add_argument('--workers', type=int, default=1, help='Concurrent video processes; size to available GPU memory')
    p.add_argument('--velocity-checkpoint',help='Three-panel learned-V comparison for every clip')
    p.add_argument('--allow-velocity-parent-mismatch',action='store_true',
                   help='Allow a V4 XYZ checkpoint with a V3-trained velocity branch; qualitative only')
    p.add_argument('--velocity-output',choices=('mean','sample'),default='mean')
    p.add_argument('--velocity-limit',type=float,default=2.)
    p.add_argument('--ffmpeg',help='Optional ffmpeg executable path')
    p.add_argument('--actions',nargs='+',help='Only render these action names')
    p.add_argument('--one-per-action',action='store_true',help='Choose one eligible active clip per action')
    p.add_argument('--prioritize-actions',nargs='+',default=['jumpjack','walking','boxing'])
    p.add_argument('--plan-only', action='store_true')
    args = p.parse_args(argv)
    if bool(args.compare_cache)!=bool(args.compare_checkpoint):
        p.error('--compare-cache and --compare-checkpoint must be provided together')
    if args.compare_checkpoint and args.velocity_checkpoint:
        p.error('Anchor comparison uses geometric velocity coloring for the two XYZ checkpoints')
    if args.workers < 1:
        p.error('--workers must be positive')
    if args.frames < 2:
        p.error('--frames must be at least 2')
    if args.steps<1 or not np.isfinite(args.velocity_limit) or args.velocity_limit<=0:
        p.error('Steps and velocity color limit must be positive')
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    settings = {k: str(Path(getattr(args, k)).resolve())
                for k in ['cache', 'checkpoint', 'data_root', 'smpl_model']}
    settings.update(split=args.split, frames=args.frames, steps=args.steps,
                    seed=args.seed, device=args.device)
    if args.devices:
        settings['devices'] = args.devices
    if args.compare_checkpoint:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from radar_diffusion.video_render import VELOCITY_PALETTE_NAME
        settings.update(compare_cache=str(Path(args.compare_cache).resolve()),
                        compare_checkpoint=str(Path(args.compare_checkpoint).resolve()),
                        xyz_checkpoint_sha256=digest(args.checkpoint),
                        compare_checkpoint_sha256=digest(args.compare_checkpoint),
                        cache_index_sha256=digest(Path(args.cache)/'index.json'),
                        compare_cache_index_sha256=digest(Path(args.compare_cache)/'index.json'),
                        velocity_limit=args.velocity_limit, velocity_palette=VELOCITY_PALETTE_NAME)
    if args.one_per_action:
        settings.update(one_per_action=True,prioritize_actions=args.prioritize_actions)
    if args.velocity_checkpoint:
        settings.update(velocity_checkpoint=str(Path(args.velocity_checkpoint).resolve()),
            velocity_output=args.velocity_output,velocity_limit=args.velocity_limit,
            velocity_checkpoint_sha256=digest(args.velocity_checkpoint),
            xyz_checkpoint_sha256=digest(args.checkpoint),
            cache_index_sha256=digest(Path(args.cache)/'index.json'))
    if args.actions:
        settings['actions']=list(args.actions)
    if args.allow_velocity_parent_mismatch:
        settings['allow_velocity_parent_mismatch']=True
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['settings'] != settings:
            raise ValueError('Existing manifest settings differ; use a new output directory')
    else:
        cache = Path(args.cache)
        index = json.loads((cache / 'index.json').read_text(encoding='utf-8'))
        if args.compare_checkpoint:
            other_cache = Path(args.compare_cache)
            other = json.loads((other_cache/'index.json').read_text(encoding='utf-8'))
            if index.get('max_gap_seconds',.25)!=other.get('max_gap_seconds',.25):
                raise ValueError('The 48- and 96-anchor caches use different timestamp gap limits')
            splits = ('val','test') if args.split=='heldout' else (args.split,)
            if any(set(index['splits'][part]) != set(other['splits'][part]) for part in splits):
                raise ValueError('The 48- and 96-anchor caches must have the same sequences in the selected split')
            for part in splits:
                for name in index['splits'][part]:
                    left = (cache/index['sequences'][name]['file']).resolve()
                    right = (other_cache/other['sequences'][name]['file']).resolve()
                    if left!=right:
                        raise ValueError(f'The 48- and 96-anchor caches use different radar files for {name}')
        clips,skipped=plan_clips(cache,index,args.split,args.frames,args.one_per_action,
                                 args.prioritize_actions,tuple(args.actions or ()))
        if not clips:raise ValueError('No eligible continuous clips in this split')
        manifest = dict(settings=settings,
                        selection='Maximum summed SMPL rotation change in a continuous window; earliest tie. '
                        'One eligible sequence per action if requested. No generated result or radar density used.',
                        skipped=skipped,clips=clips)
        save(manifest_path, manifest)
    clips = manifest['clips']
    if args.actions:
        missing=sorted(set(args.actions)-{c['action'] for c in clips})
        if missing:raise ValueError(f'Requested actions not found: {missing}')
    print(f'{len(clips)} clips, {len({c["action"] for c in clips})} actions', flush=True)
    print('Action order: '+', '.join(dict.fromkeys(c['action'] for c in clips)),flush=True)
    if manifest.get('skipped'):
        print(f'{len(manifest["skipped"])} sequences skipped; reasons in manifest.json',flush=True)
    if args.plan_only:
        return 0
    script = Path(__file__).with_name('render_sequence_video.py')
    lock = threading.RLock()
    devices = args.devices or [args.device]
    device_slots = Queue()
    for worker in range(args.workers):
        device_slots.put(devices[worker % len(devices)])

    def persist():
        with lock:
            save(manifest_path, manifest)

    def comparison_matches(metadata, clip):
        pair = metadata.get('anchor_comparison',{}).get('checkpoints',[])
        return (metadata.get('sequence')==clip['sequence']
                and metadata.get('split')==clip.get('split',args.split)
                and metadata.get('seed')==args.seed and metadata.get('sampling_steps')==args.steps
                and [item.get('anchors') for item in pair]==[48,96]
                and [item.get('sha256') for item in pair]==
                [settings['xyz_checkpoint_sha256'],settings['compare_checkpoint_sha256']])

    def render_one(number, clip, device):
        output = out / clip['output']
        clip_split = clip.get('split',args.split)
        sidecar = output.with_suffix('.json')
        if output.is_file() and output.stat().st_size > 0 and sidecar.is_file():
            metadata = json.loads(sidecar.read_text(encoding='utf-8'))
            if (metadata.get('sequence') == clip['sequence']
                    and metadata.get('split') == clip_split
                    and metadata.get('frame_count') == args.frames
                    and metadata.get('sampling_steps') == args.steps
                    and metadata.get('seed') == args.seed
                    and (not args.compare_checkpoint or (
                        comparison_matches(metadata,clip)
                        and metadata.get('frame_indices')==list(range(clip['start_frame'],clip['end_frame']+1))
                        and metadata.get('radial_velocity_coloring',{}).get('palette')==settings['velocity_palette']
                        and metadata.get('radial_velocity_coloring',{}).get('shared_color_limit_mps')==args.velocity_limit))
                    and (not args.velocity_checkpoint or (
                        metadata.get('velocity_checkpoint_sha256')==settings['velocity_checkpoint_sha256']
                        and metadata.get('xyz_checkpoint_sha256')==settings['xyz_checkpoint_sha256']
                        and metadata.get('velocity_output')==args.velocity_output
                        and metadata.get('velocity_parent_mismatch')==args.allow_velocity_parent_mismatch
                        and metadata.get('radial_velocity_coloring',{}).get('shared_color_limit_mps')==args.velocity_limit))):
                with lock:
                    clip['status'] = 'complete'
                    clip.pop('error', None)
                    persist()
                return
        # A failed encode may have saved all expensive sampling data already.
        if output.exists() or output.with_suffix('.preview.png').exists() or output.with_suffix('.json').exists():
            with lock:
                clip['status'] = 'failed'
                clip['error'] = 'Partial outputs exist; inspect them before retrying'
                persist()
            return
        command = [sys.executable, str(script), '--output', str(output)]
        if args.ffmpeg:
            command+=['--ffmpeg',args.ffmpeg]
        if args.compare_checkpoint:
            command+=['--velocity-limit',str(args.velocity_limit)]
        if args.velocity_checkpoint:
            if (digest(args.velocity_checkpoint)!=settings['velocity_checkpoint_sha256']
                    or digest(args.checkpoint)!=settings['xyz_checkpoint_sha256']):
                with lock:
                    clip.update(status='failed',error='Checkpoint changed during batch; preserve a fixed checkpoint and use a new output directory')
                    persist()
                return
            command+=['--velocity-limit',str(args.velocity_limit)]
            if args.allow_velocity_parent_mismatch:
                command.append('--allow-velocity-parent-mismatch')
        command+=['--progress-position','1']
        if output.with_suffix('.npz').exists():
            if args.compare_checkpoint:
                with np.load(output.with_suffix('.npz'),allow_pickle=False) as z:
                    stored=json.loads(str(z['metadata']))
                    expected_ids=np.arange(clip['start_frame'],clip['end_frame']+1)
                    archive_matches=comparison_matches(stored,clip) and np.array_equal(z['frame_indices'],expected_ids)
                if not archive_matches:
                    with lock:
                        clip.update(status='failed',error='Saved anchor comparison differs; use a new output directory')
                        persist()
                    return
            if args.velocity_checkpoint:
                with np.load(output.with_suffix('.npz'),allow_pickle=False) as z:
                    stored=json.loads(str(z['metadata']))
                if (stored.get('velocity_checkpoint_sha256')!=settings['velocity_checkpoint_sha256']
                        or stored.get('xyz_checkpoint_sha256')!=settings['xyz_checkpoint_sha256']
                        or stored.get('velocity_output')!=args.velocity_output):
                    with lock:
                        clip.update(status='failed',error='Saved NPZ V configuration differs; use a new output directory')
                        persist()
                    return
            command += ['--render-only', str(output.with_suffix('.npz'))]
        else:
            for key in ['cache', 'checkpoint', 'data_root', 'smpl_model']:
                command += ['--' + key.replace('_', '-'), settings[key]]
            command += ['--sequence', clip['sequence'], '--split', clip_split,
                        '--start-frame', str(clip['start_frame']), '--frames', str(args.frames),
                        '--steps', str(args.steps), '--seed', str(args.seed), '--device', device]
            if args.compare_checkpoint:
                command+=['--compare-cache',settings['compare_cache'],
                          '--compare-checkpoint',settings['compare_checkpoint']]
            if args.velocity_checkpoint:
                command+=['--velocity-checkpoint',settings['velocity_checkpoint'],
                          '--velocity-output',args.velocity_output]
        with lock:
            clip.update(status='running', started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
            clip.pop('error', None)
            persist()
        tqdm.write(f'[{number}/{len(clips)}] {clip["sequence"]}: {clip["start_frame"]}-{clip["end_frame"]}')
        start = time.monotonic()
        returncode=run_logged(command,output.with_suffix('.log'),live=args.workers==1)
        mismatch = False
        if returncode==0 and args.compare_checkpoint:
            metadata=json.loads(sidecar.read_text(encoding='utf-8'))
            mismatch=not comparison_matches(metadata,clip)
        with lock:
            clip['elapsed_seconds'] = round(time.monotonic() - start, 2)
            clip['status'] = 'complete' if returncode == 0 and not mismatch else 'failed'
            if returncode:
                clip['error'] = f'Exit {returncode}; see {output.with_suffix(".log").name}'
            elif mismatch:
                clip['error'] = 'Comparison checkpoint changed during rendering; use a new output directory'
            persist()
        tqdm.write(f'  {clip["status"]} ({clip["elapsed_seconds"]}s)')
    def render_with_device(number,clip):
        device = device_slots.get()
        try:
            render_one(number,clip,device)
        except (OSError, ValueError, KeyError) as error:
            with lock:
                clip.update(status='failed',error=str(error))
                persist()
        finally:
            device_slots.put(device)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(render_with_device, number, clip) for number, clip in enumerate(clips, 1)]
        with tqdm(total=len(clips),desc='Videos',unit='video',position=0,dynamic_ncols=True) as progress:
            for future in as_completed(futures):
                future.result()
                progress.update(1)
                progress.set_postfix(complete=sum(c['status']=='complete' for c in clips),
                                     failed=sum(c['status']=='failed' for c in clips),refresh=False)
    failed = [c['sequence'] for c in clips if c['status'] != 'complete']
    if args.compare_checkpoint and len(failed)<len(clips):
        from tools.build_velocity_gallery import build_gallery
        page,count=build_gallery(out)
        print(f'Gallery: {page} ({count} videos)',flush=True)
    print(json.dumps(dict(total=len(clips), complete=len(clips)-len(failed), failed=failed)), flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
