"""Select an active continuous clip from every held-out sequence and render it.

Selection uses only cached SMPL pose changes, never generated-cloud quality.
The manifest and per-video logs support inspection and safe resume.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
import threading

import numpy as np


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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--smpl-model', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    p.add_argument('--frames', type=int, default=150)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--seed', type=int, default=20261103)
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=1, help='Concurrent video processes; size to available GPU memory')
    p.add_argument('--plan-only', action='store_true')
    args = p.parse_args()
    if args.workers < 1:
        p.error('--workers must be positive')
    if args.frames < 2:
        p.error('--frames must be at least 2')
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'manifest.json'
    settings = {k: str(Path(getattr(args, k)).resolve())
                for k in ['cache', 'checkpoint', 'data_root', 'smpl_model']}
    settings.update(split=args.split, frames=args.frames, steps=args.steps,
                    seed=args.seed, device=args.device)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['settings'] != settings:
            raise ValueError('Existing manifest settings differ; use a new output directory')
    else:
        cache = Path(args.cache)
        index = json.loads((cache / 'index.json').read_text(encoding='utf-8'))
        clips = []
        for name in sorted(index['splits'][args.split]):
            interval = choose_clip(cache, index['sequences'][name], args.frames,
                                   float(index.get('max_gap_seconds', .25)))
            action = name.split('_move_', 1)[1].rsplit('_', 1)[0]
            filename = f'{name}_{interval["start_frame"]}_{interval["end_frame"]}.mp4'
            clips.append(dict(sequence=name, action=action, **interval,
                              output=filename, status='pending'))
        manifest = dict(settings=settings,
                        selection='All sequences in split; maximum summed SMPL joint rotation change over a continuous window; earliest tie. No generated result or radar density used.',
                        clips=clips)
        save(manifest_path, manifest)
    clips = manifest['clips']
    print(f'{len(clips)} clips, {len({c["action"] for c in clips})} actions', flush=True)
    if args.plan_only:
        return 0
    script = Path(__file__).with_name('render_sequence_video.py')
    lock = threading.RLock()

    def persist():
        with lock:
            save(manifest_path, manifest)

    def render_one(number, clip):
        output = out / clip['output']
        sidecar = output.with_suffix('.json')
        if output.is_file() and output.stat().st_size > 0 and sidecar.is_file():
            metadata = json.loads(sidecar.read_text(encoding='utf-8'))
            if (metadata.get('sequence') == clip['sequence']
                    and metadata.get('split') == args.split
                    and metadata.get('frame_count') == args.frames
                    and metadata.get('sampling_steps') == args.steps
                    and metadata.get('seed') == args.seed):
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
        if output.with_suffix('.npz').exists():
            command += ['--render-only', str(output.with_suffix('.npz'))]
        else:
            for key in ['cache', 'checkpoint', 'data_root', 'smpl_model']:
                command += ['--' + key.replace('_', '-'), settings[key]]
            command += ['--sequence', clip['sequence'], '--split', args.split,
                        '--start-frame', str(clip['start_frame']), '--frames', str(args.frames),
                        '--steps', str(args.steps), '--seed', str(args.seed), '--device', args.device]
        with lock:
            clip.update(status='running', started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
            clip.pop('error', None)
            persist()
        print(f'[{number}/{len(clips)}] {clip["sequence"]}: {clip["start_frame"]}-{clip["end_frame"]}', flush=True)
        start = time.monotonic()
        with output.with_suffix('.log').open('a', encoding='utf-8') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        with lock:
            clip['elapsed_seconds'] = round(time.monotonic() - start, 2)
            clip['status'] = 'complete' if result.returncode == 0 else 'failed'
            if result.returncode:
                clip['error'] = f'Exit {result.returncode}; see {output.with_suffix(".log").name}'
            persist()
        print(f'  {clip["status"]} ({clip["elapsed_seconds"]}s)', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(render_one, number, clip) for number, clip in enumerate(clips, 1)]
        for future in futures:
            future.result()
    failed = [c['sequence'] for c in clips if c['status'] != 'complete']
    print(json.dumps(dict(total=len(clips), complete=len(clips)-len(failed), failed=failed)), flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
