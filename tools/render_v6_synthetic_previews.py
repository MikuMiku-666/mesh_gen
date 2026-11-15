#!/usr/bin/env python3
"""Render representative 15-second real/synthetic V6 input comparisons on server.

Uses the already exported CSVs, never regenerates diffusion samples. Delegates
pose inference/rendering to mm-smpl's existing viewer; keeps raw rotations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.data import rotation_6d


def choose_clip(source, sequence, seconds, evaluated, fps=15.):
    """Choose active GT motion, without using prediction error or a best seed."""
    root = source / sequence
    with (root / 'pointcloud/pcdata_aligned.csv').open(encoding='utf-8-sig') as handle:
        times = np.asarray([float(row[0]) for row in csv.reader(handle)], dtype=np.float64)
    intervals = np.diff(times)
    dt = float(np.median(intervals[np.isfinite(intervals) & (intervals > 0)]))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f'{sequence}: cannot determine acquisition rate')
    length = int(round(seconds / dt))
    # Leave the causal model's initial window and final missing conditions aside.
    starts = np.arange(60, len(times) - length - 7 + 1)
    if length < 2 or not len(starts):
        raise ValueError(f'{sequence}: insufficient data for {seconds:g}s after warmup')
    labels = json.loads((root / 'smpl/smpl.json').read_text(encoding='utf-8-sig'))['frames']
    if len(labels) != len(times):
        raise ValueError(f'{sequence}: CSV/SMPL frame alignment differs')
    motion = np.zeros(len(times))
    previous = None
    for i, frame in enumerate(labels):
        persons = frame.get('persons', [])
        if len(persons) != 1:
            previous = None
            continue
        person = persons[0]
        angles = np.concatenate((np.asarray(person['Rh']).reshape(1, 3),
                                 np.asarray(person['poses']).reshape(24, 3)))
        pose = rotation_6d(angles).reshape(-1)
        translation = np.asarray(person['Th']).reshape(3)
        if not np.isfinite(pose).all() or not np.isfinite(translation).all():
            previous = None
            continue
        if previous is not None and 0 < times[i] - times[i - 1] <= .25:
            motion[i] = np.linalg.norm(pose - previous[0]) + np.linalg.norm(translation - previous[1])
        previous = pose, translation
    valid = np.zeros(len(times))
    for frame in evaluated:
        if 0 <= frame < len(valid):
            valid[frame] = 1
    def windows(array):
        prefix = np.r_[0., np.cumsum(array)]
        return prefix[starts + length] - prefix[starts]
    coverage = windows(valid) / length
    activity = windows(motion)
    candidates = np.flatnonzero(coverage >= .9)
    if not len(candidates):
        candidates = np.flatnonzero(coverage == coverage.max())
    # Tie-break toward the middle of the sequence, not toward a high model error.
    index = max(candidates, key=lambda j: (activity[j], -abs(starts[j] + length / 2 - len(times) / 2)))
    start = int(starts[index])
    return dict(sequence=sequence, start_frame=start, frames=length, stop_frame_exclusive=start + length,
                fps=fps, acquisition_fps=1 / dt, source_span_seconds=float(times[start + length - 1] - times[start]),
                source_requested_seconds=seconds, video_seconds=length / fps,
                common_evaluated_fraction=float(coverage[index]),
                selection='Highest GT pose/translation activity in a 15s window with >=90% common evaluated frames; '
                          'fallback to maximum coverage. No prediction-error selection.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smpl-root', type=Path, default=Path('/mnt/data/lzy/workspace/mm-smpl'))
    p.add_argument('--checkpoint', type=Path,
                   help='V6 checkpoint; default matches existing official V6 test videos')
    p.add_argument('--beta-window', type=int, default=1,
                   help='Causal shape aggregation; original official V6 test videos use 1')
    p.add_argument('--export-root', type=Path, default=Path('runs/v6_synth_v4cosine_v2'))
    p.add_argument('--set', default='pred_s20261112')
    p.add_argument('--seconds', type=float, default=15., help='Duration of original data to select; no frames dropped')
    p.add_argument('--fps', type=float, default=15., help='Playback FPS; lower values slow down the same source frames')
    p.add_argument('--devices', default='0,1', help='Physical GPU IDs; one independent sequence job per GPU')
    p.add_argument('--render-workers', type=int, default=4, help='CPU workers per GPU job')
    p.add_argument('--output', type=Path, default=Path('runs/v6_synth_v4cosine_v2/videos_test_15s_official_fps15'))
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    if (not np.isfinite(args.seconds) or args.seconds <= 0 or not np.isfinite(args.fps) or args.fps <= 0
            or args.render_workers < 1 or args.beta_window < 1):
        p.error('Duration, FPS, worker count and beta window must be positive')
    args.smpl_root, args.export_root, args.output = (path.resolve() for path in
                                                   (args.smpl_root, args.export_root, args.output))
    devices = [value.strip() for value in args.devices.split(',') if value.strip()]
    if not devices or len(devices) != len(set(devices)):
        p.error('Provide one or more distinct GPU IDs')
    report = json.loads((args.export_root / 'comparison_test/comparison.json').read_text())
    if args.set not in report:
        raise ValueError(f'Set not found in test comparison: {args.set}')
    sequences = sorted(report[args.set]['per_sequence'])
    source = args.smpl_root / 'dataset'
    gt_report = args.smpl_root / 'outputs/smpl_evaluation/v6_native_earlystop'
    def evaluated(path):
        result = {}
        with path.open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                result.setdefault(row['sequence'], set()).add(int(float(row['frame'])))
        return result
    real = evaluated(gt_report / 'per_frame.csv')
    synthetic = evaluated(args.export_root / 'evaluation' / args.set / 'per_frame.csv')
    clips = [choose_clip(source, sequence, args.seconds, real[sequence] & synthetic[sequence], args.fps)
             for sequence in sequences]
    checkpoint = args.checkpoint or Path('checkpoints/smplv6/v6_ptv2_official_enc3_g6_8_10_w51_b32/best.pt')
    if not checkpoint.is_absolute():
        checkpoint = args.smpl_root / checkpoint
    checkpoint = checkpoint.resolve()
    for path in (checkpoint, args.export_root / 'split.json', args.smpl_root / 'tools/visualize_smpl_predictions.py'):
        if not path.is_file():
            raise FileNotFoundError(path)
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    args.output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with checkpoint.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    manifest = dict(set=args.set, checkpoint=str(checkpoint), checkpoint_sha256=digest.hexdigest(),
        beta_window=args.beta_window, rotation_smoothing='none', playback_fps=args.fps, clips=clips,
        clip_selection_reference=str(gt_report),
        layout='Top: real input, GT mesh | V6 prediction. Bottom: generated input, GT mesh | V6 prediction.',
        note='Existing exported clouds, FP32 visualization inference, no rotation smoothing. '
             'Native evaluation frame lists select clips only: these videos are not a re-evaluation of the old error table. '
             'Camera angles match; each input viewer fits its own bounds.')
    target_manifest = args.output / 'manifest.json'
    if target_manifest.exists() and json.loads(target_manifest.read_text()) != manifest and not args.overwrite:
        raise FileExistsError('Preview settings changed: use a new --output or --overwrite')
    target_manifest.write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    def worker(gpu, cases):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        for clip in cases:
            sequence, start, frames = clip['sequence'], clip['start_frame'], clip['frames']
            final = args.output / f'{sequence}_15s.mp4'
            if final.exists() and final.stat().st_size and not args.overwrite:
                print(f'[GPU {gpu}] Reusing {final}', flush=True)
                continue
            videos = []
            for label, data_root in (('real', source), ('generated', args.export_root / args.set)):
                out = args.output / label
                empty_cache = args.output / 'unused_fps_cache' / label
                empty_cache.mkdir(parents=True, exist_ok=True)
                if any(empty_cache.iterdir()):
                    raise ValueError(f'Expected empty FPS cache: {empty_cache}')
                command = [sys.executable, 'tools/visualize_smpl_predictions.py', '--checkpoint', str(checkpoint),
                    '--data-root', str(data_root), '--split-manifest', str(args.export_root / 'split.json'),
                    '--cache-root', str(empty_cache), '--sequence', sequence, '--out-dir', str(out),
                    '--start-frame', str(start), '--max-frames', str(frames), '--fps', str(clip['fps']),
                    '--beta-window', str(args.beta_window), '--rotation-smoothing', 'none', '--batch-size', '32',
                    '--render-workers', str(args.render_workers), '--render-chunk-size', '32',
                    '--width', '1440', '--height', '720', '--elev', '18', '--azim', '-60', '--device', 'cuda']
                log = args.output / f'{sequence}_{label}.log'
                print(f'[GPU {gpu}] Rendering {sequence}: {label}, start={start}, frames={frames}', flush=True)
                with log.open('w') as handle:
                    subprocess.run(command, cwd=args.smpl_root, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
                videos.append(out / sequence / f'frames_{start:06d}_{start + frames - 1:06d}.mp4')
            temporary = final.with_name(final.stem + '.tmp.mp4')
            subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(videos[0]),
                '-i', str(videos[1]), '-filter_complex', '[0:v][1:v]vstack=inputs=2[v]', '-map', '[v]',
                '-an', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p', '-threads', '2',
                '-movflags', '+faststart', str(temporary)], check=True)
            os.replace(temporary, final)
            print(f'[done] {final}', flush=True)
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        jobs = [executor.submit(worker, gpu, clips[i::len(devices)]) for i, gpu in enumerate(devices)]
        for job in jobs:
            job.result()
    cards = ''.join(f'<h2>{html.escape(clip["sequence"])}</h2>'
        '<p>Top: real points / V6. Bottom: generated points / V6. Left: GT mesh; right: prediction.</p>'
        f'<p>Source: {clip["source_requested_seconds"]:g}s; playback: {clip["fps"]:g} FPS, {clip["video_seconds"]:.1f}s; all source frames retained.</p>'
        f'<video controls preload="none" style="width:100%;max-width:1100px" src="{clip["sequence"]}_15s.mp4"></video>' for clip in clips)
    (args.output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>V6 15s comparison</title>'
        '<h1>V6 real / synthetic input comparison</h1>' + cards, encoding='utf-8')
    print(f'Gallery: {args.output / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
