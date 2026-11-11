"""Render a three-panel GT / checkpoint-A / checkpoint-B mmBody comparison video.

Reads two ``predict_mmbody_v4.py`` output directories (each holding
``<sequence>/predictions.npz``), verifies they share the same cache, seeds and
GT, selects a continuous clip, and renders GT plus both predictions side by side
in absolute world coordinates. No grid/occupancy post-processing, alignment,
filtering or smoothing is applied. Run from the repository root.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.geometry import SMPLGeometry, load_projected_geometry
from radar_diffusion.velocity import file_digest
from radar_diffusion.video_render import render_video, resolve_ffmpeg
from tools.predict_mmbody_v4 import preview_data, preview_interval, save_json, save_npz


def _metadata(prediction):
    return json.loads(str(prediction['metadata']))


def validate_pair(a, b):
    """Confirm two prediction archives describe the same frames, seeds and GT."""
    for key in ('frame_indices', 'centers', 'per_frame_seeds', 'gt_offsets'):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f'Predictions differ in {key}; use matching cache/seed runs')
    if not np.allclose(a['timestamps'], b['timestamps'], rtol=0, atol=1e-6):
        raise ValueError('Predictions differ in timestamps')
    if not np.allclose(a['translations'], b['translations'], rtol=0, atol=1e-6):
        raise ValueError('Predictions differ in world translations')
    if not np.array_equal(a['gt_points'], b['gt_points']):
        raise ValueError('GT point clouds differ; the two runs do not share the same cache')
    ma, mb = _metadata(a), _metadata(b)
    for key in ('cache_index_sha256', 'seed', 'steps', 'smpl_asset_sha256', 'sequence'):
        if ma.get(key) != mb.get(key):
            raise ValueError(f'Prediction metadata differs in {key}')
    if ma.get('checkpoint_sha256') == mb.get('checkpoint_sha256'):
        raise ValueError('Both archives use the same checkpoint; nothing to compare')
    return dict(metadata_a=ma, metadata_b=mb,
                step_a=int(ma['checkpoint_step']), step_b=int(mb['checkpoint_step']))


def motion_interval(ids, centers, times, pose, seconds, max_gap):
    """Continuous interval spanning ``seconds`` with the largest SMPL pose change.

    ``pose`` is the per-center 6D joint-rotation feature block. Selection uses
    only cached pose motion, never generated-cloud quality; earliest wins ties.
    """
    ids, centers, times = map(np.asarray, (ids, centers, times))
    pose = np.asarray(pose, dtype=np.float64)
    if len(times) < 2 or not np.isfinite(times).all():
        raise ValueError('Need at least two frames with finite timestamps')
    links = ((np.diff(ids) == 1) & (np.diff(centers) == 1)
             & (np.diff(times) > 0) & (np.diff(times) <= max_gap))
    boundaries = np.r_[0, np.flatnonzero(~links) + 1, len(times)]
    energy = np.r_[0., np.linalg.norm(np.diff(pose, axis=0), axis=1)]
    prefix = np.r_[0., np.cumsum(energy)]
    best = None
    for start_seg, stop_seg in zip(boundaries[:-1], boundaries[1:]):
        for start in range(int(start_seg), int(stop_seg) - 1):
            end = int(np.searchsorted(times[start_seg:stop_seg], times[start] + seconds)) + int(start_seg) + 1
            if end > stop_seg or end - start < 2:
                continue
            score = float(prefix[end] - prefix[start + 1])
            if not np.isfinite(score):
                continue
            candidate = (score, -start, start, end)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    if best is None:
        raise ValueError(f'No continuous interval spanning {seconds:g} seconds')
    return best[2], best[3], best[0]


def comparison_data(a, b, start, stop, document, projected, body, metadata):
    """Build n_samples=2 render data: GT from A, generated panels interleaved A/B."""
    data = preview_data(a, start, stop, document, projected, body, metadata)
    a_offsets, a_points = data['generated_offsets'], data['generated_points']
    b_offsets, b_points = b['generated_offsets'], b['generated_points']
    parts, offsets = [], [0]
    for i in range(stop - start):
        cloud_a = a_points[a_offsets[i]:a_offsets[i + 1]]
        cloud_b = b_points[b_offsets[start + i]:b_offsets[start + i + 1]]
        parts.append(cloud_a)
        offsets.append(offsets[-1] + len(cloud_a))
        parts.append(cloud_b)
        offsets.append(offsets[-1] + len(cloud_b))
    data['generated_points'] = (np.concatenate(parts, axis=0) if parts
                                else np.empty((0, 3), dtype=np.float64))
    data['generated_offsets'] = np.asarray(offsets, dtype=np.int64)
    data['metadata'] = np.asarray(json.dumps(metadata))
    return data


def select_interval(cache, entry, prediction, seconds, selection, max_gap, start_frame=None):
    centers = np.asarray(prediction['centers'], dtype=np.int64)
    ids = np.asarray(prediction['frame_indices'], dtype=np.int64)
    times = np.asarray(prediction['timestamps'], dtype=np.float64)
    if start_frame is not None:
        matches = np.flatnonzero(ids == start_frame)
        if not len(matches):
            raise ValueError(f'--start-frame {start_frame} is not an accepted center')
        start = int(matches[0])
        end = int(np.searchsorted(times, times[start] + seconds)) + 1
        if end > len(times) or times[end - 1] - times[start] < seconds:
            raise ValueError(f'No continuous {seconds:g}s interval from frame {start_frame}')
        if np.any(np.diff(ids[start:end]) != 1) or np.any(np.diff(times[start:end]) <= 0):
            raise ValueError('Requested interval is not continuous')
        return start, end, None
    if selection == 'first':
        start, stop = preview_interval(ids, centers, times, seconds, max_gap)
        return start, stop, None
    with np.load(cache / entry['file'], allow_pickle=False) as z:
        pose = z['features'][centers, :144]
    return motion_interval(ids, centers, times, pose, seconds, max_gap)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True, type=Path, help='V4 mmBody cache used by both runs')
    p.add_argument('--predictions-a', required=True, type=Path, help='predict_mmbody_v4 output dir for checkpoint A')
    p.add_argument('--predictions-b', required=True, type=Path, help='predict_mmbody_v4 output dir for checkpoint B')
    p.add_argument('--data-root', required=True, type=Path, help='Converted mmBody root')
    p.add_argument('--smpl-model', type=Path, default=Path('assets/smpl/SMPL_NEUTRAL.pkl'))
    p.add_argument('--sequence', action='append', required=True, help='Test sequence name; repeatable')
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--seconds', type=float, default=10., help='Continuous capture span per clip')
    p.add_argument('--selection', choices=['motion', 'first'], default='motion',
                   help='motion: largest SMPL pose change; first: first eligible interval')
    p.add_argument('--start-frame', type=int, help='Explicit start frame (single sequence only)')
    p.add_argument('--label-a', help='Panel label for checkpoint A')
    p.add_argument('--label-b', help='Panel label for checkpoint B')
    p.add_argument('--width', type=int, default=1920)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--ffmpeg')
    p.add_argument('--plan-only', action='store_true', help='Print clip selection without rendering')
    args = p.parse_args(argv)
    if not np.isfinite(args.seconds) or args.seconds < 2:
        p.error('--seconds must be finite and >= 2')
    if min(args.width, args.height) < 2 or args.width % 2 or args.height % 2:
        p.error('--width and --height must be positive even numbers')
    if args.start_frame is not None and len(args.sequence) != 1:
        p.error('--start-frame requires exactly one --sequence')
    names = list(dict.fromkeys(args.sequence))
    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    max_gap = float(index.get('max_gap_seconds', .25))
    for name in names:
        if Path(name).name != name or name in ('.', '..') or name not in index['sequences']:
            raise ValueError(f'Unsafe or unknown sequence: {name}')

    plans = []
    for name in names:
        entry = index['sequences'][name]
        archive = args.predictions_a / name / 'predictions.npz'
        if args.plan_only and not archive.exists():
            with np.load(args.cache / entry['file'], allow_pickle=False) as z:
                centers = np.asarray(z['centers'], dtype=np.int64)
                prediction = dict(centers=centers, frame_indices=z['frame_indices'][centers],
                                  timestamps=z['timestamps'][centers])
        else:
            with np.load(archive, allow_pickle=False) as z:
                prediction = {k: z[k] for k in ('centers', 'frame_indices', 'timestamps')}
        try:
            start, stop, score = select_interval(args.cache, entry, prediction, args.seconds,
                                                 args.selection, max_gap, args.start_frame)
            plans.append(dict(sequence=name, start=start, stop=stop, frames=stop - start,
                              start_frame=int(prediction['frame_indices'][start]),
                              capture_seconds=float(prediction['timestamps'][stop - 1] - prediction['timestamps'][start]),
                              pose_motion_score=score))
        except ValueError as error:
            plans.append(dict(sequence=name, error=str(error)))
    if args.plan_only:
        print(json.dumps(plans, indent=2, ensure_ascii=False))
        return int(any('error' in plan for plan in plans))

    ffmpeg = resolve_ffmpeg(args.ffmpeg)
    body = SMPLGeometry(args.smpl_model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(version='mmbody_v4_checkpoint_comparison_v1',
                    cache_index_sha256=file_digest(args.cache / 'index.json'),
                    data_root=str(args.data_root.resolve()),
                    smpl_asset_sha256=body.metadata['asset_sha256'],
                    seconds=args.seconds, selection=args.selection,
                    start_frame=args.start_frame, width=args.width, height=args.height,
                    sequences=names)
    manifest_path = args.output_dir / 'manifest.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['settings'] != settings:
            raise ValueError('Output settings differ; choose a new --output-dir')
    manifest = dict(settings=settings, sequences=[])
    save_json(manifest_path, manifest)

    for plan in plans:
        record = dict(plan, status='failed')
        manifest['sequences'].append(record)
        if 'error' in plan:
            save_json(manifest_path, manifest)
            continue
        name = plan['sequence']
        folder = args.output_dir / name
        folder.mkdir(exist_ok=True)
        try:
            with np.load(args.predictions_a / name / 'predictions.npz', allow_pickle=False) as z:
                a = {k: z[k] for k in z.files}
            with np.load(args.predictions_b / name / 'predictions.npz', allow_pickle=False) as z:
                b = {k: z[k] for k in z.files}
            pair = validate_pair(a, b)
            ma = pair['metadata_a']
            if body.metadata['asset_sha256'] != ma['smpl_asset_sha256']:
                raise ValueError('SMPL asset differs from prediction archives')
            label_a = args.label_a or f"V4 step {pair['step_a']}"
            label_b = args.label_b or f"V4 step {pair['step_b']}"
            metadata = dict(ma, n_samples=2, generated_labels=[label_a, label_b],
                            checkpoint_step=pair['step_b'],
                            checkpoint_step_a=pair['step_a'], checkpoint_step_b=pair['step_b'],
                            checkpoint_a=ma.get('checkpoint'), checkpoint_b=pair['metadata_b'].get('checkpoint'),
                            coordinates='absolute world meters; no alignment, filtering, smoothing or grid post-processing',
                            count_mode='autonomous predicted N per checkpoint; no GT N supplied')
            smpl_path = args.data_root / name / 'smpl/smpl.json'
            document = json.loads(smpl_path.read_text(encoding='utf-8-sig'))
            projected = load_projected_geometry(smpl_path, document, body.metadata['asset_sha256'])
            data = comparison_data(a, b, plan['start'], plan['stop'], document, projected, body, metadata)
            fps = (len(data['timestamps']) - 1) / float(np.ptp(data['timestamps']))
            video = folder / 'comparison.mp4'
            sidecar = folder / 'comparison.json'
            if sidecar.exists() and video.exists() and video.stat().st_size:
                saved = json.loads(sidecar.read_text(encoding='utf-8'))
                if saved.get('comparison_metadata') != metadata:
                    raise ValueError('Saved comparison differs; use a new output directory')
                record.update(status='complete', video=str(video))
                save_json(manifest_path, manifest)
                continue
            save_npz(folder / 'comparison.npz', data)
            result = render_video(data, video, fps=fps, width=args.width, height=args.height, ffmpeg=ffmpeg)
            save_json(sidecar, dict(result, comparison_metadata=metadata,
                                    selection=args.selection, pose_motion_score=plan['pose_motion_score'],
                                    duration_seconds=len(data['timestamps']) / fps,
                                    capture_span_seconds=float(np.ptp(data['timestamps']))))
            record.update(status='complete', video=str(video))
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'
            print(f'{name}: {record["error"]}', file=sys.stderr, flush=True)
        finally:
            save_json(manifest_path, manifest)
    failed = sum(r['status'] != 'complete' for r in manifest['sequences'])
    print(f'{len(plans) - failed}/{len(plans)} sequences complete; {manifest_path}', flush=True)
    return int(failed > 0)


if __name__ == '__main__':
    raise SystemExit(main())