"""Export every accepted mmBody test frame and a >=10 s GT/V4 video per sequence.

Run from the repository root. See tools/PREDICT_MMBODY_V4.md for server commands.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.data import RadarFrameDataset, collate_frames, relative_to_world
from radar_diffusion.evaluation_protocol import condition_seed
from radar_diffusion.geometry import SMPLGeometry, load_projected_geometry
from radar_diffusion.train import (load_model_checkpoint, make_generator,
                                   model_geometry_kwargs, resolve_device)
from radar_diffusion.velocity import file_digest
from radar_diffusion.video_render import render_video, resolve_ffmpeg
from tools.render_sequence_video import pack_clouds
from tools.visualize_generation import _validate_checkpoint_cache


def preview_interval(ids, centers, times, seconds, max_gap):
    """First continuous interval spanning seconds of real capture time.

    Missing frames split intervals; no looping, slowing, or gap compression.
    """
    ids, centers, times = map(np.asarray, (ids, centers, times))
    if len(times) < 2 or not np.isfinite(times).all():
        raise ValueError('Need at least two frames with finite timestamps')
    links = ((np.diff(ids) == 1) & (np.diff(centers) == 1)
             & (np.diff(times) > 0) & (np.diff(times) <= max_gap))
    boundaries = np.r_[0, np.flatnonzero(~links) + 1, len(times)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if times[stop - 1] - times[start] >= seconds:
            end = int(np.searchsorted(times[start:stop], times[start] + seconds)) + int(start) + 1
            return int(start), end
    raise ValueError(f'No continuous interval spanning {seconds:g} seconds; sequence cannot supply the requested preview')


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def save_npz(path, data):
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **data)
    temporary.replace(path)


def predict_sequence(dataset, name, model, device, scale, steps, seed):
    sequence_id = dataset.names.index(name)
    begin = dataset.cumulative[sequence_id - 1] if sequence_id else 0
    end = dataset.cumulative[sequence_id]
    truth, generated, ids, seeds = [], [], [], []
    for i in tqdm(range(begin, end), desc=name, unit='frame'):
        item = dataset[i]
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in collate_frames([item]).items()}
        frame_id = int(item['frame_index'])
        draw_seed = condition_seed(seed, f'{name}:{frame_id}', 0)
        with torch.inference_mode():
            result = model.sample(batch['features'], steps=steps,
                                  generator=make_generator(device, draw_seed),
                                  **model_geometry_kwargs(batch))
        points = result['points'][0][result['mask'][0]].cpu().numpy()
        if len(points) != int(result['counts'][0]) or not np.isfinite(points).all():
            raise ValueError(f'{name}/{frame_id}: invalid generated cloud')
        reference = item['center'].numpy()
        generated.append(relative_to_world(points, reference, scale))
        truth.append(relative_to_world(item['points'].numpy(), reference, scale))
        ids.append(frame_id)
        seeds.append(draw_seed)
    gt, gt_offsets = pack_clouds(truth)
    gen, gen_offsets = pack_clouds(generated)
    cached = dataset._load(name)
    centers = np.asarray(cached['centers'], dtype=np.int64)
    return dict(frame_indices=np.asarray(ids, dtype=np.int64),
                timestamps=np.asarray(cached['timestamps'])[centers],
                centers=centers, translations=np.asarray(cached['translations'])[centers],
                per_frame_seeds=np.asarray(seeds, dtype=np.int64),
                gt_points=gt, gt_offsets=gt_offsets,
                generated_points=gen, generated_offsets=gen_offsets,
                generated_counts=np.diff(gen_offsets))


def preview_data(prediction, start, stop, document, projected, body, metadata):
    meshes = []
    for i, (row, frame_id) in enumerate(zip(prediction['centers'][start:stop], prediction['frame_indices'][start:stop]), start):
        frame = document['frames'][int(row)]
        if int(frame['frame_index']) != int(frame_id):
            raise ValueError('SMPL/cache frame order differs')
        if not np.allclose(body._parse_frame(frame)[3], prediction['translations'][i], rtol=0, atol=1e-6):
            raise ValueError('SMPL translation differs from cached world reference')
        kwargs = {} if projected is None else {'projected_geometry': projected[int(row)]}
        meshes.append(body.world_mesh(frame, **kwargs))
    data = dict(frame_indices=prediction['frame_indices'][start:stop],
                timestamps=prediction['timestamps'][start:stop],
                smpl_vertices=np.stack([m['vertices'] for m in meshes]),
                smpl_joints=np.stack([m['joints'] for m in meshes]),
                smpl_faces=meshes[0]['faces'], metadata=np.asarray(json.dumps(metadata)))
    for prefix in ('gt', 'generated'):
        offsets = prediction[prefix + '_offsets'][start:stop + 1]
        data[prefix + '_points'] = prediction[prefix + '_points'][offsets[0]:offsets[-1]]
        data[prefix + '_offsets'] = offsets - offsets[0]
    return data


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True, type=Path, help='Complete V4 mmBody training cache')
    p.add_argument('--checkpoint', required=True, type=Path, help='Trusted V4 checkpoint')
    p.add_argument('--data-root', required=True, type=Path, help='Converted mmBody root, not raw release')
    p.add_argument('--smpl-model', type=Path, default=Path('assets/smpl/SMPL_NEUTRAL.pkl'))
    p.add_argument('--output-dir', type=Path, default=Path('runs/mmbody_v4_predictions'))
    p.add_argument('--seconds', type=float, default=12., help='Minimum continuous capture span (>=10)')
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--seed', type=int, default=20261111)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cpu-threads', type=int, default=2)
    p.add_argument('--ffmpeg')
    p.add_argument('--width', type=int, default=1440)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--sequence', action='append', help='Optional test sequence subset; repeatable')
    p.add_argument('--plan-only', action='store_true', help='Check all test intervals without loading model')
    args = p.parse_args(argv)
    if not np.isfinite(args.seconds) or args.seconds < 10:
        p.error('--seconds must be finite and >=10')
    if args.steps < 1 or args.cpu_threads < 1:
        p.error('--steps and --cpu-threads must be positive')
    if min(args.width, args.height) < 2 or args.width % 2 or args.height % 2:
        p.error('--width and --height must be positive even numbers')
    torch.set_num_threads(args.cpu_threads)
    dataset = RadarFrameDataset(args.cache, 'test', memory_sequences=1)
    source = json.loads((args.data_root / 'split.json').read_text(encoding='utf-8-sig'))
    if source.get('dataset') != 'mmBody':
        raise ValueError('--data-root must contain a completed mmBody conversion')
    names = args.sequence or dataset.names
    if not names or len(set(names)) != len(names) or any(n not in dataset.names for n in names):
        raise ValueError('Choose unique sequence names from the nonempty test split')
    plans = []
    for name in names:
        if Path(name).name != name or name in ('.', '..'):
            raise ValueError(f'Unsafe sequence name: {name}')
        cached = dataset._load(name)
        centers = np.asarray(cached['centers'], dtype=np.int64)
        ids, times = cached['frame_indices'][centers], cached['timestamps'][centers]
        try:
            start, stop = preview_interval(ids, centers, times, args.seconds,
                                          float(dataset.index.get('max_gap_seconds', .25)))
            plans.append(dict(sequence=name, start=start, stop=stop, total_frames=len(ids),
                              preview_frames=stop-start, capture_seconds=float(times[stop-1]-times[start])))
        except ValueError as error:
            plans.append(dict(sequence=name, error=str(error)))
    if args.plan_only:
        print(json.dumps(plans, indent=2, ensure_ascii=False))
        return int(any('error' in plan for plan in plans))
    args.ffmpeg = resolve_ffmpeg(args.ffmpeg)
    device = resolve_device(args.device)
    model, checkpoint, norm = load_model_checkpoint(args.checkpoint, device)
    if getattr(model.config, 'architecture', None) != 'radar_visibility_v4':
        raise ValueError('Expected a radar_visibility_v4 checkpoint')
    if args.steps > model.config.diffusion_steps:
        raise ValueError('--steps exceeds the checkpoint diffusion schedule')
    scale, radar, direction, _ = _validate_checkpoint_cache(model, checkpoint, norm, dataset.index)
    model.eval()
    body = SMPLGeometry(args.smpl_model)
    if body.metadata['asset_sha256'] != checkpoint['geometry']['asset_sha256']:
        raise ValueError('SMPL asset differs from checkpoint')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = dict(version='mmbody_v4_prediction_video_v1',
                    checkpoint_sha256=file_digest(args.checkpoint),
                    cache_index_sha256=file_digest(args.cache / 'index.json'),
                    data_root=str(args.data_root.resolve()),
                    smpl_asset_sha256=body.metadata['asset_sha256'],
                    seconds=args.seconds, steps=args.steps, seed=args.seed,
                    width=args.width, height=args.height, sequences=list(names))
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
            smpl_path = args.data_root / name / 'smpl/smpl.json'
            label_hash = file_digest(smpl_path)
            expected = dataset.index['sequences'][name].get('smpl_sha256')
            if expected and expected != label_hash:
                raise ValueError('SMPL labels changed since cache preparation')
            document = json.loads(smpl_path.read_text(encoding='utf-8-sig'))
            projected = load_projected_geometry(smpl_path, document, body.metadata['asset_sha256'])
            metadata = dict(settings, sequence=name, split='test', n_samples=1,
                            generated_labels=['V4 prediction'], checkpoint=str(args.checkpoint),
                            checkpoint_step=int(checkpoint.get('step', 0)),
                            radar_position_m=radar.tolist(), radar_direction=direction.tolist(),
                            smpl_labels_sha256=label_hash,
                            coordinates='absolute world meters; no alignment, filtering or smoothing',
                            count_mode='autonomous predicted N; no GT N supplied',
                            temporal_sampling='independent hash-seeded draw per frame',
                            frame_scope='all accepted test centers; invalid context and sequence edges excluded')
            archive = folder / 'predictions.npz'
            if archive.exists():
                with np.load(archive, allow_pickle=False) as z:
                    if json.loads(str(z['metadata'])) != metadata:
                        raise ValueError('Saved predictions differ; use a new output directory')
                    prediction = {k: z[k] for k in z.files if k != 'metadata'}
            else:
                prediction = predict_sequence(dataset, name, model, device, scale, args.steps, args.seed)
                save_npz(archive, dict(prediction, metadata=np.asarray(json.dumps(metadata))))
            video = folder / 'preview.mp4'
            sidecar = folder / 'preview.json'
            if sidecar.exists() and video.exists() and video.stat().st_size:
                saved = json.loads(sidecar.read_text(encoding='utf-8'))
                if saved.get('prediction_metadata') != metadata:
                    raise ValueError('Saved preview differs; use a new output directory')
                record.update(status='complete', video=str(video), predictions=str(archive))
                continue
            data = preview_data(prediction, plan['start'], plan['stop'], document, projected, body, metadata)
            # Uniform playback covers the actual timestamp span. At mmBody's
            # fixed cadence this is native FPS; retain all original timestamps.
            fps = (len(data['timestamps']) - 1) / float(np.ptp(data['timestamps']))
            save_npz(folder / 'preview.npz', data)
            result = render_video(data, video, fps=fps, width=args.width, height=args.height, ffmpeg=args.ffmpeg)
            save_json(sidecar, dict(result, prediction_metadata=metadata,
                                   duration_seconds=len(data['timestamps']) / fps,
                                   capture_span_seconds=float(np.ptp(data['timestamps']))))
            record.update(status='complete', video=str(video), predictions=str(archive))
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'
            print(f'{name}: {record["error"]}', file=sys.stderr, flush=True)
        finally:
            save_json(manifest_path, manifest)
    failed = sum(r['status'] != 'complete' for r in manifest['sequences'])
    print(f'{len(plans)-failed}/{len(plans)} sequences complete; {manifest_path}', flush=True)
    return int(failed > 0)


if __name__ == '__main__':
    raise SystemExit(main())
