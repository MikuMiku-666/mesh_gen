"""Export matched real and V5 XYZ inputs, with an optional V4 comparison."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from radar_diffusion.count_tiers import TierPolicy, frame_seed
from radar_diffusion.data_v5 import RadarClipDataset, collate_clips
from radar_diffusion.evaluation_protocol import condition_seed
from radar_diffusion.evaluate_v5 import (MODEL_CONDITION_KEYS, checkpoint_metadata, clip_kwargs,
                                         to_device, validate_checkpoint_cache)
from radar_diffusion.train import load_model_checkpoint, make_generator, resolve_device
from radar_diffusion.velocity import file_digest
from tools.export_v6_synthetic import atomic_json, format_row, write_manifest


INPUTS = ('real', 'v4', 'v5')
FORMAT = 'v6_xyz_paired_export_v1'
V5_PAIR_FORMAT = 'v6_xyz_real_v5_export_v1'


def source_files(folder):
    return (folder/'pointcloud'/'pcdata_aligned.csv', folder/'smpl'/'smpl.json')


def select_clip_rows(starts, clip_frames, budget, sequence_midpoint):
    if not budget:
        stop = -1
        selected = []
        for start in starts:
            if start >= stop:
                selected.append(start)
                stop = start + clip_frames
        return selected
    offsets = range(0, budget, clip_frames)
    available = set(starts)
    candidates = [start for start in starts if all(start+offset in available for offset in offsets)]
    if not candidates:
        raise ValueError(f'no continuous span of {budget} frames')
    start = min(candidates, key=lambda i: (abs(i + (budget-1)/2 - sequence_midpoint), i))
    return [start+offset for offset in offsets]


def sequence_clip_lookup(dataset, name):
    sequence = dataset.base.names.index(name)
    first = dataset.cumulative[sequence-1] if sequence else 0
    last = dataset.cumulative[sequence]
    base_first = dataset.base.cumulative[sequence-1] if sequence else 0
    return sequence, base_first, {dataset.starts[i]: i for i in range(first, last)}


def select_clips(dataset, name, budget):
    sequence, base_first, lookup = sequence_clip_lookup(dataset, name)
    midpoint = (base_first + dataset.base.cumulative[sequence] - 1) / 2
    selected = select_clip_rows(lookup, dataset.frames, budget, midpoint)
    if not selected:
        raise ValueError(f'{name}: no eligible V5 clips')
    return [lookup[i] for i in selected]


def select_video_clips(dataset, name, seconds, history):
    _, base_first, lookup = sequence_clip_lookup(dataset, name)
    with np.load(dataset.root / dataset.index['sequences'][name]['file'], allow_pickle=False) as arrays:
        centers, times = arrays['centers'], arrays['timestamps']
        features, translations = arrays['features'], arrays['translations']
    available = {int(centers[row - base_first]): index for row, index in lookup.items()}
    if not available:
        return None
    delta = np.diff(times)
    breaks = ~np.isfinite(delta) | (delta <= 0) | (delta > dataset.index.get('max_gap_seconds', .25))
    segment_ends = np.r_[np.flatnonzero(breaks) + 1, len(times)]
    # Cache pose features start with 24 joint rotations and the root rotation, all in 6D.
    motion = np.linalg.norm(np.diff(features[:, :150], axis=0), axis=1)
    motion += np.linalg.norm(np.diff(translations, axis=0), axis=1)
    motion[breaks | ~np.isfinite(motion)] = 0
    activity = np.r_[0., np.cumsum(motion, dtype=np.float64)]
    midpoint = (min(available) + max(available) + dataset.frames - 1) / 2
    midpoint_time = times[int(midpoint)]
    if not np.isfinite(midpoint_time):
        midpoint_time = (times[min(available)] + times[max(available)]) / 2
    best_score, selected = None, None
    for start in available:
        first_display = start + history
        end = segment_ends[np.searchsorted(segment_ends, start, side='right')]
        if (first_display >= end or not np.isfinite(times[first_display])
                or times[end - 1] < times[first_display] + seconds):
            continue
        last_needed = first_display + np.searchsorted(times[first_display:end], times[first_display] + seconds)
        clip_starts = range(start, last_needed + 1, dataset.frames)
        if clip_starts[-1] + dataset.frames > end or any(row not in available for row in clip_starts):
            continue
        # Select by GT activity within the displayed span, with a midpoint tie-break.
        score = (activity[last_needed - 1] - activity[first_display],
                 -abs(times[first_display] + seconds / 2 - midpoint_time), -start)
        if best_score is None or score > best_score:
            best_score, selected = score, clip_starts
    return [available[row] for row in selected] if selected is not None else None


def v4_clouds(model, items, batch, *, steps, seed, scale):
    features = batch['features'].flatten(0, 1)
    geometry = {key: batch[key].flatten(0, 1) for key in MODEL_CONDITION_KEYS if key in batch}
    frames = [(item['sequence'], frame) for item in items for frame in item['frame_index'].tolist()]
    counts, noise = [], []
    for i, (sequence, frame) in enumerate(frames):
        generator = make_generator(features.device, condition_seed(seed, f'{sequence}:{frame}', 0))
        local = {key: value[i:i+1] for key, value in geometry.items()}
        probabilities = model.count_logits(features[i:i+1], **local).softmax(-1)
        count = torch.multinomial(probabilities, 1, generator=generator).reshape(())
        counts.append(count)
        noise.append(torch.randn((1, int(count), 3), device=features.device,
                                dtype=features.dtype, generator=generator)[0])
    result = model.sample(features, counts=torch.stack(counts), steps=steps,
                          initial_noise=pad_sequence(noise, batch_first=True), **geometry)
    points, mask = result['points'].cpu(), result['mask'].cpu()
    centers = torch.cat([item['center'] for item in items]).numpy()
    return [points[i, mask[i]].numpy()*scale+center for i, center in enumerate(centers)]


def v5_clouds(model, item, batch, *, steps, seed, scale):
    generator = make_generator(batch['features'].device,
        frame_seed(seed, item['sequence'], int(item['frame_index'][0])) % (2**63-1))
    result = model.sample(batch['features'], **clip_kwargs(batch), steps=steps, generator=generator)
    points, mask = result['points'][0].cpu(), result['mask'][0].cpu()
    return [points[i, mask[i]].numpy()*scale+center.numpy() for i, center in enumerate(item['center'])]


def verified_inputs(root, name, record, versions=INPUTS):
    for version in versions:
        paths = source_files(root/version/name)
        expected = record['input_hashes'][version]
        if any(not path.is_file() or file_digest(path) != digest for path, digest in zip(paths, expected)):
            raise ValueError(f'{name}: {version} input changed after export')


def export_sequence(args, name, dataset, models, device, original_hashes, video_indices=None):
    source = args.source_data_root/name
    csv_path, labels_path = source_files(source)
    csv_lines = csv_path.read_text(encoding='utf-8-sig').splitlines()
    stamps = [line.split(',', 1)[0] for line in csv_lines]
    labels = json.loads(labels_path.read_text(encoding='utf-8-sig'))
    frames = labels['frames']
    arrays = dataset.base._load(name)
    if (len(frames) != len(stamps) or not np.array_equal(np.asarray(stamps, dtype=np.float64), arrays['timestamps'])
            or any(frame['frame_index'] != i for i, frame in enumerate(frames))
            or not np.array_equal(arrays['frame_indices'], np.arange(len(frames)))):
        raise ValueError(f'{name}: source CSV, SMPL labels and cache frames do not align')
    indices = video_indices if video_indices is not None else select_clips(dataset, name, args.frames_per_sequence)
    generated = {version: {} for version in models}
    scale = dataset.index['normalization']['xyz_scale']
    for first in tqdm(range(0, len(indices), args.v4_batch_clips), desc=name, unit='batch', mininterval=12):
        items = [dataset[i] for i in indices[first:first+args.v4_batch_clips]]
        batch = to_device(collate_clips(items), device)
        kwargs = dict(steps=args.sample_steps, seed=args.seed, scale=scale)
        cur_frames = [frame for item in items for frame in item['frame_index'].tolist()]
        if any(frame in generated['v5'] for frame in cur_frames):
            raise ValueError(f'{name}: overlapping generation clips')
        if 'v4' in models:
            generated['v4'].update(zip(cur_frames, v4_clouds(models['v4'], items, batch, **kwargs)))
        for i, item in enumerate(items):
            single = {key: batch[key][i:i+1] for key in ('features', *clip_kwargs(batch))}
            generated['v5'].update(zip(item['frame_index'].tolist(), v5_clouds(models['v5'], item, single, **kwargs)))
    generated_frames = sorted(generated['v5'])
    if 'v4' in generated and generated_frames != sorted(generated['v4']):
        raise ValueError(f'{name}: V4 and V5 frame coverage differs')
    start, stop = 0, len(frames)
    if args.frames_per_sequence or video_indices is not None:
        start = generated_frames[0]
        stop = start + len(indices) * dataset.frames
        if generated_frames != list(range(start, stop)):
            raise ValueError(f'{name}: selected preview crosses a source-frame gap')
    cropped = [dict(frame, frame_index=i) for i, frame in enumerate(frames[start:stop])]
    hashes = {}
    for version in ('real', *models):
        target = args.output_root/version/name
        points_path, smpl_path = source_files(target)
        points_path.parent.mkdir(parents=True, exist_ok=True)
        with points_path.open('w', encoding='utf-8', newline='\n') as handle:
            for i in range(start, stop):
                if version == 'real':
                    line = csv_lines[i]
                elif i in generated[version]:
                    xyz = generated[version][i]
                    line = format_row(stamps[i], xyz, np.zeros(len(xyz), dtype=np.float32))
                else:
                    line = stamps[i]
                handle.write(line+'\n')
        atomic_json(smpl_path, dict(labels, sequence_path=str(target.resolve()), num_frames=len(cropped), frames=cropped))
        if (source/'calibration').is_dir():
            shutil.copytree(source/'calibration', target/'calibration', dirs_exist_ok=True)
        hashes[version] = [file_digest(path) for path in (points_path, smpl_path)]
    record = dict(original_start=start, original_end=stop-1, source_frames=len(frames),
                  exported_frames=stop-start, generated_frames=len(generated_frames),
                  empty_predictions={key:sum(len(cloud)==0 for cloud in value.values())
                                     for key, value in generated.items()},
                  source_hashes=original_hashes, input_hashes=hashes)
    if video_indices is not None:
        record['preview'] = dict(seconds=args.preview_seconds, first_frame=args.preview_history_frames)
    return record


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cache', 'v5-checkpoint', 'source-data-root',
                'source-split-manifest', 'output-root'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--v4-checkpoint', type=Path, help='Include V4 alongside the real and V5 inputs')
    length = parser.add_mutually_exclusive_group()
    length.add_argument('--frames-per-sequence', type=int, default=156,
                        help='A contiguous midpoint span, or 0 for all eligible nonoverlapping clips')
    length.add_argument('--preview-seconds', type=int,
                        help='Export one contiguous timed segment per sequence, plus V6 pre-roll')
    parser.add_argument('--preview-history-frames', type=int, default=50,
                        help='V6 history frames to generate before the displayed segment')
    parser.add_argument('--v4-batch-clips', type=int, default=2)
    parser.add_argument('--sample-steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=20261116)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--cuda-memory-fraction', type=float)
    parser.add_argument('--resume', action='store_true', help='Verify and reuse finished sequences')
    args = parser.parse_args(argv)
    if args.preview_seconds is not None:
        if args.preview_seconds < 1 or args.preview_history_frames < 0:
            parser.error('preview duration must be positive and history must be nonnegative')
        args.frames_per_sequence = 0
    if args.frames_per_sequence < 0 or min(args.v4_batch_clips, args.sample_steps) < 1:
        parser.error('invalid frame, batch or sampling size')
    device = resolve_device(args.device)
    if args.cuda_memory_fraction is not None:
        if device.type != 'cuda' or not 0 < args.cuda_memory_fraction <= 1:
            parser.error('--cuda-memory-fraction requires CUDA and a fraction in (0, 1]')
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device)
    torch.set_num_threads(2)
    checkpoints = {name: path for name, path in
                   (('v4', args.v4_checkpoint), ('v5', args.v5_checkpoint)) if path is not None}
    checkpoint_hashes = {key:file_digest(path) for key, path in checkpoints.items()}
    loaded = {name: load_model_checkpoint(path, device) for name, path in checkpoints.items()}
    if checkpoint_hashes != {key:file_digest(path) for key, path in checkpoints.items()}:
        raise ValueError('a generator checkpoint changed during loading; use frozen weights')
    expected_architectures = {'v4': 'radar_visibility_v4', 'v5': 'radar_temporal_v5'}
    for name, (model, _, _) in loaded.items():
        if model.config.architecture != expected_architectures[name]:
            raise ValueError(f'{name} checkpoint must use {expected_architectures[name]}')
    config = loaded['v5'][0].config
    if args.frames_per_sequence % config.clip_frames:
        parser.error('--frames-per-sequence must be 0 or a multiple of V5 clip length')
    settings = loaded['v5'][1]['data_settings']
    dataset = RadarClipDataset(args.cache, 'test', frames=config.clip_frames, context_frames=config.context_frames,
        policy=TierPolicy(config.count_levels, config.tier_boundaries), seed=settings['seed'],
        voxel_m=settings['voxel_m'], memory_sequences=1)
    for checkpoint in loaded.values():
        validate_checkpoint_cache(*checkpoint, dataset.index)
    source_split = json.loads(args.source_split_manifest.read_text(encoding='utf-8-sig'))
    names = sorted(set(dataset.base.names) & set(source_split['groups']['test']))
    if not names:
        raise ValueError('generator and V6 test splits have no sequences in common')
    preview_indices = {}
    skipped = []
    if args.preview_seconds is not None:
        for name in names:
            indices = select_video_clips(dataset, name, args.preview_seconds, args.preview_history_frames)
            if indices is None:
                skipped.append(name)
                print(f'{name}: no contiguous {args.preview_seconds}s clip with the requested history', flush=True)
            else:
                preview_indices[name] = indices
        names = list(preview_indices)
        if not names:
            raise ValueError('No common test sequence has a usable video clip')
    options = dict(format=FORMAT if 'v4' in loaded else V5_PAIR_FORMAT,
        names=names, cache=file_digest(args.cache/'index.json'),
        split=file_digest(args.source_split_manifest), **checkpoint_hashes,
        seed=args.seed, steps=args.sample_steps, device=str(device),
        frames_per_sequence=args.frames_per_sequence, v4_batch_clips=args.v4_batch_clips)
    if args.preview_seconds is not None:
        options.update(preview_seconds=args.preview_seconds, preview_history_frames=args.preview_history_frames)
    manifest_path = args.output_root/'generation.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if not args.resume or manifest['identity'] != options:
            raise ValueError('export identity mismatch or --resume omitted; use a new output root')
    else:
        if args.output_root.exists() and any(args.output_root.iterdir()):
            raise ValueError('new export needs an empty directory')
        checkpoint_records = {name: checkpoint_metadata(path, loaded[name][1])
                              for name, path in checkpoints.items()}
        manifest = dict(identity=options, checkpoints=checkpoint_records,
                        clip_frames=config.clip_frames, sequences={})
        if args.preview_seconds is not None:
            manifest['preview_skipped'] = skipped
        atomic_json(manifest_path, manifest)
    models = {name: checkpoint[0] for name, checkpoint in loaded.items()}
    del loaded, checkpoint
    write_manifest(args, names)
    for name in names:
        hashes = [file_digest(path) for path in source_files(args.source_data_root/name)]
        if name in manifest['sequences']:
            record = manifest['sequences'][name]
            if hashes != record['source_hashes']:
                raise ValueError(f'{name}: source files changed after export')
            verified_inputs(args.output_root, name, record, ('real', *models))
            continue
        record = export_sequence(args, name, dataset, models, device, hashes, preview_indices.get(name))
        manifest['sequences'][name] = record
        atomic_json(manifest_path, manifest)
        print(name, record['exported_frames'], record['generated_frames'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
