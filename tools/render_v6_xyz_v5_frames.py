"""Render matched real and V5 clouds with the same frozen V6-XYZ predictor."""

import argparse
import html
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from radar_diffusion.data import read_radar_csv
from radar_diffusion.velocity import file_digest
from tools.export_v6_xyz_pair import FORMAT, V5_PAIR_FORMAT, source_files, verified_inputs
from tools.export_v6_synthetic import atomic_json


SIDES = ('real', 'v5')
TITLES = ('Real radar + V6-XYZ prediction', 'V5 radar + V6-XYZ prediction')


def read_clouds(path):
    points, offsets, times, valid, errors = read_radar_csv(path)
    if not valid.all():
        raise ValueError(f'{path}: invalid radar rows: {errors[:3]}')
    return [points[a:b, :3] for a, b in zip(offsets[:-1], offsets[1:], strict=True)], times


def render_frames(viewer, name, output, clouds, vertices, faces, selected, times, original_start, args):
    # One camera per sequence, shared across panels and all selected snapshots.
    visible = [clouds[side][frame] for side in SIDES for frame in selected if len(clouds[side][frame])]
    visible.extend(vertices[side].reshape(-1, 3) for side in SIDES)
    lo = np.min([array.min(0) for array in visible], axis=0)
    hi = np.max([array.max(0) for array in visible], axis=0)
    center, radius = (lo + hi) / 2, max(float((hi - lo).max()) * .55, .5)
    frames = []
    for i, frame in enumerate(selected):
        original = original_start + int(frame)
        destination = output / name / f'frame_{original:06d}.png'
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig = viewer.plt.figure(figsize=(13.6, 6.5), dpi=140, facecolor='white')
        try:
            fig.subplots_adjust(left=.025, right=.975, bottom=.05, top=.82, wspace=.02)
            fig.suptitle(f'{name}\nOriginal frame {original:06d}  |  t = {times[frame]:.3f} s',
                         fontsize=13, y=.96)
            counts = {}
            for panel, (side, title) in enumerate(zip(SIDES, TITLES, strict=True), 1):
                ax = fig.add_subplot(1, 2, panel, projection='3d')
                viewer.set_axes(ax, center, radius, args)
                ax.set_xlabel('X (m)')
                ax.set_ylabel('Y (m)')
                ax.set_zlabel('Z (m)')
                cloud = clouds[side][frame]
                counts[side] = len(cloud)
                ax.add_collection3d(viewer.Poly3DCollection(
                    vertices[side][i][faces], facecolors='#e78b43', edgecolors='none', alpha=.44))
                if len(cloud):
                    ax.scatter(*cloud.T, s=9, color='#075274', alpha=.85, depthshade=False)
                ax.set_title(f'{title}\n{len(cloud)} points', fontsize=11, pad=7)
            temporary = destination.with_suffix('.tmp.png')
            fig.savefig(temporary)
            temporary.replace(destination)
        finally:
            viewer.plt.close(fig)
        frames.append(dict(frame=original, timestamp=float(times[frame]), points=counts,
                           file=destination.relative_to(output).as_posix()))
    return dict(camera_center_m=center.tolist(), camera_radius_m=radius, frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('export-root', 'mm-smpl-root', 'checkpoint', 'output'):
        parser.add_argument('--'+option, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--images-per-sequence', type=int, default=6)
    parser.add_argument('--elev', type=float, default=18)
    parser.add_argument('--azim', type=float, default=-60)
    args = parser.parse_args()
    if min(args.batch_size, args.images_per_sequence) < 1:
        parser.error('batch size and images per sequence must be positive')

    export, output = args.export_root, args.output
    if output == export or export in output.parents:
        raise ValueError('set --output outside the export directory')
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Use a new or empty output directory: {output}')
    state = json.loads((export/'generation.json').read_text(encoding='utf-8'))
    identity, records = state['identity'], state['sequences']
    names = identity['names']
    if (identity['format'] not in (FORMAT, V5_PAIR_FORMAT) or not names
            or set(names) != set(records)):
        raise ValueError('Expected a completed paired V5 export')
    if any(Path(name).is_absolute() or '..' in Path(name).parts for name in names):
        raise ValueError('Expected data-root-relative sequence names')

    sys.path.insert(0, str(args.mm_smpl_root))
    os.chdir(args.mm_smpl_root)
    # Reuse the checkpoint loader, radar preprocessing and SMPL geometry from mm-smpl.
    from tools import visualize_smpl_predictions as viewer

    checkpoint_sha256 = file_digest(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    saved = checkpoint['config']
    if saved.get('model_version') != 'v6' or saved.get('in_channels') != 3:
        raise ValueError('Expected a frozen three-channel V6-XYZ checkpoint')
    split = args.mm_smpl_root / saved['split_manifest']
    split_test = json.loads(split.read_text(encoding='utf-8-sig'))['groups']['test']
    if identity['split'] != file_digest(split) or not set(names).issubset(split_test):
        raise ValueError('Export and V6-XYZ checkpoint must use the same test manifest')
    epoch = checkpoint.get('epoch')
    model, settings = viewer.build_model(checkpoint)
    del checkpoint
    device = viewer.select_device(args.device)
    model.to(device)
    smpl_path = args.mm_smpl_root / settings['smpl_model_file']
    smpl = viewer.OfficialSMPL(str(smpl_path)).to(device).eval()
    faces = np.asarray(smpl.body_model.faces)

    gallery = {}
    for name in names:
        print(f'Rendering {name}', flush=True)
        record = records[name]
        verified_inputs(export, name, record, SIDES)
        clouds, times, prediction = {}, {}, {}
        for side in SIDES:
            root = export / side
            points_path, _ = source_files(root/name)
            clouds[side], times[side] = read_clouds(points_path)
            if len(times[side]) != record['exported_frames']:
                raise ValueError(f'{name}/{side}: unexpected number of CSV frames')
        if not np.array_equal(times['real'], times['v5']):
            raise ValueError(f'{name}: real and V5 timestamps differ')
        for side in SIDES:
            # Isolate FPS preprocessing for the two different input clouds.
            args.cache_root = output / 'unused_fps_cache' / side
            try:
                dataset = viewer.make_dataset(export/side/name, settings, args, export/side, smpl_path)
            except ValueError as error:
                if not str(error).startswith('No valid SMPL clips:'):
                    raise
                print(f'{name}/{side}: {error}', flush=True)
                prediction[side] = {'valid': np.zeros(record['exported_frames'], dtype=bool)}
                continue
            prediction[side] = viewer.infer(model, dataset, 0, record['exported_frames'], 1,
                                            args.batch_size, device, rotation_smoothing='none')
            del dataset
        shared = np.flatnonzero(prediction['real']['valid'] & prediction['v5']['valid'])
        if not len(shared):
            gallery[name] = dict(common_prediction_frames=0, frames=[])
            print(f'{name}: no frame has predictions from both inputs', flush=True)
            continue
        selected = shared[np.linspace(0, len(shared)-1, min(args.images_per_sequence, len(shared)), dtype=int)]
        vertices = {side: viewer.geometry(smpl, prediction[side], selected, device, predicted=True)['vertices']
                    for side in SIDES}
        gallery[name] = render_frames(viewer, name, output, clouds, vertices, faces, selected,
                                      times['real'], record['original_start'], args)
        gallery[name]['common_prediction_frames'] = len(shared)

    atomic_json(output/'manifest.json', dict(v6_checkpoint=str(args.checkpoint), v6_epoch=epoch,
        v6_checkpoint_sha256=checkpoint_sha256, generation_sha256=file_digest(export/'generation.json'),
        generation=identity, beta_window=1, rotation_smoothing='none',
        elev=args.elev, azim=args.azim, sequences=gallery))
    cards = []
    for name, record in gallery.items():
        cards.append(f'<h2>{html.escape(name)}</h2>')
        if not record['frames']:
            cards.append('<p>No shared frame with valid predictions from both inputs.</p>')
        for item in record['frames']:
            path = html.escape(item['file'], quote=True)
            cards.append(f'<a href="{path}"><img loading="lazy" src="{path}" '
                         f'alt="Original frame {item["frame"]}"></a>')
    (output/'index.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>Real vs V5 · V6-XYZ</title>'
        '<style>body{max-width:1100px;margin:2rem auto;padding:0 1rem;font:16px system-ui}'
        'img{width:100%;height:auto;display:block;margin:1rem 0}</style>'
        '<h1>Real radar vs V5 radar</h1><p>Same V6-XYZ checkpoint, original frame and world camera. '
        'Points: dark blue. Predicted SMPL: orange.</p>'+''.join(cards), encoding='utf-8')
    print(f'Gallery: {output / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
