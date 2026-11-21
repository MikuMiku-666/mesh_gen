"""Render paired V5/V6-XYZ previews and a local HTML gallery from a timed export."""

import argparse
import html
import json
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote
import sys

import numpy as np
import torch

from radar_diffusion.velocity import file_digest
from tools.export_v6_xyz_pair import FORMAT, V5_PAIR_FORMAT, source_files, verified_inputs
from tools.export_v6_synthetic import atomic_json
from tools.render_v6_xyz_v5_frames import read_clouds


SIDES = ('real', 'v5')
PANELS = (
    ('gt', 'Ground-truth SMPL', '#448c89'),
    ('real', 'Real radar · V6-XYZ', '#d78445'),
    ('v5', 'V5 radar · V6-XYZ', '#d78445'),
)
ACTION_LABELS = {'boxing': '拳击', 'gym': '健身', 'squat': '深蹲', 'drink': '喝水',
                 'goose_step': '正步', 'lie': '躺下', 'sit': '坐下'}


def playback_indices(times, first_frame, seconds, fps):
    elapsed = times - times[first_frame]
    if (not np.isfinite(elapsed).all() or (np.diff(elapsed) <= 0).any()
            or elapsed[-1] < seconds):
        raise ValueError('The timed export does not contain a continuous playback interval')
    playback = np.arange(seconds * fps, dtype=np.float64) / fps
    return np.searchsorted(elapsed, playback, side='right') - 1


def frame_geometry(viewer, smpl, parameters, valid, frames, device, batch_size, predicted):
    selected = frames[valid[frames]]
    meshes = {}
    for start in range(0, len(selected), batch_size):
        batch = selected[start:start + batch_size]
        geometry = viewer.geometry(smpl, parameters, batch, device, predicted=predicted)
        meshes.update(zip(batch.tolist(), geometry['vertices'], strict=True))
    return meshes


def render_video(viewer, name, path, clouds, meshes, faces, playback, original_start, args):
    shown = set(playback.tolist())
    visible = [clouds[side][frame] for side in SIDES for frame in shown if len(clouds[side][frame])]
    visible.extend(vertices for layer in meshes.values() for vertices in layer.values())
    lo = np.min([points.min(axis=0) for points in visible], axis=0)
    hi = np.max([points.max(axis=0) for points in visible], axis=0)
    center, radius = (lo + hi) / 2, max(float((hi - lo).max()) * .55, .5)
    fig = viewer.plt.figure(figsize=(14.4, 5.6), dpi=100, facecolor='#f3f6f9')
    fig.subplots_adjust(left=.02, right=.98, bottom=.06, top=.85, wspace=.02)
    axes = [fig.add_subplot(1, 3, index, projection='3d') for index in range(1, 4)]
    for ax in axes:
        viewer.set_axes(ax, center, radius, args)
        ax.set_facecolor('#f3f6f9')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
    heading = fig.suptitle('', y=.97, fontsize=13)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + '.tmp.mp4')
    writer = viewer.animation.FFMpegWriter(fps=args.fps, codec='libx264', bitrate=-1,
        extra_args=['-crf', '20', '-pix_fmt', 'yuv420p', '-threads', '2', '-movflags', '+faststart'])
    artists = []
    try:
        with writer.saving(fig, str(temporary), 100):
            for index, frame in enumerate(playback):
                for artist in artists:
                    artist.remove()
                artists.clear()
                for ax, (side, title, color) in zip(axes, PANELS, strict=True):
                    vertices = meshes[side].get(frame)
                    detail = ''
                    if vertices is not None:
                        layer = viewer.Poly3DCollection(vertices[faces], facecolor=color,
                                                        edgecolor='none', alpha=.48)
                        ax.add_collection3d(layer)
                        artists.append(layer)
                    else:
                        detail = ' · missing GT' if side == 'gt' else ' · no prediction'
                    if side in clouds:
                        points = clouds[side][frame]
                        detail = f' · {len(points)} points' + detail
                        if len(points):
                            artists.append(ax.scatter(*points.T, s=7, c='#154964',
                                                      depthshade=False, alpha=.8))
                    ax.set_title(title + detail, fontsize=10, pad=4)
                heading.set_text(f'{name}\nSource frame {original_start + frame}  |  {index / args.fps:05.2f} s')
                writer.grab_frame()
                if (index + 1) % args.fps == 0:
                    print(f'[render] {name} {index + 1}/{len(playback)} frames', flush=True)
        temporary.replace(path)
    finally:
        viewer.plt.close(fig)
        temporary.unlink(missing_ok=True)
    return dict(center_m=center.tolist(), radius_m=radius)


def write_gallery(output, state):
    identity = state['identity']
    links, cards = [], []
    for index, (name, clip) in enumerate(state['videos'].items()):
        action = html.escape(ACTION_LABELS.get(clip['action'], clip['action']))
        title = html.escape(name, quote=True)
        clip_id = f'clip-{index}'
        url = html.escape(quote(clip['video']), quote=True)
        links.append(f'<a href="#{clip_id}">{action}</a>')
        cards.append(
            f'<section id="{clip_id}"><h2>{action}</h2><p class="sequence">{title}</p>'
            f'<video controls playsinline preload="none" src="{url}" aria-label="{title}">'
            '请使用支持 H.264 的浏览器，或直接打开下方 MP4。</video>'
            f'<p class="meta">{clip["seconds"]} 秒 · {identity["fps"]} FPS · '
            f'源帧 {clip["first_source_frame"]}–{clip["last_source_frame"]}'
            f'<a href="{url}">打开 MP4</a></p></section>')
    skipped = ''.join(f'<li>{html.escape(name)}</li>' for name in state['skipped'])
    skipped_note = f'<details><summary>无法截取连续片段的序列</summary><ul>{skipped}</ul></details>' if skipped else ''
    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>V5 点云与 V6-XYZ 视频预览</title>
<style>
:root {{ color-scheme: light; font: 16px/1.55 Inter, system-ui, sans-serif; color: #142535; background: #eef3f7; }}
* {{ box-sizing: border-box; }}
body {{ max-width: 76rem; margin: 0 auto; padding: clamp(1rem, 4vw, 3rem); }}
h1 {{ font-size: clamp(1.75rem, 4vw, 2.65rem); line-height: 1.15; margin: 0 0 .7rem; }}
h2 {{ font-size: 1.25rem; margin: 0 0 .2rem; }}
p {{ margin: .4rem 0; }} a {{ color: #065878; }}
nav {{ display: flex; flex-wrap: wrap; gap: .55rem; margin: 1.4rem 0; }}
nav a {{ background: #fff; border: 1px solid #ccdbe6; border-radius: .45rem; padding: .35rem .7rem; text-decoration: none; }}
section {{ background: #fff; padding: clamp(.8rem, 3vw, 1.5rem); border: 1px solid #d3e0e9; border-radius: .75rem; margin: 1rem 0; }}
.sequence {{ overflow-wrap: anywhere; color: #4a6174; font-size: .875rem; margin-bottom: .8rem; }}
video {{ display: block; width: 100%; aspect-ratio: 1440 / 560; background: #152333; border-radius: .35rem; }}
.meta {{ display: flex; flex-wrap: wrap; gap: .5rem 1rem; justify-content: space-between; color: #364f63; }}
</style>
</head><body>
<h1>V5 点云与 V6-XYZ</h1>
<p>从左到右依次为真值网格、真实雷达与 V6-XYZ 预测、V5 点云与 V6-XYZ 预测。</p>
<p>已生成 {len(cards)} / {len(identity["names"])} 个视频</p>
{skipped_note}
<nav aria-label="按动作跳转">{''.join(links)}</nav>
<main>{''.join(cards)}</main>
</body></html>
"""
    temporary = output / 'index.tmp.html'
    temporary.write_text(page, encoding='utf-8')
    temporary.replace(output / 'index.html')


@torch.inference_mode()
def render_sequence(viewer, model, smpl, settings, name, record, path, args, device, smpl_path):
    clouds, times = {}, {}
    for side in SIDES:
        points_path, _ = source_files(args.export_root / side / name)
        clouds[side], times[side] = read_clouds(points_path)
    if (len(times['real']) != record['exported_frames'] or not np.array_equal(times['real'], times['v5'])):
        raise ValueError(f'{name}: exported real and V5 frame timestamps do not match')
    preview = record['preview']
    first = preview['first_frame']
    history = settings['clip_len'] - 1 + (settings.get('val_drop_first_n') or 0)
    if first < history or first >= len(times['real']):
        raise ValueError(f'{name}: timed export has incompatible V6 history')
    playback = playback_indices(times['real'], first, preview['seconds'], args.fps)
    frames = np.unique(playback)
    meshes = {}
    for side in SIDES:
        data_root = args.export_root / side
        cache = args.output / 'unused_fps_cache' / side
        if cache.exists() and any(cache.iterdir()):
            raise ValueError(f'Expected an empty FPS cache: {cache}')
        try:
            dataset = viewer.make_dataset(data_root / name, settings, SimpleNamespace(cache_root=cache),
                                          data_root, smpl_path)
        except ValueError as error:
            if side != 'v5' or not str(error).startswith('No valid SMPL clips:'):
                raise
            print(f'{name}/v5: {error}', flush=True)
            meshes[side] = {}
            continue
        prediction = viewer.infer(model, dataset, int(frames[0]), int(frames[-1]) + 1, 1,
                                  args.batch_size, device, rotation_smoothing='none')
        meshes[side] = frame_geometry(viewer, smpl, prediction, prediction['valid'], frames,
                                      device, args.batch_size, predicted=True)
        if side == 'real':
            sequence = dataset.sequences[0]
            gt = {key: getattr(sequence, key).numpy() for key in ('Rh', 'body_pose', 'betas', 'Th')}
            meshes['gt'] = frame_geometry(viewer, smpl, gt, sequence.person_mask[:, 0].numpy(),
                                          frames, device, args.batch_size, predicted=False)
        del dataset, prediction
    faces = np.asarray(smpl.body_model.faces)[::args.mesh_face_step]
    offset = record['original_start']
    camera = render_video(viewer, name, path, clouds, meshes, faces, playback, offset, args)
    return dict(seconds=preview['seconds'], frames=len(playback),
                first_source_frame=int(playback[0]) + offset, last_source_frame=int(playback[-1]) + offset,
                source_frames_rendered=len(frames), camera=camera,
                missing_prediction_video_frames={side: sum(frame not in meshes[side] for frame in playback)
                                                 for side in SIDES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('export-root', 'mm-smpl-root', 'checkpoint', 'output'):
        parser.add_argument('--' + name, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--mesh-face-step', type=int, default=3)
    parser.add_argument('--elev', type=float, default=18)
    parser.add_argument('--azim', type=float, default=-60)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.fps, args.batch_size, args.mesh_face_step) < 1:
        parser.error('FPS, batch size and face step must be positive')
    if args.output == args.export_root or args.export_root in args.output.parents:
        parser.error('Use a separate output directory for videos')

    export_manifest = args.export_root / 'generation.json'
    export = json.loads(export_manifest.read_text(encoding='utf-8'))
    names = export['identity']['names']
    if (export['identity']['format'] not in (FORMAT, V5_PAIR_FORMAT)
            or 'preview_seconds' not in export['identity'] or not names
            or set(names) != set(export['sequences'])
            or any('preview' not in export['sequences'][name] for name in names)):
        raise ValueError('Expected a complete export made with --preview-seconds')
    if any(Path(name).is_absolute() or '..' in Path(name).parts for name in names):
        raise ValueError('Expected relative sequence names')
    for name in names:
        verified_inputs(args.export_root, name, export['sequences'][name], SIDES)

    sys.path.insert(0, str(args.mm_smpl_root))
    os.chdir(args.mm_smpl_root)
    from tools import visualize_smpl_predictions as viewer

    torch.set_num_threads(2)
    sha = file_digest(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    saved = checkpoint['config']
    if (saved.get('model_version') != 'v6' or saved.get('in_channels') != 3
            or saved['v6_ptv2_config']['backend'] != 'official'):
        raise ValueError('Expected an official V6-XYZ checkpoint')
    split = args.mm_smpl_root / saved['split_manifest']
    if export['identity']['split'] != file_digest(split) or not set(names).issubset(viewer.read_split(split)):
        raise ValueError('The timed export uses a different split from the V6-XYZ checkpoint')
    actions = json.loads(split.read_text(encoding='utf-8-sig'))['actions']
    epoch = checkpoint['epoch']
    model, settings = viewer.build_model(checkpoint)
    del checkpoint
    if file_digest(args.checkpoint) != sha:
        raise ValueError('V6 checkpoint changed while loading')
    device = viewer.select_device(args.device)
    model.to(device)
    smpl_path = args.mm_smpl_root / settings['smpl_model_file']
    smpl = viewer.OfficialSMPL(str(smpl_path)).to(device).eval()
    viewer.configure_ffmpeg()

    identity = dict(names=names, export_sha256=file_digest(export_manifest), v5=export['checkpoints']['v5'],
                    v6_checkpoint=str(args.checkpoint), v6_sha256=sha, v6_epoch=epoch, device=str(device),
                    fps=args.fps, batch_size=args.batch_size, mesh_face_step=args.mesh_face_step,
                    elev=args.elev, azim=args.azim, beta_window=1, rotation_smoothing='none')
    path = args.output / 'manifest.json'
    if path.exists():
        state = json.loads(path.read_text(encoding='utf-8'))
        if not args.resume or state['identity'] != identity:
            raise ValueError('Video settings changed or --resume omitted; select a new output directory')
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError(f'Use a new or empty output directory: {args.output}')
        state = dict(identity=identity, skipped=export.get('preview_skipped', []), videos={})
        atomic_json(path, state)
    write_gallery(args.output, state)
    for name in names:
        video = args.output / 'videos' / name / 'preview.mp4'
        existing = state['videos'].get(name)
        if existing and video.is_file() and file_digest(video) == existing['sha256']:
            print(f'[reuse] {video}', flush=True)
            continue
        result = render_sequence(viewer, model, smpl, settings, name, export['sequences'][name],
                                 video, args, device, smpl_path)
        result.update(action=actions[name], video=video.relative_to(args.output).as_posix(),
                      sha256=file_digest(video))
        state['videos'][name] = result
        atomic_json(path, state)
        write_gallery(args.output, state)
        print(f'[done] {video}', flush=True)
    print(f'Gallery: {args.output / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
