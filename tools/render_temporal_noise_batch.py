"""Render per-action GT/independent/AR(1) videos and an offline comparison gallery."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.data import RadarFrameDataset, collate_frames, relative_to_world
from radar_diffusion.geometry import SMPLGeometry
from radar_diffusion.splits import parse_sequence_name
from radar_diffusion.train import load_model_checkpoint, model_geometry_kwargs, resolve_device
from radar_diffusion.video_render import render_video, resolve_ffmpeg
from tools.diagnose_temporal_continuity import ar_step, innovations
from tools.render_sequence_batch import choose_clip, save
from tools.render_sequence_video import (
    measured_gt_velocities, mode_label, mode_name, pack_clouds, paired_view, select_clip,
)
from tools.visualize_generation import _validate_checkpoint_cache


def select_action_clips(cache, split, frames, per_action, rhos):
    index = json.loads((cache / 'index.json').read_text(encoding='utf-8'))
    grouped = {}
    for name in sorted(index['splits'][split]):
        action = parse_sequence_name(name)['action'].removeprefix('move_')
        grouped.setdefault(action, []).append(name)
    clips = []
    for action, names in sorted(grouped.items()):
        failures = []
        for name in names:
            try:
                interval = choose_clip(cache, index['sequences'][name], frames,
                                       float(index.get('max_gap_seconds', .25)))
            except ValueError as exc:
                failures.append(f'{name}: {exc}')
                continue
            stem = f'{name}_{interval["start_frame"]}_{interval["end_frame"]}'
            clips.append(dict(sequence=name, action=action, **interval, data=stem + '.npz',
                              videos=[dict(rho=rho, mode=mode_name(rho),
                                           output=f'{stem}__{mode_name(rho)}.mp4')
                                      for rho in rhos]))
            if sum(c['action'] == action for c in clips) == per_action:
                break
        selected = sum(c['action'] == action for c in clips)
        if selected != per_action:
            details = '; '.join(failures[-3:])
            raise ValueError(f'Action {action!r} has {selected}/{per_action} usable clips. {details}')
    return clips


@torch.inference_mode()
def sample_clip(args, model, checkpoint, dataset, body, clip, scale):
    sequence = clip['sequence']
    indices, rows, times = select_clip(dataset, sequence, clip['start_frame'], args.frames)
    source = Path(args.data_root) / sequence / 'smpl/smpl.json'
    source_bytes = source.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    expected = dataset.index['sequences'][sequence].get('smpl_sha256')
    if expected and expected != source_hash:
        raise ValueError('SMPL labels changed since geometry preparation')
    labels = json.loads(source_bytes.decode('utf-8-sig'))['frames']
    rhos = list(args.noise_rhos)
    modes = [mode_name(None), *(mode_name(rho) for rho in rhos)]
    states = [None for _ in rhos]
    truth, generated, vertices, joints, frame_ids = [], [], [], [], []
    counts_by_frame, uniforms_by_frame = [], []
    faces = None
    for index, row in tqdm(list(zip(indices, rows)), desc=f'Generate {sequence}', unit='frame'):
        item = dataset[index]
        frame_id = item['frame_index']
        label = labels[int(row)]
        if int(label['frame_index']) != frame_id:
            raise ValueError('SMPL frame order does not match the point-cloud cache')
        _, _, _, th, _, _ = body._parse_frame(label)
        center = item['center'].numpy()
        if not np.allclose(th, center, rtol=0, atol=1e-6):
            raise ValueError('SMPL translation differs from cache world reference')
        mesh = body.world_mesh(label)
        raw = collate_frames([item])
        batch = {key: value.to(args.resolved_device) if isinstance(value, torch.Tensor) else value
                 for key, value in raw.items()}
        truth.append(relative_to_world(item['points'].numpy(), center, scale))
        count_innovation, point_innovation = innovations(
            args.seed, sequence, frame_id, 1, model.config.max_points)
        point_innovation = point_innovation[0]
        noises = [point_innovation]
        for state_index, rho in enumerate(rhos):
            states[state_index] = ar_step(states[state_index], point_innovation, rho)
            noises.append(states[state_index])
        initial_noise = torch.from_numpy(np.stack(noises))
        uniforms = np.minimum(ndtr(count_innovation), np.nextafter(1., 0.))
        count_uniform = torch.from_numpy(np.repeat(uniforms, len(modes)))
        geometry = {key: value.expand(len(modes), *([-1] * (value.ndim - 1)))
                    for key, value in model_geometry_kwargs(batch).items()}
        result = model.sample(batch['features'].expand(len(modes), -1, -1), steps=args.steps,
                              count_uniform=count_uniform, initial_noise=initial_noise, **geometry)
        counts = result['counts'].cpu().numpy()
        if not np.all(counts == counts[0]):
            raise ValueError('Paired modes produced different counts despite a shared count uniform')
        for mode in range(len(modes)):
            cloud = result['points'][mode][result['mask'][mode]].cpu().numpy()
            if len(cloud) != int(counts[mode]) or not np.isfinite(cloud).all():
                raise ValueError('Invalid generated cloud/mask/count')
            generated.append(relative_to_world(cloud, center, scale))
        vertices.append(mesh['vertices'])
        joints.append(mesh['joints'])
        faces = mesh['faces']
        frame_ids.append(frame_id)
        counts_by_frame.append(counts)
        uniforms_by_frame.append(uniforms[0])
    gt, gt_offsets = pack_clouds(truth)
    points, offsets = pack_clouds(generated)
    metadata = dict(sequence=sequence, action=clip['action'], split=args.split,
                    checkpoint=str(args.checkpoint), checkpoint_step=checkpoint['step'],
                    architecture=getattr(model.config, 'architecture', 'legacy'),
                    weight_source='EMA' if checkpoint.get('ema_state_dict') is not None else 'online',
                    seed=args.seed, sampling_steps=args.steps, n_samples=len(modes), modes=modes,
                    noise_rhos=rhos, generated_labels=[mode_label(None), *(mode_label(r) for r in rhos)],
                    radar_position_m=args.radar.tolist(), radar_direction=args.direction.tolist(),
                    smpl_asset_sha256=body.metadata['asset_sha256'], smpl_labels_sha256=source_hash,
                    coordinates='original world meters; no cloud alignment or outlier clipping',
                    temporal_sampling='Matched innovations; independent coordinate noise versus stationary Gaussian AR(1); shared count uniform; fixed-width noise prefix; state resets per clip',
                    alignment_status=dataset.index.get('alignment_status', 'unknown'),
                    count_mode='Autonomous model-predicted N, identical across all generated modes in each frame')
    return dict(frame_indices=np.asarray(frame_ids, np.int64), timestamps=times,
                smpl_vertices=np.stack(vertices), smpl_joints=np.stack(joints), smpl_faces=faces,
                gt_points=gt, gt_offsets=gt_offsets, generated_points=points, generated_offsets=offsets,
                generated_counts=np.asarray(counts_by_frame, np.int64),
                count_uniforms=np.asarray(uniforms_by_frame, np.float64),
                metadata=np.asarray(json.dumps(metadata)))


def video_complete(output, clip, args, rho):
    sidecar = output.with_suffix('.json')
    preview = output.with_suffix('.preview.png')
    if output.is_file() and output.stat().st_size > 0 and sidecar.is_file() and preview.is_file():
        metadata = json.loads(sidecar.read_text(encoding='utf-8'))
        coloring = metadata.get('radial_velocity_coloring', {})
        return (metadata.get('sequence') == clip['sequence']
                and metadata.get('split') == args.split
                and metadata.get('frame_count') == args.frames
                and metadata.get('sampling_steps') == args.steps
                and metadata.get('seed') == args.seed
                and metadata.get('comparison_rho') == rho
                and bool(coloring) == args.radial_velocity
                and (not args.radial_velocity
                     or coloring.get('gt_csv_assumed_positive_direction') == args.gt_velocity_sign))
    if any(path.exists() for path in (output, sidecar, preview)):
        raise FileExistsError(f'Partial video outputs exist; inspect or move them before retrying: {output}')
    return False


def write_gallery(output, settings, clips):
    velocity_note = ''
    if settings.get('radial_velocity'):
        positive = '远离' if settings['gt_velocity_sign'] == 'away' else '朝向'
        velocity_note = (f'<p class="note">三栏共用 ±2 m/s 色标，红色朝向雷达，蓝色远离。'
                         f'GT 使用实测 CSV V，暂按单位 m/s、{positive}为正转换。'
                         '生成点使用 SMPL 投影估速，灰色表示无法估速。</p>')
    actions = ''.join(f'<option>{html.escape(action)}</option>'
                      for action in sorted({clip['action'] for clip in clips}))
    sections = []
    for clip in clips:
        cards = []
        for video in clip['videos']:
            rho = video['rho']
            name = Path(video['output']).name
            preview = Path(video['output']).with_suffix('.preview.png').name
            cards.append(f'''<section class="video-card"><h3>独立噪声 vs ρ={rho:g}</h3>
<video controls loop muted playsinline preload="metadata" poster="{html.escape(preview, quote=True)}" src="{html.escape(name, quote=True)}"></video>
<div><a href="{html.escape(name, quote=True)}" download>下载 MP4</a> · <a href="{html.escape(Path(video['output']).with_suffix('.json').name, quote=True)}">参数</a></div></section>''')
        sections.append(f'''<article class="clip" data-action="{html.escape(clip['action'], quote=True)}">
<h2>{html.escape(clip['action'])}</h2><p class="sequence">{html.escape(clip['sequence'])}</p>
<p>测试片段：帧 {clip['start_frame']}–{clip['end_frame']}，共 {clip['frames']} 帧 · <a href="{html.escape(clip['data'], quote=True)}">采样 NPZ</a></p>
<div class="video-grid">{''.join(cards)}</div></article>''')
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V3 时序噪声相关性对比</title><style>
body{{font:15px system-ui,sans-serif;background:#f3f5f7;color:#18232d;margin:24px}}h1{{font-size:26px;margin-bottom:8px}}
header{{position:sticky;top:0;background:#f3f5f7f2;padding:12px 0;z-index:2;border-bottom:1px solid #d9dfe4}}
select,button{{padding:7px 10px;margin:4px}}.clip{{background:white;border-radius:12px;padding:18px;margin:20px 0;box-shadow:0 2px 10px #0001}}
.clip h2{{margin:0 0 4px}}.sequence{{overflow-wrap:anywhere;color:#475763}}.video-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:14px}}
.video-card{{min-width:0}}.video-card h3{{font-size:16px}}video{{width:100%;background:#fff;border:1px solid #d8dee3}}a{{color:#146da0}}[hidden]{{display:none!important}}
.note{{max-width:1100px;line-height:1.65}}#shown{{margin-left:12px;color:#52616c}}</style></head><body>
<h1>V3 时序噪声相关性对比</h1><p class="note">每段 {settings['frames']} 帧，数据划分：{html.escape(settings['split'])}。每个视频从左到右为 <b>GT、独立噪声、AR(1) 相关噪声</b>；同一帧两个生成面板的点数完全相同，仅坐标噪声相关性不同。所有对比视频共享世界坐标范围，保留全部散点，不做居中、ICP 或离群点裁剪。</p>
{velocity_note}
<header>动作 <select id="action"><option value="">全部</option>{actions}</select><button id="play">同步从头播放</button><button id="pause">暂停全部</button>
速度 <select id="rate"><option>0.5</option><option selected>1</option><option>1.5</option><option>2</option></select><span id="shown"></span></header>
{''.join(sections)}<script>
const action=document.getElementById('action'),rate=document.getElementById('rate');
function visibleVideos(){{return [...document.querySelectorAll('.clip:not([hidden]) video')]}}
function filter(){{let n=0;document.querySelectorAll('.clip').forEach(c=>{{c.hidden=!!(action.value&&c.dataset.action!==action.value);if(!c.hidden)n++}});document.getElementById('shown').textContent='显示 '+n+' 个片段'}}
document.getElementById('play').onclick=()=>{{const videos=visibleVideos();videos.forEach(v=>{{v.currentTime=0;v.playbackRate=Number(rate.value)}});Promise.all(videos.map(v=>v.play())).catch(()=>{{}})}};
document.getElementById('pause').onclick=()=>visibleVideos().forEach(v=>v.pause());
rate.onchange=()=>visibleVideos().forEach(v=>v.playbackRate=Number(rate.value));action.onchange=filter;filter();
</script></body></html>'''
    (output / 'index.html').write_text(page, encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--smpl-model', default='assets/smpl/SMPL_NEUTRAL.pkl')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    parser.add_argument('--frames', type=int, default=300)
    parser.add_argument('--clips-per-action', type=int, default=1)
    parser.add_argument('--noise-rhos', type=float, nargs='+', default=[.4, .6, .8])
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=20261103)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--fps', type=float)
    parser.add_argument('--camera-elev', type=float, default=20.)
    parser.add_argument('--camera-azim', type=float, default=-65.)
    parser.add_argument('--rotate-camera', action='store_true')
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--mesh-alpha', type=float, default=.10)
    parser.add_argument('--point-size', type=float, default=10.)
    parser.add_argument('--radial-velocity', action='store_true',
                        help='Color GT CSV V and SMPL estimates using the same radial velocity scale')
    parser.add_argument('--gt-velocity-sign', choices=('away', 'toward'), default='away',
                        help='Assumed positive direction in CSV V (assumed m/s, default: away)')
    parser.add_argument('--ffmpeg')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args(argv)
    if args.frames < 2 or args.clips_per_action < 1 or args.cpu_threads < 1:
        parser.error('--frames >= 2, --clips-per-action >= 1 and --cpu-threads >= 1 are required')
    if any(not 0 < rho < 1 for rho in args.noise_rhos) or len(set(args.noise_rhos)) != len(args.noise_rhos):
        parser.error('--noise-rhos must contain unique values strictly between 0 and 1')
    if args.width < 2 or args.height < 2 or args.width % 2 or args.height % 2:
        parser.error('--width and --height must be positive even integers')
    if args.fps is not None and (not np.isfinite(args.fps) or args.fps <= 0):
        parser.error('--fps must be finite and positive')
    if (not np.isfinite([args.camera_elev, args.camera_azim, args.mesh_alpha, args.point_size]).all()
            or not -90 <= args.camera_elev <= 90 or not 0 <= args.mesh_alpha <= 1
            or args.point_size <= 0):
        parser.error('Invalid camera angle, mesh alpha, or point size')
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = {key: str(Path(getattr(args, key)).resolve())
                for key in ('cache', 'checkpoint', 'data_root', 'smpl_model')}
    settings.update(split=args.split, frames=args.frames, clips_per_action=args.clips_per_action,
                    noise_rhos=args.noise_rhos, steps=args.steps, seed=args.seed, device=args.device,
                    fps=args.fps, camera_elev=args.camera_elev, camera_azim=args.camera_azim,
                    rotate_camera=args.rotate_camera, width=args.width, height=args.height,
                    mesh_alpha=args.mesh_alpha, point_size=args.point_size)
    if args.radial_velocity:
        settings.update(radial_velocity=True, gt_velocity_sign=args.gt_velocity_sign)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['settings'] != settings:
            raise ValueError('Existing manifest settings differ; use a new output directory')
    else:
        clips = select_action_clips(Path(args.cache), args.split, args.frames, args.clips_per_action,
                                    args.noise_rhos)
        manifest = dict(settings=settings,
                        selection='Per action, earliest sequences with a valid continuous interval; each interval maximizes SMPL joint rotation change without using generated results',
                        clips=clips)
        save(manifest_path, manifest)
    clips = manifest['clips']
    write_gallery(output, settings, clips)
    print(f'{len(clips)} clips, {len({c["action"] for c in clips})} actions, '
          f'{len(args.noise_rhos)} comparison videos per clip', flush=True)
    if args.plan_only:
        print(json.dumps([dict(sequence=c['sequence'], action=c['action'],
                               start_frame=c['start_frame'], end_frame=c['end_frame']) for c in clips],
                         indent=2), flush=True)
        return 0
    torch.set_num_threads(args.cpu_threads)
    args.resolved_device = resolve_device(args.device)
    model, checkpoint, norm = load_model_checkpoint(args.checkpoint, args.resolved_device)
    if args.steps < 1 or args.steps > model.config.diffusion_steps:
        raise ValueError('--steps must be between 1 and the model diffusion schedule length')
    dataset = RadarFrameDataset(args.cache, args.split)
    scale, args.radar, args.direction, _ = _validate_checkpoint_cache(model, checkpoint, norm, dataset.index)
    body = SMPLGeometry(args.smpl_model)
    geometry = checkpoint.get('geometry') or {}
    if geometry.get('asset_sha256') and geometry['asset_sha256'] != body.metadata['asset_sha256']:
        raise ValueError('SMPL asset differs from checkpoint/cache geometry')
    args.ffmpeg = resolve_ffmpeg(args.ffmpeg)
    for number, clip in enumerate(clips, 1):
        print(f'[{number}/{len(clips)}] {clip["sequence"]}: '
              f'{clip["start_frame"]}-{clip["end_frame"]}', flush=True)
        pending = [video for video in clip['videos']
                   if not video_complete(output / video['output'], clip, args, video['rho'])]
        if not pending:
            print('  complete; skipping', flush=True)
            continue
        data_path = output / clip['data']
        if data_path.is_file():
            with np.load(data_path, allow_pickle=False) as archive:
                master = {key: archive[key] for key in archive.files}
            print('  reusing saved sampling data', flush=True)
        else:
            master = sample_clip(args, model, checkpoint, dataset, body, clip, scale)
            with data_path.open('wb') as stream:
                np.savez_compressed(stream, **master)
        gt_velocity = None
        if args.radial_velocity:
            csv_path = Path(args.data_root) / clip['sequence'] / dataset.index['radar_file']
            gt_velocity = measured_gt_velocities(master, csv_path)
        for video in pending:
            target = output / video['output']
            view = paired_view(master, video['rho'])
            result = render_video(view, target, fps=args.fps, elev=args.camera_elev,
                                  azim=args.camera_azim, rotate_camera=args.rotate_camera,
                                  width=args.width, height=args.height, mesh_alpha=args.mesh_alpha,
                                  point_size=args.point_size, ffmpeg=args.ffmpeg,
                                  radial_velocity=args.radial_velocity, gt_csv_velocity=gt_velocity,
                                  gt_csv_sign=args.gt_velocity_sign)
            metadata = {**json.loads(str(view['metadata'])), **result,
                        'data_file': str(data_path.resolve())}
            target.with_suffix('.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
            print(f'  {target.name}', flush=True)
    write_gallery(output, settings, clips)
    print(json.dumps(dict(clips=len(clips), videos=len(clips) * len(args.noise_rhos),
                          gallery=str(output / 'index.html'))), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
