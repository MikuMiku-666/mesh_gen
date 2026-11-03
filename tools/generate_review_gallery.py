"""Generate a local, offline gallery of held-out radar cloud comparisons."""
from __future__ import annotations
import argparse
import hashlib
import html
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.data import RadarFrameDataset, collate_frames, relative_to_world
from radar_diffusion.splits import parse_sequence_name
from radar_diffusion.train import load_model_checkpoint, make_generator, model_geometry_kwargs, resolve_device


COLORS = ('#68737d', '#147bb8', '#ec8725')


def bounds(clouds, center, axes):
    points = np.concatenate([center[None]] + [x for x in clouds if len(x)])[:, axes]
    low, high = points.min(0)-.08, points.max(0)+.08
    span = np.maximum(high-low, .30)
    return (low+high)/2-span/2, (low+high)/2+span/2


def plot_points(ax, cloud, axes, color, label, size=9):
    if len(cloud):
        ax.scatter(cloud[:, axes[0]], cloud[:, axes[1]], s=size, c=color, alpha=.65,
                   label=label, linewidths=0, rasterized=True)


def render_case(out, case, clouds, center):
    fig, axes = plt.subplots(3, 4, figsize=(16, 11.7))
    for row, (dims, labels) in enumerate((((0, 1), ('X', 'Y')), ((0, 2), ('X', 'Z')), ((1, 2), ('Y', 'Z')))):
        lo, hi = bounds(clouds, center, dims)
        for col in range(4):
            ax = axes[row, col]
            if col < 3:
                plot_points(ax, clouds[col], dims, COLORS[col], ('Real', 'Generated A', 'Generated B')[col])
                if not len(clouds[col]):
                    ax.text(.5, .5, 'No detections', transform=ax.transAxes, ha='center')
            else:
                for j, cloud in enumerate(clouds):
                    plot_points(ax, cloud, dims, COLORS[j], ('Real', 'Generated A', 'Generated B')[j], 8)
            ax.scatter(center[dims[0]], center[dims[1]], marker='+', s=35, c='#873d95', label='SMPL Th')
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect('equal', adjustable='box')
            ax.set_xlabel(f'World {labels[0]} (m)'); ax.set_ylabel(f'World {labels[1]} (m)'); ax.grid(alpha=.2)
            if row == 0:
                title = ('Real radar', 'Generated A', 'Generated B', 'Overlay')[col]
                ax.set_title(title + (f' | N={len(clouds[col])}' if col < 3 else ''))
            if row == 0 and col == 3:
                ax.legend(fontsize=8, loc='best')
    fig.suptitle(f"{case['id']} | {case['sequence']} | frame {case['frame_index']} | {case['position']}\n"
                 f"V2 last.pt step {case['checkpoint_step']}, EMA; predicted N; 50 DDIM steps\n"
                 'Same world axes per row; no centering, alignment, or outlier clipping', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(out/'images'/f"{case['id']}.png", dpi=145); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.3, 4.3))
    dims = (0, 2); lo, hi = bounds(clouds, center, dims)
    for j, cloud in enumerate(clouds):
        plot_points(ax, cloud, dims, COLORS[j], ('Real', 'Gen A', 'Gen B')[j], 9)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('World X (m)'); ax.set_ylabel('World Z (m)'); ax.grid(alpha=.2)
    ax.set_title(f"{case['id']} | {case['action']} | {case['subject']}\n"
                 f"frame {case['frame_index']} | N={len(clouds[0])}/{len(clouds[1])}/{len(clouds[2])}", fontsize=10)
    ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(out/'thumbs'/f"{case['id']}.png", dpi=110); plt.close(fig)


def gallery(out, cases, step):
    cards = []
    for c in cases:
        cards.append(f'''<article data-action="{html.escape(c['action'])}" data-person="{html.escape(c['subject'])}">
<a href="images/{c['id']}.png" target="_blank"><img loading="lazy" src="thumbs/{c['id']}.png" alt="{c['id']}"></a>
<b>{c['id']} · {html.escape(c['action'])} · {html.escape(c['subject'])}</b>
<div>帧 {c['frame_index']} · {c['position']} · 实测 {c['counts'][0]} 点 / 生成 {c['counts'][1]}、{c['counts'][2]} 点</div>
<a href="images/{c['id']}.png" target="_blank">打开三视角详细对比图</a></article>''')
    actions = ''.join(f'<option>{html.escape(a)}</option>' for a in sorted({c['action'] for c in cases}))
    people = ''.join(f'<option>{html.escape(a)}</option>' for a in sorted({c['subject'] for c in cases}))
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>V2 点云生成检查图册</title>
<style>body{font:15px system-ui,sans-serif;background:#f4f6f8;color:#172733;margin:24px}h1{font-size:25px}
header{position:sticky;top:0;background:#f4f6f8ee;padding:10px 0;z-index:1}select,button{padding:8px;margin:4px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:16px}article{background:white;padding:12px;border-radius:10px;box-shadow:0 2px 8px #0001}
article img{width:100%;height:auto}article div{margin:8px 0;font-size:13px}a{color:#126794}[hidden]{display:none!important}</style>
<h1>当前 V2 点云生成检查图册</h1>'''
    page += f'''<p>last.pt / step {step} / EMA。验证集全部31个序列，每序列取有效样本20%、50%、80%位置，共{len(cases)}组；每组自主生成两次。</p>
<p>灰色＝实测，蓝色＝生成 A，橙色＝生成 B。缩略图为 XZ 叠加；点击后查看 XY / XZ / YZ，按列分别展示实测、生成 A、生成 B、叠加。</p>
<p>每行共用世界坐标范围，保留所有离群点；未进行点云居中或对齐。位置是序列中的抽样进度，不代表动作阶段标注。图册仅用于人工检查。</p>
<header>动作 <select id="action"><option value="">全部</option>{actions}</select> 人员代号 <select id="person"><option value="">全部</option>{people}</select>
<button onclick="action.value='';person.value='';filter()">重置</button><span id="shown"></span></header><main class="grid">'''
    page += ''.join(cards)
    page += '''</main><script>const action=document.getElementById('action'),person=document.getElementById('person');
function filter(){let n=0;document.querySelectorAll('article').forEach(c=>{c.hidden=!!((action.value&&c.dataset.action!==action.value)||(person.value&&c.dataset.person!==person.value));if(!c.hidden)n++});document.getElementById('shown').textContent='显示 '+n+' 组'}
action.onchange=person.onchange=filter;filter();</script></html>'''
    (out/'index.html').write_text(page, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True); parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True); parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = resolve_device(args.device)
    out = Path(args.output)
    for sub in ('images', 'thumbs', 'clouds'):
        (out/sub).mkdir(parents=True, exist_ok=True)
    model, cp, norm = load_model_checkpoint(args.checkpoint, device)
    dataset = RadarFrameDataset(args.cache, 'val')
    if norm != dataset.index['normalization'] or cp['feature_version'] != dataset.index['feature_version']:
        raise ValueError('Cache/checkpoint condition mismatch')
    cases = []
    for seq_id, name in enumerate(dataset.names):
        start = dataset.cumulative[seq_id-1] if seq_id else 0
        length = dataset.cumulative[seq_id]-start
        info = parse_sequence_name(name)
        for q, position in ((.2, 'early-20%'), (.5, 'middle-50%'), (.8, 'late-80%')):
            if not length:
                continue
            item = dataset[start + round((length-1)*q)]
            identifier = f'{len(cases)+1:03d}'
            key = f"{name}/{item['frame_index']}"
            seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'little')
            raw = collate_frames([item])
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in raw.items()}
            center = item['center'].numpy()
            clouds = [relative_to_world(item['points'].numpy(), center, norm['xyz_scale'])]
            for offset in (0, 1):
                with torch.no_grad():
                    result = model.sample(batch['features'], steps=50, generator=make_generator(device, seed+offset),
                                          **model_geometry_kwargs(batch))
                points = result['points'][0][result['mask'][0]].cpu().numpy()
                clouds.append(relative_to_world(points, center, norm['xyz_scale']))
            if not all(np.isfinite(x).all() for x in clouds):
                raise ValueError(f'Nonfinite output in {key}')
            case = dict(id=identifier, sequence=name, action=info['action'], subject=info['subject'],
                        frame_index=item['frame_index'], quantile=q, position=position,
                        counts=[len(x) for x in clouds], seeds=[seed, seed+1], checkpoint_step=cp['step'])
            np.savez_compressed(out/'clouds'/f'{identifier}.npz', real=clouds[0], generated_a=clouds[1],
                                generated_b=clouds[2], center=center, metadata=json.dumps(case))
            render_case(out, case, clouds, center)
            cases.append(case)
            print(f"{identifier}: {name}/{item['frame_index']} N={case['counts']}", flush=True)
        gallery(out, cases, cp['step'])
        (out/'manifest.json').write_text(json.dumps(dict(checkpoint=str(Path(args.checkpoint).resolve()),
            step=cp['step'], weights='EMA' if cp.get('ema_state_dict') is not None else 'online',
            split='val', sampling_steps=50, coordinates='absolute world meters; no alignment', cases=cases), indent=2), encoding='utf-8')
    with zipfile.ZipFile(out.with_suffix('.zip'), 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in out.rglob('*'):
            if path.is_file():
                archive.write(path, path.relative_to(out.parent))
    print(json.dumps(dict(groups=len(cases), generated_clouds=2*len(cases), gallery=str(out/'index.html'),
                          zip=str(out.with_suffix('.zip')))), flush=True)


if __name__ == '__main__':
    main()
