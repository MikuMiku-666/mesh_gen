"""Build a standalone local HTML gallery beside existing velocity videos."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from urllib.parse import quote


ACTION_NAMES = dict(jumpjack='开合跳', walking='走路', boxing='拳击', jogging='慢跑',
    backwalk='倒走', sidewalk='侧走', gym='健身动作', bend='弯腰', sidebend='侧弯',
    drink='喝水', lie='躺下', sit='坐下',
    situp='仰卧起坐', squart='深蹲', sweeping='扫地', waving='挥手',
    **{'front-leg-stretch':'前侧伸腿', 'side-leg-stretch':'侧向伸腿', 'goose-step':'正步',
       'backfall':'向后跌倒', 'frontfall':'向前跌倒', 'sidefall':'侧向跌倒'})


def escape(value):
    return html.escape(str(value), quote=True)


def number(value, digits=3, percent=False):
    return '—' if value is None else f'{value * (100 if percent else 1):.{digits}f}'+('%' if percent else '')


def build_gallery(directory):
    directory=Path(directory).resolve()
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    anchor_comparison=bool(manifest['settings'].get('compare_checkpoint'))
    cards=[];epochs=set();frames=set();modes=set();actions=[];all_grid=True
    for clip in manifest['clips']:
        if clip.get('status') not in (None,'complete'):continue
        name=clip['output']
        if Path(name).name!=name or '/' in name or '\\' in name:
            raise ValueError('Gallery outputs must be filenames in the video directory')
        video=directory/name
        if not video.is_file() or video.stat().st_size==0:continue
        sidecar=video.with_suffix('.json')
        if not sidecar.is_file():continue
        metadata=json.loads(sidecar.read_text(encoding='utf-8')) if sidecar.exists() else {}
        metric=metadata.get('velocity_prediction_metrics') or {}
        is_grid='sampling_grid' in metadata
        all_grid=all_grid and is_grid
        action=clip['action'];label=ACTION_NAMES.get(action,action)
        actions.append(action)
        epoch=metadata.get('grid_velocity_epoch',metadata.get('velocity_epoch'))
        if epoch is not None:epochs.add(epoch)
        frames.add(metadata.get('frame_count',clip.get('frames',0)))
        display_mode=metadata.get('grid_velocity_output',metadata.get('velocity_output','unknown'))
        modes.add(display_mode)
        poster=(f' poster="{escape(quote(video.with_suffix(".preview.png").name))}"'
                if video.with_suffix('.preview.png').is_file() else '')
        mae=metric.get('mae_mps')
        metric_text=(f'<span>GT 速度 MAE <b>{number(mae)}</b> m/s</span>'
            f'<span>GT 运动点方向准确率 <b>{number(metric.get("moving_sign_accuracy"),2,True)}</b></span>')
        if is_grid:
            summary=metadata.get('projection_summary',{})
            mae=(summary.get('resampled_displacement_m') or summary.get('projection_displacement_m') or {}).get('mean')
            metric_text=(f'<span>平均移动 <b>{number(mae*100 if mae is not None else None,2)}</b> cm</span>'
                f'<span>实际重排点数 <b>{escape(summary.get("rearranged_from_projection_points","—"))}</b></span>')
        details=f'<span>速度权重第 {epoch if epoch is not None else "—"} 轮 · {escape(display_mode)}</span>'
        if anchor_comparison:
            checkpoints=metadata['anchor_comparison']['checkpoints']
            metric_text=''.join(f'<span>{c["anchors"]} 锚点 · step {c["step"]:,}</span>' for c in checkpoints)
            details=f'<span>{escape(metadata["split"])} 划分</span>'
        links=f'<a href="{escape(quote(name))}" download>下载视频</a>'
        if sidecar.is_file():links+=f' · <a href="{escape(quote(sidecar.name))}" target="_blank" rel="noopener">详细指标</a>'
        cards.append(f'''<article class="clip" data-action="{escape(action)}"
 data-search="{escape(label+' '+action+' '+clip['sequence'])}" data-mae="{mae if mae is not None else 1e20}">
<div class="heading"><h2>{escape(label)} <small>{escape(action)}</small></h2><span>{links}</span></div>
<div class="metrics">{metric_text}
<span>帧 {clip['start_frame']}–{clip['end_frame']} · {metadata.get('frame_count',clip.get('frames','—'))} 帧</span>
{details}</div>
<video controls muted loop playsinline preload="none"{poster} src="{escape(quote(name))}"></video>
<p class="sequence">{escape(clip['sequence'])}</p></article>''')
    if not cards:raise ValueError('No completed MP4 videos found in this directory')
    options=''.join(f'<option value="{escape(a)}">{escape(ACTION_NAMES.get(a,a))} · {escape(a)}</option>'
                    for a in dict.fromkeys(actions))
    page='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>速度预测视频预览</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#182733;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1440px;margin:auto;padding:28px 24px}h1{font-size:28px;margin:0 0 8px}p{margin:7px 0}
.intro{color:#526371}.badges{display:flex;gap:9px;flex-wrap:wrap;margin:16px 0}.badges span{background:#e1eaf0;padding:4px 11px;border-radius:20px}
.toolbar{position:sticky;top:0;z-index:5;background:#f3f5f7f5;border-bottom:1px solid #d2dce3;padding:12px 0;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
input,select,button{font:inherit;padding:7px 11px;border:1px solid #bccbd4;border-radius:7px;background:white;color:#203746}
input{min-width:200px;flex:1}button{cursor:pointer}#shown{color:#5b6b75}.clip{background:white;border:1px solid #dce3e9;border-radius:12px;padding:17px;margin:22px 0;box-shadow:0 3px 12px #15364d08}
.heading{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}h2{font-size:21px;margin:0}small{font-weight:400;color:#687b88;font-size:14px;margin-left:8px}
.metrics{display:flex;gap:8px 22px;flex-wrap:wrap;color:#4c606e;margin:10px 0}b{color:#173951}video{display:block;width:100%;aspect-ratio:8/3;background:white;border-radius:7px;border:1px solid #e1e6eb}
.sequence{font-size:12px;color:#70818d;overflow-wrap:anywhere}a{color:#126c9c;text-decoration:none}a:hover{text-decoration:underline}[hidden]{display:none!important}
.notice{padding:12px 15px;background:#e9f0f6;border-left:3px solid #537e9b;border-radius:5px}.empty{display:none;text-align:center;padding:45px;color:#697c88}
@media(max-width:650px){main{padding:15px 10px}h1{font-size:23px}.clip{padding:10px}.metrics{font-size:12px;gap:6px 14px}.heading a{font-size:12px}}
</style></head><body><main><h1>速度预测 · 动作视频预览</h1>
<p class="intro">左：GT 点＋实测速度　｜　中：同一批 GT 点＋预测速度　｜　右：生成点＋预测速度</p>
<div class="badges">__BADGES__</div>
<p class="notice">红色表示朝向雷达，蓝色表示远离雷达，色标单位为 m/s。MAE 和方向准确率仅在真实 GT 点上计算。
当前为条件均值视频时，不能把颜色分布直接当作随机采样速度分布。选择视频播放会自动暂停其他视频。</p>
<div class="toolbar"><select id="action" aria-label="筛选动作"><option value="">全部动作</option>__OPTIONS__</select>
<input id="search" type="search" placeholder="搜索动作或序列" aria-label="搜索动作或序列">
<select id="sort" aria-label="排序"><option value="original">推荐顺序</option><option value="low">MAE 从低到高</option><option value="high">MAE 从高到低</option></select>
<label>播放 <select id="rate"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="1.5">1.5×</option><option value="2">2×</option></select></label>
<button id="pause">暂停全部</button><span id="shown"></span></div>
<section id="clips">__CARDS__</section><p id="empty" class="empty">没有符合条件的视频。</p>
<p class="intro">页面及视频均在当前目录，无需联网。视频未显示时，可通过“下载视频”直接打开 MP4。</p>
</main><script>
const cards=[...document.querySelectorAll('.clip')],videos=[...document.querySelectorAll('video')];
const action=document.querySelector('#action'),search=document.querySelector('#search'),sort=document.querySelector('#sort'),rate=document.querySelector('#rate');
cards.forEach((c,i)=>c.dataset.order=i);
function filter(){let n=0;const query=search.value.toLowerCase().trim();cards.forEach(c=>{c.hidden=!!((action.value&&c.dataset.action!==action.value)||!c.dataset.search.toLowerCase().includes(query));if(c.hidden)c.querySelector('video').pause();else n++});document.querySelector('#shown').textContent=n+' / '+cards.length+' 个视频';document.querySelector('#empty').style.display=n?'none':'block'}
action.onchange=filter;search.oninput=filter;sort.onchange=()=>{[...cards].sort((a,b)=>sort.value==='original'?Number(a.dataset.order)-Number(b.dataset.order):(sort.value==='low'?1:-1)*(Number(a.dataset.mae)-Number(b.dataset.mae))).forEach(c=>document.querySelector('#clips').appendChild(c))};
rate.onchange=()=>videos.forEach(v=>v.playbackRate=Number(rate.value));document.querySelector('#pause').onclick=()=>videos.forEach(v=>v.pause());
videos.forEach(v=>v.addEventListener('play',()=>{v.playbackRate=Number(rate.value);videos.forEach(other=>{if(other!==v)other.pause()})}));filter();
</script></body></html>'''
    split=manifest['settings'].get('split','unknown')
    badges=[f'{len(cards)} 个视频','验证集与测试集' if split=='heldout' else f'{escape(split)} 划分',
            '每段 '+', '.join(map(str,sorted(frames)))+' 帧']
    if not anchor_comparison:
        badges.extend(['速度权重第 '+', '.join(map(str,sorted(epochs)))+' 轮',
                       ' / '.join(escape(m) for m in sorted(modes))])
    page=page.replace('__BADGES__',''.join(f'<span>{b}</span>' for b in badges))
    page=page.replace('__OPTIONS__',options).replace('__CARDS__','\n'.join(cards))
    if anchor_comparison:
        page=page.replace('速度预测视频预览','V4 锚点对照').replace('速度预测 · 动作视频预览','V4 · 48 / 96 锚点动作对照')
        page=page.replace('左：GT 点＋实测速度　｜　中：同一批 GT 点＋预测速度　｜　右：生成点＋预测速度',
                          '左：真实 GT　｜　中：V4 48 锚点　｜　右：V4 96 锚点')
        page=page.replace('MAE 和方向准确率仅在真实 GT 点上计算。\n当前为条件均值视频时，不能把颜色分布直接当作随机采样速度分布。',
                          '低速为黑色，灰色表示速度不可用。三栏速度均由同一 SMPL 网格估算。'
                          '两版使用同一帧、同一采样种子和同一视角，点数由各自模型生成。')
        page=page.replace('<select id="sort"','<select hidden id="sort"')
    elif all_grid:
        page=page.replace('速度预测 · 动作视频预览','格点占据重采样 · 动作视频预览')
        page=page.replace('左：GT 点＋实测速度　｜　中：同一批 GT 点＋预测速度　｜　右：生成点＋预测速度',
                          '左：真实 GT　｜　中：原始生成点　｜　右：格点投影／占据重采样后的生成点')
        page=page.replace('MAE 和方向准确率仅在真实 GT 点上计算。','低速颜色见视频色标。卡片显示平均位移和实际重排点数，不计算生成点与 GT 的伪逐点速度误差。')
        page=page.replace('MAE 从低到高','移动距离从低到高').replace('MAE 从高到低','移动距离从高到低')
    output=directory/'index.html'
    temporary=directory/'index.html.tmp'
    temporary.write_text(page,encoding='utf-8');temporary.replace(output)
    return output,len(cards)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',required=True,help='Existing video directory with manifest.json')
    args=p.parse_args(argv)
    output,count=build_gallery(args.directory)
    print(json.dumps(dict(page=str(output),videos=count),ensure_ascii=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
