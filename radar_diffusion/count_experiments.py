"""Count uncertainty and oracle-count generation diagnostics. Never trains."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data import RadarFrameDataset, collate_frames, relative_to_world
from .evaluation_protocol import condition_seed, stratified_indices
from .metrics import evaluate_cloud_pair, summarize_metric_rows, SPATIAL_METRIC_KEYS
from .train import load_model_checkpoint, make_generator, model_geometry_kwargs, resolve_device


def count_stats(probabilities, truth, draws=1000, seed=0):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError('Count probabilities must be a finite nonnegative vector')
    if draws < 1 or truth < 0:
        raise ValueError('draws must be positive and truth nonnegative')
    p = p / p.sum()
    n = np.arange(len(p)); mean = float(p @ n)
    variance = float(p @ (n-mean)**2)
    cdf = p.cumsum(); cdf[-1] = 1.
    quantile = lambda q: int(np.searchsorted(cdf, q))
    samples = np.random.default_rng(seed).choice(len(p), size=draws, p=p)
    lo, hi = quantile(.05), quantile(.95)
    stats = dict(true_count=int(truth), support_max=len(p)-1, mean=mean, std=float(np.sqrt(variance)),
        median=quantile(.5), mode=int(p.argmax()), q05=lo, q95=hi,
        gt_in_model_90pct_interval=bool(lo <= truth <= hi), p_empty=float(p[0]),
        mean_bias=mean-truth, absolute_mean_bias=abs(mean-truth),
        expected_absolute_error=float(p @ np.abs(n-truth)),
        expected_squared_error=float(p @ (n-truth)**2), variance_component=variance,
        squared_bias_component=(mean-truth)**2,
        count_nll=(-float(np.log(p[truth])) if truth < len(p) and p[truth] > 0 else None),
        nll_status=('finite' if truth < len(p) and p[truth] > 0 else 'outside_support_or_zero_probability'),
        sampled_mean=float(samples.mean()), sampled_std=float(samples.std()),
        sampled_mae=float(np.abs(samples-truth).mean()),
        sampled_q05=float(np.quantile(samples,.05)), sampled_q95=float(np.quantile(samples,.95)))
    return stats, samples


def generate_world(model, batch, count, seed, steps, normalization):
    device = batch['features'].device
    result = model.sample(batch['features'], counts=torch.tensor([count], device=device),
        steps=steps, generator=make_generator(device,seed), **model_geometry_kwargs(batch))
    points = result['points'][0][result['mask'][0]].detach().cpu().numpy()
    if len(points) != count or int(result['counts'][0]) != count or not np.isfinite(points).all():
        raise ValueError('Generated points/mask/count are inconsistent or nonfinite')
    return relative_to_world(points, batch['center'][0].cpu().numpy(), normalization['xyz_scale'])


def plot_case(path, identity, stats, draws, truth, free, oracle):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,4,figsize=(16,8))
    ax = axes[0,0]
    ax.hist(draws,bins=min(40,max(1,len(np.unique(draws)))),color='#2a82b4',alpha=.7)
    ax.axvline(stats['true_count'],color='black',label='GT N')
    ax.axvline(stats['mean'],color='#dc7722',label='Model mean')
    ax.axvspan(stats['q05'],stats['q95'],alpha=.12,color='orange',label='Model 90% interval')
    ax.set_title('Repeated count draws');ax.set_xlabel('N');ax.legend(fontsize=8)
    axes[1,0].axis('off')
    axes[1,0].text(0,.95,f"GT N = {stats['true_count']}\nModel mean = {stats['mean']:.1f}\nModel std = {stats['std']:.1f}\n"
        f"90% interval = [{stats['q05']}, {stats['q95']}]\nShown free N = {len(free)}\nOracle = diagnostic only",va='top')
    clouds = [truth, free, oracle]
    for row,dims in enumerate(((0,1),(0,2))):
        nonempty=[x for x in clouds if x is not None and len(x)]
        all_points=np.concatenate(nonempty) if nonempty else np.zeros((1,3))
        lo,hi=all_points[:,dims].min(0)-.08,all_points[:,dims].max(0)+.08
        for col,(cloud,label,color) in enumerate(zip(clouds,('Real','Model-sampled N','GT N (oracle)'),('#777777','#147bb8','#ec8725')),1):
            ax=axes[row,col]
            if cloud is None:ax.text(.5,.5,'GT N exceeds cap',ha='center',transform=ax.transAxes)
            elif len(cloud):ax.scatter(cloud[:,dims[0]],cloud[:,dims[1]],s=10,c=color,alpha=.7,linewidths=0)
            else:ax.text(.5,.5,'No detections',ha='center',transform=ax.transAxes)
            ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.2)
            ax.set_xlabel('World X (m)');ax.set_ylabel('World '+('Y' if row==0 else 'Z')+' (m)')
            if row==0:ax.set_title(label+(f' | N={len(cloud)}' if cloud is not None else ''))
    fig.suptitle(identity+' | first repeat, not selected by quality\nOriginal world coordinates; shared axes; no centering or alignment',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.92));fig.savefig(path,dpi=140);plt.close(fig)


def aggregate(rows):
    if not rows:return None
    by_sequence={}
    for r in rows:by_sequence.setdefault(r['sequence'],[]).append(r)
    keys=(*SPATIAL_METRIC_KEYS,'selection_f1_10cm')
    condition=summarize_metric_rows(rows,metric_keys=keys)
    sequence={k:summarize_metric_rows(v,metric_keys=keys) for k,v in by_sequence.items()}
    macro={}
    for key in condition:
        values=[s[key]['mean'] for s in sequence.values() if s[key]['mean'] is not None]
        macro[key]=float(np.mean(values)) if values else None
    return dict(condition_macro=condition,sequence_macro=macro)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True);p.add_argument('--device',default='auto')
    p.add_argument('--max-examples',type=int,default=64,help='Sequence-stratified validation conditions; 0=all')
    p.add_argument('--count-draws',type=int,default=1000)
    p.add_argument('--generation-repeats',type=int,default=4)
    p.add_argument('--sample-steps',type=int,default=50)
    p.add_argument('--plot-examples',type=int,default=12)
    p.add_argument('--seed',type=int,default=20261103);p.add_argument('--cohort-seed',type=int,default=20261103)
    p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--count-only',action='store_true',help='Only draw counts; no diffusion sampling')
    args=p.parse_args(argv)
    if (min(args.count_draws,args.generation_repeats,args.sample_steps,args.cpu_threads)<1
            or args.max_examples<0 or args.plot_examples<0
            or (not args.count_only and args.generation_repeats>args.count_draws)):
        raise ValueError('Invalid counts, repeats, steps, threads, or example limits')
    torch.set_num_threads(args.cpu_threads)
    out=Path(args.output)
    if (out/'conditions.jsonl').exists() or (out/'summary.json').exists():
        raise FileExistsError('Use a new output directory for each diagnostic run')
    device=resolve_device(args.device)
    model,cp,norm=load_model_checkpoint(args.checkpoint,device)
    if getattr(model.config,'architecture',None) != 'radar_geometry_v2':
        raise ValueError('These count-head diagnostics currently require a V2 checkpoint')
    data=RadarFrameDataset(args.cache,'val')
    # Share the visualizer's provenance/geometry checks rather than accepting a
    # same-shaped but differently normalized or differently skinned condition.
    from tools.visualize_generation import _validate_checkpoint_cache
    scale,radar,direction,_=_validate_checkpoint_cache(model,cp,norm,data.index)
    if args.sample_steps>model.config.diffusion_steps and not args.count_only:
        raise ValueError('Sampling steps exceed model schedule')
    indices=stratified_indices(data,args.max_examples,args.cohort_seed)
    if not indices:raise ValueError('No validation conditions selected')
    out.mkdir(parents=True,exist_ok=True);(out/'plots').mkdir(exist_ok=True);(out/'clouds').mkdir(exist_ok=True)
    chosen=set(np.linspace(0,len(indices)-1,min(args.plot_examples,len(indices)),dtype=int).tolist())
    conditions=[];free_rows=[];paired_free=[];oracle_rows=[];deltas=[];probabilities=[]
    with torch.no_grad(),(out/'conditions.jsonl').open('w',encoding='utf-8') as stream:
        for number,index in enumerate(tqdm(indices,desc='Count / GT-N diagnostics',unit='condition')):
            item=data[index];raw=collate_frames([item])
            batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in raw.items()}
            identity=f"{item['sequence']}:{item['frame_index']}";truth=int(item['counts'])
            prob=model.count_logits(batch['features'],**model_geometry_kwargs(batch)).softmax(-1)[0].cpu().numpy()
            stats,draws=count_stats(prob,truth,args.count_draws,condition_seed(args.seed,identity,'counts'))
            stats.update(condition_id=identity,sequence=item['sequence'],frame_index=item['frame_index'],
                         dataset_index=index,oracle_supported=truth<=model.config.max_points)
            probabilities.append(prob)
            reference=relative_to_world(item['points'].numpy(),item['center'].numpy(),scale)
            arrays=dict(real=reference,center=item['center'].numpy(),count_draws=draws)
            paired=[];first_free=first_oracle=None
            if not args.count_only:
                for repeat in range(args.generation_repeats):
                    seed=condition_seed(args.seed,identity,f'coordinates_{repeat}')
                    free=generate_world(model,batch,int(draws[repeat]),seed,args.sample_steps,norm)
                    oracle=(generate_world(model,batch,truth,seed,args.sample_steps,norm) if stats['oracle_supported'] else None)
                    base=dict(condition_id=identity,sequence=item['sequence'],sample_id=repeat,
                              coordinate_seed=seed,reference_point_count=truth)
                    f={**evaluate_cloud_pair(free,reference,radar,direction),**base,
                       'generated_point_count':len(free)};free_rows.append(f)
                    f['selection_f1_10cm']=f['f1_10cm'] if f['f1_10cm'] is not None else f['empty_match']
                    o=None;arrays[f'free_{repeat}']=free
                    if oracle is not None:
                        paired_free.append(f)
                        o={**evaluate_cloud_pair(oracle,reference,radar,direction),**base,
                           'generated_point_count':len(oracle)};oracle_rows.append(o)
                        o['selection_f1_10cm']=o['f1_10cm'] if o['f1_10cm'] is not None else o['empty_match']
                        deltas.append({**base,**{k:(o[k]-f[k] if o[k] is not None and f[k] is not None else None)
                                      for k in ('chamfer_m','f1_10cm','centroid_l2_m','voxel_iou_10cm','selection_f1_10cm')}})
                        arrays[f'oracle_{repeat}']=oracle
                    paired.append(dict(repeat=repeat,coordinate_seed=seed,free=f,oracle=o))
                    if repeat==0:first_free,first_oracle=free,oracle
                np.savez_compressed(out/'clouds'/f'{number+1:04d}.npz',**arrays)
                if number in chosen:plot_case(out/'plots'/f'{number+1:04d}.png',identity,stats,draws,reference,first_free,first_oracle)
            record=dict(number=number+1,count=stats,sampled_counts=draws.tolist(),generation=paired)
            stream.write(json.dumps(record,allow_nan=False)+'\n');stream.flush();conditions.append(stats)
    scalar_keys=['true_count','mean','std','absolute_mean_bias','expected_absolute_error','variance_component',
                 'squared_bias_component','sampled_mae','gt_in_model_90pct_interval']
    summary=dict(arguments=vars(args),checkpoint_step=cp['step'],architecture=model.config.architecture,
        weights='EMA' if cp.get('ema_state_dict') is not None else 'online',split='val',conditions=len(conditions),
        sequences=len({r['sequence'] for r in conditions}),oracle_unsupported_conditions=sum(not r['oracle_supported'] for r in conditions),
        count_condition_macro={k:float(np.mean([r[k] for r in conditions])) for k in scalar_keys},
        free_generation=aggregate(free_rows),oracle_generation=aggregate(oracle_rows),
        free_generation_supported_pairs=aggregate(paired_free),
        delta_fixed_minus_free=aggregate(deltas),
        limitations=['One measured cloud per condition cannot identify true conditional count variance or calibration.',
          'Count draws are from the predicted categorical distribution; moments and intervals also computed exactly.',
          'GT-count generation uses ground truth for diagnosis only and is not autonomous generation performance.',
          'Free N is independently sampled from count head, then passed explicitly to sampler; no GT N used by free branch.',
          'Coordinate seed is shared between branches; different N yields different tensor sizes, so pointwise noise correspondence is not guaranteed.',
          'Delta uses only supported paired conditions and defined metric pairs; see skipped counts. Negative distance delta or positive F1 delta indicates improvement.',
          'Means average repeats within condition, then conditions; sequence macro is also reported. No cloud alignment.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    with (out/'counts.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(conditions[0]));writer.writeheader();writer.writerows(conditions)
    np.savez_compressed(out/'count_probabilities.npz',probabilities=np.stack(probabilities),
                        condition_ids=np.asarray([r['condition_id'] for r in conditions]))
    print(json.dumps(dict(summary=str(out/'summary.json'),conditions=len(conditions),
                         count=summary['count_condition_macro'],oracle_unsupported=summary['oracle_unsupported_conditions']),indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
