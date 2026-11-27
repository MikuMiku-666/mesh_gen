"""Read-only probe for VQVAE2 Doppler heads: point-wise accuracy, baselines, NLL decomposition.

One forward pass over the validation cohort produces, per checkpoint:
- point-wise accuracy under the same soft bidirectional XYZ matching as the training NLL
  (exact-bin hit, sign accuracy, soft |dv|), against marginal/uniform/zero baselines;
- the NLL decomposition floor (soft-matched target entropy) + KL(target||pred), sign ceiling;
- distribution/predictive diagnostics and per-budget breakdowns.

No server state is modified; pass --json to also write the report to a local file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from radar_diffusion.data_v5 import collate_clips
from radar_diffusion.evaluate_v5 import to_device
from radar_diffusion.evaluate_vqvae2 import codec_dataset
from radar_diffusion.fmcw import SLOW
from radar_diffusion.train import load_checkpoint_file
from radar_diffusion.vqvae2 import RadarVQVAEConfig, RadarVQVAE2

# Same radial sign categories as radar_diffusion.xyzv_metrics.sign_mass_tv.
SIGN_THRESHOLD_MPS = .2


def sign_class(velocity):
    return np.where(velocity < -SIGN_THRESHOLD_MPS, 0, np.where(velocity <= SIGN_THRESHOLD_MPS, 1, 2))


def nan_mean(values):
    values = [v for v in values if not np.isnan(v)]
    return float(np.mean(values)) if values else None


def probe_checkpoint(run_dir, cache, name, device, batch_size, preload):
    start = time.time()
    try:
        checkpoint = load_checkpoint_file(run_dir / name)
    except Exception as error:  # checkpoint may be mid-write
        return {name: dict(load_failed=repr(error))}
    config = RadarVQVAEConfig.from_checkpoint(checkpoint['identity']['model'])
    data = checkpoint['identity']['data']
    step_mps, scale = config.doppler_step_mps, config.xyz_scale
    grid = (np.arange(SLOW) - SLOW // 2) * step_mps
    eye3 = torch.from_numpy(np.eye(3)[sign_class(grid)].astype(float))
    if not config.doppler_weight:
        return {name: dict(load_failed='checkpoint has no doppler head (doppler_weight=0)')}
    model = RadarVQVAE2(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    dataset = codec_dataset(cache, 'val', config, seed=data['seed'], voxel_m=data['voxel_m'],
                            stride=config.clip_frames, preload=preload,
                            memory_sequences=data['memory_sequences'])
    indices = json.loads((run_dir / 'config.json').read_text())['validation_indices']
    generator = torch.Generator().manual_seed(0)
    rows = []
    with torch.inference_mode():
        for lo in range(0, len(indices), batch_size):
            batch = collate_clips([dataset[i] for i in indices[lo:lo + batch_size]])
            result = model(to_device(batch, device))
            points, mask = result['points'].cpu(), result['mask'].cpu()
            logits = result['doppler_logits'].float().cpu()
            for clip, sequence in enumerate(batch['sequence']):
                center = batch['center'][clip]
                for frame in range(config.clip_frames):
                    gt_mask = batch['mask'][clip, frame]
                    if not gt_mask.any() or not mask[clip, frame].any():
                        continue
                    predicted = points[clip, frame][mask[clip, frame]].double() * scale + center[frame]
                    reference = batch['points'][clip, frame][gt_mask].double() * scale + center[frame]
                    probs = logits[clip, frame][mask[clip, frame]].softmax(-1).double()
                    argmax = probs.argmax(-1)
                    sampled = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
                    v_argmax = (argmax - SLOW // 2).numpy() * step_mps
                    v_sampled = (sampled - SLOW // 2).numpy() * step_mps
                    v_gt = batch['velocity'][clip, frame][gt_mask].cpu().double().numpy()
                    gt_bins = np.rint(v_gt / step_mps).astype(int) + SLOW // 2
                    onehot = torch.from_numpy(np.eye(SLOW)[gt_bins].astype(float))
                    scores = -.5 * (torch.cdist(predicted, reference) / .03).square()
                    wp, wr = scores.softmax(1), scores.softmax(0)
                    target = wp @ onehot  # per-predicted-point soft-matched GT bin distribution
                    target3 = target @ eye3
                    logp = probs.clamp_min(1e-12).log()
                    nll_matrix = -logp @ onehot.T  # [n_p, n_g]
                    nearest = scores.argmax(1).numpy()
                    eye = torch.arange(len(predicted))
                    mean_v = (probs @ torch.from_numpy(grid)).numpy()
                    moving = target3.argmax(1) != 1
                    rows.append(dict(
                        seq=sequence, budget=int(batch['budget'][clip]), n_p=len(predicted), n_g=len(reference),
                        h_arg=float(target[eye, argmax].mean()), h_smp=float(target[eye, sampled].mean()),
                        s_arg=float(target3[eye, torch.from_numpy(sign_class(v_argmax))].mean()),
                        s_smp=float(target3[eye, torch.from_numpy(sign_class(v_sampled))].mean()),
                        e_arg=float((wp * torch.from_numpy(np.abs(v_argmax[:, None] - v_gt[None, :]))).sum(1).mean()),
                        nll_pred=float((wp * nll_matrix).sum(1).mean()),
                        nll_ref=float((wr * nll_matrix).sum(0).mean()),
                        hi=target.mean(0).numpy(), hi3=target3.mean(0).numpy(), hr=onehot.numpy().mean(0),
                        ent=float(-(probs * logp).sum(1).mean()), pmax=float(probs.max(1).values.mean()),
                        std=float(np.sqrt(np.maximum((probs @ torch.from_numpy(grid ** 2)).numpy() - mean_v ** 2, 0)).mean()),
                        abs_arg=float(np.abs(v_argmax).mean()), abs_g=float(np.abs(v_gt).mean()),
                        floor=float(-(target * torch.where(target > 0, target.clamp_min(1e-12).log(),
                                                           torch.zeros_like(target))).sum(1).mean()),
                        kl=float((target * (target.clamp_min(1e-12).log() - logp)).sum(1).mean()),
                        ceil=float(target3.max(1).values.mean()),
                        wppl=float((-(wp.clamp_min(1e-12) * wp.clamp_min(1e-12).log()).sum(1)).exp().mean()),
                        m_floor=float((-(target[moving] * torch.where(target[moving] > 0,
                                            target[moving].clamp_min(1e-12).log(),
                                            torch.zeros_like(target[moving]))).sum(1)).mean())
                        if bool(moving.any()) else float('nan'),
                        m_kl=float((target[moving] * (target[moving].clamp_min(1e-12).log()
                                                      - logp[moving])).sum(1).mean()) if bool(moving.any()) else float('nan'),
                        m_ceil=float(target3[moving].max(1).values.mean()) if bool(moving.any()) else float('nan'),
                        m_nll=float((wp[moving] * nll_matrix[moving]).sum(1).mean()) if bool(moving.any()) else float('nan'),
                        m_share=float(moving.float().mean()),
                        nn_d=float(np.linalg.norm(predicted.numpy() - reference.numpy()[nearest], axis=1).mean()),
                        nn_h=float((argmax.numpy() == gt_bins[nearest]).mean()),
                        nn_s=float((sign_class(v_argmax) == sign_class(v_gt[nearest])).mean()),
                        nn_e=float(np.abs(v_argmax - v_gt[nearest]).mean())))
    peak = torch.cuda.max_memory_allocated(0) / 2 ** 30 if device.startswith('cuda') else None
    del model, dataset, result, batch
    torch.cuda.empty_cache()
    q = np.mean([r['hr'] for r in rows], 0)
    q3 = np.array([q[sign_class(grid) == k].sum() for k in range(3)])
    mode = int(q.argmax())
    HI = np.array([r['hi'] for r in rows])
    HI3 = np.array([r['hi3'] for r in rows])
    distances = np.abs(grid[:, None] - grid[None, :])
    sequences = sorted({r['seq'] for r in rows})
    mean = lambda key: float(np.mean([r[key] for r in rows]))
    nan_mean_all = lambda key: nan_mean([r[key] for r in rows])
    macro = lambda key, fn: float(fn([fn([r[key] for r in rows if r['seq'] == s]) for s in sequences]))
    budgets = sorted({r['budget'] for r in rows})
    report = dict(
        step=checkpoint.get('step'), frames=len(rows), predicted_points=sum(r['n_p'] for r in rows),
        gt_points=sum(r['n_g'] for r in rows), seconds=round(time.time() - start, 1),
        gpu_peak_gib=round(peak, 2) if peak is not None else None,
        exact_bin=dict(argmax=mean('h_arg'), argmax_seq_macro=macro('h_arg', np.mean), sampled=mean('h_smp'),
                       marginal_mode_baseline=float(HI[:, mode].mean()),
                       marginal_random_baseline=float((HI @ q).mean()), uniform=1 / SLOW),
        sign=dict(argmax=mean('s_arg'), argmax_seq_macro=macro('s_arg', np.mean), sampled=mean('s_smp'),
                  marginal_mode_baseline=float(HI3[:, sign_class(grid[mode])].mean()),
                  marginal_random_baseline=float((HI3 @ q3).mean()), marginal_shares=q3.tolist(), uniform=1 / 3),
        abs_error_mps=dict(argmax_soft=mean('e_arg'), zero=float((HI @ np.abs(grid)).mean()),
                           marginal_mode=float((HI @ distances[mode]).mean()),
                           marginal_random=float(np.mean(HI @ (distances @ q)))),
        nll=dict(pred_to_ref=mean('nll_pred'), ref_to_pred=mean('nll_ref'),
                 mean=(mean('nll_pred') + mean('nll_ref')) / 2,
                 marginal_only=float((HI @ -np.log(q.clip(1e-12))).mean()), uniform=float(np.log(SLOW)),
                 frame_hist_oracle=float(np.mean([-np.sum(r['hr'] * np.log(r['hr'].clip(1e-12))) for r in rows]))),
        decomposition=dict(floor_soft_target_entropy=mean('floor'), kl_reducible=mean('kl'),
                           kl_share=mean('kl') / mean('nll_pred'),
                           kl_seq_macro=macro('kl', np.mean), floor_seq_macro=macro('floor', np.mean),
                           sign_ceiling=mean('ceil'), sign_ceiling_seq_macro=macro('ceil', np.mean),
                           headroom_sign=mean('ceil') - mean('s_arg'),
                           mean_match_perplexity=mean('wppl')),
        moving_points=dict(share=nan_mean_all('m_share'), nll=nan_mean_all('m_nll'),
                           floor=nan_mean_all('m_floor'), kl=nan_mean_all('m_kl'),
                           ceiling=nan_mean_all('m_ceil')),
        predictive=dict(mean_entropy=mean('ent'), mean_pmax=mean('pmax'), mean_std_mps=mean('std'),
                        argmax_mean_abs_v=mean('abs_arg'), gt_mean_abs_v=mean('abs_g')),
        nearest_gt=dict(distance_m=mean('nn_d'), exact=mean('nn_h'), sign=mean('nn_s'), abs_error=mean('nn_e')),
        marginal_mode_mps=float(grid[mode]),
        by_budget={str(b): dict(frames=sum(r['budget'] == b for r in rows),
                                exact=float(np.mean([r['h_arg'] for r in rows if r['budget'] == b])),
                                sign=float(np.mean([r['s_arg'] for r in rows if r['budget'] == b])))
                   for b in budgets})
    return {name: report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path, help='run directory (reads config.json for the cohort)')
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--checkpoints', nargs='+', default=['last.pt'])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--no-preload', action='store_true')
    parser.add_argument('--json', type=Path, help='also write the report to this path')
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    report = {}
    for name in args.checkpoints:
        report.update(probe_checkpoint(args.run, args.cache, name, args.device, args.batch_size,
                                       preload=not args.no_preload))
    print(json.dumps(report, indent=1))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
