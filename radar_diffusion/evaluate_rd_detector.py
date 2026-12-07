"""Online and offline evaluation for the Stage 1 SMPL-to-RD binary detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .data_v5 import RadarClipDataset
from .evaluate_v5 import cohort_indices, summarize, to_device
from .fmcw import VELOCITY_STEP
from .prepare import _json_write, _outside_source
from .rd_detector import RadarRDDetector, RadarRDDetectorConfig
from .rd_axis_metrics import RDAxisCoverage
from .rd_init import (
    PairedRDClips,
    RD_DOPPLER_BINS,
    RD_RANGE_BINS,
    RD_ZERO_DOPPLER,
    collate_rd_clips,
)
from .rd_speed_metrics import SpeedDetectionMetrics, average_precision_from_hist as _average_precision_from_hist
from .train import cache_manifest, load_checkpoint_file, resolve_device


PROTOCOL = 'radar_smpl_rd_detector_v1'
SWEEP_THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
AP_BINS = 4096


def rd_clip_dataset(
    cache_root: Path,
    rd_root: Path,
    split: str,
    config: RadarRDDetectorConfig,
    *,
    seed: int = 1234,
    stride: int = 1,
    preload: bool = True,
    memory_sequences: int = 16,
    allow_partial: bool = False,
) -> PairedRDClips:
    clips = RadarClipDataset(
        cache_root,
        split=split,
        frames=config.clip_frames,
        stride=stride,
        seed=seed,
        preload=preload,
        memory_sequences=memory_sequences,
        include_velocity=False,
        context_frames=config.context_frames,
    )
    return PairedRDClips(
        clips,
        rd_root,
        preload=preload,
        memory_sequences=memory_sequences,
        allow_partial=allow_partial,
    )


def _dilate_1bin(mask: torch.Tensor) -> torch.Tensor:
    """Chebyshev 1-bin neighborhood dilation on [N, H, W] boolean/float masks."""
    return F.max_pool2d(mask.float().unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1) > 0.5


def _prf(tp: float, fp: float, fn: float) -> dict[str, float | None]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0 if (tp + fp + fn) > 0 else None
    return dict(precision=precision, recall=recall, f1=f1)


def _tolerant_prf(pred_hits_near_gt: float, pred_total: float, gt_hits_near_pred: float, gt_total: float) -> dict[str, float | None]:
    precision = pred_hits_near_gt / pred_total if pred_total > 0 else None
    recall = gt_hits_near_pred / gt_total if gt_total > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2.0 * precision * recall / (precision + recall)
    else:
        f1 = 0.0 if (pred_total + gt_total) > 0 else None
    return dict(precision=precision, recall=recall, f1=f1)


@torch.inference_mode()
def evaluate_rd_detector(
    model: RadarRDDetector,
    dataset: PairedRDClips,
    indices: list[int],
    device: torch.device,
    batch_size: int = 8,
    *,
    fixed_threshold: float | None = None,
    speed_bin_edges: tuple[float, ...] | None = None,
    rd_axis_analysis: bool = False,
) -> dict:
    if rd_axis_analysis and fixed_threshold is None:
        raise ValueError('RD axis analysis requires an explicit fixed threshold')
    model.eval()
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, collate_fn=collate_rd_clips)

    thresholds = tuple(sorted(set((*SWEEP_THRESHOLDS, *(
        (float(fixed_threshold),) if fixed_threshold is not None else ()
    )))))

    loss_sums: dict[str, float] = {}
    total_frames = 0
    brier_sum = 0.0

    pos_hist = np.zeros(AP_BINS, dtype=np.int64)
    neg_hist = np.zeros(AP_BINS, dtype=np.int64)

    sweep_stats = {
        t: dict(tp=0.0, fp=0.0, fn=0.0, pred_near_gt=0.0, pred_total=0.0, gt_near_pred=0.0)
        for t in thresholds
    }
    topk_stats = dict(tp=0.0, fp=0.0, fn=0.0, pred_near_gt=0.0, pred_total=0.0, gt_near_pred=0.0)
    init_stats = dict(tp=0.0, fp=0.0, fn=0.0, pred_near_gt=0.0, pred_total=0.0, gt_near_pred=0.0)
    gt_cells_global = 0.0

    v_axis = (torch.arange(RD_DOPPLER_BINS, dtype=torch.float32) - RD_ZERO_DOPPLER) * VELOCITY_STEP
    neg_bins = v_axis < -0.2
    stat_bins = v_axis.abs() <= 0.2
    pos_bins = v_axis > 0.2

    rows: list[dict] = []
    speed = (SpeedDetectionMetrics(speed_bin_edges, min_pos_norm=model.config.min_pos_norm,
                                    focal_gamma=model.config.focal_gamma)
             if speed_bin_edges is not None else None)
    axes = RDAxisCoverage(speed_bin_edges) if rd_axis_analysis and speed_bin_edges is not None else (
        RDAxisCoverage() if rd_axis_analysis else None)

    for raw_batch in loader:
        batch = to_device(raw_batch, device)
        pred = model.predict_rd(batch, threshold=None)
        losses = pred['losses']
        bsz, frames = pred['probs'].shape[:2]
        n_frames = bsz * frames
        total_frames += n_frames
        for key, value in losses.items():
            loss_sums[key] = loss_sums.get(key, 0.0) + float(value.detach().item()) * n_frames

        probs = pred['probs'].detach().cpu().reshape(n_frames, RD_RANGE_BINS, RD_DOPPLER_BINS)
        topk_mask = pred['binary_mask'].detach().cpu().reshape(n_frames, RD_RANGE_BINS, RD_DOPPLER_BINS)
        gt_mask = raw_batch['rd_gt'].bool().reshape(n_frames, RD_RANGE_BINS, RD_DOPPLER_BINS)
        init_dir = (raw_batch['rd_init'][:, :, 0] > 0.5).reshape(n_frames, RD_RANGE_BINS, RD_DOPPLER_BINS)

        gt_f = gt_mask.float()
        brier_sum += float((probs - gt_f).square().mean().item()) * n_frames
        gt_dil = _dilate_1bin(gt_mask)
        gt_cells_global += float(gt_mask.sum().item())
        if axes is not None:
            axes.update((probs >= fixed_threshold).numpy(), gt_mask.numpy())
        if speed is not None:
            logits, target = pred['logits'].float(), batch['rd_gt'].float()
            bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
            if model.config.focal_gamma > 0:
                p = pred['probs']
                p_t = p * target + (1. - p) * (1. - target)
                bce_map *= (1. - p_t).clamp_min(0.) ** model.config.focal_gamma
            speed.update_probabilities(probs.numpy(), None, gt_mask.numpy(),
                                       bce_map=bce_map.cpu().reshape_as(probs).numpy())

        # O(1)-memory probability histogram for AP.
        bin_ids = torch.clamp((probs * AP_BINS).long(), 0, AP_BINS - 1).numpy()
        gt_np = gt_mask.numpy()
        pos_hist += np.bincount(bin_ids[gt_np], minlength=AP_BINS)
        neg_hist += np.bincount(bin_ids[~gt_np], minlength=AP_BINS)

        for t in thresholds:
            m = probs >= t
            m_dil = _dilate_1bin(m)
            st = sweep_stats[t]
            st['tp'] += float((m & gt_mask).sum().item())
            st['fp'] += float((m & ~gt_mask).sum().item())
            st['fn'] += float((~m & gt_mask).sum().item())
            st['pred_near_gt'] += float((m & gt_dil).sum().item())
            st['pred_total'] += float(m.sum().item())
            st['gt_near_pred'] += float((gt_mask & m_dil).sum().item())
            if speed is not None:
                speed.update_mask(t, m.numpy(), gt_mask.numpy(), gt_dil.numpy(), m_dil.numpy())

        for key, m, st in (('topk', topk_mask, topk_stats), ('init', init_dir, init_stats)):
            m_dil = _dilate_1bin(m)
            st['tp'] += float((m & gt_mask).sum().item())
            st['fp'] += float((m & ~gt_mask).sum().item())
            st['fn'] += float((~m & gt_mask).sum().item())
            st['pred_near_gt'] += float((m & gt_dil).sum().item())
            st['pred_total'] += float(m.sum().item())
            st['gt_near_pred'] += float((gt_mask & m_dil).sum().item())
            if speed is not None:
                speed.update_mask(key, m.numpy(), gt_mask.numpy(), gt_dil.numpy(), m_dil.numpy())

        # Per-frame distribution & count diagnostics for overall + sequence_macro reporting.
        for b, seq in enumerate(raw_batch['sequence']):
            for f in range(frames):
                idx = b * frames + f
                p_map = probs[idx]
                g_map = gt_f[idx]
                tk_map = topk_mask[idx]
                g_dil_f = gt_dil[idx]
                tk_dil_f = _dilate_1bin(tk_map.unsqueeze(0)).squeeze(0)

                p_sum = float(p_map.sum().item())
                g_sum = float(g_map.sum().item())
                tk_sum = float(tk_map.sum().item())

                exact_tp = float((tk_map & gt_mask[idx]).sum().item())
                exact_f1 = (2.0 * exact_tp / (tk_sum + g_sum)) if (tk_sum + g_sum) > 0 else 1.0
                if tk_sum > 0 and g_sum > 0:
                    t_prec = float((tk_map & g_dil_f).sum().item()) / tk_sum
                    t_rec = float((gt_mask[idx] & tk_dil_f).sum().item()) / g_sum
                    tol1_f1 = (2.0 * t_prec * t_rec / (t_prec + t_rec)) if (t_prec + t_rec) > 0 else 0.0
                elif tk_sum == 0 and g_sum == 0:
                    tol1_f1 = 1.0
                else:
                    tol1_f1 = 0.0

                range_tv = None
                doppler_tv = None
                sign_tv = None
                if g_sum > 0:
                    if p_sum > 1e-8:
                        p_norm = p_map / p_sum
                        g_norm = g_map / g_sum
                        range_tv = 0.5 * float((p_norm.sum(1) - g_norm.sum(1)).abs().sum().item())
                        p_dop = p_norm.sum(0)
                        g_dop = g_norm.sum(0)
                        doppler_tv = 0.5 * float((p_dop - g_dop).abs().sum().item())
                        p_sign = torch.stack((p_dop[neg_bins].sum(), p_dop[stat_bins].sum(), p_dop[pos_bins].sum()))
                        g_sign = torch.stack((g_dop[neg_bins].sum(), g_dop[stat_bins].sum(), g_dop[pos_bins].sum()))
                        sign_tv = 0.5 * float((p_sign - g_sign).abs().sum().item())
                    else:
                        range_tv = 1.0
                        doppler_tv = 1.0
                        sign_tv = 1.0

                rows.append(dict(
                    sequence=seq,
                    gt_cells=g_sum,
                    pred_expected_cells=p_sum,
                    expected_count_mae=abs(p_sum - g_sum),
                    expected_count_bias=(p_sum - g_sum),
                    empty_frame_match=float((p_sum < 0.5) == (g_sum < 0.5)),
                    frame_exact_f1_topk=exact_f1,
                    frame_tol1_f1_topk=tol1_f1,
                    range_mass_tv=range_tv,
                    doppler_mass_tv=doppler_tv,
                    doppler_sign_tv=sign_tv,
                ))

    if total_frames == 0:
        raise ValueError('No frames evaluated')

    averaged_losses = {k: v / total_frames for k, v in loss_sums.items()}
    averaged_losses['brier'] = brier_sum / total_frames

    threshold_table = {}
    for t in thresholds:
        st = sweep_stats[t]
        threshold_table[f'{t:.2f}'] = dict(
            threshold=t,
            exact=_prf(st['tp'], st['fp'], st['fn']),
            tol1=_tolerant_prf(st['pred_near_gt'], st['pred_total'], st['gt_near_pred'], gt_cells_global),
            mean_predicted_cells=st['pred_total'] / total_frames,
        )

    if fixed_threshold is not None:
        chosen_t = float(fixed_threshold)
    else:
        chosen_t = max(
            SWEEP_THRESHOLDS,
            key=lambda t: threshold_table[f'{t:.2f}']['exact']['f1'] or -1.0,
        )

    chosen_entry = threshold_table[f'{chosen_t:.2f}']
    t05_entry = threshold_table['0.50']
    topk_detection = dict(
        exact=_prf(topk_stats['tp'], topk_stats['fp'], topk_stats['fn']),
        tol1=_tolerant_prf(topk_stats['pred_near_gt'], topk_stats['pred_total'], topk_stats['gt_near_pred'], gt_cells_global),
        mean_predicted_cells=topk_stats['pred_total'] / total_frames,
    )
    init_baseline = dict(
        exact=_prf(init_stats['tp'], init_stats['fp'], init_stats['fn']),
        tol1=_tolerant_prf(init_stats['pred_near_gt'], init_stats['pred_total'], init_stats['gt_near_pred'], gt_cells_global),
        mean_candidate_cells=init_stats['pred_total'] / total_frames,
    )

    metric_keys = tuple(k for k in rows[0] if k != 'sequence')
    frame_summary = summarize(rows, metric_keys=metric_keys)

    report = dict(
        protocol=PROTOCOL,
        evaluated_clips=len(indices),
        evaluated_frames=total_frames,
        losses=averaged_losses,
        ap=_average_precision_from_hist(pos_hist, neg_hist),
        selected_threshold=chosen_t,
        threshold_source=('fixed' if fixed_threshold is not None else 'val_sweep_exact_f1'),
        at_selected_threshold=chosen_entry,
        at_threshold_050=t05_entry,
        adaptive_expected_topk=topk_detection,
        rd_init_direct_baseline=init_baseline,
        threshold_sweep=threshold_table,
        frame_metrics=frame_summary,
    )
    if speed is not None:
        report['speed_buckets'] = speed.report(chosen_t, thresholds)
    if axes is not None:
        report['rd_axis_analysis'] = axes.report(chosen_t)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--rd-cache', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--max-clips', type=int, default=128,
                        help='Cohort clip count; pass 0 to evaluate all non-overlapping clips')
    parser.add_argument('--cohort-seed', type=int, default=20261116)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--threshold', type=float, default=None,
                        help='Fixed threshold (default: use checkpoint best_threshold on test, or sweep on val)')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--preload-data', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--allow-partial-rd', action='store_true')
    parser.add_argument('--speed-bin-edges', type=float, nargs='+', default=None,
                        help='Opt-in absolute radial-speed diagnostics, e.g. 0.2 1 2 (m/s)')
    parser.add_argument('--rd-axis-analysis', action='store_true',
                        help='Compare GT-conditioned range and Doppler coverage; requires --threshold')
    args = parser.parse_args(argv)

    if args.max_clips < 0 or args.batch_size < 1:
        parser.error('max-clips must be >= 0 and batch-size >= 1')
    if args.threshold is not None and not (0.0 < args.threshold < 1.0):
        parser.error('threshold must lie in (0, 1)')
    if args.rd_axis_analysis and args.threshold is None:
        parser.error('--rd-axis-analysis requires --threshold for a fixed prediction set')
    if args.speed_bin_edges is not None:
        from .rd_speed_metrics import speed_buckets
        try:
            speed_buckets(args.speed_bin_edges)
        except ValueError as error:
            parser.error(str(error))

    _outside_source(args.cache.resolve(), args.output.resolve())
    _outside_source(args.rd_cache.resolve(), args.output.resolve())

    saved = load_checkpoint_file(args.checkpoint)
    if saved.get('protocol') != PROTOCOL:
        raise ValueError(f'Expected {PROTOCOL} checkpoint, got {saved.get("protocol")!r}')
    config = RadarRDDetectorConfig.from_checkpoint(saved['identity']['model'])

    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    if cache_manifest(args.cache, index)['fingerprint'] != saved['identity']['cache_fingerprint']:
        raise ValueError('Training cache fingerprint does not match the RD detector checkpoint')

    device = resolve_device(args.device)
    model = RadarRDDetector(config).to(device).eval()
    model.load_state_dict(saved['model_state_dict'])

    dataset = rd_clip_dataset(
        args.cache,
        args.rd_cache,
        args.split,
        config,
        seed=saved['identity']['data']['seed'],
        stride=config.clip_frames,
        preload=args.preload_data,
        allow_partial=args.allow_partial_rd,
    )
    if args.max_clips == 0 or args.max_clips >= len(dataset):
        indices = list(range(len(dataset)))
    else:
        indices = cohort_indices(dataset, args.max_clips, args.cohort_seed)

    fixed_threshold = args.threshold
    if fixed_threshold is None and args.split == 'test':
        fixed_threshold = saved.get('selected_threshold')

    report = evaluate_rd_detector(
        model, dataset, indices, device, args.batch_size, fixed_threshold=fixed_threshold,
        speed_bin_edges=tuple(args.speed_bin_edges) if args.speed_bin_edges is not None else None,
        rd_axis_analysis=args.rd_axis_analysis,
    )
    report.update(
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_step=saved.get('step'),
        split=args.split,
        cohort_seed=args.cohort_seed,
    )
    _json_write(args.output.resolve(), report)
    print(json.dumps({
        'split': args.split,
        'evaluated_frames': report['evaluated_frames'],
        'ap': report['ap'],
        'selected_threshold': report['selected_threshold'],
        'exact_f1_selected': report['at_selected_threshold']['exact']['f1'],
        'tol1_f1_selected': report['at_selected_threshold']['tol1']['f1'],
        'exact_f1_topk': report['adaptive_expected_topk']['exact']['f1'],
        'tol1_f1_topk': report['adaptive_expected_topk']['tol1']['f1'],
        'init_direct_exact_f1': report['rd_init_direct_baseline']['exact']['f1'],
        'expected_count_mae': report['frame_metrics']['overall']['expected_count_mae']['mean'],
    }, indent=2), flush=True)
    if 'speed_buckets' in report:
        print(json.dumps({name: dict(gt_cell_fraction=bucket['gt_cell_fraction'],
                                     mean_gt_cells=bucket['mean_gt_cells'],
                                     gt_probability=bucket['gt_probability'],
                                     precision=bucket['at_selected_threshold']['precision'],
                                     recall=bucket['at_selected_threshold']['recall'],
                                     bce_fraction=bucket['bce_norm']['fraction_of_global'])
                          for name, bucket in report['speed_buckets']['buckets'].items()
                          if bucket['kind'] in ('partition', 'cumulative')}, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
