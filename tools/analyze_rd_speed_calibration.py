"""Diagnostic B: probability calibration, mass decomposition, broadband-row regime split,
and decoding strategy comparison for Stage 1 RD detectors.

Read-only: loads an existing training cache, paired RD cache, and one or more Stage 1
detector checkpoints without modifying datasets, caches, or checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.evaluate_rd_detector import PROTOCOL as DETECTOR_PROTOCOL, rd_clip_dataset
from radar_diffusion.evaluate_v5 import cohort_indices, to_device
from radar_diffusion.prepare import _json_write, _outside_source
from radar_diffusion.rd_detector import RadarRDDetector, RadarRDDetectorConfig
from radar_diffusion.rd_init import RD_DOPPLER_BINS, RD_RANGE_BINS, collate_rd_clips
from radar_diffusion.rd_speed_calibration import (
    CALIBRATION_PROTOCOL,
    DEFAULT_BROADBAND_MIN_VBINS,
    DEFAULT_PRIMARY_THRESHOLD,
    SpeedCalibrationAccumulator,
)
from radar_diffusion.rd_speed_metrics import DEFAULT_SPEED_EDGES, speed_buckets
from radar_diffusion.train import cache_manifest, load_checkpoint_file, resolve_device


def parse_checkpoint_specs(specs: list[str]) -> list[tuple[str, Path]]:
    if not specs:
        raise ValueError('At least one --checkpoint LABEL=PATH (or PATH) is required')
    parsed: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for raw in specs:
        if '=' in raw:
            label, path_str = raw.split('=', 1)
            label = label.strip()
            path_str = path_str.strip()
            if not label or not path_str:
                raise ValueError(f'Invalid --checkpoint specification: {raw!r}; expected LABEL=PATH')
            path = Path(path_str)
        else:
            path = Path(raw.strip())
            label = path.stem
            if not label:
                raise ValueError(f'Invalid --checkpoint path: {raw!r}')
        if label in seen:
            raise ValueError(f'Duplicate checkpoint label: {label!r}')
        seen.add(label)
        parsed.append((label, path))
    return parsed


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def evaluate_checkpoint_calibration(
    model: RadarRDDetector,
    loader: DataLoader,
    device: torch.device,
    *,
    edges: tuple[float, ...],
    primary_threshold: float,
    broadband_min_vbins: int,
    seed: int,
    label: str = '',
    log_every: int = 0,
) -> dict:
    model.eval()
    acc = SpeedCalibrationAccumulator(
        edges=edges,
        primary_threshold=primary_threshold,
        broadband_min_vbins=broadband_min_vbins,
        seed=seed,
    )
    t0 = time.perf_counter()
    total_batches = len(loader)
    for step, raw_batch in enumerate(loader, start=1):
        batch = to_device(raw_batch, device)
        pred = model.predict_rd(batch, threshold=None)
        probs = pred['probs'].detach().cpu().reshape(-1, RD_RANGE_BINS, RD_DOPPLER_BINS).numpy()
        gt_mask = raw_batch['rd_gt'].bool().reshape(-1, RD_RANGE_BINS, RD_DOPPLER_BINS).numpy()
        acc.update(probs, gt_mask)
        if log_every > 0 and (step % log_every == 0 or step == total_batches):
            elapsed = time.perf_counter() - t0
            print(
                f'[{label}] batch {step}/{total_batches} ({acc.frames} frames, {elapsed:.1f}s)',
                flush=True,
            )
    report = acc.report()
    report['elapsed_seconds'] = round(time.perf_counter() - t0, 3)
    return report


def _fmt(val: float | None, digits: int = 4) -> str:
    return 'None' if val is None else f'{val:.{digits}f}'


def _print_summary(report: dict) -> None:
    fast_key = f'abs_{max(report["edges_mps"]):g}_plus'
    print('\n=== Diagnostic B Summary ===', flush=True)
    for label, entry in report['checkpoints'].items():
        b_all = entry['buckets']['global']
        b_fast = entry['buckets'][fast_key]
        print(
            f'\n[{label}] step={entry["step"]} finetuned_from={entry["finetuned_from_rd_angle_step"]} '
            f'sel_t={entry["selected_threshold"]} ({entry["elapsed_seconds"]}s)',
            flush=True,
        )
        print(
            f'  global:   gt={_fmt(b_all["mean_gt_cells"], 2)} exp={_fmt(b_all["mean_expected_cells"], 2)} '
            f'(exp/gt={_fmt(b_all["expected_over_gt"], 3)}) '
            f'pred@0.25={_fmt(b_all["mean_pred_at_025"], 2)} ({_fmt(b_all["pred_at_025_over_gt"], 3)}x)',
            flush=True,
        )
        print(
            f'  {fast_key}: gt={_fmt(b_fast["mean_gt_cells"], 2)} exp={_fmt(b_fast["mean_expected_cells"], 2)} '
            f'(exp/gt={_fmt(b_fast["expected_over_gt"], 3)}) '
            f'pred@0.25={_fmt(b_fast["mean_pred_at_025"], 2)} ({_fmt(b_fast["pred_at_025_over_gt"], 3)}x) '
            f'p_gt_med={_fmt(b_fast["gt_probability"]["p50"], 4)}',
            flush=True,
        )
        for plabel in report['prob_bin_labels']:
            pb = b_fast['probability_bins'][plabel]
            bg_frac = pb['mass_by_region']['on_background']['fraction_of_pbin_mass']
            print(
                f'    {plabel:11s}: cells={_fmt(pb["cells_per_frame"], 1):>7s} '
                f'mass={_fmt(pb["expected_mass_per_frame"], 3)} '
                f'({100 * (pb["fraction_of_bucket_expected"] or 0):5.1f}% exp) '
                f'gt={_fmt(pb["gt_per_frame"], 3)} '
                f'pred_p={_fmt(pb["mean_pred_prob"], 4)} '
                f'emp_p={_fmt(pb["empirical_positive_rate"], 4)} '
                f'bg_mass={100 * (bg_frac or 0):4.1f}%',
                flush=True,
            )
        for rname, reg in entry['fast_row_regimes'].items():
            print(
                f'    regime {rname:18s}: gt_share={100 * (reg["fraction_of_fast_gt"] or 0):5.1f}% '
                f'p50={_fmt(reg["gt_probability"]["p50"], 4)} '
                f'rec@prim={_fmt(reg["recall_at_primary"]["exact"], 4)} '
                f'tol1={_fmt(reg["recall_at_primary"]["tol1"], 4)} '
                f'row_exp/gt={_fmt(reg["row_expected_over_gt"], 3)} '
                f'row_exp005/gt={_fmt(reg["row_expected_above005_over_gt"], 3)} '
                f'row_pprim/gt={_fmt(reg["row_pred_primary_over_gt"], 3)} '
                f'row_b005/gt={_fmt(reg["row_bern005_over_gt"], 3)}',
                flush=True,
            )
        for dec in (
            'thresh_0.25',
            'thresh_0.15',
            'thresh_0.10',
            'adaptive_topk',
            'hybrid_slow025_fast_thresh010',
            'bernoulli_floor_0.05',
            'hybrid_slow025_fast_bern005',
        ):
            d = entry['decoders'][dec]
            dg = d['buckets']['global']
            df = d['buckets'][fast_key]
            print(
                f'    dec {dec:29s}: '
                f'glob[n={_fmt(dg["mean_predicted_cells"], 1)} f1={_fmt(dg["exact"]["f1"], 3)} '
                f't1f1={_fmt(dg["tol1"]["f1"], 3)} dTV={_fmt(d["discrete_doppler_mass_tv"], 3)}] '
                f'fast[n={_fmt(df["mean_predicted_cells"], 2)} P={_fmt(df["exact"]["precision"], 3)} '
                f'R={_fmt(df["exact"]["recall"], 3)} F1={_fmt(df["exact"]["f1"], 3)} '
                f't1R={_fmt(df["tol1"]["recall"], 3)}]',
                flush=True,
            )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--rd-cache', type=Path, required=True)
    parser.add_argument(
        '--checkpoint',
        action='append',
        required=True,
        help='Repeatable LABEL=PATH (or PATH) of Stage 1 RD detector checkpoint',
    )
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument(
        '--max-clips',
        type=int,
        default=0,
        help='Cohort clip count; pass 0 to evaluate all non-overlapping clips (default: 0)',
    )
    parser.add_argument('--cohort-seed', type=int, default=20261116)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--threshold', type=float, default=DEFAULT_PRIMARY_THRESHOLD)
    parser.add_argument('--speed-bin-edges', type=float, nargs='+', default=list(DEFAULT_SPEED_EDGES))
    parser.add_argument('--broadband-min-vbins', type=int, default=DEFAULT_BROADBAND_MIN_VBINS)
    parser.add_argument('--seed', type=int, default=20261208)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--preload-data', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--allow-partial-rd', action='store_true')
    parser.add_argument('--log-every', type=int, default=50)
    args = parser.parse_args(argv)

    if args.max_clips < 0 or args.batch_size < 1:
        parser.error('max-clips must be >= 0 and batch-size >= 1')
    if not (0.0 < args.threshold < 1.0):
        parser.error('threshold must lie in (0, 1)')
    if args.broadband_min_vbins < 1:
        parser.error('broadband-min-vbins must be >= 1')
    try:
        speed_buckets(args.speed_bin_edges)
        specs = parse_checkpoint_specs(args.checkpoint)
    except ValueError as error:
        parser.error(str(error))

    _outside_source(args.cache.resolve(), args.output.resolve())
    _outside_source(args.rd_cache.resolve(), args.output.resolve())

    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    expected_fp = cache_manifest(args.cache, index)['fingerprint']

    loaded_meta: list[tuple[str, Path, dict, RadarRDDetectorConfig]] = []
    data_signature: tuple[int, int, int] | None = None
    for label, path in specs:
        saved = load_checkpoint_file(path)
        if saved.get('protocol') != DETECTOR_PROTOCOL:
            raise ValueError(f'{label}: expected {DETECTOR_PROTOCOL} checkpoint, got {saved.get("protocol")!r}')
        ckpt_fp = saved['identity']['cache_fingerprint']
        if ckpt_fp != expected_fp:
            raise ValueError(f'{label}: training cache fingerprint does not match checkpoint ({path})')
        cfg = RadarRDDetectorConfig.from_checkpoint(saved['identity']['model'])
        sig = (int(cfg.clip_frames), int(cfg.context_frames), int(saved['identity']['data']['seed']))
        if data_signature is None:
            data_signature = sig
        elif sig != data_signature:
            raise ValueError(
                f'{label}: clip/context/seed {sig} differs from first checkpoint {data_signature}; '
                'evaluate checkpoints with different clip geometry in separate runs'
            )
        loaded_meta.append((label, path, saved, cfg))

    first_cfg = loaded_meta[0][3]
    first_seed = int(loaded_meta[0][2]['identity']['data']['seed'])
    t_load = time.perf_counter()
    dataset = rd_clip_dataset(
        args.cache,
        args.rd_cache,
        args.split,
        first_cfg,
        seed=first_seed,
        stride=first_cfg.clip_frames,
        preload=args.preload_data,
        allow_partial=args.allow_partial_rd,
    )
    if args.max_clips == 0 or args.max_clips >= len(dataset):
        indices = list(range(len(dataset)))
    else:
        indices = cohort_indices(dataset, args.max_clips, args.cohort_seed)
    subset = Subset(dataset, indices)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_rd_clips)
    print(
        f'Loaded {args.split} split: {len(indices)} clips ({len(indices) * first_cfg.clip_frames} frames) '
        f'in {time.perf_counter() - t_load:.1f}s',
        flush=True,
    )

    device = resolve_device(args.device)
    print(f'Evaluating {len(loaded_meta)} checkpoints on device={device}', flush=True)

    checkpoints_out = {}
    edges = tuple(float(x) for x in args.speed_bin_edges)
    for label, path, saved, cfg in loaded_meta:
        model = RadarRDDetector(cfg).to(device).eval()
        model.load_state_dict(saved['model_state_dict'])
        res = evaluate_checkpoint_calibration(
            model,
            loader,
            device,
            edges=edges,
            primary_threshold=args.threshold,
            broadband_min_vbins=args.broadband_min_vbins,
            seed=args.seed,
            label=label,
            log_every=args.log_every,
        )
        res.update(
            checkpoint=str(path.resolve()),
            checkpoint_sha256=_sha256_file(path),
            step=saved.get('step'),
            finetuned_from_rd_angle_step=saved.get('finetuned_from_rd_angle_step'),
            selected_threshold=saved.get('selected_threshold'),
        )
        checkpoints_out[label] = res
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    first_res = next(iter(checkpoints_out.values()))
    report = dict(
        protocol=CALIBRATION_PROTOCOL,
        cache=str(args.cache.resolve()),
        rd_cache=str(args.rd_cache.resolve()),
        cache_fingerprint=expected_fp,
        split=args.split,
        evaluated_clips=len(indices),
        evaluated_frames=first_res['evaluated_frames'],
        non_empty_gt_frames=first_res['non_empty_gt_frames'],
        clip_frames=first_cfg.clip_frames,
        context_frames=first_cfg.context_frames,
        cohort_seed=args.cohort_seed,
        edges_mps=list(edges),
        fast_mps=max(edges),
        primary_threshold=args.threshold,
        broadband_min_vbins=args.broadband_min_vbins,
        sampling_seed=args.seed,
        prob_bin_edges=first_res['prob_bin_edges'],
        prob_bin_labels=first_res['prob_bin_labels'],
        mass_regions=first_res['mass_regions'],
        row_regimes=first_res['row_regimes'],
        decoders_evaluated=first_res['decoders_evaluated'],
        caveats=first_res['caveats'],
        device=str(device),
        checkpoints=checkpoints_out,
    )
    _json_write(args.output.resolve(), report)
    _print_summary(report)
    print(f'\nWrote {args.output.resolve()}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
