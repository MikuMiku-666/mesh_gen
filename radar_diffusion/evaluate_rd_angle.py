"""Evaluate Stage 2 with oracle RD cells or with the frozen detector's own queries."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .evaluate_rd_detector import PROTOCOL as RD_PROTOCOL
from .evaluate_v5 import cohort_indices, to_device
from .metrics import evaluate_cloud_pair, summarize_metric_rows
from .offbody_speed import add_offbody_arguments, optional_offbody_report
from .physics_condition import digest
from .prepare import _json_write, _outside_source
from .rd_angle_data import RD_NEIGHBOR_OFFSETS, RDAngleClips, collate_angles, pack_query_cells
from .rd_angle_model import RadarRDAngleModel, RDAngleConfig
from .rd_angle_parts import BodyPartCoverage, arm_consistency_flags, part_membership, world_joints
from .rd_detector import RadarRDDetector, RadarRDDetectorConfig
from .rd_init import RD_DOPPLER_BINS, RD_RANGE_BINS, RD_TOTAL_CELLS
from .train import cache_manifest, load_checkpoint_file, resolve_device
from .xyzv_metrics import velocity_metrics


PROTOCOL = 'radar_rd_angle_v2'
DETECTOR_KEYS = ('rd_init', 'features', 'context_features', 'surface_features', 'joint_features',
                 'physics_region_features', 'physics_global_features', 'radar_origin')
METRIC_KEYS = ('f1_5cm', 'f1_10cm', 'chamfer_m', 'chamfer_top5pct_m', 'chamfer_top10pct_m',
               'chamfer_top20pct_m', 'empty_match', 'count_abs_error', 'count_bias', 'fast_gt_xyz_coverage_5cm',
               'velocity_w1_mps', 'abs_velocity_w1_mps', 'sign_mass_tv',
               *(f'{key}_{size}cm' for key in ('voxel_mass_tv', 'neighbor_fraction_w1') for size in (5, 10, 20)))


def load_detector(path, device):
    saved = load_checkpoint_file(path)
    if saved.get('protocol') != RD_PROTOCOL:
        raise ValueError('Expected a trained Stage 1 RD detector')
    config = RadarRDDetectorConfig.from_checkpoint(saved['identity']['model'])
    model = RadarRDDetector(config).to(device).eval().requires_grad_(False)
    model.load_state_dict(saved['model_state_dict'])
    return model, config, saved['identity']


@torch.no_grad()
def detect(model, batch, threshold):
    conditions = {key: batch[key] for key in DETECTOR_KEYS if key in batch}
    return model.predict_rd(conditions, threshold=threshold, return_features=True)


def _errors(errors, denominator):
    values = np.concatenate(errors) if errors else np.empty(0)
    return dict(points=len(values), denominator=denominator,
                median_m=float(np.median(values)) if len(values) else None,
                p95_m=float(np.percentile(values, 95)) if len(values) else None,
                within_10cm=float((values <= .1).sum() / denominator) if denominator else None)


def _pair_neighbors(pred, truth):
    """Match exact cells first, then unused immediate neighbors by displacement."""
    _, a, b = np.intersect1d(pred, truth, assume_unique=True, return_indices=True)
    used = set(b.tolist())
    unmatched = set(range(len(pred))) - set(a.tolist())
    by_cell = {int(cell): i for i, cell in enumerate(truth)}
    nearby = []
    for dr, dv in RD_NEIGHBOR_OFFSETS:
        for i in sorted(unmatched):
            row, col = divmod(int(pred[i]), RD_DOPPLER_BINS)
            row, col = row + dr, col + dv
            if not (0 <= row < RD_RANGE_BINS and 0 <= col < RD_DOPPLER_BINS):
                continue
            j = by_cell.get(row * RD_DOPPLER_BINS + col)
            if j is not None and j not in used:
                nearby.append((i, j))
                unmatched.remove(i)
                used.add(j)
    return a, b, nearby


@torch.inference_mode()
def evaluate(model, detector, loader, device, threshold, seed, *, samples=1, end_to_end=False,
             sample_angles=False, angle_temperature=1.0, report_body_parts=False,
             offbody_report=None):
    if not math.isfinite(angle_temperature) or angle_temperature <= 0:
        raise ValueError('angle_temperature must be finite and positive')
    if offbody_report is not None and not end_to_end:
        raise ValueError('Fast off-body diagnostics require end-to-end evaluation')
    model.eval()
    detector_was_training = detector.training
    detector.eval()
    try:
        generator = torch.Generator(device=device).manual_seed(seed)
        decode = dict(generator=generator)
        if model.config.mode == 'logits':
            decode['sample_angles'] = sample_angles
            decode['angle_temperature'] = angle_temperature
        oracle_errors, angular_errors, azimuth_errors, elevation_errors = [], [], [], []
        fast_errors, exact_errors, shifted_errors = [], [], []
        pred_rows, gt_count, pred_count, fast_count = [], 0, 0, 0
        body_parts = BodyPartCoverage() if end_to_end and report_body_parts else None
        gated_frames = gated_total = 0
        for raw in tqdm(loader, desc='Angle validation', unit='batch', leave=False, disable=None):
            batch = to_device(raw, device)
            features = detect(detector, batch, threshold)
            pred_ids = pack_query_cells(features['binary_mask']) if end_to_end else None
            gt_mask = raw['gt_ids'] < RD_TOTAL_CELLS
            gt_count += int(gt_mask.sum()) * samples
            fast_count += int((gt_mask & (raw['gt_xyzv'][..., 3].abs() >= 1.)).sum()) * samples
            origins = raw['radar_origin'][:, None, None, :]
            gt_direction = torch.nn.functional.normalize(raw['gt_xyzv'][..., :3] - origins, dim=-1)
            gt_xy_deg = gt_direction[..., :2].clamp(-1., 1.).asin().rad2deg()
            if offbody_report is not None:
                offbody_frames = {
                    (b, f): offbody_report.prepare_frame(
                        raw['sequence'][b], int(raw['frame_index'][b, f]), raw['radar_origin'][b].numpy())
                    for b, f in np.ndindex(gt_mask.shape[:2])
                }
            if body_parts is not None:
                joints = world_joints(batch, model.config.xyz_scale)
                ref_parts = part_membership(batch['gt_xyzv'][..., :3], joints).argmax(-1).cpu()
                arm_flags = arm_consistency_flags(
                    batch['gt_xyzv'][..., :3], batch['gt_ids'] < RD_TOTAL_CELLS, joints)[0].cpu()
            for _ in range(samples):
                decoded = model(batch, features, batch['gt_ids'], **decode)
                distances = (decoded['xyz'].cpu() - raw['gt_xyzv'][..., :3]).norm(dim=-1)
                oracle_errors.append(distances[gt_mask].numpy())
                pred_dir = decoded['direction'].cpu()
                chord = (pred_dir - gt_direction).norm(dim=-1)
                angular_errors.append(torch.rad2deg(2. * torch.asin((.5 * chord).clamp_max(1.)))[gt_mask].numpy())
                axis_err = (pred_dir[..., :2].clamp(-1., 1.).asin().rad2deg() - gt_xy_deg).abs()
                azimuth_errors.append(axis_err[..., 0][gt_mask].numpy())
                elevation_errors.append(axis_err[..., 1][gt_mask].numpy())
                fast_errors.append(distances[gt_mask & (raw['gt_xyzv'][..., 3].abs() >= 1.)].numpy())
                if not end_to_end:
                    continue
                output = model(batch, features, pred_ids, **decode)
                if body_parts is not None:
                    pred_parts = part_membership(output['xyz'], joints).argmax(-1).cpu()
                xyz, velocity, mask, cells = (t.cpu() for t in (output['xyz'], output['velocity'], output['mask'], pred_ids))
                pred_count += int(mask.sum())
                for b, f in np.ndindex(gt_mask.shape[:2]):
                    real = raw['gt_xyzv'][b, f, gt_mask[b, f]]
                    generated = xyz[b, f, mask[b, f]]
                    vg = velocity[b, f, mask[b, f]]
                    if offbody_report is not None:
                        offbody_report.add_prediction(offbody_frames[b, f], generated.numpy(), vg.numpy())
                    a, c, nearby = _pair_neighbors(cells[b, f, mask[b, f]].numpy(), raw['gt_ids'][b, f, gt_mask[b, f]].numpy())
                    if len(a):
                        exact_errors.append((generated[a] - real[c, :3]).norm(dim=-1).numpy())
                    if nearby:
                        i, j = zip(*nearby)
                        shifted_errors.append((generated[list(i)] - real[list(j), :3]).norm(dim=-1).numpy())
                    stats = evaluate_cloud_pair(generated, real[:, :3], raw['radar_origin'][b])
                    if body_parts is not None:
                        gated_total += 1
                        if bool(arm_flags[b, f]):
                            gated_frames += 1
                        else:
                            body_parts.add(raw['sequence'][b], generated, pred_parts[b, f, mask[b, f]],
                                           real[:, :3], ref_parts[b, f, gt_mask[b, f]])
                    stats.update(velocity_metrics(vg, real[:, 3]))
                    fast = real[real[:, 3].abs() >= 1., :3]
                    coverage = None if not len(fast) else (
                        float((torch.cdist(fast, generated).amin(-1) <= .05).float().mean()) if len(generated) else 0.)
                    pred_rows.append(stats | dict(sequence=raw['sequence'][b],
                                                  condition_id=f'{raw["sequence"][b]}:{int(raw["frame_index"][b, f])}',
                                                  count_abs_error=abs(len(generated) - len(real)),
                                                  count_bias=len(generated) - len(real), fast_gt_xyz_coverage_5cm=coverage))
    finally:
        if detector_was_training:
            detector.train()
    angles = np.concatenate(angular_errors) if angular_errors else np.empty(0)
    az_angles = np.concatenate(azimuth_errors) if azimuth_errors else np.empty(0)
    el_angles = np.concatenate(elevation_errors) if elevation_errors else np.empty(0)
    report = dict(oracle=_errors(oracle_errors, gt_count), fast_oracle=_errors(fast_errors, fast_count), samples=samples)
    if model.config.mode == 'logits':
        report['angle_decoding'] = 'sample' if sample_angles else 'joint_topk'
        if sample_angles:
            report['angle_temperature'] = float(angle_temperature)
    report['oracle'].update(
        median_degrees=float(np.median(angles)) if len(angles) else None,
        azimuth_median_degrees=float(np.median(az_angles)) if len(az_angles) else None,
        azimuth_p95_degrees=float(np.percentile(az_angles, 95)) if len(az_angles) else None,
        elevation_median_degrees=float(np.median(el_angles)) if len(el_angles) else None,
        elevation_p95_degrees=float(np.percentile(el_angles, 95)) if len(el_angles) else None,
    )
    if end_to_end:
        exact_count = sum(map(len, exact_errors))
        displaced_count = sum(map(len, shifted_errors))
        report['predicted'] = dict(total_points=pred_count, gt_points=gt_count,
                                   exact=_errors(exact_errors, gt_count),
                                   displaced=_errors(shifted_errors, displaced_count),
                                   unmatched_predicted=pred_count - exact_count - displaced_count,
                                   rd_exact_precision=exact_count / pred_count if pred_count else None,
                                   rd_exact_recall=exact_count / gt_count if gt_count else None,
                                   rd_exact_f1=2 * exact_count / (pred_count + gt_count) if pred_count + gt_count else None,
                                   overall=summarize_metric_rows(pred_rows, METRIC_KEYS))
        group_rows = {}
        for row in pred_rows:
            group_rows.setdefault(row['sequence'], []).append(row)
        macro = [{key: metric['mean'] for key, metric in summarize_metric_rows(rows, METRIC_KEYS).items()}
                 for rows in group_rows.values()]
        report['predicted']['sequence_macro'] = summarize_metric_rows(macro, METRIC_KEYS)
        if body_parts is not None:
            report['predicted']['body_parts'] = body_parts.report()
            report['predicted']['arm_gate_fraction'] = gated_frames / max(1, gated_total)
    if offbody_report is not None:
        report['fast_offbody_clusters'] = offbody_report.report()
    return report


def check_sources(dataset, identity, split):
    expected = identity.get(f'{split}_rd')
    if expected is not None and dataset.identities != expected:
        raise ValueError(f'{split} RD cache files differ from the frozen detector checkpoint')
    if dataset.rd_index['preparation_signature'] != identity['rd_signature']:
        raise ValueError('RD cache configuration differs from the frozen detector checkpoint')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'rd-cache', 'detector', 'checkpoint', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--max-clips', type=int, default=128, help='0 evaluates every clip')
    parser.add_argument('--validation-fraction', type=float, help='Use the fixed sequence-balanced fraction of val')
    parser.add_argument('--samples', type=int, default=1)
    parser.add_argument('--sample-angles', action='store_true',
                        help='Sample the logits model instead of taking its joint peak')
    parser.add_argument('--angle-temperature', type=float, default=1.0,
                        help='Sampling temperature for --sample-angles on the logits model')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--threshold', type=float, default=None,
                        help='Detector probability threshold override (default: checkpoint threshold)')
    parser.add_argument('--oracle-only', action='store_true')
    parser.add_argument('--report-body-parts', action='store_true', help='Report end-to-end counts and coverage per SMPL part')
    add_offbody_arguments(parser)
    args = parser.parse_args(argv)
    if min(args.samples, args.batch_size) < 1 or args.max_clips < 0:
        parser.error('Invalid evaluation sizes')
    if args.validation_fraction is not None and (args.split != 'val' or not 0 < args.validation_fraction <= 1):
        parser.error('--validation-fraction requires val and a fraction in (0, 1]')
    if not math.isfinite(args.angle_temperature) or args.angle_temperature <= 0:
        parser.error('--angle-temperature must be finite and positive')
    if args.angle_temperature != 1.0 and not args.sample_angles:
        parser.error('--angle-temperature requires --sample-angles')
    if args.threshold is not None and (not math.isfinite(args.threshold) or not 0 < args.threshold < 1):
        parser.error('--threshold must lie in (0, 1)')
    if args.oracle_only and args.report_body_parts:
        parser.error('--report-body-parts requires end-to-end evaluation')
    if args.oracle_only and args.offbody_smpl_model is not None:
        parser.error('--offbody-smpl-model requires end-to-end evaluation')
    for root in (args.cache, args.rd_cache):
        _outside_source(root.resolve(), args.output.resolve())
    saved = load_checkpoint_file(args.checkpoint)
    if saved.get('protocol') != PROTOCOL:
        raise ValueError(f'Expected a {PROTOCOL} checkpoint')
    identity = saved['identity']
    mode = identity['model']['mode']
    if args.sample_angles and mode != 'logits':
        parser.error('--sample-angles applies to the logits model')
    if args.angle_temperature != 1.0 and mode != 'logits':
        parser.error('--angle-temperature requires --sample-angles on the logits model')
    if mode == 'logits' and args.samples > 1 and not args.sample_angles:
        parser.error('Use --sample-angles to evaluate multiple draws from the logits model')
    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    if cache_manifest(args.cache, index)['fingerprint'] != identity['cache'] or digest(args.detector) != identity['detector']:
        raise ValueError('Evaluation requires the original cache and Stage 1 checkpoint')
    device = resolve_device(args.device)
    detector, config, rd_identity = load_detector(args.detector, device)
    if 'detector_model' in saved:
        detector.load_state_dict(saved['detector_model'])
    dataset = RDAngleClips(args.cache, args.rd_cache, args.split, config, seed=identity['seed'], stride=config.clip_frames)
    check_sources(dataset, rd_identity, args.split)
    limit = args.max_clips if args.validation_fraction is None else math.ceil(len(dataset) * args.validation_fraction)
    cohort = cohort_indices(dataset, limit, identity['validation_seed'])
    loader = DataLoader(Subset(dataset, cohort), batch_size=args.batch_size, collate_fn=collate_angles)
    model = RadarRDAngleModel(RDAngleConfig(**identity['model'])).to(device).eval()
    model.load_state_dict(saved['model'])
    offbody = optional_offbody_report(args, dataset.clips.base)
    threshold = float(identity['threshold']) if args.threshold is None else float(args.threshold)
    report = evaluate(model, detector, loader, device, threshold, identity['validation_seed'],
                      samples=args.samples, end_to_end=not args.oracle_only,
                      sample_angles=args.sample_angles, angle_temperature=args.angle_temperature,
                      report_body_parts=args.report_body_parts or (not args.oracle_only and 'body_parts' in identity),
                      offbody_report=offbody)
    report.update(split=args.split, step=saved['step'], clips=len(cohort), threshold=threshold,
                  checkpoint_threshold=float(identity['threshold']),
                  detector_finetuned='detector_model' in saved)
    _json_write(args.output, report)
    print(json.dumps(report['oracle'], indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
