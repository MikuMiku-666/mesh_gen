"""Evaluate a saved XYZV Flow on validation or held-out test clips."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .data_v5 import collate_clips
from .evaluate_v5 import cohort_indices
from .evaluate_vqvae2 import PROTOCOL as CODEC_PROTOCOL, codec_dataset
from .latent_flow import LatentFlow, PairedClips, _file_hash
from .offbody_speed import add_offbody_arguments, optional_offbody_report
from .prepare import _json_write, _outside_source
from .rd_init import PairedRDClips
from .train import cache_manifest, load_checkpoint_file, resolve_device
from .train_latent_flow import PROTOCOL, validate
from .vqvae2 import RadarVQVAE2, RadarVQVAEConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'codec', 'checkpoint', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--rf-root', type=Path)
    source.add_argument('--rd-cache', type=Path)
    parser.add_argument('--detector', type=Path)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--fraction', type=float, help='Defaults to 0.5 for val and 1.0 for test')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--compare-rd-velocity', action='store_true',
                        help='Compare AE Doppler and two RD assignments on the same generated XYZ')
    parser.add_argument('--rd-assignment', action='append', default=[], metavar='LABEL:KEY=VALUE,...',
                        help='Repeatable post-hoc RD assignment override, e.g. loose:reject_ambiguous=false')
    parser.add_argument('--rd-angle-checkpoint', type=Path,
                        help='Rank RD Doppler candidates with a trained logits direction model')
    parser.add_argument('--rd-angle-detector', type=Path,
                        help='Original detector paired with the direction checkpoint (defaults to --detector)')
    parser.add_argument('--compare-sampling-grid', action='store_true',
                        help='Compare original XYZ with radar-grid projection on the same samples')
    parser.add_argument('--occupancy-bank', type=Path,
                        help='Add a grid occupancy comparison using motifs fitted on the current training split')
    add_offbody_arguments(parser)
    args = parser.parse_args(argv)
    if args.fraction is None:
        args.fraction = 1. if args.split == 'test' else .5
    if not 0 < args.fraction <= 1 or args.batch_size < 1:
        parser.error('Expected an evaluation fraction in (0, 1] and a positive batch size')
    if (args.detector is None) != (args.rd_cache is None):
        parser.error('--detector and --rd-cache must be provided together')
    if args.compare_rd_velocity and args.rd_cache is None:
        parser.error('--compare-rd-velocity requires --rd-cache and --detector')
    if args.rd_assignment and not args.compare_rd_velocity:
        parser.error('--rd-assignment requires --compare-rd-velocity')
    if args.rd_angle_checkpoint and not args.compare_rd_velocity:
        parser.error('--rd-angle-checkpoint requires --compare-rd-velocity')
    if args.rd_angle_detector and not args.rd_angle_checkpoint:
        parser.error('--rd-angle-detector requires --rd-angle-checkpoint')
    if args.occupancy_bank is not None and not args.compare_sampling_grid:
        parser.error('--occupancy-bank requires --compare-sampling-grid')
    for path in (args.cache, args.codec, args.rf_root, args.rd_cache, args.detector,
                 args.checkpoint, args.occupancy_bank, args.rd_angle_checkpoint, args.rd_angle_detector):
        if path is not None:
            _outside_source(path, args.output)
    if args.output.exists():
        raise ValueError(f'Evaluation output already exists: {args.output}')

    saved = load_checkpoint_file(args.checkpoint)
    if saved.get('protocol') != PROTOCOL:
        raise ValueError('Expected a Stage 2 XYZV Flow checkpoint')
    identity = saved['identity']
    uses_rd = identity['flow'].get('source_encoder') == 'rd_2d'
    if args.compare_rd_velocity and not uses_rd:
        parser.error('--compare-rd-velocity requires an RD-pred Flow checkpoint')
    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    fingerprint = cache_manifest(args.cache, index)['fingerprint']
    if identity['cache'] != fingerprint or identity['codec'] != _file_hash(args.codec):
        raise ValueError('Evaluation requires the checkpoint training cache and Stage A codec')
    stage_a = load_checkpoint_file(args.codec)
    if stage_a.get('protocol') != CODEC_PROTOCOL:
        raise ValueError('Expected a Stage A XYZV codec')
    config = RadarVQVAEConfig.from_checkpoint(stage_a['identity']['model'])
    device = resolve_device(args.device)
    codec = RadarVQVAE2(config).to(device).eval().requires_grad_(False)
    codec.load_state_dict(stage_a['model_state_dict'])
    if saved['decoder'] is not None:
        codec.decoder.load_state_dict(saved['decoder'])
    flow = LatentFlow(config, **({'source_encoder': 'frozen_ae'} | identity['flow'])).to(device)
    flow.load_state_dict(saved['flow'])
    clips = codec_dataset(args.cache, args.split, config, seed=identity['seed'], voxel_m=.1,
                          stride=config.clip_frames, preload=True, memory_sequences=8)
    detector = None
    options = {}
    offbody = optional_offbody_report(args, clips.base)
    if offbody is not None:
        options['offbody_report'] = offbody
    comparison = None
    grid_comparison = None
    collate = collate_clips
    if args.compare_sampling_grid:
        from .flow_sampling_grid import FlowSamplingGrid
        from .grid_occupancy import OccupancyBank

        bank = None
        if args.occupancy_bank is not None:
            bank = OccupancyBank.load(args.occupancy_bank)
            fitted = {row['sequence'] for row in bank.metadata.get('accepted_frames', [])}
            splits = index['splits']
            held_out = set(splits.get('val', ())) | set(splits.get('test', ()))
            if not fitted or fitted - set(splits['train']) or fitted & held_out:
                raise ValueError('Occupancy motifs must come from the checkpoint cache training sequences')
        grid_comparison = FlowSamplingGrid(seed=identity['validation_seed'], bank=bank)
        options['sampling_grid_comparison'] = grid_comparison
    if uses_rd:
        from .evaluate_rd_angle import check_sources, load_detector

        if args.rd_cache is None or identity['detector'] != _file_hash(args.detector):
            raise ValueError('Evaluation requires the original Stage 1 detector and RD cache')
        detector, _, rd_identity = load_detector(args.detector, device)
        data = PairedRDClips(clips, args.rd_cache, preload=True,
                             include_anchors=args.rd_angle_checkpoint is not None,
                             include_velocity_reference=args.compare_rd_velocity)
        check_sources(data, rd_identity, args.split)
        if args.split == 'val' and data.identities != identity['val_rd']:
            raise ValueError('Validation RD cache differs from checkpoint provenance')
        options['detector'] = detector
        if args.compare_rd_velocity:
            from .rd_flow_velocity import RDFlowVelocityComparison, assignment_configs

            scorer = None
            if args.rd_angle_checkpoint:
                from .evaluate_rd_angle import PROTOCOL as ANGLE_PROTOCOL
                from .rd_angle_model import RDAngleConfig, RadarRDAngleModel
                from .rd_flow_angle import RDFlowAngleScorer, collate_flow_angles

                angle = load_checkpoint_file(args.rd_angle_checkpoint)
                if angle.get('protocol') != ANGLE_PROTOCOL:
                    raise ValueError('Expected a trained RD angle checkpoint')
                angle_id = angle['identity']
                model_config = RDAngleConfig(**angle_id['model'])
                angle_detector_path = args.rd_angle_detector or args.detector
                if (angle_id['cache'] != fingerprint or angle_id['detector'] != _file_hash(angle_detector_path)
                        or model_config.mode != 'logits'):
                    raise ValueError('Angle inference requires matching training-cache and detector provenance')
                if args.split == 'val' and angle_id['val_rd'] != data.identities:
                    raise ValueError('Validation RD cache differs from the angle checkpoint provenance')
                if angle_detector_path != args.detector or 'detector_model' in angle:
                    angle_detector, _, angle_rd_identity = load_detector(angle_detector_path, device)
                    check_sources(data, angle_rd_identity, args.split)
                    if 'detector_model' in angle:
                        angle_detector.load_state_dict(angle['detector_model'])
                else:
                    angle_detector = detector
                angle_model = RadarRDAngleModel(model_config).to(device).eval()
                angle_model.load_state_dict(angle['model'])
                scorer = RDFlowAngleScorer(angle_model, angle_detector, angle_id['threshold'])
                collate = collate_flow_angles
            comparison = RDFlowVelocityComparison(assignment_configs(args.rd_assignment), angle_scorer=scorer)
            options['rd_velocity_comparison'] = comparison
    else:
        if args.rf_root is None:
            raise ValueError('Evaluation requires the original simulated point clouds')
        data = PairedClips(clips, args.rf_root)
        if args.split == 'val' and data.identities != identity['val_rf']:
            raise ValueError('Validation simulated clouds differ from checkpoint provenance')
    count = math.ceil(args.fraction * len(data))
    indices = cohort_indices(data, 0 if args.fraction == 1 else count, identity['validation_seed'])
    loader = DataLoader(Subset(data, indices), batch_size=args.batch_size, collate_fn=collate)
    print(f"{saved['stage']} {saved['phase_step']} | {args.split} {len(indices)}/{len(data)} clips", flush=True)
    report = validate(codec, flow, tqdm(loader, desc=f'Flow {args.split}', unit='batch'), device,
                      identity['val_steps'], identity['validation_seed'],
                      index.get('radar_position_m', [0, 0, 2.1]), sequences=index['sequences'], **options)
    report.update(protocol=PROTOCOL, split=args.split, stage=saved['stage'], step=saved['step'],
                  phase_step=saved['phase_step'], checkpoint=str(args.checkpoint),
                  evaluated_clips=len(indices), available_clips=len(data), fraction=args.fraction,
                  sampling_steps=identity['val_steps'], seed=identity['validation_seed'],
                  velocity_reference='canonical')
    if comparison is not None:
        report['rd_velocity_comparison'] = comparison.report()
        if args.rd_angle_checkpoint:
            report['rd_velocity_comparison']['angle_checkpoint'] = str(args.rd_angle_checkpoint)
            report['rd_velocity_comparison']['angle_step'] = angle['step']
    if grid_comparison is not None:
        report['sampling_grid_comparison'] = grid_comparison.report()
        if args.occupancy_bank is not None:
            report['sampling_grid_comparison']['occupancy_bank_sha256'] = _file_hash(args.occupancy_bank)
    if offbody is not None:
        report['fast_offbody_clusters'] = offbody.report()
    _json_write(args.output, report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
