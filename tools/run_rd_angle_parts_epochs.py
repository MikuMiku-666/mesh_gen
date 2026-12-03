"""Train a fresh logits model with GT, mixed-query and jointly trained pred epochs."""

import argparse
import gc
import json
from math import ceil
from pathlib import Path

from radar_diffusion.rd_angle_data import RDAngleClips
from radar_diffusion.rd_detector import RadarRDDetectorConfig
from radar_diffusion.train import load_checkpoint_file
from radar_diffusion.train_rd_angle import main as train_main


def epoch_budget(train_clips, batch_size, gt_epochs, ramp_epochs, pred_epochs):
    if min(train_clips, batch_size, gt_epochs, ramp_epochs, pred_epochs) < 1:
        raise ValueError('Dataset size, batch size and stage epoch counts must be positive')
    steps_per_epoch = ceil(train_clips / batch_size)
    gt_steps = steps_per_epoch * gt_epochs
    ramp_steps = steps_per_epoch * ramp_epochs
    return dict(train_clips=train_clips, batch_size=batch_size, steps_per_epoch=steps_per_epoch,
                gt_epochs=gt_epochs, ramp_epochs=ramp_epochs, pred_epochs=pred_epochs,
                gt_steps=gt_steps, ramp_steps=ramp_steps,
                joint_start_step=gt_steps + ramp_steps,
                total_steps=steps_per_epoch * (gt_epochs + ramp_epochs + pred_epochs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path,
                        default=Path('data_cache/single_person_smpl_holdout_20261129/training'))
    parser.add_argument('--rd-cache', type=Path,
                        default=Path('data_cache/rd_first_hit_compact_holdout_20261129'))
    parser.add_argument('--detector', type=Path,
                        default=Path('runs/rd_detector_f6_c30_b16_20261129/best_loss.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--gt-epochs', type=int, default=1)
    parser.add_argument('--ramp-epochs', type=int, default=1)
    parser.add_argument('--pred-epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--min-lr', type=float, default=2e-5)
    parser.add_argument('--joint-detector-lr', type=float, default=5e-6)
    parser.add_argument('--joint-detector-scope', choices=('full', 'last-block'), default='full')
    parser.add_argument('--part-mass-weight', type=float, default=1.)
    parser.add_argument('--part-count-weight', type=float, default=.1)
    parser.add_argument('--part-loss-version', choices=('legacy', 'occupancy'), default='occupancy')
    parser.add_argument('--part-coverage-weight', type=float, default=1.)
    parser.add_argument('--eval-every', type=int, default=10000)
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--print-only', action='store_true')
    args = parser.parse_args(argv)
    if min(args.gt_epochs, args.ramp_epochs, args.pred_epochs, args.batch_size) < 1:
        parser.error('Batch size and stage epoch counts must be positive')
    if not 0 < args.joint_detector_lr <= args.lr:
        parser.error('Final pred epochs require a positive detector LR no greater than the angle LR')

    saved = load_checkpoint_file(args.detector)
    config = RadarRDDetectorConfig.from_checkpoint(saved['identity']['model'])
    del saved
    dataset = RDAngleClips(args.cache, args.rd_cache, 'train', config, seed=1234,
                           stride=1, preload=False)
    budget = epoch_budget(len(dataset), args.batch_size, args.gt_epochs, args.ramp_epochs, args.pred_epochs)
    del dataset
    gc.collect()
    command = [
        '--cache', str(args.cache), '--rd-cache', str(args.rd_cache),
        '--detector', str(args.detector), '--output', str(args.output),
        '--mode', 'logits', '--device', args.device, '--batch-size', str(args.batch_size),
        '--preload-data', '--preload-angle-targets', '--report-body-parts',
        '--width', '128', '--heads', '4', '--threshold', '.25',
        '--seed', '1234', '--validation-seed', '20261116',
        '--steps', str(budget['total_steps']), '--rd-gt-only-steps', str(budget['gt_steps']),
        '--rd-pred-start', '0', '--rd-pred-end', '1',
        '--rd-pred-ramp-steps', str(budget['ramp_steps']),
        '--joint-detector-start-step', str(budget['joint_start_step']),
        '--joint-detector-lr', str(args.joint_detector_lr),
        '--joint-detector-scope', args.joint_detector_scope, '--joint-detector-warmup-steps', '500',
        '--joint-rd-weight', '1', '--lr', str(args.lr), '--min-lr', str(args.min_lr),
        '--warmup-steps', '1000', '--part-mass-weight', str(args.part_mass_weight),
        '--part-count-weight', str(args.part_count_weight),
        '--part-loss-version', args.part_loss_version,
        '--part-coverage-weight', str(args.part_coverage_weight),
        '--milestone-validation-every', str(budget['steps_per_epoch']),
        '--milestone-validation-fraction', '.5',
        '--val-sample-angles', '--val-angle-temperature', '.5', '--val-samples', '2',
        '--eval-every', str(args.eval_every), '--save-every', str(args.save_every), '--log-every', '100',
    ]
    manifest = dict(budget=budget, arguments=command.copy())
    print(json.dumps(manifest, indent=2), flush=True)
    if args.print_only:
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output.parent / f'{args.output.name}_epoch_budget.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Epoch budget and training arguments differ from the saved manifest')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    if args.resume is not None:
        command.extend(('--resume', str(args.resume)))
    return train_main(command)


if __name__ == '__main__':
    raise SystemExit(main())
