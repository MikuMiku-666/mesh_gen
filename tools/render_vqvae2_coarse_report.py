"""Render saved coarse-slot diagnostics; does not read a checkpoint or use a GPU."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.analyze_vqvae2_coarse import BODY_SEGMENTS


def render(path):
    report = json.loads(path.read_text(encoding='utf-8-sig'))
    rows, transitions, slots = report['frames_detail'], report['transitions_detail'], report['slots']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout='constrained')
    distances = np.concatenate([r['coarse_gt_distance_m'] for r in rows]) * 100
    axes[0, 0].hist(distances, bins=np.arange(0, 61, 2), color='#de8a27')
    axes[0, 0].axvline(10, color='black', ls='--', lw=1)
    axes[0, 0].axvline(20, color='black', ls=':', lw=1)
    axes[0, 0].set(xlabel='Coarse center to nearest GT return (cm)', ylabel='Center count',
        title=f'{np.mean(distances <= 10):.1%} within 10 cm; {np.mean(distances <= 20):.1%} within 20 cm')
    axes[0, 0].text(.98, .9, f'Above 60 cm: {np.mean(distances > 60):.2%}',
                    transform=axes[0, 0].transAxes, ha='right')
    for field, label, color in [('gt_distance_m', 'Center to GT', '#de8a27'),
            ('patch_centroid_offset_m', 'Center to child-patch centroid', '#3c77b5')]:
        axes[0, 1].plot([s['slot'] for s in slots], [s[field]['mean'] * 100 for s in slots],
                        label=label, marker='.', color=color)
    axes[0, 1].set(xlabel='Slot ID', ylabel='Mean distance (cm)', title='Correction varies substantially by slot')
    axes[0, 1].legend(fontsize=9)
    for field, label, color in [('identity_step_mean_m', 'Same slot', '#de8a27'),
            ('assignment_step_mean_m', 'Hungarian match', '#3c77b5')]:
        axes[1, 0].hist([t[field] * 100 for t in transitions], bins=25, alpha=.55, label=label, color=color)
    axes[1, 0].set(xlabel='Mean center displacement per adjacent-frame pair (cm)', ylabel='Frame pairs',
                   title='Geometric matching; does not establish scatterer identity')
    axes[1, 0].legend()
    example = report['examples'][0]
    for field, label, color, marker in [('gt', 'GT', '#777777', '.'), ('final', 'Final', '#3c77b5', '.'),
            ('centers', 'Coarse centers', '#de8a27', 'x')]:
        cloud = np.asarray(example[field])
        axes[1, 1].scatter(cloud[:, 0], cloud[:, 2], s=18, c=color, marker=marker, alpha=.65, label=label)
    axes[1, 1].set(xlabel='Th-relative X (m)', ylabel='Th-relative Z (m)',
                   title=f'Largest-offset example: frame {example["frame"]}')
    axes[1, 1].set_aspect('equal', adjustable='box')
    axes[1, 1].legend(fontsize=9)
    fig.suptitle(f'All-free VQ-VAE-2, step {report["step"]:,} | {report["clips"]} clips, '
                 f'{report["frames"]} frames, {report["sequences"]} sequences', fontsize=13)
    fig.savefig(path.parent / 'coarse_summary.png', dpi=160)
    plt.close(fig)

    lookup = {(r['sequence'], r['frame']): r for r in rows}
    events = []
    for t in transitions:
        previous = lookup[(t['sequence'], t['frame'] - 1)]
        current = lookup[(t['sequence'], t['frame'])]
        for slot, valid in enumerate(t['slot_arm_cross']):
            if valid and {previous['parts'][slot], current['parts'][slot]} == {'l_hand', 'r_hand'}:
                events.append((t['same_slot_step_m'][slot], t, slot))
    if not events:
        return
    _, transition, slot = max(events, key=lambda x: x[0])
    frame, sequence = transition['frame'], transition['sequence']
    selected = [lookup[(sequence, f)] for f in range(frame - 2, frame + 1) if (sequence, f) in lookup]
    horizontal = int(np.argmax(np.abs(np.asarray(selected[0]['joints'])[20] - np.asarray(selected[0]['joints'])[21])))
    vertical = 2 if horizontal != 2 else 1
    labels = 'XYZ'
    fig, axes = plt.subplots(1, len(selected), figsize=(13, 5), sharex=True, sharey=True, layout='constrained', squeeze=False)
    for axis, row in zip(axes[0], selected):
        centers, joints = np.asarray(row['centers']), np.asarray(row['joints'])
        for start, end in BODY_SEGMENTS:
            axis.plot(joints[[start, end], horizontal], joints[[start, end], vertical], c='#b9b9b9', lw=1)
        axis.scatter(centers[:, horizontal], centers[:, vertical], s=12, c='#b0b0b0', alpha=.65)
        for ids, label, color in [([20, 22], 'Left wrist / hand', '#3c77b5'), ([21, 23], 'Right wrist / hand', '#b54747')]:
            axis.scatter(joints[ids, horizontal], joints[ids, vertical], s=40, c=color, label=label)
        axis.scatter(centers[slot, horizontal], centers[slot, vertical], s=140, marker='*', c='#de8a27',
                     edgecolor='black', lw=.4, label=f'Coarse slot {slot}')
        axis.set(title=f'Frame {row["frame"]}: {row["parts"][slot]}', xlabel=f'Th-relative {labels[horizontal]} (m)')
        axis.set_aspect('equal', adjustable='box')
    axes[0, 0].set_ylabel(f'Th-relative {labels[vertical]} (m)')
    axes[0, -1].legend(fontsize=8, loc='lower right')
    fig.suptitle(f'Slot {slot}: anatomical hand-switch example\n{sequence}; nearest-body proxy, not scatterer identity', fontsize=12)
    fig.savefig(path.parent / 'hand_switch.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    render(parser.parse_args().report)
