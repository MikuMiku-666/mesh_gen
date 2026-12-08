"""Render a kp17 processed sequence with high-speed radar returns in red over the 17-joint skeleton."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.render_rd_high_speed import (BACKGROUND, BONE_COLOR, FAST_COLOR, SLOW_COLOR, TEXT_COLOR,
                                        Panel, _ANGLES, _draw_bones, _draw_circles)


KP17_EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
              (4, 11), (11, 12), (12, 13), (4, 14), (14, 15), (15, 16))


def _arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence-dir', type=Path, required=True,
                        help='Processed kp17 sequence directory holding points.npy/gt.npy/timestamps.npy')
    parser.add_argument('--output', type=Path, required=True, help='Output WebM path')
    parser.add_argument('--threshold', type=float, default=2.0,
                        help='Absolute radial speed in m/s above which points are drawn in red')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--frames', type=int, default=0, help='Number of frames to render; 0 renders all')
    parser.add_argument('--fps', type=float, default=0.0, help='Override the timestamp-derived frame rate')
    parser.add_argument('--panel-size', type=int, default=560)
    parser.add_argument('--ffmpeg', type=Path, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = _arguments(argv)
    if args.threshold <= 0 or args.panel_size < 160 or args.start < 0:
        raise SystemExit('Invalid threshold, panel size or start offset')
    directory = args.sequence_dir
    points = np.load(directory / 'points.npy').astype(np.float64)
    offsets = np.load(directory / 'point_offsets.npy').astype(np.int64)
    gt = np.load(directory / 'gt.npy').astype(np.float64)
    joint_valid = np.load(directory / 'gt_joint_valid.npy').astype(bool)
    times = np.load(directory / 'timestamps.npy').astype(np.float64)
    frame_ids = np.load(directory / 'frame_ids.npy').astype(np.int64)
    metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    if len(offsets) != len(gt) + 1 or len(times) != len(gt):
        raise SystemExit('Inconsistent frame arrays in the processed sequence directory')

    total = len(gt)
    stop = total if not args.frames else min(total, args.start + args.frames)
    selected = range(args.start, stop)
    if not len(selected):
        raise SystemExit('No frames selected for rendering')
    rows = {index: points[offsets[index]:offsets[index + 1]] for index in selected}
    bounds = np.concatenate([rows[index][:, :3] for index in selected if len(rows[index])]
                            + [gt[index][joint_valid[index]] for index in selected])
    panels = [Panel(name, bounds, args.panel_size, args.panel_size)
              for name in ('oblique', 'front', 'top')]
    fps = args.fps or float(np.round(1.0 / max(np.median(np.diff(times[list(selected)])), 1e-6), 2))
    canvas = np.full((args.panel_size, args.panel_size * len(panels), 3), BACKGROUND, dtype=np.uint8)
    label = f"{metadata.get('scene', '')}_{metadata.get('subject', '')}_{metadata.get('action', '')}"

    temporary = Path(tempfile.mkdtemp(prefix='kp17_high_speed_'))
    try:
        for step, index in enumerate(tqdm(selected, desc='Rendering frames', unit='frame', dynamic_ncols=True)):
            frame_points = rows[index]
            fast = np.abs(frame_points[:, 3]) >= args.threshold if len(frame_points) else np.zeros(0, dtype=bool)
            joints = gt[index]
            frame = canvas.copy()
            for position, panel in enumerate(panels):
                view = frame[:, position * panel.width:(position + 1) * panel.width]
                pixels = panel.to_pixels(joints, *_ANGLES)
                visible = joint_valid[index]
                if visible.any():
                    _draw_bones(view, pixels, BONE_COLOR,
                                tuple((a, b) for a, b in KP17_EDGES if visible[a] and visible[b]))
                    _draw_circles(view, pixels[visible], BONE_COLOR, 3)
                if len(frame_points):
                    pixels = panel.to_pixels(frame_points[:, :3], *_ANGLES)
                    _draw_circles(view, pixels[~fast], SLOW_COLOR, 2)
                    _draw_circles(view, pixels[fast], FAST_COLOR, 4)
                cv2.putText(view, panel.name, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 1, cv2.LINE_AA)
            header = (f'{label}  frame {int(frame_ids[index])}  t={times[index] - times[args.start]:.2f}s  '
                      f'points={len(frame_points)}  red(|v|>={args.threshold:g} m/s)={int(fast.sum())}')
            cv2.putText(frame, header, (10, args.panel_size - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        TEXT_COLOR, 1, cv2.LINE_AA)
            cv2.imwrite(str(temporary / f'{step:05d}.png'), frame)
        ffmpeg = str(args.ffmpeg) if args.ffmpeg is not None else shutil.which('ffmpeg')
        if ffmpeg is None:
            raise SystemExit('ffmpeg is required to encode the WebM output')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-framerate', str(fps),
                        '-i', str(temporary / '%05d.png'), '-c:v', 'libvpx-vp9', '-pix_fmt', 'yuv420p',
                        '-b:v', '0', '-crf', '32', '-row-mt', '1', '-an', str(args.output)], check=True)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    print(json.dumps(dict(output=str(args.output), frames=len(selected), fps=fps,
                          threshold_mps=args.threshold, sequence=label), indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
