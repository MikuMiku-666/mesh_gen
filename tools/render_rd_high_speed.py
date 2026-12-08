"""Render measured radar returns with high-speed points in red over the posed SMPL body."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.geometry import SMPLGeometry, load_projected_geometry
from radar_diffusion.video_render import _BONE_EDGES


BACKGROUND = (255, 255, 255)
BODY_COLOR = (205, 205, 205)
BONE_COLOR = (196, 120, 40)
SLOW_COLOR = (140, 140, 140)
FAST_COLOR = (0, 0, 255)
RADAR_COLOR = (160, 90, 20)
TEXT_COLOR = (40, 40, 40)


def _nonzero_rows(rows):
    rows = np.asarray(rows, dtype=np.float64)
    if not len(rows):
        return np.zeros((0, 4))
    return rows[(rows != 0.0).any(axis=1)]


def _panel_bounds(points, joints, vertices):
    stacked = [points[:, :3]] if len(points) else []
    if joints is not None and len(joints):
        stacked.append(np.asarray(joints, dtype=np.float64))
    if vertices is not None and len(vertices):
        stacked.append(np.asarray(vertices, dtype=np.float64))
    return np.concatenate(stacked) if stacked else np.zeros((1, 3))


def _oblique(points, azimuth_deg, elevation_deg):
    azimuth, elevation = math.radians(azimuth_deg), math.radians(elevation_deg)
    x = points[:, 0] * math.cos(azimuth) - points[:, 1] * math.sin(azimuth)
    y = points[:, 0] * math.sin(azimuth) + points[:, 1] * math.cos(azimuth)
    z = points[:, 2]
    screen_x = x
    screen_y = z * math.cos(elevation) - y * math.sin(elevation)
    return np.column_stack((screen_x, screen_y))


def _project(points, panel, azimuth_deg, elevation_deg):
    if panel == 'oblique':
        return _oblique(points, azimuth_deg, elevation_deg)
    if panel == 'front':
        return points[:, [0, 2]]
    return points[:, [0, 1]]


class Panel:
    def __init__(self, name, bounds, width, height, margin=24):
        self.name = name
        self.width, self.height, self.margin = width, height, margin
        reference = _project(bounds, name, *_ANGLES)
        low, high = reference.min(0), reference.max(0)
        extent = np.maximum(high - low, 1e-6)
        self.scale = min((width - 2 * margin) / extent[0], (height - 2 * margin) / extent[1])
        self.center = (low + high) / 2

    def to_pixels(self, points, azimuth_deg, elevation_deg):
        projected = _project(points, self.name, azimuth_deg, elevation_deg)
        px = self.width / 2 + (projected[:, 0] - self.center[0]) * self.scale
        py = self.height / 2 - (projected[:, 1] - self.center[1]) * self.scale
        return np.column_stack((px, py))


_ANGLES = (-55.0, 18.0)


def _draw_circles(image, pixels, color, radius):
    for px, py in pixels:
        if 0 <= px < image.shape[1] and 0 <= py < image.shape[0]:
            cv2.circle(image, (int(round(px)), int(round(py))), radius, color, -1, cv2.LINE_AA)


def _draw_bones(image, pixels, color, edges=_BONE_EDGES):
    for start, end in edges:
        a, b = pixels[start], pixels[end]
        if (0 <= a[0] < image.shape[1] and 0 <= a[1] < image.shape[0]
                and 0 <= b[0] < image.shape[1] and 0 <= b[1] < image.shape[0]):
            cv2.line(image, (int(round(a[0])), int(round(a[1]))),
                     (int(round(b[0])), int(round(b[1]))), color, 1, cv2.LINE_AA)


def _arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-npz', type=Path, required=True,
                        help='Cached sequence NPZ holding attributes/offsets/centers/timestamps')
    parser.add_argument('--smpl-json', type=Path, required=True, help='Matching smpl/smpl.json')
    parser.add_argument('--smpl-model', type=Path, required=True, help='Path to SMPL_NEUTRAL.pkl')
    parser.add_argument('--origin-json', type=Path, default=None,
                        help='Radar origin JSON; used to mark the sensor position')
    parser.add_argument('--sequence', default=None, help='Sequence key inside --origin-json')
    parser.add_argument('--output', type=Path, required=True, help='Output WebM path')
    parser.add_argument('--threshold', type=float, default=2.0,
                        help='Absolute radial speed in m/s above which points are drawn in red')
    parser.add_argument('--start', type=int, default=0, help='Offset into the accepted centers')
    parser.add_argument('--frames', type=int, default=0, help='Number of centers to render; 0 renders all')
    parser.add_argument('--fps', type=float, default=0.0, help='Override the timestamp-derived frame rate')
    parser.add_argument('--panel-size', type=int, default=560)
    parser.add_argument('--surface-stride', type=int, default=8)
    parser.add_argument('--ffmpeg', type=Path, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = _arguments(argv)
    if args.threshold <= 0 or args.panel_size < 160 or args.surface_stride < 1 or args.start < 0:
        raise SystemExit('Invalid threshold, panel size, surface stride or start offset')
    with np.load(args.base_npz, allow_pickle=False) as z:
        base = {key: z[key].copy() for key in (
            'attributes', 'offsets', 'timestamps', 'centers', 'frame_indices', 'label_valid')}
    centers = np.unique(base['centers'].astype(np.int64))
    selected = centers[args.start:] if not args.frames else centers[args.start:args.start + args.frames]
    if not len(selected):
        raise SystemExit('No accepted centers selected for rendering')

    document = json.loads(args.smpl_json.read_text(encoding='utf-8-sig'))
    frames = document['frames']
    if len(frames) != len(base['frame_indices']):
        raise SystemExit('SMPL frame count does not match the cached frame indices')
    encoder = SMPLGeometry(args.smpl_model, surface_points=6, surface_velocity=False)
    projected = load_projected_geometry(args.smpl_json, document, encoder.metadata['asset_sha256'])

    def mesh(index):
        if not base['label_valid'][index]:
            return None
        try:
            return encoder.world_mesh(frames[index],
                                     projected_geometry=None if projected is None else projected[index])
        except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError, IndexError):
            return None

    point_rows = {index: _nonzero_rows(base['attributes'][base['offsets'][index]:base['offsets'][index + 1]])
                  for index in selected}
    bounds = np.concatenate([rows[:, :3] for rows in point_rows.values() if len(rows)] or [np.zeros((1, 3))])
    for index in selected[::max(1, len(selected) // 24)]:
        current = mesh(index)
        if current is not None:
            bounds = np.concatenate([bounds, _panel_bounds(np.zeros((0, 3)), current['joints'],
                                                           current['vertices'][::args.surface_stride])])
    origin = None
    if args.origin_json is not None and args.sequence is not None:
        record = json.loads(args.origin_json.read_text(encoding='utf-8-sig')).get(args.sequence)
        values = record.get('origin') if isinstance(record, dict) else record
        if values is not None:
            origin = np.asarray(values, dtype=np.float64).reshape(1, 3)

    panels = [Panel(name, bounds, args.panel_size, args.panel_size)
              for name in ('oblique', 'front', 'top')]
    times = base['timestamps'][selected].astype(np.float64)
    fps = args.fps or float(np.round(1.0 / max(np.median(np.diff(times)), 1e-6), 2))
    canvas = np.full((args.panel_size, args.panel_size * len(panels), 3), BACKGROUND, dtype=np.uint8)

    temporary = Path(tempfile.mkdtemp(prefix='rd_high_speed_'))
    try:
        for step, index in enumerate(tqdm(selected, desc='Rendering frames', unit='frame', dynamic_ncols=True)):
            rows = point_rows[index]
            fast = np.abs(rows[:, 3]) >= args.threshold if len(rows) else np.zeros(0, dtype=bool)
            current = mesh(index)
            frame = canvas.copy()
            for position, panel in enumerate(panels):
                view = frame[:, position * panel.width:(position + 1) * panel.width]
                if current is not None:
                    body = panel.to_pixels(np.asarray(current['vertices'], dtype=np.float64)[::args.surface_stride],
                                           *_ANGLES)
                    _draw_circles(view, body, BODY_COLOR, 1)
                    _draw_bones(view, panel.to_pixels(np.asarray(current['joints'], dtype=np.float64),
                                                      *_ANGLES), BONE_COLOR)
                if origin is not None:
                    _draw_circles(view, panel.to_pixels(origin, *_ANGLES), RADAR_COLOR, 4)
                if len(rows):
                    pixels = panel.to_pixels(rows[:, :3], *_ANGLES)
                    _draw_circles(view, pixels[~fast], SLOW_COLOR, 2)
                    _draw_circles(view, pixels[fast], FAST_COLOR, 4)
                cv2.putText(view, panel.name, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 1, cv2.LINE_AA)
            header = (f'frame {int(base["frame_indices"][index])}  t={times[step] - times[0]:.2f}s  '
                      f'points={len(rows)}  red(|v|>={args.threshold:g} m/s)={int(fast.sum())}')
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
                          threshold_mps=args.threshold), indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
