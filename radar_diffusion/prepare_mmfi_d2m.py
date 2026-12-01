"""Build fixed-512 LiDAR/radar arrays for the released mmWaveFlow MM-Fi split."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from .evaluate_mmfi_xyz import published_radar_512, sequence_frames
from .pack_mmfi_lidar import LIDAR_FILE, read_sequence
from .prepare import _json_write, _outside_source
from .prepare_mmfi import PackedRadar, RADAR_FILE


PROTOCOL = 'mmfi_mmwaveflow_d2m_fixed512_v1'
SPLITS = {'train': (('E01', 'E02', 'E03'), 207610), 'test': (('E04',), 69271)}


def lidar_512(cloud, joints):
    """Reproduce MMFi_DataLoader's LiDAR crop and ordered prefix padding."""
    low, high = joints[:, :2].min(0) - .4, joints[:, :2].max(0) + .2
    points = cloud[((cloud[:, :2] > low) & (cloud[:, :2] < high)).all(1)]
    if not len(points):
        raise ValueError('empty LiDAR after XY crop')
    floor = joints[:, 2].min() + .1
    breaks = np.flatnonzero(np.diff(points[:, 1]) > .1) + 1
    strips = [strip for strip in np.split(points, breaks)
              if not (len(strip) > 15 and strip[0, 2] < floor)]
    if not strips:
        raise ValueError('empty LiDAR after floor strip filtering')
    take = np.concatenate(strips).copy()
    below = take[:, 2] < floor
    ankle = joints[[2, 3, 5, 6], :2]
    near_ankle = cdist(take[below, :2].astype(np.float32), ankle).min(1) < .15
    take[below] *= near_ankle[:, None]
    take = take[:512]
    count = int(np.count_nonzero(np.abs(take).sum(1)))
    if not count:
        raise ValueError('no nonzero LiDAR points after crop')
    return take[np.arange(512) % count].astype(np.float32)


def _sample(source, packed_path, name):
    sequence = source / name
    lidar_path = source / LIDAR_FILE
    if lidar_path.is_file():
        lidar_frames, labels = read_sequence(lidar_path, name)
    else:
        lidar_frames = None
        labels = np.load(sequence / 'ground_truth.npy', allow_pickle=False)
    joints = labels[..., [2, 0, 1]].astype(np.float32) * np.array([1, -1, -1], np.float32)
    lidar, radar, frame_ids = [], [], []
    with PackedRadar(packed_path) as packed:
        for frame, reference in sequence_frames(sequence, packed, name, labels=labels):
            if len(reference) <= 50:
                continue
            path = sequence / 'lidar' / f'frame{frame:03}.bin'
            cloud = (lidar_frames[frame - 1] if lidar_frames is not None
                     else np.fromfile(path, dtype='<f8').reshape(-1, 3))
            try:
                points = lidar_512(cloud, joints[frame - 1])
            except ValueError as error:
                raise ValueError(f'{name}/frame{frame:03}: {error}') from error
            if not np.isfinite(points).all():
                raise ValueError(f'{path}: nonfinite LiDAR points')
            lidar.append(points)
            radar.append(published_radar_512(reference))
            frame_ids.append(f'{name}/frame{frame:03}')
    return lidar, radar, frame_ids


def prepare(source, output, workers):
    _outside_source(source, output)
    output.mkdir(parents=True, exist_ok=False)
    packed_path = source / RADAR_FILE
    manifest = dict(protocol=PROTOCOL, source=str(source.resolve()), splits={})
    with PackedRadar(packed_path) as packed:
        all_sequences = sorted(packed.indices)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split, (environments, expected) in SPLITS.items():
            sequence_ids = [name for name in all_sequences if name.split('/')[0] in environments]
            if len(sequence_ids) != 270 * len(environments):
                raise ValueError(f'{split}: incomplete sequence roster')
            shape = expected, 512, 3
            lidar = np.lib.format.open_memmap(output / f'{split}_lidar.npy', mode='w+', shape=shape, dtype='<f4')
            radar = np.lib.format.open_memmap(output / f'{split}_radar.npy', mode='w+', shape=shape, dtype='<f4')
            ids = np.lib.format.open_memmap(output / f'{split}_ids.npy', mode='w+', shape=(expected,), dtype='S20')
            pos = 0
            results = pool.map(lambda name: _sample(source, packed_path, name), sequence_ids)
            for i, (dense, sparse, frame_ids) in enumerate(results, 1):
                end = pos + len(frame_ids)
                if end > expected:
                    raise ValueError(f'{split}: more than {expected} target frames')
                if frame_ids:
                    lidar[pos:end], radar[pos:end], ids[pos:end] = dense, sparse, frame_ids
                pos = end
                if i % 50 == 0 or i == len(sequence_ids):
                    print(f'{split}: {i}/{len(sequence_ids)} sequences, {pos} frames', flush=True)
            if pos != expected:
                raise ValueError(f'{split}: expected {expected} target frames, found {pos}')
            lidar.flush()
            radar.flush()
            ids.flush()
            manifest['splits'][split] = dict(frames=pos, environments=environments,
                                             frame_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
    _json_write(output / 'manifest.json', manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    prepare(args.source, args.output, args.workers)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
