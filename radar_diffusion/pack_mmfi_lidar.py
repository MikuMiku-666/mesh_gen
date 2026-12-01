"""Keep the original MM-Fi LiDAR returns and joint labels in one seekable HDF5 file."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np

from .prepare import _outside_source
from .prepare_mmfi import FRAMES, SUBJECT_ORDER, _subject_id


LIDAR_FILE = 'lidar.h5'
LIDAR_PROTOCOL = 'mmfi_packed_lidar_xyz_joints_v1'


def _read_subject(source, number):
    subject = _subject_id(number)
    records = []
    with ZipFile(source / f'S{number:02}.zip') as archive:
        for action in range(1, 28):
            prefix = f'S{number:02}/A{action:02}'
            joints = np.load(io.BytesIO(archive.read(f'{prefix}/ground_truth.npy')), allow_pickle=False)
            if joints.shape != (FRAMES, 17, 3) or not np.isfinite(joints).all():
                raise ValueError(f'{prefix}: invalid joint labels')
            frames = [np.frombuffer(archive.read(f'{prefix}/lidar/frame{i:03}.bin'), dtype='<f8').reshape(-1, 3)
                      for i in range(1, FRAMES + 1)]
            if any(not len(frame) for frame in frames):
                raise ValueError(f'{prefix}: empty LiDAR input')
            offsets = np.r_[0, np.cumsum([len(frame) for frame in frames], dtype=np.int64)]
            records.append((f'{subject}/A{action:02}', np.concatenate(frames), offsets, joints))
    return records


def pack_lidar(source, output, workers):
    _outside_source(source, output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.part')
    count = 0
    digest = hashlib.sha256()
    with h5py.File(temporary, 'w') as pack, ThreadPoolExecutor(max_workers=workers) as pool:
        pack.attrs.update(protocol=LIDAR_PROTOCOL, frames_per_sequence=FRAMES, first_frame=1)
        # Submit at most one subject per worker to bound the buffered raw point clouds.
        for first in range(0, len(SUBJECT_ORDER), workers):
            numbers = SUBJECT_ORDER[first:first + workers]
            for subject in pool.map(lambda number: _read_subject(source, number), numbers):
                for name, points, offsets, joints in subject:
                    sequence = pack.create_group(name)
                    sequence.create_dataset('points', data=points, dtype='<f8', chunks=(16384, 3),
                                            compression='lzf', shuffle=True, fletcher32=True)
                    sequence.create_dataset('frame_offsets', data=offsets, dtype='<i8')
                    sequence.create_dataset('ground_truth', data=joints, fletcher32=True)
                    digest.update(name.encode('ascii'))
                    digest.update(offsets.astype('<i8', copy=False).tobytes())
                    digest.update(points.astype('<f8', copy=False).tobytes())
                    count += 1
                print(f'LiDAR {count}/1080 sequences packed', flush=True)
        if count != 1080:
            raise ValueError('Incomplete LiDAR roster')
        pack.attrs.update(sequence_count=count, point_record_sha256=digest.hexdigest())
    temporary.replace(output)
    print(f'Completed {output}, {output.stat().st_size} bytes', flush=True)


def read_sequence(path, name):
    with h5py.File(path, 'r') as pack:
        if (pack.attrs.get('protocol') != LIDAR_PROTOCOL or pack.attrs.get('frames_per_sequence') != FRAMES
                or pack.attrs.get('sequence_count') != 1080):
            raise ValueError(f'{path}: incomplete MM-Fi LiDAR archive')
        sequence = pack[name]
        offsets = sequence['frame_offsets'][:]
        points = sequence['points'][:]
        joints = sequence['ground_truth'][:]
    return np.split(points, offsets[1:-1]), joints


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    pack_lidar(args.source, args.output, args.workers)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
