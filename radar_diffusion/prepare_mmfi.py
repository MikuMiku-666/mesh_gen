"""Extract MM-Fi LiDAR and labels and consolidate all radar frames into one HDF5 file."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np

from .prepare import _json_write, _outside_source


FRAMES = 297
PROTOCOL = 'mmfi_packed_mmwave_v1'
RADAR_FILE = 'mmwave.h5'
SUBJECT_ORDER = (*range(31, 41), *range(1, 31))


def _subject_id(number):
    return f'E{(number - 1) // 10 + 1:02}/S{number:02}'


def _write_checked(path, data):
    # A retry can reuse already extracted files, including after an interrupted run.
    if path.is_file() and path.read_bytes() == data:
        return
    temporary = path.with_suffix(path.suffix + '.part')
    with temporary.open('wb') as stream:
        stream.write(data)
    temporary.replace(path)


def _extract_subject(source, output, number):
    subject = _subject_id(number)
    archive = source / f'{subject.split("/")[-1]}.zip'
    records = []
    with ZipFile(archive) as zipped:
        for action_number in range(1, 28):
            sequence = f'{subject}/A{action_number:02}'
            prefix = sequence.split('/', 1)[1]
            folder = output / sequence
            lidar = folder / 'lidar'
            lidar.mkdir(parents=True, exist_ok=True)
            label = zipped.read(f'{prefix}/ground_truth.npy')
            joints = np.load(io.BytesIO(label), allow_pickle=False)
            if joints.shape != (FRAMES, 17, 3) or not np.isfinite(joints).all():
                raise ValueError(f'{sequence}: expected {FRAMES} finite 17-joint labels')
            _write_checked(folder / 'ground_truth.npy', label)
            radar_frames, lidar_bytes = [], 0
            for frame in range(1, FRAMES + 1):
                filename = f'frame{frame:03}.bin'
                lidar_raw = zipped.read(f'{prefix}/lidar/{filename}')
                radar_raw = zipped.read(f'{prefix}/mmwave/{filename}')
                if not lidar_raw or len(lidar_raw) % 24 or len(radar_raw) % 40:
                    raise ValueError(f'{sequence}/{filename}: malformed point records')
                _write_checked(lidar / filename, lidar_raw)
                lidar_bytes += len(lidar_raw)
                radar_frames.append(np.frombuffer(radar_raw, dtype='<f8').reshape(-1, 5))
            counts = np.array([len(frame) for frame in radar_frames], dtype=np.int64)
            radar = np.concatenate(radar_frames)
            records.append((sequence, radar, counts, lidar_bytes))
    return records


def pack(source, output, workers=4):
    _outside_source(source, output)
    if workers < 1:
        raise ValueError('--workers must be positive')
    archives = [source / f'S{number:02}.zip' for number in range(1, 41)]
    missing = [str(path) for path in archives if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing subject ZIP archives: {missing}')
    report_path = output / 'manifest.json'
    radar_path = output / RADAR_FILE
    if report_path.exists() or radar_path.exists():
        raise FileExistsError(f'Output already published in {output}; choose a new directory')
    output.mkdir(parents=True, exist_ok=True)
    sequence_count = len(archives) * 27
    total_points, rows, empty_frames, lidar_bytes = 0, 0, 0, 0
    radar_hash = hashlib.sha256()
    temporary = radar_path.with_suffix('.h5.part')
    with h5py.File(temporary, 'w') as packed, ThreadPoolExecutor(max_workers=workers) as pool:
        packed.attrs.update(protocol=PROTOCOL, frames_per_sequence=FRAMES,
                            first_frame=1, columns='x,y,z,signal_intensity,doppler_velocity')
        sequence_ids = packed.create_dataset('sequence_ids', shape=(sequence_count,), dtype='S11')
        offsets = packed.create_dataset('frame_offsets', shape=(sequence_count, FRAMES + 1), dtype='<i8')
        points = packed.create_dataset('points', shape=(0, 5), maxshape=(None, 5), dtype='<f8',
                                       chunks=(16384, 5), compression='lzf', shuffle=True, fletcher32=True)
        finished = pool.map(lambda number: _extract_subject(source, output, number), SUBJECT_ORDER)
        for number, subject_records in zip(SUBJECT_ORDER, finished, strict=True):
            for name, cloud, counts, unpacked_bytes in subject_records:
                end = total_points + len(cloud)
                points.resize(end, axis=0)
                points[total_points:end] = cloud
                sequence_ids[rows] = name.encode('ascii')
                offsets[rows] = total_points + np.r_[0, counts.cumsum()]
                radar_hash.update(np.asarray(counts, dtype='<i8').tobytes())
                radar_hash.update(cloud.tobytes())
                total_points = end
                empty_frames += int((counts == 0).sum())
                lidar_bytes += unpacked_bytes
                rows += 1
            print(f'{_subject_id(number)}: {rows}/{sequence_count} sequences extracted and packed', flush=True)
    if rows != sequence_count:
        raise ValueError('Packed sequence count differs from the official roster')
    temporary.replace(radar_path)
    report = dict(protocol=PROTOCOL, source=str(source.resolve()), sequence_count=rows,
                  frames_per_sequence=FRAMES, lidar_frames=rows * FRAMES, lidar_bytes=lidar_bytes,
                  pose_labels=rows, radar_file=RADAR_FILE, radar_frames=rows * FRAMES,
                  radar_empty_frames=empty_frames, radar_points=total_points,
                  radar_file_bytes=radar_path.stat().st_size, radar_records_sha256=radar_hash.hexdigest())
    _json_write(report_path, report)
    print(f'Completed {report_path} ({total_points} radar points)', flush=True)
    return report


class PackedRadar:
    def __init__(self, path):
        self.file = h5py.File(path, 'r')
        try:
            if (self.file.attrs.get('protocol') != PROTOCOL
                    or self.file.attrs.get('frames_per_sequence') != FRAMES):
                raise ValueError(f'{path}: unrecognized MM-Fi radar archive')
            self.indices = {name.decode('ascii'): i for i, name in enumerate(self.file['sequence_ids'][:])}
            if len(self.indices) != len(self.file['sequence_ids']):
                raise ValueError(f'{path}: duplicate packed sequence IDs')
        except Exception:
            self.file.close()
            raise

    def sequence(self, name):
        offsets = self.file['frame_offsets'][self.indices[name]]
        cloud = self.file['points'][offsets[0]:offsets[-1]]
        return np.split(cloud, offsets[1:-1] - offsets[0])

    def frame(self, name, number):
        if not 1 <= number <= FRAMES:
            raise IndexError(f'MM-Fi frame must be in 1..{FRAMES}')
        start, stop = self.file['frame_offsets'][self.indices[name], number - 1:number + 1]
        return self.file['points'][start:stop]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path, help='Directory containing S01.zip to S40.zip')
    parser.add_argument('--output', required=True, type=Path, help='Separate destination for LiDAR, labels and mmwave.h5')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    pack(args.source, args.output, args.workers)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
