"""CSV parsing, SMPL parameter conditioning and local cached frame datasets.

No SMPL body-model asset is needed: v1 encodes rotations/shape/translation,
not reconstructed joint positions. Coordinates stay in the supplied world frame.
"""
from __future__ import annotations

import bisect
import csv
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

FEATURE_DIM = 173
FEATURE_VERSION = "smpl_parameters_6d_root_geometry_v1"
MODEL_CONDITION_KEYS = ('joint_features', 'surface_features',
                        'physics_region_features', 'physics_global_features')


def parse_radar_row(row: list[str]) -> tuple[float, np.ndarray]:
    """timestamp, X_1..X_N, Y_1..Y_N, Z_1..Z_N, V_1..V_N.

    A timestamp-only row is a valid zero-point frame. Bad rows are never silently
    skipped, since doing that shifts the SMPL/radar correspondence.
    """
    fields = list(row)
    while fields and not fields[-1].strip():
        fields.pop()
    if not fields:
        raise ValueError("Missing radar timestamp")
    values = np.asarray([float(x) for x in fields], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite radar timestamp/attribute")
    if (len(values) - 1) % 4:
        raise ValueError("Radar payload must contain four equal X/Y/Z/V blocks")
    attributes = values[1:].reshape(4, -1).T.astype(np.float32)
    if not np.isfinite(attributes).all():
        raise ValueError("Radar attribute exceeds float32 range")
    return float(values[0]), attributes


def read_radar_csv(path: Path):
    points, offsets, timestamps, valid, errors = [], [0], [], [], []
    # Large reads matter on SSHFS; default 8 KiB buffering causes many round trips.
    with path.open(newline="", encoding="utf-8-sig", buffering=1024*1024) as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            try:
                timestamp, attributes = parse_radar_row(row)
                valid.append(True)
            except (ValueError, OverflowError) as exc:
                timestamp, attributes = np.nan, np.empty((0, 4), dtype=np.float32)
                valid.append(False)
                errors.append({"line": line, "reason": str(exc)})
            timestamps.append(timestamp)
            points.append(attributes)
            offsets.append(offsets[-1] + len(attributes))
    return (np.concatenate(points) if points else np.empty((0, 4), np.float32),
            np.asarray(offsets, dtype=np.int64), np.asarray(timestamps),
            np.asarray(valid, dtype=bool), errors)


def rotation_6d(axis_angles: np.ndarray) -> np.ndarray:
    """First two matrix columns, row-major; stable Rodrigues at zero angle."""
    a = np.asarray(axis_angles, dtype=np.float64).reshape(-1, 3)
    k = np.zeros((len(a), 3, 3))
    k[:, 0, 1], k[:, 0, 2] = -a[:, 2], a[:, 1]
    k[:, 1, 0], k[:, 1, 2] = a[:, 2], -a[:, 0]
    k[:, 2, 0], k[:, 2, 1] = -a[:, 1], a[:, 0]
    theta = np.linalg.norm(a, axis=1)
    aa = np.sinc(theta / np.pi)
    bb = .5 * np.sinc(theta / (2 * np.pi)) ** 2
    matrix = np.eye(3)[None] + aa[:, None, None]*k + bb[:, None, None]*(k@k)
    return matrix[:, :, :2].reshape(len(a), 6).astype(np.float32)


def smpl_features(frames, timestamps, radar_position=(0., 0., 2.1), max_gap=.25):
    """Only SMPL and sensor/time information enters these conditions."""
    size = len(frames)
    feature = np.zeros((size, FEATURE_DIM), np.float32)
    center = np.zeros((size, 3), np.float32)
    valid = np.zeros(size, bool)
    identity = np.full(size, -1, np.int64)
    frame_indices = np.full(size, -1, np.int64)
    for i, frame in enumerate(frames):
        try:
            frame_indices[i] = int(frame['frame_index'])
            persons = frame['persons']
            if len(persons) != 1:
                continue
            person = persons[0]
            poses = np.asarray(person['poses'], np.float64).reshape(24, 3)
            rh = np.asarray(person['Rh'], np.float64).reshape(1, 3)
            shape = np.asarray(person['shapes'], np.float64).reshape(10)
            th = np.asarray(person['Th'], np.float64).reshape(3)
            if not all(np.isfinite(x).all() for x in (poses, rh, shape, th)):
                continue
            identity[i] = int(person['id'])
            rel = th - np.asarray(radar_position)
            distance = np.linalg.norm(rel)
            cosine = -rel[2] / max(distance, 1e-6)
            center[i] = th
            feature[i, :168] = np.concatenate([
                rotation_6d(poses).reshape(-1), rotation_6d(rh).reshape(-1),
                shape, th, rel, [distance, cosine]])
            valid[i] = np.isfinite(feature[i]).all()
        except (KeyError, ValueError, TypeError, OverflowError):
            continue
    for i in range(1, size):
        dt = timestamps[i] - timestamps[i-1]
        if (valid[i] and valid[i-1] and identity[i] == identity[i-1]
                and frame_indices[i] == frame_indices[i-1]+1
                and np.isfinite(dt) and 0 < dt <= max_gap):
            velocity = (center[i] - center[i-1]) / dt
            rel = center[i] - np.asarray(radar_position)
            feature[i, 168:171] = velocity
            feature[i, 171] = np.dot(velocity, rel/max(np.linalg.norm(rel), 1e-6))
            feature[i, 172] = dt
    return feature, center, valid, identity, frame_indices


def valid_centers(label_valid, identities, frame_indices, timestamps,
                  radar_valid, window=15, max_gap=.25):
    if window < 1 or window % 2 != 1:
        raise ValueError('Window must be a positive odd integer')
    half = window // 2
    centers = []
    for i in range(half, len(label_valid)-half):
        a, b = i-half, i+half+1
        dt = np.diff(timestamps[a:b])
        if (label_valid[a:b].all() and radar_valid[a:b].all()
                and (identities[a:b] == identities[i]).all()
                and (np.diff(frame_indices[a:b]) == 1).all()
                and np.isfinite(timestamps[a:b]).all()
                and (dt > 0).all() and (dt <= max_gap).all()):
            centers.append(i)
    return np.asarray(centers, np.int64)


def standardize_features(features, normalization):
    return ((features-np.asarray(normalization['feature_mean'], np.float32)) /
            np.asarray(normalization['feature_scale'], np.float32)).astype(np.float32)


def world_to_relative(points, reference, scale):
    """Known SMPL reference only: never estimate a center from the target cloud."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Coordinate scale must be finite and positive')
    return (np.asarray(points)-np.asarray(reference))/scale


def relative_to_world(points, reference, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Coordinate scale must be finite and positive')
    return np.asarray(points)*scale+np.asarray(reference)


def standardize_geometry(values, normalization):
    """Only relative anchor positions use the point-coordinate scale.

    Other columns retain physical meters, unit rays, normal cosines and m/s.
    Their meaning must not change when the cloud normalization is refit.
    """
    result = np.asarray(values, np.float32).copy()
    result[..., :3] /= normalization['xyz_scale']
    return result


class RadarFrameDataset(Dataset):
    def __init__(self, cache_root, split='train', memory_sequences=8, include_velocity=False, *, include_points=True):
        if not include_points and include_velocity:
            raise ValueError('include_points=False cannot be combined with include_velocity=True')
        self.root = Path(cache_root)
        self.index = json.loads((self.root/'index.json').read_text(encoding='utf-8'))
        if self.index.get('physics'):
            from .physics_condition import digest
            physics = self.index['physics']
            if self.index.get('partial') or physics['normalization'].get('fit_split') != 'train':
                raise ValueError('Visibility training requires complete cache and train-only normalization')
            if digest(self.root/physics['cache_reference']/'index.json') != physics['index_sha256']:
                raise ValueError('Visibility source index changed after training-cache preparation')
            for prefix, dim in (('region', 13), ('global', 8)):
                mean = np.asarray(physics['normalization'][prefix+'_mean'])
                scale = np.asarray(physics['normalization'][prefix+'_scale'])
                if (mean.shape != (dim,) or scale.shape != (dim,)
                        or not np.isfinite(mean).all() or not np.isfinite(scale).all()
                        or (scale <= 0).any()):
                    raise ValueError('Invalid physics normalization')
        if split not in self.index['splits']:
            raise ValueError(f'Unknown split {split}')
        self.names = self.index['splits'][split]
        self.cumulative, total = [], 0
        for name in self.names:
            total += self.index['sequences'][name]['samples']
            self.cumulative.append(total)
        self.memory_sequences = max(1, memory_sequences)
        self.include_velocity = include_velocity
        self.include_points = bool(include_points)
        self._fully_preloaded = False
        self.loaded = OrderedDict()

    def __len__(self):
        return self.cumulative[-1] if self.cumulative else 0

    def preload(self):
        """Keep this split's complete decoded sequences resident in CPU memory."""
        self.memory_sequences = max(1, len(self.names))
        for name in self.names:
            self._load(name)
        self._fully_preloaded = True
        return sum(array.nbytes for data in self.loaded.values() for array in data.values())

    def _load(self, name):
        if name not in self.loaded:
            path = self.root/self.index['sequences'][name]['file']
            with np.load(path, allow_pickle=False) as z:
                self.loaded[name] = {k: z[k] for k in z.files}
            geometry_file = self.index['sequences'][name].get('geometry_file')
            if geometry_file:
                with np.load(self.root/geometry_file, allow_pickle=False) as z:
                    for k in ('joint_features', 'surface_features', 'geometry_valid'):
                        self.loaded[name][k] = z[k]
                    if 'surface_velocity_valid' in z:
                        self.loaded[name]['surface_velocity_valid'] = z['surface_velocity_valid']
            if self.index.get('physics'):
                from .physics_condition import digest, checked_visibility
                record = self.index['sequences'][name]
                physical = self.root/record['physics_file']
                if digest(physical) != record['physics_sha256']:
                    raise ValueError(f'{name}: visibility file changed after cache preparation')
                arrays, _ = checked_visibility(physical, path,
                    self.index['physics']['preparation_signature'],
                    self.index['geometry']['surface_points'])
                self.loaded[name].update(arrays)
            while len(self.loaded) > self.memory_sequences:
                self.loaded.popitem(last=False)
        if not self._fully_preloaded:
            self.loaded.move_to_end(name)
        return self.loaded[name]

    def __getitem__(self, item):
        if item < 0:
            item += len(self)
        if item < 0 or item >= len(self):
            raise IndexError(item)
        sequence_id = bisect.bisect_right(self.cumulative, item)
        name = self.names[sequence_id]
        local = item-(self.cumulative[sequence_id-1] if sequence_id else 0)
        data = self._load(name)
        frame = int(data['centers'][local])
        half = self.index['window']//2
        norm = self.index['normalization']
        features = standardize_features(data['features'][frame-half:frame+half+1], norm)
        item = dict(features=torch.from_numpy(features.copy()),
                    center=torch.from_numpy(data['translations'][frame].copy()),
                    sequence=name, frame_index=int(data['frame_indices'][frame]))
        if self.include_points:
            xyz = data['attributes'][data['offsets'][frame]:data['offsets'][frame+1], :3]
            points = world_to_relative(xyz, data['translations'][frame], norm['xyz_scale'])
            item['points'] = torch.from_numpy(points.astype(np.float32))
            item['counts'] = torch.tensor(len(points), dtype=torch.long)
        if self.include_velocity:
            attributes = data['attributes'][data['offsets'][frame]:data['offsets'][frame+1]]
            if attributes.shape[1] != 4 or not np.isfinite(attributes[:, 3]).all():
                raise ValueError('Velocity supervision requires finite cached XYZV attributes')
            item['velocity'] = torch.from_numpy(attributes[:, 3].astype(np.float32).copy())
        if 'joint_features' in data:
            if not data['geometry_valid'][frame-half:frame+half+1].all():
                raise ValueError(f'Invalid body geometry in accepted window: {name}/{frame}')
            item['joint_features'] = torch.from_numpy(standardize_geometry(
                data['joint_features'][frame-half:frame+half+1], norm))
            item['surface_features'] = torch.from_numpy(standardize_geometry(
                data['surface_features'][frame], norm))
        if self.index.get('physics'):
            pn = self.index['physics']['normalization']
            for prefix in ('region', 'global'):
                value = data[prefix+'_features'][frame]
                value = ((value - np.asarray(pn[prefix+'_mean'], dtype=np.float32))
                         / np.asarray(pn[prefix+'_scale'], dtype=np.float32))
                item['physics_'+prefix+'_features'] = torch.from_numpy(value.astype(np.float32))
        return item


def collate_frames(items):
    if not items:
        raise ValueError('Empty batch')
    counts = torch.stack([x['counts'] for x in items])
    size = max(1, int(counts.max()))
    points = torch.zeros(len(items), size, 3)
    mask = torch.arange(size)[None] < counts[:, None]
    for i, item in enumerate(items):
        points[i, :len(item['points'])] = item['points']
    batch = dict(features=torch.stack([x['features'] for x in items]),
                points=points, mask=mask, counts=counts,
                center=torch.stack([x['center'] for x in items]),
                sequence=[x['sequence'] for x in items],
                frame_index=torch.tensor([x['frame_index'] for x in items]))
    for key in MODEL_CONDITION_KEYS:
        if any(key in x for x in items):
            if not all(key in x for x in items):
                raise ValueError('Cannot mix geometry-v2 and legacy samples in one batch')
            batch[key] = torch.stack([x[key] for x in items])
    if any('velocity' in item for item in items):
        if not all('velocity' in item for item in items):
            raise ValueError('Cannot mix velocity-supervised and XYZ-only items')
        batch['velocity'] = torch.zeros(len(items), size)
        for i, item in enumerate(items):
            if item['velocity'].shape != (len(item['points']),):
                raise ValueError('Velocity labels must match the XYZ rows')
            batch['velocity'][i, :len(item['points'])] = item['velocity']
    return batch
