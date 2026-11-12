"""Offline generated XYZ pools and distribution-valued kNN velocity supervision."""
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import collate_frames
from .evaluation_protocol import condition_seed
from .velocity import file_digest


def source_fingerprint(paths):
    """Stable LF-normalized source hashes across Windows/Linux checkouts."""
    import hashlib
    return {name: hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for name, path in paths.items()}


class MixedVelocityDataset(Dataset):
    """Pair one real frame with a cached generated draw of that same condition.

    Training cycles through draws with a condition-specific phase each epoch.
    Validation visits every draw in a fixed order. No labels are stored in the
    generated pool: GT V is always read from the matching reference frame.
    """

    def __init__(self, reference, root, split, *, all_draws=False, seed=20261107):
        self.reference, self.root = reference, Path(root)
        self.index = json.loads((self.root / 'index.json').read_text(encoding='utf-8'))
        if self.index.get('format') != 'velocity_generated_pool_v1' or not self.index.get('complete'):
            raise ValueError('Requires a completed generated velocity pool')
        if self.index['identity']['cache_index_sha256'] != file_digest(reference.root / 'index.json'):
            raise ValueError('Generated pool and reference cache differ')
        self.draws = self.index['identity']['draws']
        if not isinstance(self.draws, int) or self.draws < 1:
            raise ValueError('Pool draws must be positive')
        self.all_draws, self.seed, self.epoch = all_draws, seed, 0
        self.loaded, self.memory_sequences = OrderedDict(), 2
        self.records = []
        seen = set()
        for key, record in self.index['shards'].items():
            if record['split'] != split:
                continue
            if record['sequence'] not in reference.names:
                raise ValueError('Pool shard belongs to a different reference split')
            if len(record['frame_ids']) != len(record['indices']):
                raise ValueError('Pool frame IDs and reference indices differ in length')
            for row, index in enumerate(record['indices']):
                if index in seen or not 0 <= index < len(reference):
                    raise ValueError('Duplicate or invalid reference index in pool')
                seen.add(index)
                self.records.append((key, row, index))
        if not self.records:
            raise ValueError(f'Generated pool has no {split} conditions')

    def __len__(self):
        return len(self.records) * (self.draws if self.all_draws else 1)

    def _load(self, key):
        if key not in self.loaded:
            record = self.index['shards'][key]
            path = self.root / record['file']
            if file_digest(path) != record['sha256']:
                raise ValueError(f'Generated pool shard changed: {key}')
            with np.load(path, allow_pickle=False) as archive:
                data = {name: archive[name] for name in archive.files}
            offsets, points = data['offsets'], data['points']
            if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                    or offsets.ndim != 1 or not np.issubdtype(offsets.dtype, np.integer)
                    or len(offsets) != len(record['indices']) * self.draws + 1
                    or offsets[0] != 0 or offsets[-1] != len(points) or (np.diff(offsets) < 0).any()
                    or data['frame_ids'].tolist() != record['frame_ids']):
                raise ValueError(f'Invalid generated pool arrays: {key}')
            self.loaded[key] = data
            while len(self.loaded) > self.memory_sequences:
                self.loaded.popitem(last=False)
        self.loaded.move_to_end(key)
        return self.loaded[key]

    def preload(self):
        self.memory_sequences = len(self.index['shards'])
        for key, record in self.index['shards'].items():
            if record['sequence'] in self.reference.names:
                self._load(key)
        return sum(value.nbytes for data in self.loaded.values() for value in data.values())

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        row_index, fixed_draw = divmod(index, self.draws) if self.all_draws else (index, None)
        key, row, source_index = self.records[row_index]
        item = dict(self.reference[source_index])
        record = self.index['shards'][key]
        if item['sequence'] != record['sequence'] or item['frame_index'] != record['frame_ids'][row]:
            raise ValueError('Generated/reference condition alignment differs')
        phase = condition_seed(self.seed, f"{item['sequence']}:{item['frame_index']}", 0)
        draw = fixed_draw if self.all_draws else (phase + self.epoch) % self.draws
        data = self._load(key)
        start, stop = data['offsets'][row * self.draws + draw:row * self.draws + draw + 2]
        item['generated_points'] = torch.from_numpy(data['points'][start:stop].copy())
        return item


def collate_mixed_velocity(items):
    batch = collate_frames(items)
    counts = torch.tensor([len(item['generated_points']) for item in items])
    size = max(1, int(counts.max()))
    points = torch.zeros(len(items), size, 3)
    for i, item in enumerate(items):
        points[i, :counts[i]] = item['generated_points']
    batch.update(generated_points=points, generated_mask=torch.arange(size)[None] < counts[:, None])
    batch['sample_valid'] = torch.tensor([item.get('sample_valid', True) for item in items], dtype=torch.bool)
    batch['mask'] &= batch['sample_valid'][:, None]
    batch['generated_mask'] &= batch['sample_valid'][:, None]
    return batch


def neighborhood_velocity_loss(branch, parameters, points, mask, reference, reference_mask,
                               velocities, *, xyz_scale, k, radius_m, sigma_m, chunk_size=128):
    """Expected NLL over nearby GT V values; never average their velocities.

    Return per-frame sums/counts so empty/unsupported frames are not scored as
    zero. All generated points remain in the input and coverage denominator.
    Distances are in metres even though network inputs are normalized.
    """
    if k < 1 or radius_m <= 0 or sigma_m <= 0 or xyz_scale <= 0:
        raise ValueError('Invalid kNN supervision parameters')
    losses, counts = [], []
    mae_sum = points.new_zeros(())
    distance_sum = points.new_zeros(())
    generated_count = int(mask.sum())
    neighbor_count = 0
    for b in range(len(points)):
        ids = mask[b].nonzero().flatten()
        gt = reference[b][reference_mask[b]]
        target_v = velocities[b][reference_mask[b]]
        # Keep a differentiable zero for unsupported frames.
        total = parameters['means'][b].sum() * 0
        active = 0
        for begin in range(0, len(ids), chunk_size):
            indices = ids[begin:begin + chunk_size]
            if not len(gt):
                continue
            with torch.no_grad():
                distances, nearest = (torch.cdist(points[b, indices][None], gt[None])[0]
                                      * xyz_scale).topk(min(k, len(gt)), largest=False, sorted=True)
                valid = distances <= radius_m
                supported = valid.any(-1)
                # Subtract row minimum before exp: nearest neighbor has weight 1,
                # even for very small sigma. Radius still determines support.
                exponent = -.5 * ((distances / sigma_m).square()
                                   - (distances[:, :1] / sigma_m).square())
                weights = exponent.exp() * valid
                weights /= weights.sum(-1, keepdim=True).clamp_min(1e-30)
                labels = target_v[nearest]
            selected = {name: parameters[name][b, indices, None, :]
                        for name in ('logits', 'means', 'scales')}
            nll = branch.nll(selected, labels)
            total = total + (nll * weights).sum()
            active += int(supported.sum())
            with torch.no_grad():
                means = branch.mean({name: parameters[name][b, indices] for name in ('logits', 'means')})
                mae_sum += ((means[:, None] - labels).abs() * weights).sum()
                distance_sum += distances[:, 0].sum()
                neighbor_count += int(valid.sum())
        losses.append(total)
        counts.append(active)
    return dict(loss_sums=torch.stack(losses), counts=points.new_tensor(counts),
                expected_absolute_error_sum=float(mae_sum), generated_points=generated_count,
                nearest_distance_sum_m=float(distance_sum), neighbor_links=neighbor_count,
                reference_nonempty_generated_points=int((mask & reference_mask.any(-1)[:, None]).sum()))


def mixed_frame_loss(gt_nll, gt_mask, generated, gt_weight):
    """Normalize each source by its own points, then combine within each frame.

    When only one source is usable, use its loss without reducing its weight.
    Both empty -> excluded. This prevents different N from setting the balance.
    """
    gt_count = gt_mask.sum(-1)
    gen_count = generated['counts']
    a = gt_weight * (gt_count > 0)
    b = (1 - gt_weight) * (gen_count > 0)
    weight = a + b
    active = weight > 0
    gt_mean = (gt_nll * gt_mask).sum(-1) / gt_count.clamp_min(1)
    gen_mean = generated['loss_sums'] / gen_count.clamp_min(1)
    per_frame = (a * gt_mean + b * gen_mean) / weight.clamp_min(1e-30)
    return (per_frame[active].mean() if bool(active.any()) else per_frame.sum() * 0), per_frame, active
