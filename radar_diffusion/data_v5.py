"""Consecutive same-sequence clips with per-frame conditions and canonical GT."""
import bisect

import numpy as np
import torch
from torch.utils.data import Dataset

from .count_tiers import TierPolicy, canonical_indices, frame_seed
from .data import RadarFrameDataset, MODEL_CONDITION_KEYS, standardize_features


def _budget_variant_selected(seed, sequence, start, source, target, fraction):
    if fraction >= 1:
        return True
    # Stable per-clip draw, independent of sampler order and resume point.
    draw = frame_seed(seed + 104729, sequence, f'{start}:{source}:{target}')
    return draw / 2**64 < fraction


class _MappedRadarFrameDataset(RadarFrameDataset):
    """Decode and validate once, then let the OS page in frame slices on demand."""

    def __init__(self, cache_root, split, memory_sequences, include_velocity, mapped_root, *, include_points=True):
        super().__init__(cache_root, split, 1, include_velocity, include_points=include_points)
        self.mapped_root = mapped_root / split
        self.mapped_root.mkdir()
        self.arrays = {}
        keys = ('features', 'translations', 'attributes', 'offsets', 'centers',
                'frame_indices', 'timestamps', 'joint_features', 'surface_features',
                'geometry_valid', 'region_features', 'global_features')
        for name in self.names:
            data = super()._load(name)
            path = self.mapped_root / f'{len(self.arrays)}.bin'
            layout = {}
            with path.open('wb') as stream:
                for key in keys:
                    if key in data:
                        array = data[key]
                        layout[key] = (array.shape, array.dtype, stream.tell())
                        array.tofile(stream)
            self.arrays[name] = (path, layout)
        self.loaded.clear()
        self.memory_sequences = max(1, memory_sequences)

    def _load(self, name):
        if name not in self.loaded:
            path, layout = self.arrays[name]
            mapped = np.memmap(path, mode='r', dtype=np.uint8)
            self.loaded[name] = {key: np.ndarray(shape, dtype, buffer=mapped, offset=offset)
                                 for key, (shape, dtype, offset) in layout.items()}
            if len(self.loaded) > self.memory_sequences:
                self.loaded.popitem(last=False)
        self.loaded.move_to_end(name)
        return self.loaded[name]


class RadarClipDataset(Dataset):
    def __init__(self, cache_root, split='train', *, frames=6, stride=1,
                 policy=None, seed=1234, voxel_m=.1, memory_sequences=8,
                 preload=False, include_velocity=False, context_frames=0, mapped_root=None,
                 budget_aug=None, include_points=True):
        if type(frames) is not int or frames < 1 or type(stride) is not int or stride < 1:
            raise ValueError('frames and stride must be positive integers')
        if not include_points and (include_velocity or budget_aug):
            raise ValueError('include_points=False cannot be combined with include_velocity or budget_aug')
        self.include_points = bool(include_points)
        if mapped_root is None:
            self.base = RadarFrameDataset(cache_root, split, memory_sequences, include_velocity,
                                          include_points=self.include_points)
        else:
            if preload:
                raise ValueError('mapped data and in-memory preload are mutually exclusive')
            self.base = _MappedRadarFrameDataset(cache_root, split, memory_sequences,
                                                 include_velocity, mapped_root,
                                                 include_points=self.include_points)
        self.index, self.root = self.base.index, self.base.root
        self.frames, self.policy = frames, policy or TierPolicy()
        if (type(context_frames) is not int or context_frames < 0
                or 0 < context_frames < self.index['window']+frames-1):
            raise ValueError('context_frames must be 0 or cover all per-frame windows')
        self.context_frames = context_frames
        left = (context_frames-frames)//2 if context_frames else 0
        right = context_frames-frames-left if context_frames else 0
        half = self.index['window']//2
        # The union of accepted, overlapping cached windows certifies continuity
        # and identity over the full context. No additional radar clouds are read.
        left_extension, right_extension = max(0, left-half), max(0, right-half)
        self.seed, self.voxel_m, self.stride = seed, voxel_m, stride
        if not np.isfinite(voxel_m) or voxel_m <= 0:
            raise ValueError('voxel_m must be positive')
        self.budget_aug = tuple(sorted(budget_aug or ()))
        if self.budget_aug and split != 'train':
            raise ValueError('budget augmentation is only supported for training')
        pairs = set()
        for source, target, fraction in self.budget_aug:
            if source not in self.policy.levels or target not in self.policy.levels:
                raise ValueError('budget augmentation levels must be configured count levels')
            if target >= source:
                raise ValueError('budget augmentation must lower the budget')
            if not 0 < fraction <= 1:
                raise ValueError('budget augmentation fraction must be in (0, 1]')
            if (source, target) in pairs:
                raise ValueError('duplicate budget augmentation pair')
            pairs.add((source, target))
        self.preloaded_bytes = self.base.preload() if preload else 0
        self.starts, self.clip_counts, self.sequence_names = [], [], []
        self.cumulative = []
        offset = 0
        for name in self.base.names:
            # Metadata only unless already preloaded; never decode geometry twice.
            data = self.base.loaded.get(name)
            handle = None
            if data is None:
                handle = np.load(self.root/self.index['sequences'][name]['file'], allow_pickle=False)
                data = handle
            try:
                centers = np.asarray(data['centers'])
                ids = np.asarray(data['frame_indices'])[centers]
                times = np.asarray(data['timestamps'])[centers]
                counts = np.diff(data['offsets'])[centers]
                if len(centers) != self.index['sequences'][name]['samples']:
                    raise ValueError(f'{name}: sample metadata mismatch')
                max_gap = self.index.get('max_gap_seconds', .25)
                links = ((np.diff(centers) == 1) & (np.diff(ids) == 1)
                         & (np.diff(times) > 0) & (np.diff(times) <= max_gap))
                # Accepted W>=3 windows already enforce a single identity.
                # For W=1 an explicit identity vector is required for F>1.
                if frames > 1 and self.index['window'] == 1:
                    if 'identities' not in data:
                        raise ValueError('multi-frame W=1 cache requires identities')
                    links &= np.diff(np.asarray(data['identities'])[centers]) == 0
                for start in range(0, len(centers)-frames+1, stride):
                    if start < left_extension or start+frames+right_extension > len(centers):
                        continue
                    if not np.isfinite(times[start:start+frames]).all():
                        continue
                    a, end = start-left_extension, start+frames+right_extension
                    if links[a:end-1].all():
                        self.starts.append(offset+start)
                        self.clip_counts.append(counts[start:start+frames].copy())
                        self.sequence_names.append(name)
                offset += len(centers)
                self.cumulative.append(len(self.starts))
            finally:
                if handle is not None:
                    handle.close()

        # Training-only budget augmentation: every clip keeps its default
        # variant, and lower-budget variants become additional samples. The
        # tier label stays the default assignment; budget, target, mask and
        # decoder conditioning follow the variant.
        self.default_tiers, self.default_budgets = [], []
        for counts in self.clip_counts:
            tier, budget = self.policy.assign(counts)
            self.default_tiers.append(tier)
            self.default_budgets.append(budget)
        self.sample_budgets = list(self.default_budgets)
        if self.budget_aug:
            self._expand_budget_variants()

    def _expand_budget_variants(self):
        starts, counts, names = [], [], []
        tiers, defaults, budgets = [], [], []
        sample_offsets = [0]
        for start, clip_counts, name, tier, budget in zip(
                self.starts, self.clip_counts, self.sequence_names,
                self.default_tiers, self.default_budgets):
            starts.append(start)
            counts.append(clip_counts)
            names.append(name)
            tiers.append(tier)
            defaults.append(budget)
            budgets.append(budget)
            for source, target, fraction in self.budget_aug:
                if source != budget or not _budget_variant_selected(
                        self.seed, name, start, source, target, fraction):
                    continue
                starts.append(start)
                counts.append(clip_counts)
                names.append(name)
                tiers.append(tier)
                defaults.append(budget)
                budgets.append(target)
            sample_offsets.append(len(starts))
        self.starts, self.clip_counts, self.sequence_names = starts, counts, names
        self.default_tiers, self.default_budgets, self.sample_budgets = tiers, defaults, budgets
        self.cumulative = [sample_offsets[end] for end in self.cumulative]

    def budget_distribution(self):
        values, counts = np.unique(np.asarray(self.sample_budgets, dtype=np.int64), return_counts=True)
        return {int(value): int(count) for value, count in zip(values, counts)}

    def __len__(self):
        return len(self.sample_budgets)

    def __getitem__(self, index):
        return self.clip_at_budget(index)

    def clip_at_budget(self, index, budget=None):
        """Resample the same raw clip at a configured budget for paired evaluation."""
        if not self.include_points and budget is not None:
            raise ValueError('Explicit budget resampling requires include_points=True')
        start = self.starts[index]
        items = [self.base[start+i] for i in range(self.frames)]
        keys = ('features', 'center', *MODEL_CONDITION_KEYS)
        clip = {k: torch.stack([x[k] for x in items]) for k in keys if k in items[0]}
        clip.update(sequence=items[0]['sequence'],
                    frame_index=torch.tensor([x['frame_index'] for x in items]))
        if self.include_points:
            budget = self.sample_budgets[index] if budget is None else budget
            if budget not in self.policy.levels:
                raise ValueError('budget must be a configured count level')
            budget = int(budget)
            raw_counts = np.asarray([int(x['counts']) for x in items])
            tier = self.default_tiers[index]
            clip.update(tier=torch.tensor(tier), budget=torch.tensor(budget),
                        tier_valid=torch.tensor(bool((raw_counts > 0).any())),
                        raw_counts=torch.tensor(raw_counts), raw_points=[x['points'] for x in items])
            points = torch.zeros(self.frames, budget, 3)
            row_indices = torch.full((self.frames, budget), -1, dtype=torch.long)
            counts = torch.tensor(np.where(raw_counts > 0, budget, 0))
            clip['artificial_repeat_fraction'] = torch.zeros(self.frames)
            clip['retained_observation_fraction'] = torch.zeros(self.frames)
            if self.base.include_velocity:
                clip['velocity'] = torch.zeros(self.frames, budget)
            for i, item in enumerate(items):
                world = item['points'].numpy() * self.index['normalization']['xyz_scale'] + item['center'].numpy()
                rows = canonical_indices(world, budget,
                    frame_seed(self.seed, item['sequence'], item['frame_index']), self.voxel_m)
                if len(rows):
                    points[i] = item['points'][rows]
                    row_indices[i] = torch.from_numpy(rows)
                    clip['artificial_repeat_fraction'][i] = 1 - len(np.unique(rows))/len(rows)
                    clip['retained_observation_fraction'][i] = len(np.unique(rows))/len(world)
                    if self.base.include_velocity:
                        clip['velocity'][i] = item['velocity'][rows]
            clip.update(points=points, counts=counts, source_rows=row_indices,
                        mask=torch.arange(budget)[None] < counts[:, None])
        # Preserve original timestamp precision, read from the same cached sequence.
        data = self.base._load(items[0]['sequence'])
        seq_id = bisect.bisect_right(self.base.cumulative, start)
        local = start - (self.base.cumulative[seq_id-1] if seq_id else 0)
        clip['timestamps'] = torch.from_numpy(np.asarray(
            data['timestamps'][data['centers'][local:local+self.frames]], dtype=np.float64).copy())
        if self.context_frames:
            left = (self.context_frames-self.frames)//2
            a = int(data['centers'][local])-left
            end = a+self.context_frames
            if a < 0 or end > len(data['features']):
                raise ValueError('accepted context exceeds cached sequence bounds')
            clip['context_features'] = torch.from_numpy(standardize_features(
                data['features'][a:end], self.index['normalization']).copy())
            clip['context_center'] = torch.from_numpy(data['translations'][a:end].copy())
            clip['context_frame_index'] = torch.from_numpy(data['frame_indices'][a:end].copy())
            clip['context_timestamps'] = torch.from_numpy(data['timestamps'][a:end].copy())
        return clip


def collate_clips(items):
    if not items:
        raise ValueError('empty clip batch')
    width = max(x['points'].shape[1] for x in items)
    batch = {}
    for key in items[0]:
        if key in ('sequence', 'raw_points', 'raw_velocity'):
            batch[key] = [x[key] for x in items]
        elif key in ('points', 'mask', 'source_rows', 'velocity'):
            shape = (len(items), items[0]['points'].shape[0], width)
            if key == 'points':
                shape += (3,)
            value = torch.full(shape, -1 if key == 'source_rows' else 0, dtype=items[0][key].dtype)
            for i, item in enumerate(items):
                value[i, :, :item[key].shape[1]] = item[key]
            batch[key] = value
        else:
            batch[key] = torch.stack([x[key] for x in items])
    return batch
