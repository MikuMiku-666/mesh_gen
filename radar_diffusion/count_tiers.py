"""V5 canonical point budgets, independent of the legacy raw-count protocol."""
from dataclasses import dataclass
import hashlib

import numpy as np
import torch


@dataclass(frozen=True)
class TierPolicy:
    levels: tuple[int, ...] = (32, 64, 128, 256)
    boundaries: tuple[float, ...] | None = None
    version: str = 'clip_median_tiers_v1'

    def __post_init__(self):
        object.__setattr__(self, 'levels', tuple(self.levels))
        if (not self.levels or any(type(k) is not int or k < 1 for k in self.levels)
                or tuple(sorted(set(self.levels))) != self.levels):
            raise ValueError('levels must be strictly increasing positive integers')
        edges = self.boundaries
        if edges is None:
            edges = tuple((a + b) / 2 for a, b in zip(self.levels, self.levels[1:]))
        edges = tuple(float(x) for x in edges)
        if (len(edges) != len(self.levels) - 1 or not np.isfinite(edges).all()
                or any(x <= 0 for x in edges) or tuple(sorted(set(edges))) != edges):
            raise ValueError('boundaries must be positive, strictly increasing, with len(levels)-1 entries')
        object.__setattr__(self, 'boundaries', edges)
        if self.version != 'clip_median_tiers_v1':
            raise ValueError('unsupported tier protocol version')

    def assign(self, counts):
        counts = np.asarray(counts)
        if counts.ndim != 1 or not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError('counts must be a finite nonnegative clip vector')
        positive = counts[counts > 0]
        # An all-empty clip has no tier supervision; its presence targets remain zero.
        median = float(np.median(positive)) if len(positive) else 0.
        tier = int(np.searchsorted(self.boundaries, median, side='left'))
        return tier, self.levels[tier]


def frame_seed(seed, sequence, frame_index):
    digest = hashlib.sha256(f'{seed}/{sequence}/{frame_index}'.encode()).digest()
    return int.from_bytes(digest[:8], 'little')


def canonical_indices(world_points, budget, seed, voxel_m=.1):
    """Mass-proportional systematic downsampling; balanced row repetition up.

    Grid cells are contiguous in rank order, so each cell receives floor/ceil
    of its proportional budget. Real coincident rows remain separate returns.
    No new XYZ locations are invented. The returned indices track duplicates.
    """
    points = np.asarray(world_points)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or type(budget) is not int or budget < 1 or not np.isfinite(voxel_m) or voxel_m <= 0):
        raise ValueError('finite [N,3] points, positive budget and voxel_m required')
    n = len(points)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if n > budget:
        cells = np.floor(points / voxel_m).astype(np.int64)
        order = np.lexsort((rng.random(n), cells[:, 2], cells[:, 1], cells[:, 0]))
        ranks = np.floor((np.arange(budget) + rng.random()) * n / budget).astype(np.int64)
        result = order[ranks]
    else:
        repeats, extra = divmod(budget, n)
        result = np.concatenate((np.tile(np.arange(n), repeats), rng.permutation(n)[:extra]))
    return result[rng.permutation(len(result))]


def allocation_metrics(logits, targets, valid, sampled=None):
    """Clip tier decisions, not MAE against unquantized radar cardinality."""
    probabilities = logits.detach().double().softmax(-1).cpu()
    targets, valid = targets.detach().cpu(), valid.detach().cpu().bool()
    p, y = probabilities[valid], targets[valid]
    n, classes = len(y), logits.shape[-1]
    if not n:
        return dict(clips=0, accuracy=None, nll=None, brier=None, confusion=None)
    predicted = p.argmax(-1)
    confusion = torch.bincount(y * classes + predicted, minlength=classes**2).reshape(classes, classes)
    target_mass = torch.bincount(y, minlength=classes).double() / n
    result = dict(clips=n, accuracy=float((predicted == y).double().mean()),
                  nll=float(-p[torch.arange(n), y].clamp_min(1e-15).log().mean()),
                  brier=float((p - torch.nn.functional.one_hot(y, classes)).square().sum(-1).mean()),
                  lower_tier_rate=float((predicted < y).double().mean()),
                  higher_tier_rate=float((predicted > y).double().mean()),
                  within_one_tier_rate=float(((predicted-y).abs() <= 1).double().mean()),
                  probability_mass_tv=float(.5 * (p.mean(0) - target_mass).abs().sum()),
                  target_distribution=target_mass.tolist(), predicted_distribution=p.mean(0).tolist(),
                  confusion=confusion.tolist())
    if sampled is not None:
        chosen = sampled.detach().cpu()[valid]
        result.update(sampled_accuracy=float((chosen == y).double().mean()),
                      sampled_lower_tier_rate=float((chosen < y).double().mean()),
                      sampled_higher_tier_rate=float((chosen > y).double().mean()))
    return result
