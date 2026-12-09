"""RD query sets and one-to-one direction labels from the measured XYZV cache."""

import bisect

import numpy as np
import torch

from .data_v5 import RadarClipDataset
from .fmcw import RANGE_STEP, VELOCITY_STEP
from .rd_init import PairedRDClips, RD_DOPPLER_BINS, RD_RANGE_BINS, RD_TOTAL_CELLS, RD_ZERO_DOPPLER


RD_NEIGHBOR_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def aligned_points(attributes, origin, expected_cells):
    """Recreate the sparse GT cell ordering while keeping each source point."""
    points = np.asarray(attributes, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite raw XYZV point')
    points = points[(points != 0).any(axis=-1)]
    relative = points[:, :3] - origin
    ranges = np.linalg.norm(relative, axis=-1)
    r = np.rint(ranges / RANGE_STEP).astype(np.int64)
    v = np.rint(points[:, 3] / VELOCITY_STEP + RD_ZERO_DOPPLER).astype(np.int64)
    inside = (r >= 0) & (r < RD_RANGE_BINS) & (v >= 0) & (v < RD_DOPPLER_BINS)
    ids = r[inside] * RD_DOPPLER_BINS + v[inside]
    order = np.argsort(ids)
    if not np.array_equal(ids[order], expected_cells):
        raise ValueError('Raw XYZV rows and cached GT cells are not in one-to-one correspondence')
    if np.any(relative[inside, 2] >= 0) or np.any(ranges[inside] <= 0):
        raise ValueError('Expected measured directions in the radar lower hemisphere')
    return points[inside][order].astype(np.float32)


def _aligned_frame(raw, rd, pos, name):
    g0, g1 = rd['gt_offsets'][pos:pos + 2]
    p0, p1 = raw['offsets'][pos:pos + 2]
    try:
        return aligned_points(raw['attributes'][p0:p1], rd['radar_origin_m'], rd['gt_cells'][g0:g1])
    except ValueError as error:
        raise ValueError(f'{name}, frame {rd["frame_indices"][pos]}: {error}') from error


class RDAngleClips(PairedRDClips):
    def __init__(self, cache, rd_cache, split, config, *, seed, stride, preload=True,
                 allow_partial=False, preload_targets=False):
        clips = RadarClipDataset(cache, split, frames=config.clip_frames, stride=stride,
                                 seed=seed, preload=preload, memory_sequences=16,
                                 context_frames=config.context_frames, include_points=False)
        super().__init__(clips, rd_cache, preload=preload, memory_sequences=16,
                         allow_partial=allow_partial, include_anchors=True, include_rd_gt=False)
        self.target_cache = {}
        self.target_cache_bytes = 0
        if preload_targets:
            for name in self.identities:
                rd = self._load_rd(name)
                raw = self.clips.base._load(name)
                xyzv = np.zeros((len(rd['gt_cells']), 4), dtype=np.float32)
                for pos in rd['centers'][rd['gt_valid'][rd['centers']]]:
                    g0, g1 = rd['gt_offsets'][pos:pos + 2]
                    xyzv[g0:g1] = _aligned_frame(raw, rd, pos, name)
                ids = torch.from_numpy(rd['gt_cells'].astype(np.int64))
                self.target_cache[name] = ids, torch.from_numpy(xyzv)
                self.target_cache_bytes += ids.numel() * ids.element_size() + xyzv.nbytes
            self.preloaded_bytes += self.target_cache_bytes

    def __getitem__(self, index):
        clip = super().__getitem__(index)
        name = clip['sequence']
        rd = self._load_rd(name)
        cached = self.target_cache.get(name)
        raw = None if cached is not None else self.clips.base._load(name)
        start = self.clips.starts[int(self.indices[index])]
        seq = bisect.bisect_right(self.clips.base.cumulative, start)
        start -= self.clips.base.cumulative[seq - 1] if seq else 0
        positions = rd['centers'][start:start + self.clips.frames]
        gt_ids, gt_xyzv = [], []
        for pos in positions:
            g0, g1 = rd['gt_offsets'][pos:pos + 2]
            if cached is not None:
                gt_ids.append(cached[0][g0:g1].clone())
                gt_xyzv.append(cached[1][g0:g1].clone())
            else:
                gt_ids.append(torch.from_numpy(rd['gt_cells'][g0:g1].astype(np.int64)))
                gt_xyzv.append(torch.from_numpy(_aligned_frame(raw, rd, pos, name)))
        keep = ('features', 'context_features', 'joint_features', 'surface_features', 'physics_region_features',
                'physics_global_features', 'center', 'radar_origin', 'rd_init', 'rd_init_cells',
                'rd_init_anchors', 'sequence', 'frame_index')
        return {k: clip[k] for k in keep if k in clip} | {'gt_ids': gt_ids, 'gt_xyzv': gt_xyzv}


def collate_angles(items):
    batch = {'sequence': [item['sequence'] for item in items]}
    for key, value in items[0].items():
        if isinstance(value, torch.Tensor):
            batch[key] = torch.stack([item[key] for item in items])
    for ids, values in (('gt_ids', 'gt_xyzv'), ('rd_init_cells', 'rd_init_anchors')):
        width = max(1, max(len(frame) for item in items for frame in item[ids]))
        shape = (len(items), len(items[0][ids]), width)
        batch[ids] = torch.full(shape, RD_TOTAL_CELLS, dtype=torch.long)
        batch[values] = torch.zeros((*shape, 4))
        for b, item in enumerate(items):
            for f, (frame_ids, frame_data) in enumerate(zip(item[ids], item[values])):
                batch[ids][b, f, :len(frame_ids)] = frame_ids
                batch[values][b, f, :len(frame_ids)] = frame_data
    return batch


def pack_query_cells(mask):
    mask = mask.flatten(-2)
    width = max(1, int(mask.sum(-1).max()))
    ids = torch.arange(RD_TOTAL_CELLS, device=mask.device)
    return torch.where(mask, ids, RD_TOTAL_CELLS).topk(width, largest=False).values


def _lookup_cell_indices(ids, queries):
    loc = torch.searchsorted(ids.contiguous(), queries.contiguous()).clamp_max(ids.shape[-1] - 1)
    known = (ids.gather(-1, loc) == queries) & (queries < RD_TOTAL_CELLS)
    return loc, known


def lookup_cells(ids, values, queries):
    """Gather sorted sparse rows, supplying zeros and a mask for misses."""
    loc, known = _lookup_cell_indices(ids, queries)
    rows = values.gather(-2, loc[..., None].expand(*loc.shape, values.shape[-1]))
    return rows.masked_fill(~known[..., None], 0), known


def match_angle_targets(queries, gt_ids, gt_xyzv):
    """Reserve exact matches, then assign unused adjacent GT cells one-to-one."""
    loc, exact = _lookup_cell_indices(gt_ids, queries)
    missing = gt_ids.shape[-1]
    matched = loc.masked_fill(~exact, missing)
    used = torch.zeros_like(gt_ids)
    used.scatter_add_(-1, loc, exact.long())
    row, col = queries // RD_DOPPLER_BINS, queries % RD_DOPPLER_BINS
    for dr, dv in RD_NEIGHBOR_OFFSETS:
        r, v = row + dr, col + dv
        inside = ((queries < RD_TOTAL_CELLS) & (r >= 0) & (r < RD_RANGE_BINS)
                  & (v >= 0) & (v < RD_DOPPLER_BINS))
        neighbor = (r * RD_DOPPLER_BINS + v).masked_fill(~inside, RD_TOTAL_CELLS)
        loc, found = _lookup_cell_indices(gt_ids, neighbor)
        take = (matched == missing) & found & (used.gather(-1, loc) == 0)
        # A fixed offset maps distinct queries to distinct GT cells.
        matched = torch.where(take, loc, matched)
        used.scatter_add_(-1, loc, take.long())
    valid = matched != missing
    xyz = gt_xyzv[..., :3].gather(-2, matched.clamp_max(missing - 1)[..., None].expand(*matched.shape, 3))
    return xyz.masked_fill(~valid[..., None], 0), valid, exact
