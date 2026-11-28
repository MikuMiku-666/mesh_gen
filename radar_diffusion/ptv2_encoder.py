"""Three-stage Point Transformer V2 encoder with native PyTorch operations."""

import torch
from torch import nn


def _grid_pool(xyz, features, mask, size):
    # PTv2 pools mean coordinates and max features within each occupied grid cell.
    rows, points = mask.nonzero(as_tuple=True)
    if rows.numel() == 0:
        return xyz[:, :1], features[:, :1], mask[:, :1]
    origin = xyz.masked_fill(~mask[..., None], torch.inf).amin(1)
    cells = ((xyz[rows, points] - origin[rows]) / size).floor().long()
    keys = torch.cat((rows[:, None], cells), dim=1)
    cells, inverse, counts = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
    coordinates = xyz.new_zeros(len(cells), 3).index_add(0, inverse, xyz[rows, points])
    coordinates = coordinates / counts[:, None]
    selected = features[rows, points]
    pooled = features.new_full((len(cells), features.shape[-1]), -torch.inf)
    pooled = pooled.scatter_reduce(0, inverse[:, None].expand_as(selected), selected, reduce='amax')

    frame = cells[:, 0]
    frame_counts = torch.bincount(frame, minlength=len(xyz))
    width = int(frame_counts.max().item())
    starts = frame_counts.cumsum(0) - frame_counts
    order = frame.argsort(stable=True)
    slots = torch.arange(len(cells), device=xyz.device) - starts[frame[order]]
    out_xyz = xyz.new_zeros(len(xyz), width, 3)
    out_features = features.new_zeros(len(xyz), width, features.shape[-1])
    out_xyz[frame[order], slots] = coordinates[order]
    out_features[frame[order], slots] = pooled[order]
    return out_xyz, out_features, torch.arange(width, device=xyz.device) < frame_counts[:, None]


class _VectorAttention(nn.Module):
    def __init__(self, width, groups):
        super().__init__()
        self.groups = groups
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.position = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, 2 * width))
        self.group_weight = nn.Parameter(torch.full((width,), (width // groups) ** -0.5))
        self.weight = nn.Sequential(nn.LayerNorm(groups), nn.SiLU(), nn.Linear(groups, groups))
        self.project = nn.Linear(width, width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
                                 nn.Linear(2 * width, width))

    def forward(self, features, rows, neighbours, relative, edge_mask, valid):
        query, key, value = self.qkv(self.norm(features)).chunk(3, dim=-1)
        scale, bias = self.position(relative).chunk(2, dim=-1)
        relation = (key[rows, neighbours] - query[:, :, None]) * scale + bias
        relation = (relation * self.group_weight).unflatten(-1, (self.groups, -1)).sum(-1)
        logits = self.weight(relation).float().masked_fill(~edge_mask, torch.finfo(torch.float32).min)
        weights = logits.softmax(dim=2).masked_fill(~edge_mask, 0)
        values = (value[rows, neighbours] + bias).unflatten(-1, (self.groups, -1))
        attended = (values.float() * weights[..., None]).sum(2).flatten(-2).to(features.dtype)
        features = features + self.project(attended)
        return (features + self.ffn(features)).masked_fill(~valid[..., None], 0)


class _Stage(nn.Module):
    def __init__(self, width, groups, depth, neighbours):
        super().__init__()
        self.neighbours = neighbours
        self.blocks = nn.ModuleList(_VectorAttention(width, groups) for _ in range(depth))

    def forward(self, xyz, features, valid):
        with torch.no_grad():
            distance = torch.cdist(xyz, xyz).masked_fill(~valid[:, None], torch.inf)
            count = min(self.neighbours, xyz.shape[1])
            neighbours = distance.topk(count, largest=False).indices
            rows = torch.arange(len(xyz), device=xyz.device)[:, None, None]
            relative = xyz[rows, neighbours] - xyz[:, :, None]
            edge_mask = (valid[rows, neighbours] & valid[:, :, None])[..., None]
        for block in self.blocks:
            features = block(features, rows, neighbours, relative, edge_mask, valid)
        return features


class RadarPTv2Encoder(nn.Module):
    """Return coordinates, features and masks after each of three PTv2 stages."""

    def __init__(self, width, groups, depths, neighbours, grid_sizes, *, input_dim=3):
        super().__init__()
        self.grid_sizes = grid_sizes
        self.stem = nn.Linear(input_dim, width)
        self.stem_attention = _Stage(width, groups, 1, neighbours)
        self.projections = nn.ModuleList(nn.Linear(width, width) for _ in depths)
        self.stages = nn.ModuleList(_Stage(width, groups, depth, neighbours) for depth in depths)

    def forward(self, xyz, valid, *, attributes=None):
        xyz = xyz.float().masked_fill(~valid[..., None], 0)
        inputs = xyz if attributes is None else torch.cat((
            xyz, attributes.float().masked_fill(~valid[..., None], 0)), dim=-1)
        features = self.stem_attention(xyz, self.stem(inputs), valid)
        levels = []
        for size, project, stage in zip(self.grid_sizes, self.projections, self.stages, strict=True):
            xyz, features, valid = _grid_pool(xyz, project(features), valid, size)
            features = stage(xyz, features, valid)
            levels.append((xyz, features, valid))
        return levels
