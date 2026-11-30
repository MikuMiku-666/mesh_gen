"""Paired simulated-radar to measured-radar transport with an XYZV codec."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .data import read_radar_csv
from .ptv2_encoder import RadarPTv2Encoder


RF_POINTS = 128


class PairedClips(Dataset):
    """Join simulator outputs with codec clips by sequence, frame and timestamp."""

    def __init__(self, clips, rf_root, *, allow_partial=False):
        self.clips = clips
        self.source = {}
        self.identities = {}
        for name in clips.base.names:
            path = Path(rf_root) / name
            required = [path / item for item in ('points.csv', 'frames.jsonl', 'config.json')]
            if not path.exists() and allow_partial:
                continue
            if not all(item.is_file() for item in required):
                raise ValueError(f'Incomplete simulator export: {path}')
            config = json.loads(required[2].read_text(encoding='utf-8'))
            if not config.get('smpl') or config.get('raw') or config.get('rd_top_k') != RF_POINTS:
                raise ValueError(f'Expected a synthetic CFAR Top-{RF_POINTS} export: {path}')
            attributes, offsets, times, valid, errors = read_radar_csv(required[0])
            records = [json.loads(line) for line in required[1].read_text(encoding='utf-8').splitlines()]
            frames = np.asarray([r['frame'] for r in records], dtype=np.int64)
            if (errors or not len(frames) or len(frames) != len(times) or not valid.all()
                    or not np.all(np.diff(frames) == 1) or frames[0] < 0
                    or not np.array_equal(times, [float(r['timestamp']) for r in records])
                    or config.get('emitted_frames') != len(frames)):
                raise ValueError(f'Invalid or unaligned simulator export: {path}')
            points = torch.zeros(len(frames), RF_POINTS, 4)
            mask = torch.zeros(len(frames), RF_POINTS, dtype=torch.bool)
            for i, record in enumerate(records):
                rows = attributes[offsets[i]:offsets[i + 1]]
                if len(rows) == 1 and not rows.any():
                    rows = rows[:0]  # fmcw_cli's explicit empty-frame placeholder.
                if len(rows) != record['point_count'] or len(rows) > RF_POINTS:
                    raise ValueError(f'Simulator point count mismatch: {path}, frame {frames[i]}')
                points[i, :len(rows)] = torch.from_numpy(rows)
                mask[i, :len(rows)] = True
            self.source[name] = (int(frames[0]), times, points, mask)
            self.identities[name] = [
                _file_hash(item) for item in required
            ]

        # Check the join once using the same accepted frame indices that build the codec clips.
        eligible = np.zeros(len(clips), dtype=bool)
        base_offset = 0
        for seq_id, name in enumerate(clips.base.names):
            lo = clips.cumulative[seq_id - 1] if seq_id else 0
            hi = clips.cumulative[seq_id]
            if name in self.source:
                first, times, _, _ = self.source[name]
                meta = clips.index['sequences'][name]
                with np.load(clips.root / meta['file'], allow_pickle=False) as frame_data:
                    centers = frame_data['centers']
                    indices = frame_data['frame_indices'][centers] - first
                    observed = frame_data['timestamps'][centers]
                covered = (indices >= 0) & (indices < len(times))
                if not np.array_equal(observed[covered], times[indices[covered]]):
                    raise ValueError(f'Simulator timestamps disagree with the radar cache: {name}')
                starts = np.asarray(clips.starts[lo:hi], dtype=np.int64) - base_offset
                count = np.r_[0, np.cumsum(covered)]
                eligible[lo:hi] = count[starts + clips.frames] - count[starts] == clips.frames
            base_offset = clips.base.cumulative[seq_id]
        if not allow_partial and not eligible.all():
            index = int(np.flatnonzero(~eligible)[0])
            raise ValueError(f'Missing simulator frames for codec clips in {clips.sequence_names[index]}')
        self.indices = np.flatnonzero(eligible)
        self.sequence_names = [clips.sequence_names[i] for i in self.indices]
        if not len(self.indices):
            raise ValueError('No paired clips for this split')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        clip = self.clips[int(self.indices[index])]
        first, _, points, mask = self.source[clip['sequence']]
        ids = clip['frame_index'] - first
        rf = points[ids]
        valid = mask[ids]
        xyz = (rf[..., :3] - clip['center'][:, None]) / self.clips.index['normalization']['xyz_scale']
        clip['rf_xyzv'] = torch.cat((xyz, rf[..., 3:]), dim=-1).masked_fill(~valid[..., None], 0)
        clip['rf_mask'] = valid
        return clip


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _masked_pool(features, valid):
    count = valid.sum(-1, keepdim=True)
    mean = features.masked_fill(~valid[..., None], 0).sum(-2) / count.clamp_min(1)
    maximum = features.masked_fill(~valid[..., None], torch.finfo(features.dtype).min).amax(-2)
    return mean, maximum.masked_fill(count == 0, 0)


class SimulatedPointEncoder(nn.Module):
    """Encode simulated XYZV into the frozen measured codec's vector space."""

    def __init__(self, config):
        super().__init__()
        self.points = RadarPTv2Encoder(config.point_width, config.point_groups, config.point_depths,
                                       config.neighbours, [s / config.xyz_scale for s in config.grid_sizes_m],
                                       input_dim=4)
        self.project = nn.Sequential(
            nn.Linear(6 * config.point_width + config.width, config.width),
            nn.LayerNorm(config.width), nn.SiLU(), nn.Linear(config.width, config.vector_dim))

    def forward(self, rf, valid, smpl):
        batch, frames = valid.shape[:2]
        points = rf.flatten(0, 1)
        levels = self.points(points[..., :3], valid.flatten(0, 1), attributes=points[..., 3:])
        pooled = [feature for _, features, mask in levels for feature in _masked_pool(features, mask)]
        tokens = torch.cat(pooled, dim=-1).unflatten(0, (batch, frames))
        return self.project(torch.cat((tokens, smpl), dim=-1)).masked_fill(~valid.any(-1)[..., None], 0)


class LatentFlow(nn.Module):
    """A temporal vector field with simulated XYZV and SMPL context."""

    def __init__(self, config, width=256, heads=8, depth=4, *,
                 source_encoder='ptv2', smpl_conditioning='pooled'):
        super().__init__()
        self.source_kind = source_encoder
        if source_encoder == 'rd_2d':
            from .rd_flow_encoder import RDProbabilityEncoder
            self.source_encoder = RDProbabilityEncoder(config.vector_dim, width, config.width)
            self.context_in = nn.Linear(width + config.width + config.vector_dim + 1, width)
        else:
            self.source_encoder = SimulatedPointEncoder(config) if source_encoder == 'ptv2' else None
            self.rf_points = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width))
            self.context_in = nn.Linear(2 * width + config.width + config.vector_dim + 1, width)
        self.frame_position = nn.Parameter(torch.empty(config.clip_frames, width))
        nn.init.normal_(self.frame_position, std=.02)
        self.context = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0, batch_first=True, norm_first=True),
            1, enable_nested_tensor=False)
        self.budget = nn.Embedding(len(config.count_levels), width)
        self.count = nn.Linear(width, len(config.count_levels))
        self.presence = nn.Linear(width, 1)
        self.time_in = nn.Sequential(nn.Linear(16, width), nn.SiLU(), nn.Linear(width, width))
        self.register_buffer('frequencies', torch.pi * 2 ** torch.linspace(0, 6, 8), persistent=False)
        self.latent_in = nn.Linear(config.vector_dim, width)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0, batch_first=True, norm_first=True),
            depth, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, config.vector_dim))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.smpl_attention = None
        if smpl_conditioning == 'cross_attention':
            self.smpl_projection = nn.Linear(config.width, width)
            self.smpl_slot_projection = nn.Linear(16, width, bias=False)
            self.smpl_query_norm = nn.LayerNorm(width)
            self.smpl_attention = nn.MultiheadAttention(width, heads, batch_first=True)
            self.register_buffer('smpl_frequencies', 10 ** torch.linspace(0, -4, 8), persistent=False)

    def conditions(self, anchor, rf, valid, smpl):
        features = self.rf_points(rf)
        count = valid.sum(-1, keepdim=True)
        mean, maximum = _masked_pool(features, valid)
        return self._context(torch.cat((anchor, mean, maximum, smpl, count.log1p()), dim=-1))

    def rd_conditions(self, probability, smpl):
        anchor, descriptor, mass = self.source_encoder(probability, smpl)
        context, count, presence = self._context(torch.cat((anchor, descriptor, smpl, mass), dim=-1))
        return anchor, context, count, presence

    def _context(self, inputs):
        context = self.context(self.context_in(inputs) + self.frame_position)
        return context, self.count(context.mean(1)), self.presence(context).squeeze(-1)

    def smpl_memory(self, tokens):
        if tokens is None:
            return None
        positions = torch.arange(tokens.shape[-2], device=tokens.device, dtype=torch.float32)
        phase = positions[:, None] * self.smpl_frequencies
        slots = self.smpl_slot_projection(torch.cat((phase.sin(), phase.cos()), dim=-1))
        return (self.smpl_projection(tokens) + slots).flatten(0, 1)

    def forward(self, latent, t, context, tier, presence, *, smpl_memory=None):
        phase = t[:, None].float() * self.frequencies
        time = self.time_in(torch.cat((phase.sin(), phase.cos()), dim=-1))
        tokens = self.latent_in(latent) + context + (time + self.budget(tier))[:, None]
        if self.smpl_attention is not None:
            if smpl_memory is None:
                raise ValueError('Cross-attention requires the unpooled SMPL conditions')
            query = self.smpl_query_norm(tokens).flatten(0, 1).unsqueeze(1)
            attended, _ = self.smpl_attention(query, smpl_memory, smpl_memory, need_weights=False)
            tokens = tokens + attended.reshape_as(tokens)
        return self.out(self.blocks(tokens)).masked_fill(~presence[..., None], 0)

    def integrate(self, anchor, context, tier, presence, steps, *, smpl_memory=None):
        latent = anchor.masked_fill(~presence[..., None], 0)
        h = 1 / steps
        for i in range(steps):
            t = latent.new_full((len(latent),), i * h)
            a = self(latent, t, context, tier, presence, smpl_memory=smpl_memory)
            b = self(latent + h * a, t + h, context, tier, presence, smpl_memory=smpl_memory)
            latent = latent + (.5 * h) * (a + b)
        return latent


def source_conditions(codec, batch, *, source_encoder=None, return_tokens=False):
    rf, valid = batch['rf_xyzv'], batch['rf_mask']
    with torch.no_grad():
        tokens = codec.condition(batch)
        smpl = tokens.mean(-2)
        if source_encoder is None:
            xyz_batch = batch | {'points': rf[..., :3], 'mask': valid}
            anchor = codec.encode_latent(xyz_batch)
    if source_encoder is not None:
        anchor = source_encoder(rf, valid, smpl)
    return (anchor, smpl, tokens) if return_tokens else (anchor, smpl)
