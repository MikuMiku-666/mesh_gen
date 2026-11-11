"""Noise-gated local geometric attention for V4 point-set diffusion."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .model_v2 import _InducedGeometryBlock


class LocalGeometryBlock(_InducedGeometryBlock):
    """V2/V3 induced and geometry cross-attention plus local point attention.

    Neighbor search uses detached coordinates and is performed in query chunks,
    so it stores at most ``batch * chunk_size * points`` distances. Relative
    coordinates are gathered from the original tensor afterward, keeping the
    geometric encoding differentiable. Padding is never eligible as a neighbor,
    and only the query's own slot is excluded (coincident returns remain).
    """

    def __init__(
        self,
        width: int,
        heads: int,
        inducing: int,
        geometry_bias: bool,
        local_neighbors: int,
        local_chunk_size: int,
        local_gate_power: float,
    ) -> None:
        super().__init__(width, heads, inducing, geometry_bias)
        self.local_neighbors = local_neighbors
        self.local_chunk_size = local_chunk_size
        self.local_gate_power = local_gate_power
        self.local_head_width = width // heads

        self.local_norm = nn.LayerNorm(width)
        self.local_query = nn.Linear(width, width)
        self.local_key = nn.Linear(width, width)
        self.local_value = nn.Linear(width, width)
        self.relative_encoder = nn.Sequential(
            nn.Linear(4, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        # No output bias means a point with no valid neighbors gets exactly no
        # local update, even before its mask is applied.
        self.local_output = nn.Linear(width, width, bias=False)

    def _local_parameter_zero(self, reference: Tensor) -> Tensor:
        """Connect local parameters on empty/singleton batches for DDP safety."""
        dependency = reference.new_zeros(())
        for module in (
            self.local_norm,
            self.local_query,
            self.local_key,
            self.local_value,
            self.relative_encoder,
            self.local_output,
        ):
            for parameter in module.parameters():
                dependency = dependency + parameter.sum().to(reference.dtype) * 0.0
        return dependency

    def _chunk_knn(
        self,
        noisy_points: Tensor,
        mask: Tensor,
        start: int,
        stop: int,
        k: int,
    ) -> tuple[Tensor, Tensor]:
        """Return padded KNN indices and validity for one query chunk."""
        batch, n_points, _ = noisy_points.shape
        with torch.no_grad():
            # Keep selection detached and float32, independent of autocast;
            # encoded relatives below retain the caller's dtype and gradients.
            coordinates = noisy_points.detach().to(dtype=torch.float32)
            distances = torch.cdist(coordinates[:, start:stop], coordinates)
            distances = distances.masked_fill(~mask[:, None, :], float("inf"))
            query_slots = torch.arange(start, stop, device=noisy_points.device)
            all_slots = torch.arange(n_points, device=noisy_points.device)
            distances = distances.masked_fill(
                query_slots[None, :, None] == all_slots[None, None, :], float("inf")
            )
            nearest_distances, indices = distances.topk(k, dim=-1, largest=False)
            query_valid = mask[:, start:stop, None]
            neighbor_valid = query_valid & torch.isfinite(nearest_distances)
        return indices, neighbor_valid

    def _local_attention(
        self,
        points: Tensor,
        mask: Tensor,
        noisy_points: Tensor,
    ) -> Tensor:
        batch, n_points, width = points.shape
        k = min(self.local_neighbors, max(n_points - 1, 0))
        if n_points == 0 or k == 0:
            return points.new_zeros(points.shape)

        normalized = self.local_norm(points.masked_fill(~mask.unsqueeze(-1), 0.0))
        updates = []
        for start in range(0, n_points, self.local_chunk_size):
            stop = min(start + self.local_chunk_size, n_points)
            indices, neighbor_valid = self._chunk_knn(
                noisy_points, mask, start, stop, k
            )
            chunk_points = stop - start
            flat_indices = indices.reshape(batch, -1)
            gathered_features = normalized.gather(
                1, flat_indices.unsqueeze(-1).expand(-1, -1, width)
            ).reshape(batch, chunk_points, k, width)
            gathered_xyz = noisy_points.gather(
                1, flat_indices.unsqueeze(-1).expand(-1, -1, 3)
            ).reshape(batch, chunk_points, k, 3)

            relative_xyz = gathered_xyz - noisy_points[:, start:stop, None, :]
            relative_distance = torch.linalg.vector_norm(
                relative_xyz, dim=-1, keepdim=True
            )
            relative = torch.cat((relative_xyz, relative_distance), dim=-1)
            edge_features = self.relative_encoder(relative)

            query = self.local_query(normalized[:, start:stop]).reshape(
                batch, chunk_points, self.heads, self.local_head_width
            )
            key = (
                self.local_key(gathered_features) + edge_features
            ).reshape(batch, chunk_points, k, self.heads, self.local_head_width)
            value = (
                self.local_value(gathered_features) + edge_features
            ).reshape(batch, chunk_points, k, self.heads, self.local_head_width)

            logits = torch.einsum("bchd,bckhd->bchk", query, key)
            logits = logits / math.sqrt(self.local_head_width)
            logits = logits.masked_fill(
                ~neighbor_valid[:, :, None, :], torch.finfo(logits.dtype).min
            )
            weights = torch.softmax(logits, dim=-1)
            weights = weights * neighbor_valid[:, :, None, :].to(weights.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
                torch.finfo(weights.dtype).tiny
            )
            context = torch.einsum("bchk,bckhd->bchd", weights, value)
            context = context.reshape(batch, chunk_points, width)
            update = self.local_output(context)
            update = update * neighbor_valid.any(dim=-1, keepdim=True).to(update.dtype)
            updates.append(update)
        return torch.cat(updates, dim=1)

    def forward(
        self,
        points: Tensor,
        mask: Tensor,
        condition: Tensor,
        geometry_tokens: Tensor,
        anchors: Tensor,
        noisy_points: Tensor,
        alpha_bar: Tensor,
    ) -> Tensor:
        safe_noisy_points = noisy_points.masked_fill(~mask.unsqueeze(-1), 0.0)
        base = super().forward(
            points,
            mask,
            condition,
            geometry_tokens,
            anchors,
            safe_noisy_points,
            alpha_bar,
        )
        if base.shape[1] <= 1:
            # KNN/attention has no neighbor edge at these cardinalities. Keep
            # every added parameter in the autograd graph for DDP, without
            # launching per-parameter reductions on normal multi-point frames.
            return (base + self._local_parameter_zero(base)).masked_fill(
                ~mask.unsqueeze(-1), 0.0
            )

        local_update = self._local_attention(base, mask, safe_noisy_points)
        gate = alpha_bar.to(dtype=base.dtype).clamp(0.0, 1.0).pow(
            self.local_gate_power
        ).view(base.shape[0], 1, 1)
        result = base + gate * local_update
        return result.masked_fill(~mask.unsqueeze(-1), 0.0)
