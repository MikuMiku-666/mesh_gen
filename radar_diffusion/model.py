"""Single-frame, variable-cardinality conditional point-cloud diffusion."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    feature_dim: int
    window: int = 15
    width: int = 128
    blocks: int = 4
    heads: int = 4
    inducing: int = 16
    max_points: int = 1024
    diffusion_steps: int = 1000

    def __post_init__(self) -> None:
        if self.feature_dim < 1:
            raise ValueError("feature_dim must be positive")
        if self.window < 1:
            raise ValueError("window must be positive")
        if self.width < 1 or self.blocks < 1 or self.heads < 1 or self.inducing < 1:
            raise ValueError("width, blocks, heads, and inducing must be positive")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.max_points < 1:
            raise ValueError("max_points must be positive")
        if self.diffusion_steps < 1:
            raise ValueError("diffusion_steps must be positive")


class _InducedSetBlock(nn.Module):
    """Permutation-equivariant point interaction through learned inducing tokens."""

    def __init__(self, width: int, heads: int, inducing: int) -> None:
        super().__init__()
        self.inducing_tokens = nn.Parameter(torch.randn(inducing, width) * (width**-0.5))
        self.point_to_inducing = nn.MultiheadAttention(width, heads, batch_first=True)
        self.inducing_to_point = nn.MultiheadAttention(width, heads, batch_first=True)
        self.inducing_norm = nn.LayerNorm(width)
        self.point_norm = nn.LayerNorm(width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.SiLU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, points: Tensor, mask: Tensor) -> Tensor:
        batch, n_points, width = points.shape
        if n_points == 0:
            return points

        valid = mask.any(dim=1)
        safe_points = points.masked_fill(~mask.unsqueeze(-1), 0.0)
        key_padding_mask = ~mask
        empty_rows = ~valid
        # MultiheadAttention's all-masked softmax is undefined. Give empty rows
        # one zero-valued dummy key, then explicitly clear their set summary.
        if bool(empty_rows.any()):
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[empty_rows, 0] = False

        inducing = self.inducing_tokens.unsqueeze(0).expand(batch, -1, -1)
        summary_update, _ = self.point_to_inducing(
            inducing,
            safe_points,
            safe_points,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        summary = self.inducing_norm(inducing + summary_update)
        summary = summary.masked_fill(empty_rows[:, None, None], 0.0)

        point_update, _ = self.inducing_to_point(
            self.point_norm(safe_points), summary, summary, need_weights=False
        )
        points = (safe_points + point_update).masked_fill(~mask.unsqueeze(-1), 0.0)
        points = (points + self.ffn(self.ffn_norm(points))).masked_fill(
            ~mask.unsqueeze(-1), 0.0
        )
        return points


class SingleFrameGenerator(nn.Module):
    """Generate a variable-size XYZ point set conditioned on a feature window.

    Coordinates are modeled in the caller's standardized relative-coordinate
    frame. The model does not restore world coordinates or assign point slots.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.condition_encoder = nn.GRU(
            input_size=config.feature_dim,
            hidden_size=config.width,
            num_layers=1,
            batch_first=True,
        )
        self.count_head = nn.Sequential(
            nn.Linear(config.width, config.width),
            nn.SiLU(),
            nn.Linear(config.width, config.max_points + 1),
        )
        self.point_projection = nn.Linear(3, config.width)
        self.count_embedding = nn.Embedding(config.max_points + 1, config.width)
        self.time_projection = nn.Sequential(
            nn.Linear(config.width, config.width),
            nn.SiLU(),
            nn.Linear(config.width, config.width),
        )
        self.set_blocks = nn.ModuleList(
            _InducedSetBlock(config.width, config.heads, config.inducing)
            for _ in range(config.blocks)
        )
        self.noise_head = nn.Sequential(
            nn.LayerNorm(config.width),
            nn.Linear(config.width, 3),
        )

        betas = torch.linspace(1e-4, 2e-2, config.diffusion_steps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    def _validate_features(self, features: Tensor) -> None:
        if not isinstance(features, Tensor):
            raise TypeError("features must be a torch.Tensor")
        if features.ndim != 3:
            raise ValueError("features must have shape [B, window, feature_dim]")
        if features.shape[0] < 1:
            raise ValueError("features batch dimension must be non-empty")
        if features.shape[1] != self.config.window:
            raise ValueError(
                f"expected condition window {self.config.window}, got {features.shape[1]}"
            )
        if features.shape[2] != self.config.feature_dim:
            raise ValueError(
                f"expected feature_dim {self.config.feature_dim}, got {features.shape[2]}"
            )
        if not features.is_floating_point():
            raise TypeError("features must use a floating-point dtype")

    def _validate_counts(self, counts: Tensor, batch: int, device: torch.device) -> Tensor:
        if not isinstance(counts, Tensor):
            raise TypeError("counts must be a torch.Tensor")
        if counts.ndim != 1 or counts.shape[0] != batch:
            raise ValueError("counts must have shape [B]")
        if counts.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError("counts must use an integer dtype")
        counts = counts.to(device=device, dtype=torch.long)
        if bool(((counts < 0) | (counts > self.config.max_points)).any()):
            raise ValueError(f"counts must be between 0 and {self.config.max_points}")
        return counts

    def _validate_set(
        self, noisy: Tensor, counts: Tensor, mask: Tensor, batch: int
    ) -> tuple[Tensor, Tensor]:
        if not isinstance(noisy, Tensor) or noisy.ndim != 3 or noisy.shape[0] != batch:
            raise ValueError("noisy must have shape [B, N, 3]")
        if noisy.shape[-1] != 3:
            raise ValueError("noisy point coordinates must have exactly 3 channels")
        if noisy.shape[1] > self.config.max_points:
            raise ValueError("noisy point dimension exceeds max_points")
        if not noisy.is_floating_point():
            raise TypeError("noisy coordinates must use a floating-point dtype")
        if not isinstance(mask, Tensor) or mask.ndim != 2 or mask.shape != noisy.shape[:2]:
            raise ValueError("mask must have shape [B, N]")
        if mask.dtype != torch.bool:
            raise TypeError("mask must have bool dtype")

        counts = self._validate_counts(counts, batch, noisy.device)
        mask = mask.to(device=noisy.device)
        if not torch.equal(mask.sum(dim=1).to(dtype=torch.long), counts):
            raise ValueError("counts must equal the number of valid points in mask")
        return counts, mask

    def encode_condition(self, features: Tensor) -> Tensor:
        """Encode ``[B, window, feature_dim]`` to one ``[B, width]`` vector."""
        self._validate_features(features)
        _, hidden = self.condition_encoder(features)
        return hidden[-1]

    def count_logits(self, features: Tensor) -> Tensor:
        """Return logits for all counts from zero through ``max_points``."""
        return self.count_head(self.encode_condition(features))

    def _time_embedding(self, diffusion_t: Tensor, dtype: torch.dtype) -> Tensor:
        width = self.config.width
        half_width = width // 2
        t = diffusion_t.to(dtype=torch.float32)
        if half_width == 0:
            embedding = t.unsqueeze(-1)
        else:
            denominator = max(half_width - 1, 1)
            frequencies = torch.exp(
                -math.log(10_000.0)
                * torch.arange(half_width, device=t.device, dtype=t.dtype)
                / denominator
            )
            angles = t.unsqueeze(-1) * frequencies.unsqueeze(0)
            embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        if embedding.shape[-1] < width:
            embedding = F.pad(embedding, (0, width - embedding.shape[-1]))
        return self.time_projection(embedding.to(dtype=dtype))

    def _predict_noise_from_condition(
        self,
        noisy: Tensor,
        diffusion_t: Tensor,
        condition: Tensor,
        counts: Tensor,
        mask: Tensor,
    ) -> Tensor:
        batch = noisy.shape[0]
        counts, mask = self._validate_set(noisy, counts, mask, batch)
        if diffusion_t.ndim != 1 or diffusion_t.shape[0] != batch:
            raise ValueError("diffusion_t must have shape [B]")
        if diffusion_t.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise TypeError("diffusion_t must use an integer dtype")
        diffusion_t = diffusion_t.to(device=noisy.device, dtype=torch.long)
        if bool(((diffusion_t < 0) | (diffusion_t >= self.config.diffusion_steps)).any()):
            raise ValueError(
                f"diffusion_t must be between 0 and {self.config.diffusion_steps - 1}"
            )
        if noisy.shape[1] == 0:
            return noisy.new_zeros(noisy.shape)

        safe_noisy = noisy.masked_fill(~mask.unsqueeze(-1), 0.0)
        hidden = self.point_projection(safe_noisy)
        hidden = hidden + self._time_embedding(diffusion_t, hidden.dtype).unsqueeze(1)
        hidden = hidden + condition.to(dtype=hidden.dtype).unsqueeze(1)
        hidden = hidden + self.count_embedding(counts).to(dtype=hidden.dtype).unsqueeze(1)
        hidden = hidden.masked_fill(~mask.unsqueeze(-1), 0.0)
        for block in self.set_blocks:
            hidden = block(hidden, mask)
        prediction = self.noise_head(hidden)
        return prediction.masked_fill(~mask.unsqueeze(-1), 0.0)

    def predict_noise(
        self,
        noisy: Tensor,
        diffusion_t: Tensor,
        features: Tensor,
        counts: Tensor,
        mask: Tensor,
    ) -> Tensor:
        """Predict epsilon for a padded batch of variable-size point sets."""
        self._validate_features(features)
        if noisy.shape[0] != features.shape[0]:
            raise ValueError("noisy and features batch dimensions must match")
        condition = self.encode_condition(features)
        return self._predict_noise_from_condition(noisy, diffusion_t, condition, counts, mask)

    def loss(
        self, features: Tensor, points: Tensor, mask: Tensor, counts: Tensor, *,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, Tensor]:
        """Compute count cross entropy plus per-nonempty-sample epsilon MSE."""
        self._validate_features(features)
        batch = features.shape[0]
        if not isinstance(points, Tensor) or points.ndim != 3 or points.shape[0] != batch:
            raise ValueError("points must have shape [B, N, 3]")
        if points.shape[-1] != 3:
            raise ValueError("points must have exactly 3 coordinate channels")
        if points.shape[1] > self.config.max_points:
            raise ValueError("point dimension exceeds max_points")
        if not points.is_floating_point():
            raise TypeError("points must use a floating-point dtype")
        counts, mask = self._validate_set(points, counts, mask, batch)

        condition = self.encode_condition(features)
        logits = self.count_head(condition)
        count_loss = F.cross_entropy(logits, counts)

        nonempty = counts > 0
        if points.shape[1] == 0 or not bool(nonempty.any()):
            diffusion_loss = logits.sum() * 0.0
        else:
            diffusion_t = self._randint(
                self.config.diffusion_steps, (batch,), points.device, generator
            )
            epsilon = self._randn(tuple(points.shape), points.device, points.dtype, generator)
            alpha_bar = self.alpha_bars[diffusion_t].to(dtype=points.dtype).view(batch, 1, 1)
            noisy = alpha_bar.sqrt() * points + (1.0 - alpha_bar).sqrt() * epsilon
            noisy = noisy.masked_fill(~mask.unsqueeze(-1), 0.0)
            predicted = self._predict_noise_from_condition(
                noisy, diffusion_t, condition, counts, mask
            )
            squared_error = (predicted - epsilon).square().masked_fill(
                ~mask.unsqueeze(-1), 0.0
            )
            per_sample = squared_error.sum(dim=(1, 2)) / (counts.clamp_min(1) * 3)
            diffusion_loss = per_sample[nonempty].mean()

        return {
            "loss": count_loss + diffusion_loss,
            "count_loss": count_loss,
            "diffusion_loss": diffusion_loss,
        }

    @staticmethod
    def _randint(
        high: int,
        shape: tuple[int, ...],
        device: torch.device,
        generator: Optional[torch.Generator],
    ) -> Tensor:
        if generator is None or torch.device(generator.device) == device:
            return torch.randint(high, shape, device=device, generator=generator)
        return torch.randint(
            high, shape, device=torch.device(generator.device), generator=generator
        ).to(device)

    @staticmethod
    def _randn(
        shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
        generator: Optional[torch.Generator],
    ) -> Tensor:
        if generator is None or torch.device(generator.device) == device:
            return torch.randn(shape, device=device, dtype=dtype, generator=generator)
        # A CPU generator can still seed a CUDA sample (and vice versa).
        noise = torch.randn(
            shape,
            device=torch.device(generator.device),
            dtype=torch.float32,
            generator=generator,
        )
        return noise.to(device=device, dtype=dtype)

    @torch.no_grad()
    def sample(
        self,
        features: Tensor,
        counts: Optional[Tensor] = None,
        steps: int = 50,
        generator: Optional[torch.Generator] = None,
    ) -> dict[str, Tensor]:
        """Sample counts (if omitted) and point sets using deterministic DDIM."""
        self._validate_features(features)
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise TypeError("steps must be an integer")
        if steps < 1 or steps > self.config.diffusion_steps:
            raise ValueError(
                f"steps must be between 1 and {self.config.diffusion_steps}"
            )

        condition = self.encode_condition(features)
        batch = features.shape[0]
        if counts is None:
            probabilities = self.count_head(condition).softmax(dim=-1)
            sampling_device = (
                probabilities.device
                if generator is None
                else torch.device(generator.device)
            )
            counts = torch.multinomial(
                probabilities.to(device=sampling_device),
                num_samples=1,
                generator=generator,
            ).squeeze(-1).to(device=features.device, dtype=torch.long)
        else:
            counts = self._validate_counts(counts, batch, features.device)

        max_count = int(counts.max().item())
        mask = torch.arange(max_count, device=features.device).unsqueeze(0) < counts.unsqueeze(1)
        points = features.new_zeros((batch, max_count, 3))
        if max_count == 0:
            return {"counts": counts, "points": points, "mask": mask}

        points = self._randn(
            (batch, max_count, 3), features.device, features.dtype, generator
        )
        points = points.masked_fill(~mask.unsqueeze(-1), 0.0)
        if steps == 1:
            timesteps = [self.config.diffusion_steps - 1]
        else:
            timesteps = (
                torch.linspace(
                    self.config.diffusion_steps - 1,
                    0,
                    steps,
                    dtype=torch.float64,
                )
                .round()
                .to(dtype=torch.long)
                .tolist()
            )

        for index, timestep in enumerate(timesteps):
            diffusion_t = torch.full(
                (batch,), timestep, device=features.device, dtype=torch.long
            )
            epsilon = self._predict_noise_from_condition(
                points, diffusion_t, condition, counts, mask
            )
            alpha_bar = self.alpha_bars[timestep].to(dtype=points.dtype)
            predicted_x0 = (points - (1.0 - alpha_bar).sqrt() * epsilon) / alpha_bar.sqrt()
            if index + 1 < len(timesteps):
                previous_alpha_bar = self.alpha_bars[timesteps[index + 1]].to(
                    dtype=points.dtype
                )
                points = (
                    previous_alpha_bar.sqrt() * predicted_x0
                    + (1.0 - previous_alpha_bar).sqrt() * epsilon
                )
            else:
                points = predicted_x0
            points = points.masked_fill(~mask.unsqueeze(-1), 0.0)

        return {"counts": counts, "points": points, "mask": mask}
