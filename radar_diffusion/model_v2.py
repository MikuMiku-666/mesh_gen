"""Geometry-conditioned, variable-cardinality point-cloud diffusion (v2).

The condition includes an SMPL joint trajectory and radar surface samples.
Point coordinates are modeled in the caller's standardized Th-relative frame;
the model does not restore world coordinates or assign point slots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfigV2:
    architecture: str = "radar_geometry_v2"
    feature_dim: int = 173
    window: int = 15
    width: int = 192
    blocks: int = 6
    heads: int = 6
    inducing: int = 32
    max_points: int = 1024
    diffusion_steps: int = 1000
    joint_dim: int = 17
    surface_dim: int = 18
    joints: int = 24
    surface_points: int = 48
    prediction_type: str = "v"
    centroid_weight: float = 0.05
    drop_absolute_translation: bool = True
    geometry_bias: bool = True
    noise_schedule: str = field(default="linear", kw_only=True)

    def __post_init__(self) -> None:
        if self.architecture != "radar_geometry_v2":
            raise ValueError("architecture must be 'radar_geometry_v2'")
        if self.prediction_type != "v":
            raise ValueError("prediction_type must be 'v'")
        if self.noise_schedule not in ("linear", "cosine"):
            raise ValueError("noise_schedule must be 'linear' or 'cosine'")
        for name in (
            "feature_dim", "window", "width", "blocks", "heads", "inducing",
            "max_points", "diffusion_steps", "joint_dim", "surface_dim",
            "joints", "surface_points",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.centroid_weight < 0 or not math.isfinite(self.centroid_weight):
            raise ValueError("centroid_weight must be finite and non-negative")


@dataclass
class _EncodedCondition:
    global_feature: Tensor
    joint_tokens: Tensor
    surface_tokens: Tensor
    geometry_tokens: Tensor
    anchor_positions: Tensor
    count_feature: Tensor


class _InducedGeometryBlock(nn.Module):
    """Induced point self-attention followed by soft geometry cross-attention."""

    def __init__(self, width: int, heads: int, inducing: int, geometry_bias: bool) -> None:
        super().__init__()
        self.heads = heads
        self.geometry_bias = geometry_bias
        self.inducing_tokens = nn.Parameter(torch.randn(inducing, width) * (width**-0.5))
        self.point_to_inducing = nn.MultiheadAttention(width, heads, batch_first=True)
        self.inducing_to_point = nn.MultiheadAttention(width, heads, batch_first=True)
        self.inducing_norm = nn.LayerNorm(width)
        self.point_norm = nn.LayerNorm(width)
        self.cross_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.SiLU(),
            nn.Linear(4 * width, width),
        )
        self.condition_film = nn.Linear(width, 2 * width)
        # softplus(-3) ~= .05 at initialization; multiplying by alpha_bar also
        # makes the spatial prior fade smoothly as input SNR falls.
        self.geometry_bias_log_scale = nn.Parameter(torch.tensor(-3.0))

    def _geometry_attention_bias(
        self,
        noisy_points: Tensor,
        anchors: Tensor,
        alpha_bar: Tensor,
    ) -> Optional[Tensor]:
        if not self.geometry_bias:
            return None
        batch, n_points, _ = noisy_points.shape
        if n_points == 0:
            return None
        a = alpha_bar.sqrt().view(batch, 1, 1)
        # x_t is approximately a*x_0 + b*epsilon, so compare it with the
        # correspondingly attenuated anchor. This is a soft additive bias,
        # never a nearest-joint assignment or a geometry mask.
        distance_squared = (
            noisy_points.unsqueeze(2) - a.unsqueeze(-1) * anchors.unsqueeze(1)
        ).square().sum(dim=-1)
        strength = F.softplus(self.geometry_bias_log_scale) * alpha_bar.view(batch, 1, 1)
        bias = -strength * distance_squared
        return bias.unsqueeze(1).expand(-1, self.heads, -1, -1).reshape(
            batch * self.heads, n_points, anchors.shape[1]
        )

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
        batch, n_points, _ = points.shape
        if n_points == 0:
            return points

        empty_rows = ~mask.any(dim=1)
        safe_points = points.masked_fill(~mask.unsqueeze(-1), 0.0)
        point_scale, point_shift = self.condition_film(condition).chunk(2, dim=-1)

        def conditioned_norm(norm: nn.LayerNorm, values: Tensor) -> Tensor:
            normalized = norm(values)
            return normalized * (1.0 + point_scale.unsqueeze(1)) + point_shift.unsqueeze(1)

        conditioned_points = conditioned_norm(self.point_norm, safe_points)
        key_padding_mask = ~mask
        if bool(empty_rows.any()):
            # MultiheadAttention has undefined softmax for an all-masked row.
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[empty_rows, 0] = False

        inducing = self.inducing_tokens.unsqueeze(0).expand(batch, -1, -1)
        summary_update, _ = self.point_to_inducing(
            inducing,
            conditioned_points,
            conditioned_points,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        summary = self.inducing_norm(inducing + summary_update)
        summary = summary.masked_fill(empty_rows[:, None, None], 0.0)

        point_update, _ = self.inducing_to_point(
            conditioned_points, summary, summary, need_weights=False
        )
        points = (safe_points + point_update).masked_fill(~mask.unsqueeze(-1), 0.0)

        cross_query = conditioned_norm(self.cross_norm, points)
        attention_bias = self._geometry_attention_bias(noisy_points, anchors, alpha_bar)
        cross_update, _ = self.cross_attention(
            cross_query,
            geometry_tokens,
            geometry_tokens,
            attn_mask=attention_bias,
            need_weights=False,
        )
        points = (points + cross_update).masked_fill(~mask.unsqueeze(-1), 0.0)
        points = (points + self.ffn(self.ffn_norm(points))).masked_fill(
            ~mask.unsqueeze(-1), 0.0
        )
        return points


class SingleFrameGeneratorV2(nn.Module):
    """Generate a point set conditioned on motion, joints, and radar geometry."""

    _INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)

    def __init__(self, config: ModelConfigV2) -> None:
        super().__init__()
        self.config = config
        self.condition_encoder = nn.GRU(
            input_size=config.feature_dim,
            hidden_size=config.width,
            num_layers=1,
            batch_first=True,
        )
        self.joint_encoder = nn.GRU(
            input_size=config.joint_dim,
            hidden_size=config.width,
            num_layers=1,
            batch_first=True,
        )
        self.joint_id_embedding = nn.Embedding(config.joints, config.width)
        self.surface_encoder = nn.Sequential(
            nn.Linear(config.surface_dim, config.width),
            nn.SiLU(),
            nn.Linear(config.width, config.width),
            nn.LayerNorm(config.width),
        )
        self.count_fusion = nn.Sequential(
            nn.Linear(3 * config.width, config.width),
            nn.SiLU(),
            nn.Linear(config.width, config.width),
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
            _InducedGeometryBlock(
                config.width, config.heads, config.inducing, config.geometry_bias
            )
            for _ in range(config.blocks)
        )
        self.v_head = nn.Sequential(nn.LayerNorm(config.width), nn.Linear(config.width, 3))

        if config.noise_schedule == "cosine":
            # Improved DDPM: adjacent ratios cancel the normalization at t=0.
            time = torch.linspace(0.0, 1.0, config.diffusion_steps + 1, dtype=torch.float64)
            signal = ((time + 0.008) / 1.008 * (math.pi / 2)).cos().square()
            betas = (1.0 - signal[1:] / signal[:-1]).clamp(max=0.999).float()
        else:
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

    def _validate_geometry(
        self,
        features: Tensor,
        joint_features: Optional[Tensor],
        surface_features: Optional[Tensor],
    ) -> tuple[Tensor, Tensor]:
        missing = []
        if joint_features is None:
            missing.append("joint_features")
        if surface_features is None:
            missing.append("surface_features")
        if missing:
            raise ValueError(
                "radar_geometry_v2 requires joint_features and surface_features; "
                f"missing {', '.join(missing)}"
            )
        assert joint_features is not None and surface_features is not None
        if not isinstance(joint_features, Tensor):
            raise TypeError("joint_features must be a torch.Tensor")
        if not isinstance(surface_features, Tensor):
            raise TypeError("surface_features must be a torch.Tensor")
        expected_joints = (
            features.shape[0], self.config.window, self.config.joints, self.config.joint_dim
        )
        expected_surface = (
            features.shape[0], self.config.surface_points, self.config.surface_dim
        )
        if tuple(joint_features.shape) != expected_joints:
            raise ValueError(
                f"joint_features must have shape {expected_joints}; "
                f"got {tuple(joint_features.shape)}"
            )
        if tuple(surface_features.shape) != expected_surface:
            raise ValueError(
                f"surface_features must have shape {expected_surface}; "
                f"got {tuple(surface_features.shape)}"
            )
        for name, value in (
            ("joint_features", joint_features), ("surface_features", surface_features)
        ):
            if not value.is_floating_point():
                raise TypeError(f"{name} must use a floating-point dtype")
            if value.device != features.device:
                raise ValueError(f"{name} and features must be on the same device")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} must contain only finite values")
        return joint_features, surface_features

    def _prepare_condition(
        self,
        features: Tensor,
        joint_features: Optional[Tensor],
        surface_features: Optional[Tensor],
    ) -> _EncodedCondition:
        self._validate_features(features)
        joints, surface = self._validate_geometry(features, joint_features, surface_features)

        global_input = features
        # The absolute Th is restored by the caller. Keep the network's spatial
        # frame translation-invariant while retaining Th-radar and other inputs.
        if self.config.drop_absolute_translation and self.config.feature_dim == 173:
            global_input = features.clone()
            global_input[..., 160:163] = 0
        _, global_hidden = self.condition_encoder(global_input)
        global_feature = global_hidden[-1]

        batch = features.shape[0]
        joint_sequences = joints.permute(0, 2, 1, 3).reshape(
            batch * self.config.joints, self.config.window, self.config.joint_dim
        )
        _, joint_hidden = self.joint_encoder(joint_sequences)
        joint_tokens = joint_hidden[-1].reshape(batch, self.config.joints, self.config.width)
        joint_tokens = joint_tokens + self.joint_id_embedding.weight.unsqueeze(0)
        surface_tokens = self.surface_encoder(surface)
        geometry_tokens = torch.cat((joint_tokens, surface_tokens), dim=1)
        anchors = torch.cat(
            (joints[:, self.config.window // 2, :, :3], surface[:, :, :3]), dim=1
        )
        geometry_summary = torch.cat(
            (joint_tokens.mean(dim=1), surface_tokens.mean(dim=1)), dim=-1
        )
        count_feature = self.count_fusion(
            torch.cat((global_feature, geometry_summary), dim=-1)
        )
        return _EncodedCondition(
            global_feature=global_feature,
            joint_tokens=joint_tokens,
            surface_tokens=surface_tokens,
            geometry_tokens=geometry_tokens,
            anchor_positions=anchors,
            count_feature=count_feature,
        )

    def encode_condition(
        self,
        features: Tensor,
        *,
        joint_features: Optional[Tensor] = None,
        surface_features: Optional[Tensor] = None,
        **condition_kwargs,
    ) -> Tensor:
        """Return the global GRU feature after validating the required geometry."""
        return self._prepare_condition(features, joint_features, surface_features, **condition_kwargs).global_feature

    def count_logits(
        self,
        features: Tensor,
        *,
        joint_features: Optional[Tensor] = None,
        surface_features: Optional[Tensor] = None,
        **condition_kwargs,
    ) -> Tensor:
        """Return count logits after fusing global, joint, and surface context."""
        condition = self._prepare_condition(features, joint_features, surface_features, **condition_kwargs)
        return self.count_head(condition.count_feature)

    def _validate_counts(self, counts: Tensor, batch: int, device: torch.device) -> Tensor:
        if not isinstance(counts, Tensor):
            raise TypeError("counts must be a torch.Tensor")
        if counts.ndim != 1 or counts.shape[0] != batch:
            raise ValueError("counts must have shape [B]")
        if counts.dtype not in self._INTEGER_DTYPES:
            raise TypeError("counts must use an integer dtype")
        counts = counts.to(device=device, dtype=torch.long)
        if bool(((counts < 0) | (counts > self.config.max_points)).any()):
            raise ValueError(f"counts must be between 0 and {self.config.max_points}")
        return counts

    def _validate_set(
        self, points: Tensor, counts: Tensor, mask: Tensor, batch: int
    ) -> tuple[Tensor, Tensor]:
        if not isinstance(points, Tensor) or points.ndim != 3 or points.shape[0] != batch:
            raise ValueError("points must have shape [B, N, 3]")
        if points.shape[-1] != 3:
            raise ValueError("points must have exactly 3 coordinate channels")
        if points.shape[1] > self.config.max_points:
            raise ValueError("point dimension exceeds max_points")
        if not points.is_floating_point():
            raise TypeError("point coordinates must use a floating-point dtype")
        if not isinstance(mask, Tensor) or mask.ndim != 2 or mask.shape != points.shape[:2]:
            raise ValueError("mask must have shape [B, N]")
        if mask.dtype != torch.bool:
            raise TypeError("mask must have bool dtype")
        counts = self._validate_counts(counts, batch, points.device)
        mask = mask.to(device=points.device)
        if not torch.equal(mask.sum(dim=1).to(dtype=torch.long), counts):
            raise ValueError("counts must equal the number of valid points in mask")
        return counts, mask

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

    def _predict_v_from_condition(
        self,
        noisy: Tensor,
        diffusion_t: Tensor,
        condition: _EncodedCondition,
        counts: Tensor,
        mask: Tensor,
    ) -> Tensor:
        batch = noisy.shape[0]
        counts, mask = self._validate_set(noisy, counts, mask, batch)
        if diffusion_t.ndim != 1 or diffusion_t.shape[0] != batch:
            raise ValueError("diffusion_t must have shape [B]")
        if diffusion_t.dtype not in self._INTEGER_DTYPES:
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
        time_condition = self._time_embedding(diffusion_t, hidden.dtype)
        condition_vector = (
            condition.global_feature.to(dtype=hidden.dtype)
            + time_condition
            + self.count_embedding(counts).to(dtype=hidden.dtype)
        )
        hidden = hidden.masked_fill(~mask.unsqueeze(-1), 0.0)
        alpha_bar = self.alpha_bars[diffusion_t].to(dtype=noisy.dtype)
        for block in self.set_blocks:
            hidden = block(
                hidden,
                mask,
                condition_vector,
                condition.geometry_tokens.to(dtype=hidden.dtype),
                condition.anchor_positions.to(dtype=noisy.dtype),
                safe_noisy,
                alpha_bar,
            )
        predicted_v = self.v_head(hidden)
        return predicted_v.masked_fill(~mask.unsqueeze(-1), 0.0)

    def predict_v(
        self,
        noisy: Tensor,
        diffusion_t: Tensor,
        features: Tensor,
        counts: Tensor,
        mask: Tensor,
        *,
        joint_features: Optional[Tensor] = None,
        surface_features: Optional[Tensor] = None,
        **condition_kwargs,
    ) -> Tensor:
        """Predict the diffusion v target for diagnostics and training helpers."""
        condition = self._prepare_condition(features, joint_features, surface_features, **condition_kwargs)
        if noisy.shape[0] != features.shape[0]:
            raise ValueError("noisy and features batch dimensions must match")
        return self._predict_v_from_condition(noisy, diffusion_t, condition, counts, mask)

    @staticmethod
    def v_target(points: Tensor, epsilon: Tensor, alpha_bar: Tensor) -> Tensor:
        """Compute ``v = a*epsilon - b*x0`` with broadcastable alpha bars."""
        a = alpha_bar.clamp(0.0, 1.0).sqrt()
        b = (1.0 - alpha_bar).clamp_min(0.0).sqrt()
        return a * epsilon - b * points

    @staticmethod
    def v_to_x0_epsilon(
        noisy: Tensor, predicted_v: Tensor, alpha_bar: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Recover clean points and epsilon without dividing by the signal scale."""
        a = alpha_bar.clamp(0.0, 1.0).sqrt()
        b = (1.0 - alpha_bar).clamp_min(0.0).sqrt()
        return a * noisy - b * predicted_v, b * noisy + a * predicted_v

    def predict_noise(
        self,
        noisy: Tensor,
        diffusion_t: Tensor,
        features: Tensor,
        counts: Tensor,
        mask: Tensor,
        *,
        joint_features: Optional[Tensor] = None,
        surface_features: Optional[Tensor] = None,
        **condition_kwargs,
    ) -> Tensor:
        """Predict epsilon, converting internally from the v parameterization."""
        condition = self._prepare_condition(features, joint_features, surface_features, **condition_kwargs)
        if noisy.shape[0] != features.shape[0]:
            raise ValueError("noisy and features batch dimensions must match")
        predicted_v = self._predict_v_from_condition(
            noisy, diffusion_t, condition, counts, mask
        )
        valid_t = diffusion_t.to(device=noisy.device, dtype=torch.long)
        alpha_bar = self.alpha_bars[valid_t].to(dtype=noisy.dtype).view(-1, 1, 1)
        _, epsilon = self.v_to_x0_epsilon(noisy, predicted_v, alpha_bar)
        return epsilon.masked_fill(~mask.to(device=noisy.device).unsqueeze(-1), 0.0)

    def loss(
        self,
        features: Tensor,
        points: Tensor,
        mask: Tensor,
        counts: Tensor,
        *,
        generator: Optional[torch.Generator] = None,
        joint_features: Optional[Tensor] = None,
        surface_features: Optional[Tensor] = None,
        **condition_kwargs,
    ) -> dict[str, Tensor]:
        """Compute count CE, masked v-MSE, epsilon diagnostic, and centroid loss."""
        condition = self._prepare_condition(features, joint_features, surface_features, **condition_kwargs)
        batch = features.shape[0]
        counts, mask = self._validate_set(points, counts, mask, batch)
        logits = self.count_head(condition.count_feature)
        count_loss = F.cross_entropy(logits, counts)
        nonempty = counts > 0
        if points.shape[1] == 0 or not bool(nonempty.any()):
            zero = logits.sum() * 0.0
            return {
                "loss": count_loss + zero,
                "count_loss": count_loss,
                "diffusion_loss": zero,
                "epsilon_mse": zero,
                "centroid_loss": zero,
                "v_prediction_loss": zero,
            }

        diffusion_t = self._randint(
            self.config.diffusion_steps, (batch,), points.device, generator
        )
        epsilon = self._randn(tuple(points.shape), points.device, points.dtype, generator)
        epsilon = epsilon.masked_fill(~mask.unsqueeze(-1), 0.0)
        alpha_bar = self.alpha_bars[diffusion_t].to(dtype=points.dtype).view(batch, 1, 1)
        a, b = alpha_bar.sqrt(), (1.0 - alpha_bar).clamp_min(0.0).sqrt()
        noisy = (a * points + b * epsilon).masked_fill(~mask.unsqueeze(-1), 0.0)
        target_v = self.v_target(points, epsilon, alpha_bar).masked_fill(
            ~mask.unsqueeze(-1), 0.0
        )
        predicted_v = self._predict_v_from_condition(
            noisy, diffusion_t, condition, counts, mask
        )
        predicted_x0, predicted_epsilon = self.v_to_x0_epsilon(
            noisy, predicted_v, alpha_bar
        )
        predicted_x0 = predicted_x0.masked_fill(~mask.unsqueeze(-1), 0.0)
        predicted_epsilon = predicted_epsilon.masked_fill(~mask.unsqueeze(-1), 0.0)

        denominator = counts.clamp_min(1).to(dtype=points.dtype) * 3.0
        v_error = (predicted_v - target_v).square().masked_fill(
            ~mask.unsqueeze(-1), 0.0
        )
        epsilon_error = (predicted_epsilon - epsilon).square().masked_fill(
            ~mask.unsqueeze(-1), 0.0
        )
        v_per_sample = v_error.sum(dim=(1, 2)) / denominator
        epsilon_per_sample = epsilon_error.sum(dim=(1, 2)) / denominator
        v_loss = v_per_sample[nonempty].mean()
        epsilon_mse = epsilon_per_sample[nonempty].mean()

        point_count = counts.clamp_min(1).to(dtype=points.dtype).view(batch, 1)
        target_centroid = (points.masked_fill(~mask.unsqueeze(-1), 0.0).sum(dim=1)
                           / point_count)
        predicted_centroid = predicted_x0.sum(dim=1) / point_count
        centroid_per_sample = (predicted_centroid - target_centroid).square().mean(dim=-1)
        centroid_loss = centroid_per_sample[nonempty].mean()
        total_loss = count_loss + v_loss + self.config.centroid_weight * centroid_loss
        return {
            "loss": total_loss,
            "count_loss": count_loss,
            "diffusion_loss": v_loss,
            "epsilon_mse": epsilon_mse,
            "centroid_loss": centroid_loss,
            "v_prediction_loss": v_loss,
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
        noise = torch.randn(
            shape,
            device=torch.device(generator.device),
            dtype=torch.float32,
            generator=generator,
        )
        return noise.to(device=device, dtype=dtype)

    def _sample_timesteps(self, steps: int) -> list[int]:
        if steps == 1:
            return [self.config.diffusion_steps - 1]
        return (
            torch.linspace(
                self.config.diffusion_steps - 1, 0, steps, dtype=torch.float64
            ).round().to(dtype=torch.long).tolist()
        )

    @staticmethod
    def _strictly_decreasing(timesteps: list[int]) -> list[int]:
        # Rounding can repeat adjacent timesteps for steps near diffusion_steps.
        unique: list[int] = []
        for value in timesteps:
            if not unique or value < unique[-1]:
                unique.append(value)
        return unique

    def _sample_ddim(
        self,
        condition: _EncodedCondition,
        counts: Tensor,
        mask: Tensor,
        points: Tensor,
        timesteps: list[int],
    ) -> Tensor:
        batch = points.shape[0]
        for index, timestep in enumerate(timesteps):
            diffusion_t = torch.full(
                (batch,), timestep, device=points.device, dtype=torch.long
            )
            predicted_v = self._predict_v_from_condition(
                points, diffusion_t, condition, counts, mask
            )
            alpha_bar = self.alpha_bars[timestep].to(dtype=points.dtype)
            predicted_x0, predicted_epsilon = self.v_to_x0_epsilon(
                points, predicted_v, alpha_bar
            )
            if index + 1 < len(timesteps):
                previous_alpha_bar = self.alpha_bars[timesteps[index + 1]].to(
                    dtype=points.dtype
                )
                points = (
                    previous_alpha_bar.sqrt() * predicted_x0
                    + (1.0 - previous_alpha_bar).clamp_min(0.0).sqrt() * predicted_epsilon
                )
            else:
                points = predicted_x0
            points = points.masked_fill(~mask.unsqueeze(-1), 0.0)
        return points

    def _sample_dpm_solver(
        self,
        condition: _EncodedCondition,
        counts: Tensor,
        mask: Tensor,
        points: Tensor,
        timesteps: list[int],
        order: int = 2,
    ) -> Tensor:
        """DPM-Solver++ in data-prediction form over the DDPM alpha bars.

        Update ``x_{i+1} = (s_{i+1}/s_i) x_i + (a_{i+1} - a_i s_{i+1}/s_i) x0``
        with ``a = sqrt(alpha_bar)`` and ``s = sqrt(1 - alpha_bar)``. The 2M
        variant extrapolates ``x0`` from the last two estimates (Lu et al.,
        2022, DPM-Solver++). Order one is algebraically identical to DDIM.
        """
        batch = points.shape[0]
        timesteps = self._strictly_decreasing(timesteps)
        alpha = self.alpha_bars[timesteps].to(torch.float64).sqrt()
        sigma = (1.0 - self.alpha_bars[timesteps].to(torch.float64)).clamp_min(0.0).sqrt()
        log_snr_half = (alpha / sigma).log()
        ratio = sigma[1:] / sigma[:-1]
        coefficient = alpha[1:] - alpha[:-1] * ratio
        previous_x0: Optional[Tensor] = None
        for index, timestep in enumerate(timesteps):
            diffusion_t = torch.full(
                (batch,), timestep, device=points.device, dtype=torch.long
            )
            predicted_v = self._predict_v_from_condition(
                points, diffusion_t, condition, counts, mask
            )
            alpha_bar = self.alpha_bars[timestep].to(dtype=points.dtype)
            predicted_x0, _ = self.v_to_x0_epsilon(points, predicted_v, alpha_bar)
            predicted_x0 = predicted_x0.masked_fill(~mask.unsqueeze(-1), 0.0)
            if index + 1 == len(timesteps):
                points = predicted_x0
                break
            effective_x0 = predicted_x0
            if order == 2 and previous_x0 is not None:
                h = log_snr_half[index + 1] - log_snr_half[index]
                h_last = log_snr_half[index] - log_snr_half[index - 1]
                weight = (0.5 * h / h_last).to(points.dtype)
                effective_x0 = (1.0 + weight) * predicted_x0 - weight * previous_x0
            points = (
                ratio[index].to(points.dtype) * points
                + coefficient[index].to(points.dtype) * effective_x0
            )
            points = points.masked_fill(~mask.unsqueeze(-1), 0.0)
            previous_x0 = predicted_x0
        return points

    @torch.no_grad()
    def sample(
        self,
        features: Tensor,
        counts: Optional[Tensor] = None,
        steps: int = 50,
        generator: Optional[torch.Generator] = None,
        *,
        joint_features: Optional[Tensor] = None,
        surface_features: Optional[Tensor] = None,
        count_uniform: Optional[Tensor] = None,
        initial_noise: Optional[Tensor] = None,
        solver: str = "ddim",
        **condition_kwargs,
    ) -> dict[str, Tensor]:
        """Sample counts and points with DDIM or DPM-Solver++, optionally
        supplying randomness. Both solvers consume an identical draw sequence,
        so one seed pairs their counts and initial noise."""
        condition = self._prepare_condition(features, joint_features, surface_features, **condition_kwargs)
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise TypeError("steps must be an integer")
        if steps < 1 or steps > self.config.diffusion_steps:
            raise ValueError(f"steps must be between 1 and {self.config.diffusion_steps}")
        if solver not in ("ddim", "dpmpp_2m"):
            raise ValueError("solver must be 'ddim' or 'dpmpp_2m'")
        batch = features.shape[0]
        if count_uniform is not None:
            if counts is not None:
                raise ValueError('count_uniform and counts are mutually exclusive')
            if (count_uniform.shape != (batch,) or not count_uniform.is_floating_point()
                    or not bool(((count_uniform >= 0) & (count_uniform < 1)).all())):
                raise ValueError('count_uniform must contain one value in [0, 1) per item')
            cdf = self.count_head(condition.count_feature).double().softmax(dim=-1).cumsum(-1)
            cdf[:, -1] = 1.0
            uniform = count_uniform.to(device=features.device, dtype=cdf.dtype)
            counts = torch.searchsorted(cdf, uniform[:, None].contiguous(), right=True).squeeze(-1)
        elif counts is None:
            probabilities = self.count_head(condition.count_feature).softmax(dim=-1)
            sampling_device = (
                probabilities.device if generator is None else torch.device(generator.device)
            )
            counts = torch.multinomial(
                probabilities.to(device=sampling_device), num_samples=1, generator=generator
            ).squeeze(-1).to(device=features.device, dtype=torch.long)
        else:
            counts = self._validate_counts(counts, batch, features.device)

        max_count = int(counts.max().item())
        if initial_noise is not None:
            if (initial_noise.ndim != 3 or initial_noise.shape[0] != batch
                    or initial_noise.shape[1] < max_count or initial_noise.shape[2] != 3
                    or not initial_noise.is_floating_point()
                    or not bool(torch.isfinite(initial_noise).all())):
                raise ValueError('initial_noise must be finite with shape [B, at least max_count, 3]')
        mask = torch.arange(max_count, device=features.device).unsqueeze(0) < counts.unsqueeze(1)
        points = features.new_zeros((batch, max_count, 3))
        if max_count == 0:
            return {"counts": counts, "points": points, "mask": mask}

        if initial_noise is None:
            points = self._randn((batch, max_count, 3), features.device, features.dtype, generator)
        else:
            points = initial_noise[:, :max_count].to(features)
        points = points.masked_fill(~mask.unsqueeze(-1), 0.0)
        if steps == 1:
            timesteps = [self.config.diffusion_steps - 1]
        else:
            timesteps = (
                torch.linspace(
                    self.config.diffusion_steps - 1, 0, steps, dtype=torch.float64
                ).round().to(dtype=torch.long).tolist()
            )

        for index, timestep in enumerate(timesteps):
            diffusion_t = torch.full(
                (batch,), timestep, device=features.device, dtype=torch.long
            )
            predicted_v = self._predict_v_from_condition(
                points, diffusion_t, condition, counts, mask
            )
            alpha_bar = self.alpha_bars[timestep].to(dtype=points.dtype)
            predicted_x0, predicted_epsilon = self.v_to_x0_epsilon(
                points, predicted_v, alpha_bar
            )
            if index + 1 < len(timesteps):
                previous_alpha_bar = self.alpha_bars[timesteps[index + 1]].to(
                    dtype=points.dtype
                )
                points = (
                    previous_alpha_bar.sqrt() * predicted_x0
                    + (1.0 - previous_alpha_bar).clamp_min(0.0).sqrt() * predicted_epsilon
                )
            else:
                points = predicted_x0
            points = points.masked_fill(~mask.unsqueeze(-1), 0.0)
        return {"counts": counts, "points": points, "mask": mask}
