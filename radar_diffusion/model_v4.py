"""Visibility-conditioned V3; geometry and physical evidence stay separate."""
from dataclasses import dataclass, fields
import math
import torch
from torch import nn
from .model_v2 import SingleFrameGeneratorV2, _EncodedCondition
from .model_v3 import ModelConfigV3, SingleFrameGeneratorV3
from .local_geometry import LocalGeometryBlock


@dataclass(frozen=True)
class ModelConfigV4(ModelConfigV3):
    architecture: str = 'radar_visibility_v4'
    physics_region_dim: int = 13
    physics_global_dim: int = 8
    local_geometry: bool = False
    local_neighbors: int = 16
    local_chunk_size: int = 128
    local_gate_power: float = 2.0

    def __post_init__(self):
        if self.architecture != 'radar_visibility_v4':
            raise ValueError('architecture must be radar_visibility_v4')
        values = {f.name: getattr(self, f.name) for f in fields(ModelConfigV3)}
        values['architecture'] = 'radar_density_v3'
        ModelConfigV3(**values)
        if self.physics_region_dim != 13 or self.physics_global_dim != 8:
            raise ValueError('V4 requires human_visibility_v2 13D/8D features')
        if not isinstance(self.local_geometry, bool):
            raise TypeError('local_geometry must be bool')
        for name in ('local_neighbors', 'local_chunk_size'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not math.isfinite(self.local_gate_power) or self.local_gate_power <= 0:
            raise ValueError('local_gate_power must be finite and positive')


class SingleFrameGeneratorV4(SingleFrameGeneratorV3):
    def __init__(self, config):
        super().__init__(config)
        w = config.width
        self.physics_region_encoder = nn.Sequential(
            nn.Linear(13, w), nn.SiLU(), nn.Linear(w, w), nn.LayerNorm(w))
        self.physics_global_encoder = nn.Sequential(
            nn.Linear(8, w), nn.SiLU(), nn.Linear(w, w), nn.LayerNorm(w))
        self.physics_count_fusion = nn.Linear(2*w, w)
        if config.local_geometry:
            # Reuse each existing global/condition block's initialized weights.
            # The default-off model never constructs this branch and therefore
            # keeps both its historical parameter keys and initialization path.
            local_blocks = []
            for block in self.set_blocks:
                local_block = LocalGeometryBlock(
                    config.width,
                    config.heads,
                    config.inducing,
                    config.geometry_bias,
                    config.local_neighbors,
                    config.local_chunk_size,
                    config.local_gate_power,
                )
                local_block.load_state_dict(block.state_dict(), strict=False)
                local_blocks.append(local_block)
            self.set_blocks = nn.ModuleList(local_blocks)

    def _base_condition(self, features, joint_features, surface_features, *,
                        physics_region_features=None, physics_global_features=None):
        b = features.shape[0]
        for name, value, shape in (
            ('physics_region_features', physics_region_features,
             (b, self.config.surface_points, 13)),
            ('physics_global_features', physics_global_features, (b, 8)),
        ):
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                    or not value.is_floating_point() or value.device != features.device
                    or not bool(torch.isfinite(value).all())):
                raise ValueError(f'{name} requires finite floating tensor {shape} on condition device')
        base = SingleFrameGeneratorV2._prepare_condition(
            self, features, joint_features, surface_features)
        region = self.physics_region_encoder(physics_region_features)
        global_physics = self.physics_global_encoder(physics_global_features)
        surfaces = base.surface_tokens + region
        return _EncodedCondition(
            base.global_feature + global_physics, base.joint_tokens, surfaces,
            torch.cat((base.joint_tokens, surfaces), dim=1), base.anchor_positions,
            base.count_feature + self.physics_count_fusion(
                torch.cat((region.mean(1), global_physics), dim=-1)))
