"""Visibility-conditioned V3; geometry and physical evidence stay separate."""
from dataclasses import dataclass, fields
import torch
from torch import nn
from .model_v2 import SingleFrameGeneratorV2, _EncodedCondition
from .model_v3 import ModelConfigV3, SingleFrameGeneratorV3


@dataclass(frozen=True)
class ModelConfigV4(ModelConfigV3):
    architecture: str = 'radar_visibility_v4'
    physics_region_dim: int = 13
    physics_global_dim: int = 8

    def __post_init__(self):
        if self.architecture != 'radar_visibility_v4':
            raise ValueError('architecture must be radar_visibility_v4')
        values = {f.name: getattr(self, f.name) for f in fields(ModelConfigV3)}
        values['architecture'] = 'radar_density_v3'
        ModelConfigV3(**values)
        if self.physics_region_dim != 13 or self.physics_global_dim != 8:
            raise ValueError('V4 requires human_visibility_v2 13D/8D features')


class SingleFrameGeneratorV4(SingleFrameGeneratorV3):
    def __init__(self, config):
        super().__init__(config)
        w = config.width
        self.physics_region_encoder = nn.Sequential(
            nn.Linear(13, w), nn.SiLU(), nn.Linear(w, w), nn.LayerNorm(w))
        self.physics_global_encoder = nn.Sequential(
            nn.Linear(8, w), nn.SiLU(), nn.Linear(w, w), nn.LayerNorm(w))
        self.physics_count_fusion = nn.Linear(2*w, w)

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
