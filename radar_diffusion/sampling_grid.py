"""Count-preserving projection to a coupled beam-search/range output lattice."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .fmcw import VELOCITY_STEP


@dataclass(frozen=True)
class SamplingGridConfig:
    origin_csv_m: tuple[float, float, float]
    range_step_m: float = .059765625
    angle_step_deg: float = 1.
    angle_limit_deg: float = 80.
    range_min_m: float = .2
    range_max_m: float = 8.
    doppler_step_mps: float = VELOCITY_STEP


def grid_profile(name, origin=None):
    profiles={'debug-current':(0.,0.,2.275), 'training-audit':(0.,0.,2.404)}
    if name not in profiles:raise ValueError('Unknown grid profile')
    return SamplingGridConfig(tuple(origin) if origin is not None else profiles[name])


class SamplingGrid:
    """CSV axis convention: X=-r sin(b), Y=-r sin(e), Z=h-r sqrt(...).

    This is an output sampling model, not a reconstruction of RF scattering.
    Snap direction to the nearest feasible beam-search cell, then snap range.
    Point identities, order and duplicates are preserved; no density filtering.
    """
    def __init__(self, config):
        self.config=config
        if (np.asarray(config.origin_csv_m).shape!=(3,)
                or not np.isfinite(config.origin_csv_m).all()
                or not all(np.isfinite(x) and x>0 for x in (config.range_step_m,
                    config.angle_step_deg,config.angle_limit_deg,config.range_min_m,
                    config.range_max_m,config.doppler_step_mps))
                or config.angle_limit_deg>=90 or config.range_min_m>=config.range_max_m):
            raise ValueError('Invalid sampling grid configuration')
        bins=config.angle_limit_deg/config.angle_step_deg
        if abs(bins-round(bins))>1e-9 or bins>1000:
            raise ValueError('Angle limit must be an integer number of steps (at most 1000)')
        angles=np.arange(-round(bins),round(bins)+1)*config.angle_step_deg
        b,e=np.meshgrid(angles,angles,indexing='ij')
        u,v=np.sin(np.deg2rad(b)),np.sin(np.deg2rad(e))
        feasible=u*u+v*v<=1.+1e-12
        self.beam_angles=np.column_stack((b[feasible],e[feasible]))
        self.directions=np.column_stack((-u[feasible],-v[feasible],
            -np.sqrt(np.maximum(0.,1-u[feasible]**2-v[feasible]**2))))
        self.tree=cKDTree(self.directions)
        self.first=int(np.ceil(config.range_min_m/config.range_step_m))
        self.last=int(np.floor(config.range_max_m/config.range_step_m))
        if self.first>self.last:raise ValueError('No valid distance bins')

    def project(self, points):
        points=np.asarray(points,dtype=np.float64)
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
            raise ValueError('Expected finite world CSV points[N,3]')
        delta=points-np.asarray(self.config.origin_csv_m)
        radius=np.linalg.norm(delta,axis=-1)
        unit=np.zeros_like(points);unit[:,2]=-1
        np.divide(delta,radius[:,None],out=unit,where=radius[:,None]>1e-12)
        _,nearest=self.tree.query(unit)
        bins=np.clip(np.floor(radius/self.config.range_step_m+.5),self.first,self.last).astype(np.int64)
        projected=(bins*self.config.range_step_m)[:,None]*self.directions[nearest]+self.config.origin_csv_m
        return dict(points=projected,range_bin=bins,beam_index=nearest,
            displacement_m=np.linalg.norm(projected-points,axis=-1),
            original_range_m=radius,behind_sensor=delta[:,2]>0,
            outside_range=(radius<self.config.range_min_m)|(radius>self.config.range_max_m),
            degenerate_sight=radius<=1e-12)

    def quantize_velocity(self, velocity_mps):
        velocity=np.asarray(velocity_mps,dtype=float)
        if not np.isfinite(velocity).all():raise ValueError('Nonfinite velocity')
        step=self.config.doppler_step_mps
        return np.sign(velocity)*np.floor(np.abs(velocity)/step+.5)*step
