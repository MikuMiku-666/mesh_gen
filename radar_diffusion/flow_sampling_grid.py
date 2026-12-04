"""Radar sampling-grid postprocessing and paired spatial metrics for Flow."""

import numpy as np

from .evaluation_protocol import condition_seed
from .evaluate_v5 import summarize
from .metrics import evaluate_cloud_pair
from .sampling_grid import SamplingGrid, grid_profile


SPATIAL_KEYS = (
    'precision_10cm', 'recall_10cm', 'f1_5cm', 'f1_10cm', 'chamfer_m',
    'chamfer_top5pct_m', 'chamfer_top10pct_m', 'chamfer_top20pct_m',
    'voxel_mass_tv_5cm', 'voxel_mass_tv_10cm', 'voxel_mass_tv_20cm',
)
MOTIF_MOVE_LIMIT_M = .12


class FlowSamplingGrid:
    def __init__(self, *, seed, bank=None):
        self.seed = seed
        self.bank = bank
        self.grids = {}
        self.rows = {'original': [], 'projection': []}
        if bank is not None:
            self.rows['occupancy'] = []

    def grid(self, radar):
        origin = tuple(map(float, radar))
        if origin not in self.grids:
            self.grids[origin] = SamplingGrid(grid_profile('training-audit', origin=origin))
        return self.grids[origin]

    def apply(self, points, radar, *, sequence, frame):
        """Return projected XYZ in input order, allowing one Doppler value per input point."""
        grid = self.grid(radar)
        projection = grid.project(points)
        occupancy = None
        if self.bank is not None:
            occupancy = self.bank.resample(
                grid, points, seed=condition_seed(self.seed, f'{sequence}:{frame}', 0),
                max_move_m=MOTIF_MOVE_LIMIT_M)
        return projection, occupancy

    def add(self, points, reference, radar, *, sequence, frame, original_metrics):
        projection, occupancy = self.apply(points, radar, sequence=sequence, frame=frame)
        self.rows['original'].append(self._row(sequence, original_metrics))
        self.rows['projection'].append(self._row(
            sequence, evaluate_cloud_pair(projection['points'], reference, radar)))
        if occupancy is not None:
            self.rows['occupancy'].append(self._row(
                sequence, evaluate_cloud_pair(occupancy['points'], reference, radar)))

    @staticmethod
    def _row(sequence, metrics):
        return dict(sequence=sequence, **{key: metrics[key] for key in SPATIAL_KEYS})

    def report(self):
        grid = grid_profile('training-audit')
        return dict(
            range_step_m=grid.range_step_m, angle_step_deg=grid.angle_step_deg,
            motif_move_limit_m=MOTIF_MOVE_LIMIT_M if self.bank is not None else None,
            seed=self.seed,
            metrics={method: summarize(rows, metric_keys=SPATIAL_KEYS) for method, rows in self.rows.items()},
        )
