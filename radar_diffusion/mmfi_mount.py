"""Map the MM-Fi LiDAR and radar measurements into the RD sensor frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


RADAR_BELOW_LIDAR_M = 0.24
RADAR_NATIVE_TO_LOCAL = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
# z = a*x + b*y + c, fitted to the published LiDAR ground points from
# A01/A03/A18, ten subjects and ten sweeps per action in each environment.
LIDAR_FLOOR_PLANES = {
    'E01': (-0.04156421, 0.01354019, -1.04926500),
    'E02': (-0.03733627, 0.01682105, -1.05319997),
    'E03': (-0.04219516, 0.02581395, -1.04814710),
    'E04': (-0.03836330, 0.02487228, -1.05155988),
}


@dataclass(frozen=True)
class MMFiMount:
    lidar_to_radar: np.ndarray
    radar_origin_in_lidar_m: np.ndarray
    radar_height_m: float

    def mount_frame(self, frame):
        person, = frame['persons']
        rotation = self.lidar_to_radar @ Rotation.from_rotvec(person['Rh']).as_matrix()
        translation = self.lidar_to_radar @ (person['Th'] - self.radar_origin_in_lidar_m)
        mounted = person | dict(Rh=Rotation.from_matrix(rotation).as_rotvec().tolist(),
                                Th=translation.tolist())
        return frame | {'persons': [mounted]}


def mount_for_sequence(sequence: str) -> MMFiMount:
    """Assume a level radar aimed along the horizontal projection of LiDAR +X."""
    scene = sequence.split('/', 1)[0]
    a, b, c = LIDAR_FLOOR_PLANES[scene]
    normal = np.array([-a, -b, 1.])
    normal_length = np.linalg.norm(normal)
    up = normal / normal_length
    forward = np.array([1., 0., 0.]) - up[0] * up
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    return MMFiMount(lidar_to_radar=np.stack((right, up, -forward)),
                     radar_origin_in_lidar_m=-RADAR_BELOW_LIDAR_M * up,
                     radar_height_m=float(-c / normal_length - RADAR_BELOW_LIDAR_M))
