"""Human-only, single-bounce real ADC synthesis from posed SMPL meshes."""

import numpy as np

from .fmcw import (
    ADC_RATE, ADC_START, ARRAY_X, ARRAY_Z, C, CHANNEL_PHASE, CHIRP_PERIOD,
    RAW_SHAPE, RX, SAMPLES, SLOPE, SLOW, START_HZ, TX,
)
from .physics_visibility import _face_occluded


class SurfaceSampler:
    """Use fixed, area-weighted face centers with full-mesh line-of-sight checks."""

    def __init__(self, geometry, pose, patches, seed):
        self.geometry = geometry
        self.pose = pose
        self.faces = geometry.faces
        self.seed = seed
        neutral = geometry.template_vertices[self.faces].astype(float)
        area = np.linalg.norm(np.cross(neutral[:, 1] - neutral[:, 0],
                                       neutral[:, 2] - neutral[:, 0]), axis=1) / 2
        cdf = np.cumsum(area)
        selected = np.searchsorted(cdf, (np.arange(patches) + .5) * cdf[-1] / patches)
        self.indices, count = np.unique(selected, return_counts=True)
        self.area_scale = count * cdf[-1] / (patches * area[self.indices])

    def mesh(self, frame):
        people = {}
        for person in frame["persons"]:
            identity = int(person["id"])
            if identity in people:
                raise ValueError(f"Duplicate SMPL identity {identity}")
            vertices = self.geometry.world_mesh(person)["vertices"]
            people[identity] = self.pose.local(vertices)[self.faces]
        return people

    def scatterers(self, current, neighbors):
        """Return [range, range-rate, b/e direction cosines, magnitude, phase]."""
        if not current:
            return np.empty((0, 6))
        triangles = np.concatenate(list(current.values()))
        v0 = triangles[:, 0]
        e1, e2 = triangles[:, 1] - v0, triangles[:, 2] - v0
        origin = np.zeros(3)
        result = []
        for identity, mesh in current.items():
            tri = mesh[self.indices]
            center = tri.mean(axis=1)
            distances = np.linalg.norm(center, axis=1)
            cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            double_area = np.linalg.norm(cross, axis=1)
            direction = center / np.maximum(distances, 1e-9)[:, None]
            projected_area = -np.einsum("ij,ij->i", cross, direction)
            visible = (center[:, 2] < 0) & (distances >= .2) & (projected_area > 0)
            for i in np.flatnonzero(visible):
                visible[i] = not _face_occluded(origin, direction[i], v0, e1, e2, distances[i] - 1e-4)
            centers_by_time = [(dt, other[identity][self.indices].mean(axis=1))
                               for dt, other in neighbors if identity in other]
            centers_by_time.append((0., center))
            first, last = min(centers_by_time, key=lambda x: x[0]), max(centers_by_time, key=lambda x: x[0])
            velocity = (last[1] - first[1]) / (last[0] - first[0]) if last[0] > first[0] else np.zeros_like(center)
            vr = np.einsum("ij,ij->i", velocity, direction)
            # An area-weighted diffuse voltage proxy, with two-way spreading.
            facing = projected_area[visible] / double_area[visible]
            amplitude = (.5 * projected_area[visible] * self.area_scale[visible]
                         * np.sqrt(facing) / distances[visible]**2)
            generator = np.random.default_rng(np.random.SeedSequence([self.seed, identity % 2**32]))
            phase = generator.uniform(-np.pi, np.pi, size=len(tri))
            result.append(np.column_stack((distances[visible], vr[visible],
                                           -direction[visible, 0], direction[visible, 1],
                                           amplitude, phase[visible])))
        return np.concatenate(result)


def synthesize_adc(scatterers, generator, *, gain, noise_std):
    """Synthesize real dechirped samples in the acquisition file's channel order.

    Motion is linear within each frame. Carrier phase is updated every chirp.
    Beat frequency is held within 16 slow-time samples (5.12 ms per TX).
    """
    adc = generator.normal(0., noise_std, RAW_SHAPE)
    if len(scatterers):
        distance, speed, b, e, magnitude, phase = scatterers.T
        fast = ADC_START + np.arange(SAMPLES) / ADC_RATE
        fast_center = fast.mean()
        count = RAW_SHAPE[0]
        slow = (np.arange(count) - (count - 1) / 2) * CHIRP_PERIOD
        delays = 2 * (distance + slow[:, None] * speed) / C
        # Phase of TX(t) * conj(RX(t)); positive beats enter the retained range FFT bins.
        carrier = 2 * np.pi * (delays * (START_HZ + SLOPE * fast_center) - SLOPE * delays**2 / 2)
        virtual_array = 2 * np.pi * (ARRAY_X[:, None] * b + ARRAY_Z[:, None] * e)
        path = (gain * magnitude * np.exp(1j * (virtual_array + CHANNEL_PHASE[:, None] + phase)))
        for tx in range(TX):
            rx_path = path[tx * RX:(tx + 1) * RX].astype(np.complex64)
            for start in range(0, SLOW, 16):
                chirps = tx + TX * np.arange(start, start + 16)
                delay = delays[chirps].mean(axis=0)
                tones = np.exp(2j * np.pi * SLOPE * delay[:, None] * (fast - fast_center)).astype(np.complex64)
                weights = np.exp(1j * carrier[chirps]).astype(np.complex64)
                adc[chirps] += ((weights[:, None, :] * rx_path) @ tones).real
    clipped = int(np.count_nonzero((adc < -32768) | (adc > 32767)))
    return np.clip(np.rint(adc), -32768, 32767).astype("<i2"), clipped
