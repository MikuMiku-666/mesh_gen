"""Single horizontal ground plane for the ADC-level FMCW synthesizer.

The static return ``TX -> ground -> RX`` and the human-assisted returns
``TX -> ground -> H -> RX`` and ``TX -> H -> ground -> RX`` are evaluated with
the image method.  TX and RX physical positions come from a rank-one
decomposition of the calibrated virtual phase coordinates.  That split is
defined up to moving a common vector between TX and RX; centering both element
sets fixes the gauge.  The virtual centroid is placed at the CSV range origin,
so direct and ground paths share one phase reference.  The absolute TX/RX
geometry and phase-center offset still need hardware calibration.  Each path
gets one round-trip length per TDM channel and is added coherently to the
direct SMPL echo before the shared range FFT, CFAR and DBF chain.

This is the first-round switch model from the review: one horizontal plane, a
constant complex reflection coefficient, no antenna pattern, and the sampler's
diffuse face proxy extended to the third propagation leg.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .fmcw import ARRAY_X, ARRAY_Z, C, RX, START_HZ, TX
from .physics_visibility import _face_occluded
from .scattering import (
    AntennaPattern, boresight_cosine, ground_coefficient as reflection_coefficient,
    surface_mix,
)

PLANE_NORMAL_WORLD = np.array([0., 0., 1.])


@lru_cache(maxsize=1)
def _cached_elements():
    wavelength = C / START_HZ
    virtual = np.column_stack((ARRAY_X, -ARRAY_Z, np.zeros(TX * RX)))
    grid = virtual.reshape(TX, RX, 3)
    centered = grid - grid.mean(axis=(0, 1), keepdims=True)
    tx = centered.mean(axis=1)
    rx = centered.mean(axis=0)
    residual = (centered - tx[:, None, :] - rx[None, :, :]) * wavelength
    return tx * wavelength, rx * wavelength, float(np.sqrt((residual**2).mean())), float(np.abs(residual).max())


def element_positions():
    """Local TX/RX positions in meters, TX-major and RX-minor like the ADC rows."""
    tx, rx, _, _ = _cached_elements()
    return tx.copy(), rx.copy()


def element_fit_error():
    """Rank-one decomposition residual of the calibrated virtual array, in wavelengths."""
    _, _, rms, maximum = _cached_elements()
    return {"rms_wavelengths": rms / (C / START_HZ),
            "max_wavelengths": maximum / (C / START_HZ)}


@dataclass(frozen=True)
class GroundReflection:
    """Ground reflection: first-round constant coefficient or angle-dependent Fresnel."""

    height: float = 0.
    magnitude: float = .5
    phase_deg: float = 180.
    static_amplitude: float = .01
    human: bool = True
    static: bool = False
    model: str = "constant"
    epsilon_r: float = 5.5
    conductivity: float = .01
    polarization: str = "h"
    roughness_m: float = 0.

    @property
    def coefficient(self):
        return self.magnitude * np.exp(1j * np.deg2rad(self.phase_deg))

    def ground_gamma(self, cos_theta):
        return reflection_coefficient(cos_theta, self)


@dataclass(frozen=True)
class GroundPaths:
    """Per-path round-trip length and rate, one column per TDM channel."""

    ranges: np.ndarray
    speeds: np.ndarray
    amplitudes: np.ndarray
    phases: np.ndarray

    def __len__(self):
        return len(self.amplitudes)

    @classmethod
    def empty(cls):
        return cls(np.empty((0, TX * RX)), np.empty((0, TX * RX)),
                   np.empty(0), np.empty(0))

    @classmethod
    def stack(cls, parts):
        parts = [part for part in parts if len(part)]
        if not parts:
            return cls.empty()
        return cls(*(np.concatenate([getattr(part, name) for part in parts])
                     for name in ("ranges", "speeds", "amplitudes", "phases")))


def local_plane(pose, height):
    """Plane ``normal . p + offset = 0`` in the radar frame."""
    normal = PLANE_NORMAL_WORLD @ pose.radar_to_world
    norm = np.linalg.norm(normal)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Invalid radar rotation")
    return normal / norm, float((PLANE_NORMAL_WORLD @ pose.origin - height) / norm)


def mirror_points(points, normal, offset):
    points = np.asarray(points, dtype=np.float64)
    signed = points @ normal + offset
    return points - 2 * signed[..., None] * normal


def reflection_point(source, targets, normal, offset):
    """Specular ground point of a source-target segment via the mirrored source."""
    source = np.asarray(source, dtype=np.float64).reshape(3)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    source_above = float(source @ normal + offset)
    target_above = targets @ normal + offset
    image = source - 2 * source_above * normal
    denominator = source_above + target_above
    fraction = np.zeros_like(target_above)
    np.divide(source_above, denominator, out=fraction, where=denominator > 1e-9)
    points = image + fraction[:, None] * (targets - image)
    valid = (source_above > 1e-6) & (target_above > 1e-6)
    return points, image, valid


def _channel_ranges(centers, image, direct, *, image_is_tx):
    """Round-trip lengths in TX-major, RX-minor channel order."""
    leg_image = np.linalg.norm(centers[:, None, :] - image[None, :, :], axis=2)
    leg_direct = np.linalg.norm(centers[:, None, :] - direct[None, :, :], axis=2)
    if image_is_tx:
        return (leg_image[:, :, None] + leg_direct[:, None, :]).reshape(len(centers), -1)
    return (leg_direct[:, :, None] + leg_image[:, None, :]).reshape(len(centers), -1)


def _velocity(kept, centers_by_time, helper):
    if not centers_by_time:
        return np.zeros((len(kept), TX * RX))
    first, last = min(centers_by_time, key=lambda item: item[0]), max(centers_by_time, key=lambda item: item[0])
    if last[0] <= first[0]:
        return np.zeros((len(kept), TX * RX))
    at_first = helper(first[1][kept])
    at_last = helper(last[1][kept])
    return (at_last - at_first) / (last[0] - first[0])


def _face_phases(seed, identity, count):
    generator = np.random.default_rng(np.random.SeedSequence([seed, identity % 2**32]))
    return generator.uniform(-np.pi, np.pi, size=count)


def _segment_clear(start, end, v0, e1, e2, *, start_offset=0.):
    delta = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(delta))
    if length <= start_offset + 1e-4:
        return False
    direction = delta / length
    origin = np.asarray(start, dtype=np.float64) + start_offset * direction
    return not _face_occluded(origin, direction, v0, e1, e2,
                              length - start_offset - 1e-4)


def _visible_from_origin(triangles, v0, e1, e2):
    """Direct line-of-sight mask used by the baseline SurfaceSampler."""
    center = triangles.mean(axis=1)
    cross = np.cross(triangles[:, 1] - triangles[:, 0],
                     triangles[:, 2] - triangles[:, 0])
    direction = center / np.maximum(np.linalg.norm(center, axis=1), 1e-9)[:, None]
    projected = -np.einsum("ij,ij->i", cross, direction)
    distances = np.linalg.norm(center, axis=1)
    visible = (center[:, 2] < 0) & (distances >= .2) & (projected > 0)
    origin = np.zeros(3)
    for i in np.flatnonzero(visible):
        visible[i] = not _face_occluded(origin, direction[i], v0, e1, e2,
                                        distances[i] - 1e-4)
    return visible


def _ground_amplitude(area, area_scale, normal, incoming, outgoing, r_in, r_out, r_extra):
    """Bistatic extension of the sampler's diffuse voltage proxy.

    The direct proxy divides by the two propagation legs squared; a
    ground-bounce path adds the source-ground or ground-receiver leg.
    """
    facing = np.maximum(np.einsum("ij,ij->i", normal, incoming), 0.)
    facing *= np.maximum(np.einsum("ij,ij->i", normal, outgoing), 0.)
    safe_in = np.maximum(r_in, 1e-6)
    safe_out = np.maximum(r_out, 1e-6)
    safe_extra = np.maximum(r_extra, 1e-6)
    return (.5 * area * area_scale * facing**.75
            / (np.sqrt(2.) * safe_in * safe_out * safe_extra))


def _physical_ground_amplitude(area, area_scale, normal, incoming, outgoing,
                               r_in, r_out, r_extra, material):
    mix = surface_mix(normal, incoming, outgoing, material)
    safe_in = np.maximum(r_in, 1e-6)
    safe_out = np.maximum(r_out, 1e-6)
    safe_extra = np.maximum(r_extra, 1e-6)
    return .5 * area * area_scale * mix / (safe_in * safe_out * safe_extra)


def _antenna_gain(antenna, tx_direction, rx_direction):
    if antenna is None or antenna.cosine_exponent is None:
        return 1.
    return (antenna.voltage(boresight_cosine(tx_direction))
            * antenna.voltage(boresight_cosine(rx_direction)))


def _unit(vector):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.divide(vector, np.maximum(length, 1e-9), out=np.zeros_like(vector),
                     where=length > 1e-9), length[..., 0]


def static_ground_paths(pose, config, antenna=None):
    if not config.static or config.static_amplitude <= 0:
        return GroundPaths.empty()
    if config.model == "constant" and config.magnitude <= 0:
        return GroundPaths.empty()
    tx, rx = element_positions()
    normal, offset = local_plane(pose, config.height)
    above = tx @ normal + offset
    if np.any(above <= 1e-6):
        return GroundPaths.empty()
    image = tx - 2 * above[:, None] * normal
    ranges = np.linalg.norm(image[:, None, :] - rx[None, :, :], axis=2).reshape(1, -1)
    tx_center, rx_center = tx.mean(axis=0), rx.mean(axis=0)
    ground, _, valid = reflection_point(tx_center, rx_center[None, :], normal, offset)
    if not valid[0]:
        return GroundPaths.empty()
    leg = np.linalg.norm(tx_center - ground[0])
    gamma = config.ground_gamma(float((tx_center @ normal + offset) / max(leg, 1e-9)))
    gain = _antenna_gain(antenna, ground[0] - tx_center, ground[0] - rx_center)
    return GroundPaths(ranges, np.zeros_like(ranges),
                       np.array([abs(gamma) * config.static_amplitude * float(gain)]),
                       np.array([np.angle(gamma)]))


def human_ground_paths(sampler, current, neighbors, config):
    """Both single-bounce human-ground directions for the selected faces."""
    if not config.human or not current:
        return GroundPaths.empty()
    if config.model == "constant" and config.magnitude <= 0:
        return GroundPaths.empty()
    antenna = getattr(sampler, "antenna", None)
    material = getattr(sampler, "material", None)
    tx, rx = element_positions()
    tx_center, rx_center = tx.mean(axis=0), rx.mean(axis=0)
    normal, offset = local_plane(sampler.pose, config.height)
    all_triangles = np.concatenate(list(current.values()))
    v0 = all_triangles[:, 0]
    e1 = all_triangles[:, 1] - v0
    e2 = all_triangles[:, 2] - v0
    parts = []
    for identity, mesh in current.items():
        triangles = mesh[sampler.indices]
        centers = triangles.mean(axis=1)
        cross = np.cross(triangles[:, 1] - triangles[:, 0],
                         triangles[:, 2] - triangles[:, 0])
        double_area = np.linalg.norm(cross, axis=1)
        usable = double_area > 1e-10
        face_normal = np.zeros_like(cross)
        np.divide(cross, double_area[:, None], out=face_normal, where=usable[:, None])
        area = .5 * double_area
        above = centers @ normal + offset
        visible = _visible_from_origin(triangles, v0, e1, e2)
        visible &= usable & (above > 1e-3)
        face_phases = _face_phases(sampler.seed, identity, len(triangles))
        centers_by_time = [(dt, other[identity][sampler.indices].mean(axis=1))
                           for dt, other in neighbors if identity in other]
        centers_by_time.append((0., centers))
        for incoming_is_ground in (True, False):
            if incoming_is_ground:
                ground, _, ok = reflection_point(tx_center, centers, normal, offset)
                image_elements = mirror_points(tx, normal, offset)
                direct_elements = rx
                incoming_vector = ground - centers
                outgoing_vector = rx_center - centers
            else:
                ground, _, ok = reflection_point(rx_center, centers, normal, offset)
                image_elements = mirror_points(rx, normal, offset)
                direct_elements = tx
                incoming_vector = tx_center - centers
                outgoing_vector = ground - centers
            incoming, r_in = _unit(incoming_vector)
            outgoing, r_out = _unit(outgoing_vector)
            if incoming_is_ground:
                r_extra = np.linalg.norm(ground - tx_center, axis=1)
            else:
                r_extra = np.linalg.norm(ground - rx_center, axis=1)
            mask = (visible & ok & (r_in > .05) & (r_out > .05) & (r_extra > .05)
                    & (np.einsum("ij,ij->i", face_normal, incoming) > 0.)
                    & (np.einsum("ij,ij->i", face_normal, outgoing) > 0.))
            keep = []
            for i in np.flatnonzero(mask):
                if incoming_is_ground:
                    clear = (_segment_clear(tx_center, ground[i], v0, e1, e2)
                             and _segment_clear(ground[i], centers[i], v0, e1, e2,
                                                start_offset=1e-3))
                else:
                    clear = (_segment_clear(centers[i], ground[i], v0, e1, e2,
                                            start_offset=1e-3)
                             and _segment_clear(ground[i], rx_center, v0, e1, e2))
                if clear:
                    keep.append(i)
            if not keep:
                continue
            kept = np.asarray(keep)
            ranges = _channel_ranges(centers[kept], image_elements, direct_elements,
                                     image_is_tx=incoming_is_ground)

            def ranges_at(centers_at_time):
                return _channel_ranges(centers_at_time, image_elements, direct_elements,
                                       image_is_tx=incoming_is_ground)

            speeds = _velocity(kept, centers_by_time, ranges_at)
            cos_ground = ((tx_center if incoming_is_ground else rx_center) @ normal
                          + offset) / np.maximum(r_extra[kept], 1e-9)
            gamma = config.ground_gamma(np.clip(cos_ground, 0., 1.))
            if incoming_is_ground:
                tx_direction = ground[kept] - tx_center
                rx_direction = centers[kept] - rx_center
            else:
                tx_direction = centers[kept] - tx_center
                rx_direction = ground[kept] - rx_center
            if material is not None and material.model == "physical":
                amplitude = _physical_ground_amplitude(
                    area[kept], sampler.area_scale[kept], face_normal[kept],
                    incoming[kept], outgoing[kept], r_in[kept], r_out[kept],
                    r_extra[kept], material)
            else:
                amplitude = _ground_amplitude(
                    area[kept], sampler.area_scale[kept], face_normal[kept],
                    incoming[kept], outgoing[kept], r_in[kept], r_out[kept],
                    r_extra[kept])
            amplitude = np.abs(gamma) * _antenna_gain(antenna, tx_direction, rx_direction) * amplitude
            parts.append(GroundPaths(ranges, speeds, amplitude,
                                     face_phases[kept] + np.angle(gamma)))
    return GroundPaths.stack(parts)