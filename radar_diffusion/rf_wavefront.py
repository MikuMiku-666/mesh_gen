"""Angular first hits and scalar physical optics for FMCW channel synthesis."""

from dataclasses import dataclass

import numpy as np

from .fmcw import C, RX, TX
from .ground_reflection import element_positions, local_plane, mirror_points
from .physics_visibility import _cached_angular_pixels, _face_occluded, angular_first_hits
from .rf_materials import CENTER_HZ, field_gain, layer_reflection, textile_reflection
from .scattering import roughness_attenuation


WAVE_NUMBER = 2 * np.pi * CENTER_HZ / C


@dataclass(frozen=True)
class ChannelPaths:
    """Round-trip length, length rate and complex voltage, all TX-major."""

    ranges: np.ndarray
    speeds: np.ndarray
    voltage: np.ndarray

    def __len__(self):
        return len(self.ranges)

    @classmethod
    def stack(cls, paths):
        paths = [path for path in paths if len(path)]
        if not paths:
            empty = np.empty((0, TX * RX))
            return cls(empty, empty, empty.astype(complex))
        return cls(*(np.concatenate([getattr(path, name) for path in paths])
                     for name in ("ranges", "speeds", "voltage")))


def unit(vector):
    length = np.linalg.norm(vector, axis=-1)
    return vector / np.maximum(length[..., None], 1e-12), length


def _refine_pixels(depth, threshold):
    """Mark both sides of a depth jump or the boundary of a first-hit silhouette."""
    refine = np.zeros_like(depth, dtype=bool)
    for a, b, left, right in (
        (depth[:-1], depth[1:], refine[:-1], refine[1:]),
        (depth[:, :-1], depth[:, 1:], refine[:, :-1], refine[:, 1:]),
    ):
        fa, fb = np.isfinite(a), np.isfinite(b)
        both = fa & fb
        jump = fa ^ fb
        jump[both] = np.abs(a[both] - b[both]) > threshold * np.minimum(a[both], b[both])
        left |= jump
        right |= jump
    return refine


def first_hits(triangles, normals, origin, transform, *, limit, step, refinements, backend):
    """Return disjoint angular cells with first hits and their integration footprints."""
    local = (triangles - origin) @ transform
    front = np.einsum("ij,ij->i", normals, origin - triangles[:, 0]) > 0.
    in_front = local[:, :, 2] < -1e-6
    active = None
    ids, ranges, directions, solid_angles, widths = [], [], [], [], []
    for level in range(refinements + 1):
        pixels = _cached_angular_pixels(limit, step, 2**level)
        n = pixels["n"]
        depth, face = angular_first_hits(local, front, in_front, np.zeros(3), pixels, limit,
                                         raster_backend=backend, active=active)
        refine = np.zeros((n, n), dtype=bool)
        if level < refinements:
            refine = _refine_pixels(depth.reshape(n, n), .05)
            if active is not None:
                refine &= active.reshape(n, n)
        keep = (face >= 0) & ~refine.ravel()
        ids.append(face[keep])
        ranges.append(depth[keep])
        directions.append(pixels["directions"][keep])
        solid_angles.append(pixels["solid_angle"][keep])
        widths.append(np.full(keep.sum(), np.deg2rad(pixels["sub_step_deg"])))
        if not refine.any():
            break
        active = refine.repeat(2, axis=0).repeat(2, axis=1).ravel()
    face, distance, direction, omega, width = map(np.concatenate,
                                                  (ids, ranges, directions, solid_angles, widths))
    world_direction = direction @ transform.T
    cosine = -np.einsum("ij,ij->i", world_direction, normals[face])
    keep = (cosine >= .025) & (distance >= .05)
    face, distance, direction, omega, width = (item[keep] for item in
                                                (face, distance, direction, omega, width))
    cosine, world_direction = cosine[keep], world_direction[keep]
    position = origin + distance[:, None] * world_direction
    # Derivatives of the surface intersection w.r.t. both angular coordinates.
    db = np.sqrt(1. - direction[:, 0]**2)
    de = np.sqrt(1. - direction[:, 1]**2)
    zeros = np.zeros(len(face))
    tangent_b = np.column_stack((-db, zeros, direction[:, 0] * db / direction[:, 2]))
    tangent_e = np.column_stack((zeros, -de, direction[:, 1] * de / direction[:, 2]))
    tangents = np.stack((tangent_b, tangent_e), axis=1) @ transform.T
    normal_rate = np.einsum("nkd,nd->nk", tangents, normals[face])
    tangents += (normal_rate / cosine[:, None])[..., None] * world_direction[:, None]
    area = distance**2 * omega / cosine
    footprint = tangents * (distance * width)[:, None, None]
    return face, position, area, footprint


def _vertex_weights(triangles, points):
    edge1, edge2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    offset = points - triangles[:, 0]
    gram = np.stack((np.sum(edge1 * edge1, axis=1), np.sum(edge1 * edge2, axis=1),
                     np.sum(edge2 * edge2, axis=1)), axis=1)
    uu, uv, vv = gram.T
    u, v = np.sum(edge1 * offset, axis=1), np.sum(edge2 * offset, axis=1)
    determinant = uu * vv - uv**2
    second = (vv * u - uv * v) / determinant
    third = (uu * v - uv * u) / determinant
    return np.column_stack((1. - second - third, second, third))


def _velocity(current, neighbors, faces, points):
    result = np.zeros_like(points)
    offset = 0
    for identity, mesh in current.items():
        selected = (faces >= offset) & (faces < offset + len(mesh))
        face = faces[selected] - offset
        weights = _vertex_weights(mesh[face], points[selected])
        frames = [(time, frame[identity]) for time, frame in neighbors if identity in frame]
        frames.append((0., mesh))
        first, last = min(frames, key=lambda item: item[0]), max(frames, key=lambda item: item[0])
        if last[0] > first[0]:
            delta = (last[1][face] - first[1][face]) / (last[0] - first[0])
            result[selected] = np.einsum("nv,nvd->nd", weights, delta)
        offset += len(mesh)
    return result


def _clear_segment(start, end, mesh):
    direction, length = unit(end - start)
    return not _face_occluded(start + direction * 1e-5, direction, *mesh, length - 2e-5)


def _floor_visibility(points, image, normal, offset, mesh):
    """Check the actual broken ray and the corresponding direct leg."""
    fraction = (image @ normal + offset) / ((image - points) @ normal)
    bounce = image + fraction[:, None] * (points - image)
    return np.array([_clear_segment(np.zeros(3), ground, mesh)
                     and _clear_segment(ground, point, mesh)
                     and _clear_segment(np.zeros(3), point, mesh)
                     for ground, point in zip(bounce, points)], dtype=bool)


class PhysicalOptics:
    def __init__(self, pose, textile, gap_m, floor, floor_height, floor_roughness_m, polarization,
                 antenna, pattern, *, limit, step, refinements, backend):
        self.textile = textile
        self.gap_m = gap_m
        self.floor = floor
        self.floor_roughness_m = floor_roughness_m
        self.polarization = polarization
        self.antenna = antenna
        self.pattern = pattern or (None, None)
        self.grid = dict(limit=limit, step=step, refinements=refinements, backend=backend)
        self.tx, self.rx = element_positions()
        self.normal, self.offset = local_plane(pose, floor_height)
        self.mirror = np.eye(3) - 2. * np.outer(self.normal, self.normal)
        self.tx_image = mirror_points(self.tx, self.normal, self.offset)
        self.rx_image = mirror_points(self.rx, self.normal, self.offset)
        self.image = -2. * self.offset * self.normal

    def _ground_field(self, cosine):
        reflection = layer_reflection(cosine, [], self.floor, WAVE_NUMBER, self.polarization)
        return reflection * roughness_attenuation(cosine, self.floor_roughness_m, CENTER_HZ)

    def _surface_field(self, points, normal, area, footprint, velocity, tx_ground, rx_ground):
        tx = self.tx_image if tx_ground else self.tx
        rx = self.rx_image if rx_ground else self.rx
        incoming, r_tx = unit(points[:, None] - tx)
        outgoing, r_rx = unit(points[:, None] - rx)
        cos_tx = np.maximum(-np.einsum("nid,nd->ni", incoming, normal), 0.)
        cos_rx = np.maximum(-np.einsum("nid,nd->ni", outgoing, normal), 0.)
        # Scalar Kirchhoff obliquity factor, with illumination from both sides tested.
        obliquity = .5 * (cos_tx[:, :, None] + cos_rx[:, None, :])
        obliquity *= (cos_tx[:, :, None] > 0.) & (cos_rx[:, None, :] > 0.)
        tx_reflection = textile_reflection(cos_tx, self.textile, self.gap_m, WAVE_NUMBER, self.polarization)
        rx_reflection = textile_reflection(cos_rx, self.textile, self.gap_m, WAVE_NUMBER, self.polarization)
        # Conjugate EM phasors for the acquisition's positive-beat dechirp convention.
        field = .5 * np.conjugate(tx_reflection[:, :, None] + rx_reflection[:, None, :])
        gradient = incoming[:, :, None] + outgoing[:, None, :]
        # Integrate the linearized carrier phase over each angular-cell footprint.
        phase_width = np.einsum("ntkd,nud->ntku", gradient, footprint)
        integral = np.sinc(phase_width * WAVE_NUMBER / (2 * np.pi)).prod(axis=-1)
        voltage = (area[:, None, None] * obliquity * field * integral
                   / (4 * np.pi * r_tx[:, :, None] * r_rx[:, None, :]))
        if tx_ground:
            voltage *= np.conjugate(self._ground_field(incoming @ self.normal))[:, :, None]
            incoming = incoming @ self.mirror
        if rx_ground:
            voltage *= np.conjugate(self._ground_field(outgoing @ self.normal))[:, None, :]
            outgoing = outgoing @ self.mirror
        voltage *= (field_gain(self.pattern[0], self.antenna, incoming)[:, :, None]
                    * field_gain(self.pattern[1], self.antenna, outgoing)[:, None, :])
        ranges = r_tx[:, :, None] + r_rx[:, None, :]
        speeds = np.einsum("ntkd,nd->ntk", gradient, velocity)
        shape = (len(points), TX * RX)
        return ChannelPaths(ranges.reshape(shape), speeds.reshape(shape), voltage.reshape(shape))

    def surface_paths(self, current, neighbors, *, direct=True, ground=False):
        if not current:
            return ChannelPaths.stack([])
        triangles = np.concatenate(list(current.values()))
        v0 = triangles[:, 0]
        edges = triangles[:, 1] - v0, triangles[:, 2] - v0
        normals, _ = unit(np.cross(*edges))
        paths = []
        for is_ground in (False, True):
            if (is_ground and not ground) or (not is_ground and not direct):
                continue
            origin = self.image if is_ground else np.zeros(3)
            transform = self.mirror if is_ground else np.eye(3)
            faces, points, area, footprint = first_hits(triangles, normals, origin, transform,
                                                         **self.grid)
            if is_ground:
                above = points @ self.normal + self.offset > 1e-3
                keep = np.flatnonzero(above)
                keep = keep[_floor_visibility(points[keep], self.image, self.normal, self.offset,
                                               (v0, *edges))]
                faces, points, area, footprint = (a[keep] for a in (faces, points, area, footprint))
            if not len(points):
                continue
            velocity = _velocity(current, neighbors, faces, points)
            legs = ((True, False), (False, True)) if is_ground else ((False, False),)
            for tx_ground, rx_ground in legs:
                paths.append(self._surface_field(points, normals[faces], area, footprint, velocity,
                                                 tx_ground, rx_ground))
        return ChannelPaths.stack(paths)

    def static_floor_path(self, current):
        vector, length = unit(self.rx[None, :, :] - self.tx_image[:, None, :])
        cosine = vector @ self.normal
        fraction = -(self.tx_image @ self.normal + self.offset)[:, None] / np.maximum(cosine, 1e-9)
        bounce = self.tx_image[:, None, :] + vector * fraction[..., None]
        tx_direction = vector @ self.mirror
        rx_direction = -vector
        gains_tx = field_gain(self.pattern[0], self.antenna, tx_direction.transpose(1, 0, 2)).T
        gains_rx = field_gain(self.pattern[1], self.antenna, rx_direction)
        voltage = (np.conjugate(self._ground_field(cosine)) * gains_tx * gains_rx
                   / (2 * WAVE_NUMBER * np.maximum(length, 1e-9)))
        if current:
            triangles = np.concatenate(list(current.values()))
            v0 = triangles[:, 0]
            mesh = (v0, triangles[:, 1] - v0, triangles[:, 2] - v0)
            for tx, rx in np.ndindex(TX, RX):
                if not (_clear_segment(self.tx[tx], bounce[tx, rx], mesh)
                        and _clear_segment(self.rx[rx], bounce[tx, rx], mesh)):
                    voltage[tx, rx] = 0.
        return ChannelPaths(length.reshape(1, -1), np.zeros((1, TX * RX)), voltage.reshape(1, -1))
