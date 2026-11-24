"""First-order scalar UTD for explicitly identified, convex physical wedges."""

import json

import numpy as np
from scipy.special import erfcx

from .fmcw import RX, TX
from .rf_materials import field_gain, layer_reflection, textile_reflection
from .rf_wavefront import ChannelPaths, WAVE_NUMBER, _clear_segment, unit


def load_wedges(path, faces, vertex_count):
    """Each wedge gives endpoints, then one point on each adjacent face."""
    world, attached = [], []
    triangles = {tuple(sorted(face)) for face in faces}
    for edge in json.loads(path.read_text(encoding="utf-8"))["wedges"]:
        if set(edge) == {"world"}:
            points = np.asarray(edge["world"], dtype=float)
            if points.shape != (4, 3) or not np.isfinite(points).all() or _basis(points) is None:
                raise ValueError("World wedges require four finite XYZ points defining a convex edge")
            world.append(points)
        elif set(edge) == {"mesh_vertices"}:
            indices = np.asarray(edge["mesh_vertices"])
            if (indices.shape != (4,) or not np.issubdtype(indices.dtype, np.integer)
                    or len(set(indices)) != 4 or (indices < 0).any()
                    or (indices >= vertex_count).any()
                    or any(tuple(sorted([*indices[:2], i])) not in triangles for i in indices[2:])):
                raise ValueError("Attached wedges must name an edge and the third vertex of each incident face")
            attached.append(indices)
        else:
            raise ValueError("Each wedge must specify exactly one of world or mesh_vertices")
    return world, attached


def _basis(points):
    start, stop, face0, face1 = points
    axis, length = unit(stop - start)
    face_vectors = np.stack((face0, face1)) - start
    face, width = unit(face_vectors - (face_vectors @ axis)[:, None] * axis)
    interior = np.arccos(np.clip(face[0] @ face[1], -1., 1.))
    # UTD is asymptotic. Ignore degenerate, sub-wavelength and near-flat wedges.
    if length < 2 * np.pi / WAVE_NUMBER or (width < 1e-6).any() or not .01 < interior < np.pi - .01:
        return None
    cross = np.cross(axis, face[0])
    if cross @ face[1] > 0.:
        cross = -cross
    return axis, length, face[0], cross, 2 * np.pi - interior


def _stationary_points(points, tx, rx):
    start, stop = points[:2]
    axis, length = unit(stop - start)
    tx_along, rx_along = (tx - start) @ axis, (rx - start) @ axis
    tx_radius = np.linalg.norm(tx - start - tx_along[:, None] * axis, axis=-1)
    rx_radius = np.linalg.norm(rx - start - rx_along[:, None] * axis, axis=-1)
    along = ((tx_along[:, None] * rx_radius + rx_along * tx_radius[:, None])
             / np.maximum(tx_radius[:, None] + rx_radius, 1e-12))
    return start + along[..., None] * axis, (along > 0.) & (along < length)


def _transition_term(beta, n, sign, k_l):
    # Sionna EM primer (157–164). Evaluate the analytic F(x) with erfcx.
    psi = (np.pi + sign * beta) / (2 * n)
    pole = np.rint(psi / np.pi) * np.pi
    displacement = psi - pole
    displacement = np.where(np.abs(displacement) < 1e-8,
                            np.copysign(1e-8, displacement), displacement)
    root = np.sqrt(2. * k_l) * np.abs(np.sin(n * displacement))
    rotation = np.exp(1j * np.pi / 4)
    transition = np.sqrt(np.pi) * root * rotation * erfcx(rotation * root)
    return transition / np.tan(displacement)


def _wedge_field(points, coefficient, optics, mesh):
    basis = _basis(points)
    if basis is None:
        return ChannelPaths.stack([])
    axis, _, x, y, exterior = basis
    spot, valid = _stationary_points(points, optics.tx, optics.rx)
    source, r_tx = unit(optics.tx[:, None, :] - spot)
    receiver, r_rx = unit(optics.rx[None, :, :] - spot)
    phi_in = np.mod(np.arctan2(source @ y, source @ x), 2 * np.pi)
    phi_out = np.mod(np.arctan2(receiver @ y, receiver @ x), 2 * np.pi)
    sine = np.sqrt(np.maximum(1. - (source @ axis)**2, 0.))
    valid &= ((phi_in <= exterior) & (phi_out <= exterior) & (sine > 1e-6)
              & (r_tx > .05) & (r_rx > .05) & (source[..., 2] > 0.) & (receiver[..., 2] > 0.))
    if mesh is not None:
        for i, j in zip(*np.nonzero(valid)):
            valid[i, j] = (_clear_segment(optics.tx[i], spot[i, j], mesh)
                           and _clear_segment(optics.rx[j], spot[i, j], mesh))
    if not valid.any():
        return ChannelPaths.stack([])
    side_normal = -np.sin(exterior) * x + np.cos(exterior) * y
    gamma0, gamman = coefficient(np.abs(source @ y)), coefficient(np.abs(source @ side_normal))
    swap = phi_in > np.pi
    phi_in, phi_out = np.where(swap, exterior - phi_in, phi_in), np.where(swap, exterior - phi_out, phi_out)
    gamma0, gamman = np.where(swap, gamman, gamma0), np.where(swap, gamma0, gamman)
    gamman = np.where(exterior > phi_in + np.pi, -1., gamman)
    n = exterior / np.pi
    length = r_tx + r_rx
    k_l = WAVE_NUMBER * r_tx * r_rx / np.maximum(length, 1e-12) * sine**2
    diff, total = phi_out - phi_in, phi_out + phi_in
    d1, d2 = (_transition_term(diff, n, sign, k_l) for sign in (1, -1))
    d3, d4 = (_transition_term(total, n, sign, k_l) for sign in (1, -1))
    factor = np.exp(-1j * np.pi / 4) / (
        2 * n * np.sqrt(2 * np.pi * WAVE_NUMBER) * np.maximum(sine, 1e-9))
    diffraction = factor * ((d4 - d1) * gamma0 + (d3 - d2) * gamman)
    voltage = np.conjugate(diffraction) / (
        2 * WAVE_NUMBER * np.sqrt(np.maximum(r_tx * r_rx * length, 1e-12)))
    tx_gain = field_gain(optics.pattern[0], optics.antenna, -source.transpose(1, 0, 2)).T
    rx_gain = field_gain(optics.pattern[1], optics.antenna, -receiver)
    voltage = np.where(valid, voltage * tx_gain * rx_gain, 0.)
    return ChannelPaths(length.reshape(1, -1), np.zeros((1, TX * RX)), voltage.reshape(1, -1))


def wedge_paths(optics, pose, wedges, current, neighbors, vertex_indices):
    if wedges is None:
        return ChannelPaths.stack([])
    mesh = None
    if current:
        triangles = np.concatenate(list(current.values()))
        v0 = triangles[:, 0]
        mesh = v0, triangles[:, 1] - v0, triangles[:, 2] - v0

    def wood(cosine):
        return layer_reflection(cosine, [], optics.floor, WAVE_NUMBER, optics.polarization)

    def textile(cosine):
        return textile_reflection(cosine, optics.textile, optics.gap_m, WAVE_NUMBER, optics.polarization)

    static, attached = wedges
    paths = [_wedge_field(pose.local(points), wood, optics, mesh) for points in static]
    for identity, triangles in current.items():
        vertices = triangles.reshape(-1, 3)[vertex_indices]
        frames = [(t, data[identity].reshape(-1, 3)[vertex_indices])
                  for t, data in neighbors if identity in data]
        frames.append((0., vertices))
        start, end = min(frames, key=lambda item: item[0]), max(frames, key=lambda item: item[0])
        for indices in attached:
            path = _wedge_field(vertices[indices], textile, optics, mesh)
            if len(path) and end[0] > start[0]:
                first, _ = _stationary_points(start[1][indices], optics.tx, optics.rx)
                last, _ = _stationary_points(end[1][indices], optics.tx, optics.rx)
                first_range = (np.linalg.norm(first - optics.tx[:, None], axis=-1)
                               + np.linalg.norm(first - optics.rx[None, :], axis=-1))
                last_range = (np.linalg.norm(last - optics.tx[:, None], axis=-1)
                              + np.linalg.norm(last - optics.rx[None, :], axis=-1))
                speed = (last_range - first_range) / (end[0] - start[0])
                path = ChannelPaths(path.ranges, speed.reshape(1, -1), path.voltage)
            paths.append(path)
    return ChannelPaths.stack(paths)
