"""Fresnel, roughness, diffuse and antenna terms for the FMCW scattering model.

The physical mode is a Fresnel + Lambertian + Beckmann approximation of the
paper's scattering front end.  It is not a full physical-optics integral; the
facet phase remains the sampler's roughness surrogate.
"""

from dataclasses import dataclass

import numpy as np

from .fmcw import C, START_HZ

EPS0 = 8.8541878128e-12


@dataclass(frozen=True)
class AntennaPattern:
    """Voltage pattern ``cos(theta) ** exponent`` inside the forward half-space."""

    cosine_exponent: float | None = None

    def voltage(self, cos_theta):
        if self.cosine_exponent is None:
            return np.ones_like(cos_theta, dtype=np.float64)
        return np.maximum(cos_theta, 0.) ** self.cosine_exponent


@dataclass(frozen=True)
class SurfaceMaterial:
    """Human-surface scattering parameters; legacy keeps the original proxy."""

    model: str = "legacy"
    albedo: float = .3
    epsilon_r: float = 3.
    conductivity: float = .01
    specular_fraction: float = .5
    roughness_slope: float = .3
    polarization: str = "power"


@dataclass(frozen=True)
class GroundMaterial:
    """Ground reflection; ``constant`` keeps the first-round complex coefficient."""

    model: str = "constant"
    magnitude: float = .5
    phase_deg: float = 180.
    epsilon_r: float = 5.5
    conductivity: float = .01
    polarization: str = "h"
    roughness_m: float = 0.


def complex_permittivity(epsilon_r, conductivity, frequency=START_HZ):
    return epsilon_r - 1j * conductivity / (2 * np.pi * frequency * EPS0)


def fresnel_coefficient(cos_theta, epsilon_r, conductivity, polarization="h",
                        frequency=START_HZ):
    """Complex Fresnel coefficient for a plane interface with air."""
    cosine = np.clip(np.asarray(cos_theta, dtype=np.float64), 0., 1.)
    sine2 = np.maximum(1. - cosine * cosine, 0.)
    epsilon = complex_permittivity(epsilon_r, conductivity, frequency)
    root = np.sqrt(epsilon - sine2)
    horizontal = (cosine - root) / (cosine + root)
    vertical = (epsilon * cosine - root) / (epsilon * cosine + root)
    if polarization == "h":
        return horizontal
    if polarization == "v":
        return vertical
    if polarization == "power":
        # Scalar polarization-insensitive magnitude; circular co/cross-pol
        # needs a vector Jones model and is intentionally not claimed here.
        return np.sqrt((np.abs(horizontal)**2 + np.abs(vertical)**2) / 2)
    raise ValueError(f"Unknown polarization {polarization!r}")


def roughness_attenuation(cos_theta, roughness_m, frequency=START_HZ):
    """Kirchhoff roughness factor for a Gaussian height standard deviation."""
    if roughness_m <= 0:
        return np.ones_like(cos_theta, dtype=np.float64)
    wave_number = 2 * np.pi * frequency / C
    return np.exp(-2 * (wave_number * roughness_m * np.asarray(cos_theta))**2)


def ground_coefficient(cos_theta, material):
    if material.model == "constant":
        return material.magnitude * np.exp(1j * np.deg2rad(material.phase_deg))
    if material.model == "fresnel":
        coefficient = fresnel_coefficient(
            cos_theta, material.epsilon_r, material.conductivity, material.polarization)
        return coefficient * roughness_attenuation(cos_theta, material.roughness_m)
    raise ValueError(f"Unknown ground model {material.model!r}")


def beckmann_lobe(normal, incoming, outgoing, roughness_slope):
    """Relative specular lobe around the half-vector of the two directions."""
    half = incoming + outgoing
    length = np.linalg.norm(half, axis=-1, keepdims=True)
    cosine = np.divide(np.einsum("ij,ij->i", normal, half), length[:, 0],
                       out=np.zeros(len(normal)), where=length[:, 0] > 1e-9)
    cosine = np.clip(cosine, -1., 1.)
    if roughness_slope <= 0:
        return (cosine > 1. - 1e-9).astype(np.float64)
    tangent2 = np.maximum(1. - cosine * cosine, 0.) / np.maximum(cosine * cosine, 1e-12)
    return np.exp(-tangent2 / (2 * roughness_slope**2))


def surface_mix(face_normal, incoming, outgoing, material):
    """Diffuse + specular voltage factor before the geometric spreading terms."""
    f_in = np.maximum(np.einsum("ij,ij->i", face_normal, incoming), 0.)
    f_out = np.maximum(np.einsum("ij,ij->i", face_normal, outgoing), 0.)
    if material.model != "physical":
        raise ValueError(f"Unknown surface model {material.model!r}")
    half = incoming + outgoing
    length = np.linalg.norm(half, axis=-1, keepdims=True)
    half = np.divide(half, length, out=np.zeros_like(half), where=length > 1e-9)
    cos_micro = np.clip(np.einsum("ij,ij->i", half, incoming), 0., 1.)
    gamma = fresnel_coefficient(cos_micro, material.epsilon_r, material.conductivity,
                                material.polarization)
    specular = np.abs(gamma) * beckmann_lobe(
        face_normal, incoming, outgoing, material.roughness_slope)
    diffuse = np.sqrt(np.maximum(material.albedo, 0.) * f_in * f_out)
    share = material.specular_fraction
    return (1. - share) * diffuse + share * specular


def boresight_cosine(direction):
    """Cosine to the local -Z boresight for a direction vector."""
    direction = np.asarray(direction, dtype=np.float64)
    length = np.linalg.norm(direction, axis=-1, keepdims=True)
    return np.divide(-direction[..., 2], length[..., 0],
                     out=np.zeros(length.shape[:-1]), where=length[..., 0] > 1e-9)