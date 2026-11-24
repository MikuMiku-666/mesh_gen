"""Published dielectric models for the RF Genesis-inspired FMCW front end."""

from dataclasses import dataclass
import json

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .fmcw import ADC_RATE, ADC_START, RX, SAMPLES, SLOPE, START_HZ, TX
from .scattering import EPS0, boresight_cosine


CENTER_HZ = START_HZ + SLOPE * (ADC_START + (SAMPLES - 1) / (2 * ADC_RATE))
TEXTILE_SOURCE = "https://doi.org/10.3389/fpubh.2022.795414"
WOOD_SOURCE = "https://www.itu.int/rec/R-REC-P.2040-4-202509-I/en"


@dataclass(frozen=True)
class Textile:
    epsilon_r: float
    epsilon_loss: float
    thickness_m: float


# Li and Sasaki, Table 1, representative dry samples at 60 GHz.
TEXTILES = {
    "cotton": Textile(2.0, .04, .0002),
    "wool": Textile(1.22, .036, .002),
}


def floor_epsilon(name, frequency=CENTER_HZ):
    """ITU-R P.2040-4 Table 3 floorboard (50–100 GHz) or generic wood."""
    epsilon, scale, exponent = {
        "floorboard": (3.66, .0044, 1.3515),
        "wood": (1.99, .0047, 1.0718),
    }[name]
    sigma = scale * (frequency / 1e9) ** exponent
    return epsilon - 1j * sigma / (2 * np.pi * frequency * EPS0)


def material_profile(textile_name, floor_name, path=None):
    """Load published presets with optional measured complex-permittivity overrides."""
    textile = TEXTILES[textile_name]
    floor = floor_epsilon(floor_name)
    profile = {
        "textile": {**vars(textile), "frequency_hz": 60e9, "source": TEXTILE_SOURCE},
        "floor": {"epsilon_r": floor.real, "epsilon_loss": -floor.imag,
                  "frequency_hz": CENTER_HZ, "source": WOOD_SOURCE},
    }
    if path is None:
        return textile, floor, profile
    overrides = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(overrides, dict) or not overrides or set(overrides) - profile.keys():
        raise ValueError("RF materials must contain a textile and/or floor object")
    for name, record in overrides.items():
        keys = set(profile[name])
        if not isinstance(record, dict) or set(record) != keys:
            raise ValueError(f"RF {name} requires {', '.join(sorted(keys))}")
        values = {key: float(record[key]) for key in keys - {"source"}}
        values["source"] = record["source"]
        if (not np.isfinite([values[key] for key in keys - {"source"}]).all()
                or values["epsilon_r"] <= 0. or values["epsilon_loss"] < 0.
                or values["frequency_hz"] <= 0. or values.get("thickness_m", 1.) <= 0.
                or not isinstance(values["source"], str) or not values["source"].strip()):
            raise ValueError(f"Invalid electric properties or provenance in RF {name}")
        profile[name] = values
    cloth, wood = profile["textile"], profile["floor"]
    return (Textile(cloth["epsilon_r"], cloth["epsilon_loss"], cloth["thickness_m"]),
            complex(wood["epsilon_r"], -wood["epsilon_loss"]), profile)


def layer_reflection(cosine, layers, backing, wave_number, polarization):
    """Tangential electric-field reflection using TE/TM wave admittances."""
    cosine = np.clip(cosine, 1e-8, 1.)
    sin2 = 1. - cosine**2

    def admittance(epsilon):
        normal_wave = np.sqrt(epsilon - sin2 + 0j)
        adm = normal_wave if polarization == "h" else epsilon / normal_wave
        return normal_wave, adm

    _, load = admittance(backing)
    for epsilon, thickness in reversed(layers):
        normal_wave, adm = admittance(epsilon)
        reflection = (adm - load) / (adm + load)
        reflection *= np.exp(-2j * wave_number * normal_wave * thickness)
        load = adm * (1. - reflection) / (1. + reflection)
    air = cosine if polarization == "h" else 1. / cosine
    return (air - load) / (air + load)


def textile_reflection(cosine, textile, air_gap_m, wave_number, polarization):
    # Cloth and epidermis are finite layers. Dermis is modeled as a half-space.
    layers = [(textile.epsilon_r - 1j * textile.epsilon_loss, textile.thickness_m),
              (1., air_gap_m), (8.5 - 9.9j, .0000794)]
    return layer_reflection(cosine, layers, 10.4 - 11.9j, wave_number, polarization)


def load_field_pattern(path):
    """Read one-way dechirped field gains on the FMCW direction-cosine grid."""
    with np.load(path, allow_pickle=False) as data:
        b, e = (np.asarray(data[key], dtype=float) for key in ("azimuth_deg", "elevation_deg"))
        tx, rx = (np.asarray(data[key], dtype=complex) for key in ("tx_voltage", "rx_voltage"))
    for axis in (b, e):
        if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
                or np.any(np.diff(axis) <= 0.) or np.any(np.abs(axis) > 90.)):
            raise ValueError("Antenna pattern axes must increase within [-90, 90] degrees")
    for gains, count in ((tx, TX), (rx, RX)):
        if gains.shape != (count, len(b), len(e)) or not np.isfinite(gains).all():
            raise ValueError("Antenna voltage tables must have shape [element, azimuth, elevation]")
    return tuple(RegularGridInterpolator((b, e), np.moveaxis(gains, 0, -1),
                                         bounds_error=False, fill_value=0.)
                 for gains in (tx, rx))


def field_gain(pattern, antenna, direction):
    """Return the voltage of each physical element along its own ray."""
    if pattern is None:
        return antenna.voltage(boresight_cosine(direction))
    b = np.rad2deg(np.arcsin(np.clip(-direction[..., 0], -1., 1.)))
    e = np.rad2deg(np.arcsin(np.clip(direction[..., 1], -1., 1.)))
    values = pattern(np.stack((b, e), axis=-1))
    return np.where(direction[..., 2] < 0., np.diagonal(values, axis1=-2, axis2=-1), 0.)
