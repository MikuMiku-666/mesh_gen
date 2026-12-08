"""Offline baseband and detection model for the project CAL60S244-IB capture."""

from dataclasses import dataclass
from functools import cached_property
import math
from numbers import Integral
import os

import numpy as np
from scipy.fft import fft, fftshift
from scipy.signal import convolve2d


C = 3e8  # Preserve the acquisition software's distance and velocity axes.
START_HZ = 60.5e9
SLOPE = 3e9 / 30.6e-6
ADC_RATE = 10e6
ADC_START = 2e-6
CHIRP_PERIOD = 80e-6
TX = RX = 4
SAMPLES = 256
SLOW = 128
RAW_SHAPE = (SLOW * TX, RX, SAMPLES)
RAW_FRAME_BYTES = int(np.prod(RAW_SHAPE)) * 2
RANGE_STEP = C * ADC_RATE / (2 * SAMPLES * SLOPE)
# Radars that quantize Doppler differently (MM-Fi: 0.604 m/s) override the hardware step.
# The RD cache records the grid it was built with and is verified against this on load.
VELOCITY_STEP = float(os.environ.get('MESH_GEN_VELOCITY_STEP')
                      or C / (2 * START_HZ * TX * CHIRP_PERIOD * SLOW))
if not math.isfinite(VELOCITY_STEP) or VELOCITY_STEP <= 0:
    raise ValueError('MESH_GEN_VELOCITY_STEP must be a finite positive velocity step in m/s')

CFAR_GUARD = 5
CFAR_TRAINING = 3
CFAR_PFA = 5e-4
BACKGROUND_POWER_RATIO = 7.
BACKGROUND_UPDATE_RATE = .0001

# Calibrated virtual phase coordinates in wavelengths, ordered TX-major, RX-minor.
# X is chip-face azimuth and Z is chip-face elevation, in-plane axes.
# For the default top-down pose these face axes correspond to +CSV X and -CSV Y
# under the simulator's TX * conj(RX) convention. Boresight is -CSV Z.
ARRAY_X = np.array([0, -.56, -1.05, -1.64, 2.03, 1.46, .98, .39,
                    2.1, 1.53, 1.04, .46, 2.08, 1.51, 1.02, .44])
ARRAY_Z = -np.array([0, .04, .06, .09, -1.03, -.97, -.96, -.97,
                     -.52, -.46, -.44, -.45, -.01, .05, .08, .06])
CHANNEL_PHASE = np.deg2rad([0, 3.39, -.04, 16.24, 33, 67, 36.79, 44.43,
                           41.84, 40.60, 44.52, 57.26, 14.27, 13.81, 15.34, 30.76])
AZIMUTH_CHANNELS = np.array([0, 1, 2, 3, 12, 13, 14, 15])


@dataclass(frozen=True)
class RadarPose:
    """Pose of the radar frame with canonical boresight along its negative Z axis."""

    origin: np.ndarray
    radar_to_world: np.ndarray

    def local(self, world):
        return (world - self.origin) @ self.radar_to_world

    def world(self, local):
        return local @ self.radar_to_world.T + self.origin


def read_adc(stream):
    """Read one header-free, little-endian real ADC frame; EOF returns None."""
    data = stream.read(RAW_FRAME_BYTES)
    if not data:
        return None
    if len(data) != RAW_FRAME_BYTES:
        raise ValueError("Incomplete ADC frame")
    return np.frombuffer(data, dtype="<i2").reshape(RAW_SHAPE)


def range_doppler(adc):
    """The offline FFT chain, with output axes [TX, RX, Doppler, range]."""
    if adc.shape != RAW_SHAPE:
        raise ValueError(f"Expected an ADC frame shaped {RAW_SHAPE}")
    # ADC sample is the innermost wire axis. Every fourth chirp repeats a TX.
    fast_window = np.hamming(SAMPLES).astype(np.float32)
    range_fft = fft(adc.astype(np.float32) * (fast_window / 4), axis=-1)[..., :SAMPLES // 2]
    range_fft = range_fft.reshape(SLOW, TX, RX, SAMPLES // 2)
    range_fft -= range_fft.mean(axis=0)
    rd = fftshift(fft(range_fft, axis=0), axes=0).transpose(1, 2, 0, 3)
    # Correct the per-TX firing offset before the 16-channel DBF.
    frequency = (np.arange(SLOW) - SLOW // 2) / (SLOW * TX * CHIRP_PERIOD)
    shift = np.exp(-2j * np.pi * CHIRP_PERIOD * np.arange(TX)[:, None] * frequency)
    return rd * shift[:, None, :, None]


def portable_ca_cfar(power):
    """Approximate first-frame CA-CFAR using clipped training windows at edges."""
    outer = CFAR_GUARD + CFAR_TRAINING
    kernel = np.ones((2 * outer + 1, 2 * outer + 1))
    kernel[CFAR_TRAINING:-CFAR_TRAINING, CFAR_TRAINING:-CFAR_TRAINING] = 0
    n = convolve2d(np.ones_like(power), kernel, mode="same")
    noise = convolve2d(power, kernel, mode="same") / n
    factor = n * np.expm1(-np.log(CFAR_PFA) / n)
    return power > np.maximum(factor * noise, power.mean())


class PointCloudProcessor:
    """First-frame CA-CFAR, then historical background detection and DBF."""

    def __init__(self, pose, *, initial_cfar=portable_ca_cfar,
                 crop=((-1.2, 1.2), (-1.2, 1.2), (0., 2.1)),
                 background_power_ratio=BACKGROUND_POWER_RATIO, aggregate_rda=False,
                 rd_top_k=None):
        if not np.isfinite(background_power_ratio) or background_power_ratio <= 0:
            raise ValueError("Background power ratio must be finite and positive")
        if rd_top_k is not None and (isinstance(rd_top_k, bool)
                                    or not isinstance(rd_top_k, Integral) or rd_top_k < 1):
            raise ValueError("RD top-k must be a positive integer")
        self.pose = pose
        self.initial_cfar = initial_cfar
        self.crop = np.array(crop, dtype=float)
        self.background_power_ratio = float(background_power_ratio)
        self.background = None
        self.aggregate_rda = aggregate_rda
        self.peak_mask = None
        self.rd_top_k = rd_top_k
        self.angle_mask = None

    @cached_property
    def steering(self):
        s = np.sin(np.deg2rad(np.arange(-80, 81)))
        return (s, np.exp(-2j * np.pi * s[:, None] * ARRAY_X),
                np.exp(-2j * np.pi * s[:, None] * ARRAY_Z))

    def detect(self, power):
        if self.background is None:
            mask = np.asarray(self.initial_cfar(power), dtype=bool)
            if mask.shape != power.shape or mask.all():
                raise ValueError("Invalid first-frame CFAR mask")
            self.background = np.where(mask, power[~mask].mean(), power)
            return mask
        mask = power > self.background_power_ratio * self.background
        self.background[~mask] += BACKGROUND_UPDATE_RATE * (power[~mask] - self.background[~mask])
        return mask

    def estimate_points(self, rd, mask):
        # MATLAB find() traverses columns (range) first, then rows (Doppler).
        range_bin, doppler_bin = np.nonzero(mask.T)
        distance = range_bin * RANGE_STEP
        speed = (doppler_bin - SLOW // 2) * VELOCITY_STEP
        valid = (distance >= .2) & (distance <= 8.) & (speed <= 4.)
        distance, speed = distance[valid], speed[valid]
        channel = rd[:, :, doppler_bin[valid], range_bin[valid]].reshape(TX * RX, -1).T
        channel *= np.exp(-1j * CHANNEL_PHASE)
        s, steer_x, steer_z = self.steering
        b = np.abs(channel[:, AZIMUTH_CHANNELS] @ steer_x[:, AZIMUTH_CHANNELS].T).argmax(axis=1)
        e = np.abs((channel * steer_x[b]) @ steer_z.T).argmax(axis=1)
        remaining = 1 - s[b]**2 - s[e]**2
        valid = remaining >= 0
        direction = np.column_stack((-s[b[valid]], s[e[valid]], -np.sqrt(remaining[valid])))
        xyz = self.pose.world(distance[valid, None] * direction)
        points = np.column_stack((xyz, speed[valid]))
        keep = ((xyz > self.crop[:, 0]) & (xyz < self.crop[:, 1])).all(axis=1)
        points = points[keep & (np.abs(points[:, 3]) < 5.)]
        # Historical spatial post-processing in ransec, not an extra denoiser.
        while len(points):
            xy = points[:, :2]
            keep = np.linalg.norm(xy - xy.mean(axis=0), axis=1) < 2.5
            if keep.all():
                break
            points = points[keep]
        return points

    def process(self, adc):
        rd = range_doppler(adc)
        power = np.sum(np.abs(rd)**2, axis=(0, 1))
        mask = self.detect(power)
        self.peak_mask = mask
        if self.aggregate_rda:
            from .rf_detection import aggregate_point_response
            self.peak_mask = aggregate_point_response(rd, power, mask)
        self.angle_mask = self.peak_mask
        if self.rd_top_k is not None:
            candidates = np.flatnonzero(self.peak_mask)
            if len(candidates) > self.rd_top_k:
                order = np.argsort(-power.ravel()[candidates], kind="stable")
                self.angle_mask = np.zeros_like(self.peak_mask)
                self.angle_mask.flat[candidates[order[:self.rd_top_k]]] = True
        return self.estimate_points(rd, self.angle_mask), power, mask
