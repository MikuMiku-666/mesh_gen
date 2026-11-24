"""Identify adjacent detections explained by one coherent FMCW point response."""

from functools import lru_cache

import numpy as np

from .fmcw import RX, SAMPLES, SLOW, TX


_OFFSETS = np.linspace(-.5, .5, 101)


@lru_cache(maxsize=1)
def point_spread():
    """Analytic complex response of the acquisition's FFT windows."""
    def axis(window):
        phase = 2j * np.pi * (_OFFSETS[:, None, None] - np.arange(-1, 2)[None, :, None])
        response = np.exp(phase * np.arange(len(window)) / len(window)) @ window
        return response / response[:, 1:2]

    return axis(np.ones(SLOW)), axis(np.hamming(SAMPLES))


def _fit_offset(rd, peak, origin_power, d, r, axis, templates):
    measured, indices = [], []
    limit = rd.shape[-2 + axis]
    center = (d, r)[axis]
    for shift in (-1, 1):
        if not 0 <= center + shift < limit or (axis == 0 and center + shift == SLOW // 2):
            continue
        other = rd[:, d + (shift if axis == 0 else 0), r + (shift if axis == 1 else 0)]
        if axis == 0:
            other = other * _tx_correction(shift).conj()
        measured.append(np.vdot(peak, other) / origin_power)
        indices.append(shift + 1)
    if not indices:
        return len(_OFFSETS) // 2
    return int(np.argmin(np.sum(np.abs(templates[:, indices] - measured)**2, axis=1)))


@lru_cache(maxsize=3)
def _tx_correction(shift):
    return np.repeat(np.exp(-2j * np.pi * shift * np.arange(TX) / (TX * SLOW)), RX)


def aggregate_point_response(rd, power, mask):
    """Keep the strongest cell of each locally coherent point-spread response.

    A neighbor must agree with the complex FFT lobe across all TDM channels.
    Adjacent peaks with distinct steering vectors or a different complex
    amplitude survive. CFAR and its background track the original RD power.
    """
    kept = mask.copy()
    nr, nc = mask.shape
    channels = rd.reshape(-1, nr, nc)
    doppler_model, range_model = point_spread()
    d_bins, r_bins = np.nonzero(mask)
    order = np.argsort(-power[d_bins, r_bins], kind="stable")
    for i in order:
        d, r = d_bins[i], r_bins[i]
        if not kept[d, r] or power[d, r] <= 0.:
            continue
        neighbors = [(dd, rr) for dd in range(max(d - 1, 0), min(d + 2, nr))
                     for rr in range(max(r - 1, 0), min(r + 2, nc))
                     if kept[dd, rr] and power[dd, rr] < power[d, r] and dd != SLOW // 2]
        if not neighbors:
            continue
        peak = channels[:, d, r]
        doppler = _fit_offset(channels, peak, power[d, r], d, r, 0, doppler_model)
        distance = _fit_offset(channels, peak, power[d, r], d, r, 1, range_model)
        for dd, rr in neighbors:
            ratio = doppler_model[doppler, dd - d + 1] * range_model[distance, rr - r + 1]
            if abs(ratio) < .025:
                continue
            predicted = ratio * _tx_correction(dd - d) * peak
            measured = channels[:, dd, rr]
            if np.linalg.norm(measured - predicted) <= .25 * np.linalg.norm(measured):
                kept[dd, rr] = False
    return kept
