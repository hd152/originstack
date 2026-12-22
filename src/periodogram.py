"""Period searches on unevenly sampled series: Lomb-Scargle (floating mean) and box least squares.

The Lomb-Scargle power is Zechmeister & Kurster (2009, A&A 496, 577) in the "standard"
normalisation, summed directly rather than through a non-uniform FFT; the false-alarm
probability is Baluev (2008, MNRAS 385, 1279), eq. 6. The box search is the binned phase scan of
Kovacs et al. (2002, A&A 391, 369), maximising the depth's signal-to-noise. Both are checked
against astropy's in ``tests/test_astropy_parity.py``.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

_BLOCK = 2_000_000              # sin/cos evaluations held at once


class LombScargle:
    """``y(t)`` with optional 1-sigma errors, modelled as an offset plus one sinusoid."""

    def __init__(self, t, y, dy=None):
        self.t = np.asarray(t, float)
        self.y = np.asarray(y, float)
        self.dy = np.ones_like(self.y) if dy is None else np.broadcast_to(np.asarray(dy, float), self.y.shape)
        w = self.dy ** -2.0
        self._w = w / w.sum()
        self._t0 = float(self.t.min())

    def autopower(self, minimum_frequency: float, maximum_frequency: float,
                  samples_per_peak: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """(frequencies, power) on a grid of ``samples_per_peak`` steps per 1 / baseline."""
        df = 1.0 / float(np.ptp(self.t)) / samples_per_peak
        n = 1 + int(np.round((maximum_frequency - minimum_frequency) / df))
        freq = minimum_frequency + df * np.arange(n)
        return freq, self.power(freq)

    def power(self, freq) -> np.ndarray:
        freq = np.atleast_1d(np.asarray(freq, float))
        t, w = self.t - self._t0, self._w
        y = self.y - np.dot(w, self.y)
        yy = np.dot(w, y ** 2)
        out = np.empty(freq.size)
        step = max(1, _BLOCK // max(1, t.size))
        for i in range(0, freq.size, step):
            arg = 2.0 * np.pi * freq[i:i + step, None] * t
            s, c = np.sin(arg), np.cos(arg)
            S, C = s @ w, c @ w
            YS, YC = s @ (w * y), c @ (w * y)
            CC = (c * c) @ w - C * C
            SS = (s * s) @ w - S * S
            CS = (c * s) @ w - C * S
            with np.errstate(divide='ignore', invalid='ignore'):
                out[i:i + step] = (SS * YC ** 2 + CC * YS ** 2 - 2.0 * CS * YC * YS) / (yy * (CC * SS - CS ** 2))
        return out

    def model_parameters(self, freq: float) -> np.ndarray:
        """Weighted least-squares ``[offset, sin, cos]`` coefficients at ``freq`` (the offset is
        relative to the weighted mean)."""
        arg = 2.0 * np.pi * freq * self.t
        x = np.column_stack([np.ones_like(arg), np.sin(arg), np.cos(arg)]) / self.dy[:, None]
        y = (self.y - np.dot(self._w, self.y)) / self.dy
        return np.linalg.solve(x.T @ x, x.T @ y)

    def false_alarm_probability(self, power: float, maximum_frequency: float) -> float:
        """Chance that pure noise peaks at ``power`` or above anywhere below ``maximum_frequency``."""
        from scipy.special import gammaln
        n = self.t.size
        nh, nk = n - 1, n - 3
        z = float(power)
        single = (1.0 - z) ** (0.5 * nk)
        var_t = np.dot(self._w, (self.t - np.dot(self._w, self.t)) ** 2)
        width = maximum_frequency * np.sqrt(4.0 * np.pi * var_t)
        gamma = np.sqrt(2.0 / nh) * np.exp(gammaln(0.5 * nh) - gammaln(0.5 * (nh - 1)))
        tau = gamma * width * (1.0 - z) ** (0.5 * (nk - 1)) * np.sqrt(0.5 * nh * z)
        return float(-np.expm1(-tau) + single * np.exp(-tau))


def box_least_squares(t, y, dy, periods, durations, oversample: int = 10) -> Optional[Dict[str, float]]:
    """The box-shaped dip with the highest depth signal-to-noise over ``periods`` x ``durations``:
    ``period``, ``transit_time`` (mid-dip, within one period of the first point), ``duration``,
    ``depth``, ``depth_snr``. None when no dip was found."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    ivar = 1.0 / np.asarray(dy, float) ** 2
    periods, durations = np.asarray(periods, float), np.asarray(durations, float)
    if periods.min() <= 0 or durations.min() <= 0 or durations.max() > periods.min():
        raise ValueError('durations must be positive and shorter than every period')
    rel = t - t.min()
    y = y - np.median(y)
    wy = y * ivar
    sum_y, sum_ivar = wy.sum(), ivar.sum()
    tiny = np.finfo(float).eps
    width = durations.min() / oversample                                   # one phase bin
    spans = [int(np.floor(d / width + 0.5)) for d in durations]
    best = None
    for period in periods:
        n_bins = int(np.ceil(period / width)) + oversample
        idx = ((rel - period * np.floor(rel / period)) / width).astype(int) + 1
        cum_y = np.bincount(idx, wy, n_bins + 1)[:n_bins + 1]
        cum_w = np.bincount(idx, ivar, n_bins + 1)[:n_bins + 1]
        for a in (cum_y, cum_w):                                           # wrap the phase around
            a[n_bins - oversample:n_bins] = a[1:oversample + 1]
            np.cumsum(a, out=a)
        for span in spans:
            w_in = cum_w[span:] - cum_w[:n_bins + 1 - span]
            y_in = cum_y[span:] - cum_y[:n_bins + 1 - span]
            w_out = sum_ivar - w_in
            ok = (w_in >= tiny) & (w_out >= tiny)
            if not ok.any():
                continue
            with np.errstate(divide='ignore', invalid='ignore'):
                depth = (sum_y - y_in) / w_out - y_in / w_in
                snr = np.where(ok & (depth >= 0), depth / np.sqrt(1.0 / w_in + 1.0 / w_out), -np.inf)
            k = int(np.argmax(snr))
            if np.isfinite(snr[k]) and (best is None or snr[k] > best['depth_snr']):
                mid = float(np.fmod(k * width + 0.5 * span * width, period))
                best = {'period': float(period), 'transit_time': float(t.min()) + mid,
                        'duration': float(span * width), 'depth': float(depth[k]), 'depth_snr': float(snr[k])}
    return best
