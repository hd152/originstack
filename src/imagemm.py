"""Joint multi-frame restoration (ImageMM, Sukurdeep et al. 2025, AJ; arXiv 2501.03002) -- ``--imagemm N``.

Opt-in, off by default, and a side product: the stack itself is untouched. After the proper
coadd, the aligned frames are restored *jointly* into one latent image x, the maximum-likelihood
sky under the model

    y_j = F_j (h_j * x) + sky_j + noise_j,     noise_j ~ N(0, s_j^2)

with the per-frame PSF h_j, transparency F_j and noise s_j the proper coadd measured. ImageMM's
majorisation-minimisation step is multiplicative and keeps x non-negative:

    x <- x * clip(u, 1/kappa, kappa),   u = sum_j H_j^T W_j y_j / sum_j H_j^T W_j H_j x

(kappa = 2, the paper's value). Outliers (cosmic rays, satellite trails) are rejected inside the
seeing groups below. The paper's robust variant (Huber weights of the current residuals, delta =
2 sigma, recomputed every iteration) is kept as ``robust=True`` but is off: on simulated frames it
took 3-15% of the flux off bright stars, whose residuals the Moffat PSF model cannot fit to 2 sigma.

What it costs, and how it is kept affordable. Every iteration needs every frame's forward model,
three FFTs per frame and channel: ~3x a whole proper coadd per iteration, hours on a 300-frame
session. So frames of similar seeing are first merged into ``groups`` (default 8) by their
inverse-variance mean, which is exact in expectation: a linear mean whose weights do not depend on
the signal has as PSF the same weighted mean of the frames' PSFs (Mandelbaum et al. 2023, "PSFs of
coadded images"). Cosmic rays and satellite trails are rejected *inside* a group, against that
group's own mean -- frames of the same seeing, so a sharp frame's star core is never judged against
a softer stack's (the proper coadd's own cleaning compares every frame with the normal stack).

Background: x must stay positive while sky-subtracted data scatter around zero, so a pedestal of
``_PED_SIGMA`` noise sigmas is added to the data and the model (a unit-sum PSF maps a constant to
itself) and taken off again. The output is on the proper coadd's flux scale (median frame, F = 1)
with the frames' weighted-mean sky added back.

It is a *restoration* (a deconvolution, without a prior: early stopping is the regulariser), not
a stack: noise is amplified like Richardson-Lucy's, so it is written beside the stack as
``<stem>_imagemm.fits`` and never feeds photometry. ``--from-stack <stem>_imagemm.fits`` runs
Phase 4 on it.

What it adds over "proper coadd, then deconvolve": under Gaussian noise with one weight per frame
the two use the same information (Zackay & Ofek 2017: the proper coadd is a sufficient statistic;
dev-notes/research-2026-11.md), so the gain comes from keeping the seeing groups apart: each
group's sharper or softer PSF is fitted on its own instead of through the coadd's single PSF. On
simulated frames it ended 7-31% closer to the truth than Richardson-Lucy on the proper coadd, more
the wider the seeing spread (dev-notes/research-2026-12.md).
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from src.utils import safe_print

_log = logging.getLogger("originstack")

try:
    import scipy.fft as sfft
    HAS_SCIPY = True
except Exception:          # pragma: no cover - scipy is a hard dependency in practice
    HAS_SCIPY = False

KAPPA = 2.0                # update clip (paper: 2 works well)
HUBER_DELTA = 2.0          # robust weights, in noise sigmas (paper: 2)
DEFAULT_GROUPS = 8
_PED_SIGMA = 20.0          # pedestal, in the noise sigma of the least-weighted group
_STOP_TOL = 1e-4           # stop when no pixel's clipped update changes by more than this
_REJECT_K = 5.0            # in-group rejection: as the proper coadd's
_SIGNAL_FRAC = 0.15


def group_frames(fwhms, groups: int):
    """Indices into ``fwhms`` split into at most ``groups`` runs of similar FWHM (sorted), each of
    at least 3 frames when there are enough frames for that."""
    order = np.argsort(np.asarray(fwhms, np.float64), kind='stable')
    n = len(order)
    g = max(1, min(int(groups), n // 3 if n >= 3 else 1))
    return [list(map(int, part)) for part in np.array_split(order, g) if len(part)]


def _group_means(aligned, frames, F, sky, sig, cancel_event=None):
    """In-group robust mean of the sky-subtracted frames on the F = 1 scale: ``(Y, Wmap)``, each
    (C, H, W) float32. Two reads of each frame: the plain inverse-variance mean, then the mean
    again without samples further than ``_REJECT_K`` sigmas (shot term as the proper coadd's) from
    F_j times it. ``Wmap`` is the summed weight F^2/s^2 of the samples kept (0: none)."""
    from src.models import check_cancel
    _, H, W, C = aligned.shape
    S = np.zeros((C, H, W), np.float64)
    Wt = np.zeros((C, H, W), np.float64)
    for j in frames:
        check_cancel(cancel_event, "cancelled during ImageMM")
        fr = np.asarray(aligned[j], np.float32)
        for c in range(C):
            d = fr[..., c].astype(np.float64) - sky[j][c]
            ok = np.isfinite(d)
            S[c] += np.where(ok, d, 0.0) * (F[j] / sig[j][c] ** 2)
            Wt[c] += ok * (F[j] ** 2 / sig[j][c] ** 2)
    mean = np.where(Wt > 0, S / np.maximum(Wt, 1e-300), 0.0)
    S[:] = 0.0
    Wt[:] = 0.0
    for j in frames:
        check_cancel(cancel_event, "cancelled during ImageMM")
        fr = np.asarray(aligned[j], np.float32)
        for c in range(C):
            d = fr[..., c].astype(np.float64) - sky[j][c]
            exp_c = F[j] * mean[c]
            tol = _REJECT_K * np.sqrt(sig[j][c] ** 2 + (_SIGNAL_FRAC * np.maximum(exp_c, 0.0)) ** 2)
            ok = np.isfinite(d) & (np.abs(d - exp_c) <= tol)
            S[c] += np.where(ok, d, 0.0) * (F[j] / sig[j][c] ** 2)
            Wt[c] += ok * (F[j] ** 2 / sig[j][c] ** 2)
    Y = np.where(Wt > 0, S / np.maximum(Wt, 1e-300), 0.0).astype(np.float32)
    return Y, Wt.astype(np.float32)


def _psf_spectrum(kernel: np.ndarray, PH: int, PW: int) -> np.ndarray:
    """rfft2 of ``kernel`` (odd square, unit sum) placed with its centre on the FFT origin."""
    R = kernel.shape[0] // 2
    plane = np.zeros((PH, PW), np.float64)
    plane[:R + 1, :R + 1] = kernel[R:, R:]
    plane[:R + 1, -R:] = kernel[R:, :R]
    plane[-R:, :R + 1] = kernel[:R, R:]
    plane[-R:, -R:] = kernel[:R, :R]
    return sfft.rfft2(plane, workers=-1)


def mm_restore(data, weights, psfs, x0, iterations: int, pad: int,
               kappa: float = KAPPA, huber_delta: Optional[float] = None,
               pedestal: float = 0.0, cancel_event=None, history: Optional[list] = None) -> np.ndarray:
    """ImageMM's multiplicative restoration of one channel.

    ``data`` (G, H, W): the observations (here group means) on the F = 1 scale, sky subtracted;
    ``weights`` (G, H, W): their inverse variances (0 = no data); ``psfs``: G odd square unit-sum
    kernels; ``x0`` (H, W): the starting image. The latent image lives on the grid padded by
    ``pad`` px (flux just outside the field still reaches it), the data only inside. Returns the
    (H, W) restoration. ``huber_delta`` None: plain least squares (Algorithm 1 of the paper);
    otherwise its robust Algorithm 2. ``history`` collects the loss per iteration."""
    from src.models import check_cancel
    G, H, W = data.shape
    PH = sfft.next_fast_len(H + 2 * pad, real=True)
    PW = sfft.next_fast_len(W + 2 * pad, real=True)
    inner = (slice(pad, pad + H), slice(pad, pad + W))
    D = np.zeros((G, PH, PW), np.float32)       # float32 storage: ~0.4 GB less on a 6 Mpx frame
    Wd = np.zeros((G, PH, PW), np.float32)
    for g in range(G):
        D[g][inner] = data[g] + pedestal
        Wd[g][inner] = np.maximum(weights[g], 0.0)
    P = [_psf_spectrum(np.asarray(k, np.float64), PH, PW) for k in psfs]
    x = np.full((PH, PW), max(pedestal, 1e-6), np.float64)
    x[inner] = np.maximum(np.asarray(x0, np.float64) + pedestal, 1e-6 + 0.01 * pedestal)
    # outside the field: replicate the nearest edge (flux from just beyond it)
    x = np.pad(x[inner], ((pad, PH - H - pad), (pad, PW - W - pad)), mode='edge')
    u_prev = None
    floor = 1e-12
    for it in range(int(iterations)):
        check_cancel(cancel_event, "cancelled during ImageMM")
        X = sfft.rfft2(x, workers=-1)
        num = np.zeros(X.shape, np.complex128)
        den = np.zeros(X.shape, np.complex128)
        loss = 0.0
        for g in range(G):
            Hx = sfft.irfft2(X * P[g], s=(PH, PW), workers=-1)
            Wg = Wd[g]
            if huber_delta is not None:
                r = (D[g] - Hx) * np.sqrt(Wg)
                a = np.abs(r)
                psi = np.where(a > huber_delta, huber_delta / np.maximum(a, 1e-300), 1.0)
                Wg = Wg * psi
                loss += float(np.where(a <= huber_delta, 0.5 * a * a,
                                       huber_delta * (a - 0.5 * huber_delta)).sum())
            else:
                loss += float((0.5 * (D[g] - Hx) ** 2 * Wg).sum())
            Pc = np.conj(P[g])
            num += Pc * sfft.rfft2(Wg * D[g], workers=-1)
            den += Pc * sfft.rfft2(Wg * Hx, workers=-1)
        if history is not None:
            history.append(loss)
        n_img = sfft.irfft2(num, s=(PH, PW), workers=-1)
        d_img = sfft.irfft2(den, s=(PH, PW), workers=-1)
        ok = (d_img > floor) & (n_img > 0)
        u = np.where(ok, n_img / np.where(ok, d_img, 1.0), 1.0)
        # numerator <= 0 (sky noise far below the pedestal): the smallest step allowed
        u = np.where((d_img > floor) & (n_img <= 0), 1.0 / kappa, u)
        np.clip(u, 1.0 / kappa, kappa, out=u)
        x *= u
        if u_prev is not None:
            change = float(np.max(np.abs(u[inner] - u_prev[inner])))
            if change < _STOP_TOL:
                _log.debug("ImageMM: converged after %d iterations (update change %.2e)", it + 1, change)
                break
        u_prev = u
    return (x[inner] - pedestal).astype(np.float32)


def imagemm(aligned, frame_psfs, x0: np.ndarray, iterations: int = 30, groups: int = DEFAULT_GROUPS,
            robust: bool = False, verbose: bool = True, cancel_event=None,
            stats: Optional[dict] = None) -> Optional[np.ndarray]:
    """ImageMM restoration of ``aligned`` (N, H, W, C) float32.

    ``frame_psfs``: {frame index: (Moffat params, F)} from the proper coadd (``stats['frames_psf']``);
    ``x0`` (H, W, C): the proper coadd (start point, and its sky level). Returns float32
    (H, W, C) on the proper coadd's flux scale with its sky, or None when there is nothing to
    restore."""
    if not HAS_SCIPY or not frame_psfs or iterations <= 0:
        return None
    from src.proper_coadd import _PSF_R, _sky_noise, psf_fwhm, psf_kernel
    t0 = time.time()
    N, H, W, C = aligned.shape
    idx = sorted(frame_psfs)
    sky, sig, F, ps = {}, {}, {}, {}
    for j in idx:
        p, Fj = frame_psfs[j]
        fr = aligned[j] if getattr(aligned, 'decodes', False) else np.ascontiguousarray(aligned[j])
        s_k, s_n = _sky_noise(np.asarray(fr, np.float32))
        if not (np.all(np.isfinite(s_n)) and np.all(s_n > 0)):
            continue
        sky[j], sig[j], F[j], ps[j] = s_k, s_n, float(Fj), p
    use = [j for j in idx if j in F]
    if len(use) < 3:
        return None
    parts = group_frames([psf_fwhm(ps[j]) for j in use], groups)
    parts = [[use[i] for i in part] for part in parts]
    G = len(parts)
    Y = np.zeros((G, C, H, W), np.float32)
    Wm = np.zeros((G, C, H, W), np.float32)
    kernels = np.zeros((G, C, 2 * _PSF_R + 1, 2 * _PSF_R + 1))
    sky_num = np.zeros(C)
    sky_den = np.zeros(C)
    for g, part in enumerate(parts):
        Y[g], Wm[g] = _group_means(aligned, part, F, sky, sig, cancel_event)
        for c in range(C):
            w = np.array([F[j] ** 2 / sig[j][c] ** 2 for j in part])
            kernels[g, c] = sum(wj * psf_kernel(ps[j]) for wj, j in zip(w, part)) / w.sum()
            sky_num[c] += float((w * np.array([sky[j][c] / F[j] for j in part])).sum())
            sky_den[c] += float(w.sum())
    sky_out = sky_num / np.maximum(sky_den, 1e-300)
    if verbose:
        fw = [psf_fwhm(ps[j]) for j in use]
        safe_print(f"    ImageMM: {len(use)} frames in {G} seeing groups (FWHM {np.min(fw):.2f}-"
                   f"{np.max(fw):.2f} px), {'robust ' if robust else ''}restoration, "
                   f"up to {iterations} iterations ({time.time() - t0:.1f}s to group)")
    out = np.empty((H, W, C), np.float32)
    hist_all = []
    for c in range(C):
        w_hi = float(np.max([np.median(Wm[g, c][Wm[g, c] > 0]) if (Wm[g, c] > 0).any() else 0.0
                             for g in range(G)]))
        w_lo = float(np.min([np.median(Wm[g, c][Wm[g, c] > 0]) if (Wm[g, c] > 0).any() else w_hi
                             for g in range(G)]))
        ped = _PED_SIGMA / np.sqrt(max(w_lo, 1e-300))
        start = np.asarray(x0[..., c], np.float64) - float(np.median(x0[::4, ::4, c]))
        hist = []
        out[..., c] = mm_restore(Y[:, c], Wm[:, c], kernels[:, c], start, iterations, pad=_PSF_R + 8,
                                 huber_delta=HUBER_DELTA if robust else None, pedestal=ped,
                                 cancel_event=cancel_event, history=hist) + np.float32(sky_out[c])
        hist_all.append(hist)
        if verbose:
            safe_print(f"    ImageMM: channel {c + 1}/{C} done in {len(hist)} iterations "
                       f"({time.time() - t0:.1f}s)")
    if stats is not None:
        stats['groups'] = G
        stats['frames'] = len(use)
        stats['loss'] = hist_all
        stats['seconds'] = time.time() - t0
    return out
