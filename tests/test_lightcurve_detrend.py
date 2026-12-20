"""--lightcurve-detrend: EPD and TFA (src/lightcurve_detrend.py)."""
import numpy as np

from src import lightcurve_detrend as ld


def _series(n_f=120, n_s=40, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n_f)
    airmass = 1.0 + 0.8 * t ** 2
    fwhm = 2.5 + 0.4 * np.sin(7 * t) + 0.05 * rng.normal(size=n_f)
    base = rng.uniform(10, 13, n_s)
    noise = 0.003 * rng.normal(size=(n_f, n_s))
    return rng, t, airmass, fwhm, base, noise


def test_epd_removes_star_specific_airmass_and_seeing_terms():
    rng, t, airmass, fwhm, base, noise = _series()
    k_air = rng.uniform(-0.05, 0.05, base.size)      # a colour term differs star to star
    k_fw = rng.uniform(-0.02, 0.02, base.size)
    mag = base + np.outer(airmass, k_air) + np.outer(fwhm - fwhm.mean(), k_fw) + noise
    out = ld.epd(mag, None, {"airmass": airmass, "fwhm": fwhm})
    assert np.median(ld.robust_rms(mag)) > 3 * np.median(ld.robust_rms(out))
    assert np.median(ld.robust_rms(out)) < 0.0045
    assert np.allclose(np.nanmean(out, axis=0), np.nanmean(mag, axis=0), atol=1e-6)


def test_tfa_removes_shared_systematic_and_keeps_a_real_signal():
    rng, t, airmass, fwhm, base, noise = _series(seed=1)
    sys1 = 0.02 * np.sin(11 * t)
    sys2 = 0.015 * np.cos(4 * t + 1)
    a = rng.uniform(0.5, 1.5, base.size)
    b = rng.uniform(0.5, 1.5, base.size)
    mag = base + np.outer(sys1, a) + np.outer(sys2, b) + noise
    var = 3
    signal = 0.03 * np.sin(2 * np.pi * 9.3 * t)        # not in any template
    mag[:, var] += signal
    pool = np.ones(base.size, bool)
    pool[var] = False
    res = ld.detrend(mag, None, {}, pool)
    out = res["tfa"]
    quiet = [i for i in range(base.size) if i != var]
    assert np.median(ld.robust_rms(out[:, quiet])) < 0.0045
    assert var not in set(res["templates"].tolist())
    # the variable keeps most of its amplitude
    resid = out[:, var] - out[:, var].mean()
    amp = np.sqrt(2) * resid.std()
    assert 0.02 < amp < 0.04


def test_missing_points_stay_missing():
    rng, t, airmass, fwhm, base, noise = _series(seed=2)
    mag = base + noise
    mag[5, 2] = np.nan
    pool = np.ones(base.size, bool)
    res = ld.detrend(mag, None, {"airmass": airmass}, pool)
    assert np.isnan(res["epd"][5, 2]) and np.isnan(res["tfa"][5, 2])
    assert np.isfinite(res["tfa"][6, 2])


def test_few_points_returned_unchanged():
    mag = np.array([[10.0, 11.0], [10.1, 11.1], [np.nan, 11.2]])
    out = ld.epd(mag, None, {"airmass": np.array([1.0, 1.1, 1.2])})
    assert np.allclose(out, mag, equal_nan=True)
