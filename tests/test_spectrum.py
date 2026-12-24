"""Star spectra from grating frames (src/spectrum.py, src/spectrum_cli.py) against simulated truth."""
import csv
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import simulate_spectrum as sim  # noqa: E402

from src import fits_file as fits  # noqa: E402
from src import spectrum as sx  # noqa: E402
from src.spectrum_cli import load_result, run_spectrum_cli  # noqa: E402

SHAPE, NMPX = (560, 1200), 0.28


@lru_cache(maxsize=None)
def frame(angle=20.0, kind='A', i=0, colour='bayer', nm_per_px=NMPX):
    return sim.render(SHAPE, angle=angle, nm_per_px=nm_per_px, kind=kind, drift=(4.0 * i, -2.0 * i),
                      field_turn=2.0 * i, seed=i, colour=colour, n_stars=25)


def pattern(colour):
    return 'GRBG' if colour == 'bayer' else None


def measured(img, colour='bayer'):
    return sx.extract(img, pattern(colour), sx._orient(img, pattern(colour), sx.find_traces(img)[0]))


def true_nm(ex, s, angle, i=0, nm_per_px=NMPX):
    """The real wavelength at position ``s`` of a frame's trace."""
    a = math.radians(angle)
    ux, uy = ex.trace.u
    x = ex.trace.x0 + s * ux - SHAPE[1] / 2 - 4.0 * i
    y = ex.trace.y0 + s * uy - SHAPE[0] / 2 + 2.0 * i
    return sim.nm_at(x * math.cos(a) + y * math.sin(a), nm_per_px)


def curves(kind, nm_per_px=0.25, mid=545.0, n=1500, amp=3e4, seed=0, shift=0.0):
    """A combined spectrum made directly, without an image."""
    s = np.arange(-n // 2, n // 2, dtype=float)
    nm = np.clip(mid + nm_per_px * (s - shift), 300, 1000)
    f = sim.star_light(nm, kind) * sim.sensor(nm)
    f = gaussian_filter1d(f / f.max(), 1.4, axis=1) * amp
    e = np.sqrt(f + 400)
    return sx.Spectrum(s, f + np.random.default_rng(seed).normal(0, 1, f.shape) * e, e, 1, 3.3, 0.0)


@pytest.mark.parametrize('angle', [0.0, 20.0, 160.0])
def test_wavelengths_from_hydrogen_lines(angle):
    ex = measured(frame(angle))
    sp = sx.combine([ex])
    cal = sx.calibrate_lines(sp)
    lo, hi = sx.usable_range(sp)
    err = cal.nm(sp.s[lo:hi]) - true_nm(ex, sp.s[lo:hi], angle)
    assert cal.mode == 'lines' and len(cal.lines) >= 3
    assert np.abs(err).max() < 1.5 * NMPX


@pytest.mark.parametrize('colour', ['bayer', 'rgb'])
def test_light_per_colour_is_right(colour):
    angle = 20.0
    ex = measured(frame(angle, colour=colour), colour)
    s = ex.s0 + np.arange(ex.flux.shape[1])
    nm = true_nm(ex, s, angle)
    fine = np.arange(-900, 900, 0.25)
    raw = sim.star_light(np.clip(sim.nm_at(fine, NMPX), 300, 1000)) * sim.sensor(sim.nm_at(fine, NMPX))
    raw *= 9000.0 / raw.max()
    sig = 3.2 / 2.355
    for c in range(3):
        truth = sum(w * gaussian_filter1d(raw[c], q / 0.25) for w, q in ((0.85, sig), (0.15, 2.2 * sig)))
        want = np.interp(nm, sim.nm_at(fine, NMPX), truth * sig * math.sqrt(2 * math.pi))
        ok = (want > 0.2 * want.max()) & np.isfinite(ex.flux[c])
        ratio = ex.flux[c][ok] / want[ok]
        assert np.median(ratio) == pytest.approx(1.0, abs=0.02)
        z = (ex.flux[c][ok] - want[ok]) / ex.error[c][ok]
        assert 1.4826 * np.median(np.abs(z)) < 2.0            # the errors are the real scatter


def test_direction_comes_from_the_colours():
    ex = measured(frame(200.0))                             # blue end on the right
    assert math.cos(math.radians(ex.trace.angle - 200.0)) > 0.999


def test_frames_are_laid_on_each_other():
    exs = [measured(frame(i=i)) for i in range(3)]
    for i in (1, 2):
        shift, match = sx.shift_between(exs[0], exs[i])
        # the same wavelength at s in one and s + shift in the other
        assert true_nm(exs[i], 100 + shift, 20.0, i) == pytest.approx(true_nm(exs[0], 100, 20.0), abs=0.3 * NMPX)
        assert match > 0.95
    sp = sx.combine(exs)
    assert sp.n_frames == 3 and not sp.rejected


def test_star_on_the_streak_is_left_out_of_the_average():
    exs = [measured(frame(i=i)) for i in range(3)]
    clean = sx.combine(exs)
    k = int(np.nanargmin(np.abs(clean.s - 150)))
    at = int(round(150 - exs[1].s0))
    f = exs[1].flux.copy()
    f[:, at - 3:at + 4] += 3 * np.nanmax(f)
    hit = sx.combine([exs[0], sx.Extracted(exs[1].s0, f, exs[1].error, exs[1].fwhm, 0.0, exs[1].trace), exs[2]])
    assert hit.n_frames == 3
    assert np.nanmax(hit.total[k - 15:k + 15]) < 1.15 * np.nanmax(clean.total[k - 15:k + 15])


@pytest.mark.parametrize('seed', range(4))
def test_cool_star_gets_no_hydrogen_scale(seed):
    with pytest.raises(sx.SpectrumError):
        sx.calibrate_lines(curves('K', 0.14 + 0.05 * seed, seed=seed))


def test_one_odd_dip_does_not_hide_four_hydrogen_lines():
    # the red end of the real Vega picture this was tried on has one, at 680 nm
    sp = curves('A')
    k = int(round((680.0 - 545.0) / 0.25)) + 750
    sp.flux[:, k - 3:k + 4] *= 0.45
    cal = sx.calibrate_lines(sp)
    assert len(cal.lines) == 4 and cal.nm(0.0) == pytest.approx(545.0, abs=0.3)


def test_pure_noise_is_refused():
    sp = curves('A')
    rng = np.random.default_rng(1)
    flat = np.full(sp.flux.shape, 1e4)
    with pytest.raises(sx.SpectrumError):
        sx.calibrate_lines(sx.Spectrum(sp.s, flat + rng.normal(0, 100, flat.shape), np.full(flat.shape, 100.0),
                                       1, 3.3, 0.0))


def test_scale_carried_over_from_a_hot_star():
    hot, cool = curves('A', seed=1), curves('K', seed=2, shift=137.4)
    cal = sx.calibrate_reference(cool, hot, sx.calibrate_lines(hot))
    lo, hi = sx.usable_range(cool)
    want = 545.0 + 0.25 * (cool.s[lo:hi] - 137.4)
    assert np.abs(cal.nm(cool.s[lo:hi]) - want).max() < 0.6
    names = {ln.name for ln in sx.identify(cool, cal)}
    assert {'Na I D', 'Mg I b'} <= names and 'H-beta' not in names


def test_colours_alone_give_a_rough_scale():
    sp = curves('K')
    cal = sx.calibrate_colour(sp)
    lo, hi = sx.usable_range(sp)
    assert cal.rough
    assert np.abs(cal.nm(sp.s[lo:hi]) - (545.0 + 0.25 * sp.s[lo:hi])).max() < 30


def test_prism_formula():
    a, b, c = 210.0, -1.1e5, 520.0                          # nm = a + b / (s - c), blue end dispersed
    pts = [(n, v, c + b / (v - a)) for n, v in sx.BALMER[:4]]
    cal = sx.calibrate_manual(pts, prism=True)
    mid = c + b / (550.0 - a)
    assert cal.nm(mid) == pytest.approx(550.0, abs=0.05)
    with pytest.raises(sx.SpectrumError):
        sx.calibrate_manual(pts[:2], prism=True)


def test_mono_camera():
    ex = measured(frame(colour='mono'), 'mono')
    assert ex.flux.shape[0] == 1
    sp = sx.combine([ex])
    cal = sx.calibrate_lines(sp, NMPX)
    lo, hi = sx.usable_range(sp)
    assert np.abs(cal.nm(sp.s[lo:hi]) - true_nm(ex, sp.s[lo:hi], 20.0)).max() < 1.5 * NMPX


def test_no_streak_in_a_star_field():
    rng = np.random.default_rng(0)
    img = rng.normal(1000, 20, SHAPE)
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    for x, y in zip(rng.uniform(20, 1180, 40), rng.uniform(20, 540, 40)):
        img += rng.uniform(200, 20000) * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / 2.0)
    assert sx.find_traces(img.astype(np.float32)) == []


def _write(path, img, **cards):
    hdu = fits.PrimaryHDU(img.astype(np.uint16))
    for k, v in {'BAYERPAT': 'GRBG', 'EXPTIME': 10.0, 'OBJECT': 'Test star', **cards}.items():
        hdu.header[k] = v
    hdu.writeto(str(path))


def test_command_writes_a_spectrum_others_can_read(tmp_path, capsys):
    from astropy.io import fits as afits
    src = tmp_path / 'raw'
    src.mkdir()
    for i in range(3):
        _write(src / f'Light_{i}.fits', frame(i=i))
    (src / 'Light_cut.fits').write_bytes((src / 'Light_0.fits').read_bytes()[:200000])      # damaged
    out = tmp_path / 'out' / 'star.fits'
    assert run_spectrum_cli(['-d', str(src), '-o', str(out)]) == 0
    text = capsys.readouterr().out
    assert 'Light_cut.fits' in text and 'hydrogen lines' in text
    with afits.open(out) as hd:
        h, y = hd[0].header, hd[0].data
    assert h['CUNIT1'] == 'Angstrom' and h['NFRAMES'] == 3 and h['TOTEXP'] == 30.0
    nm = (h['CRVAL1'] + h['CDELT1'] * np.arange(y.size)) / 10
    near = np.abs(nm - 486.1) < 4
    assert nm[near][np.argmin(y[near])] == pytest.approx(486.13, abs=0.6)
    with open(out.with_suffix('.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
    assert float(rows[0]['wavelength_nm']) < float(rows[-1]['wavelength_nm'])
    assert out.with_suffix('.png').stat().st_size > 10000
    sp, cal = load_result(str(out))
    assert cal.mode == 'lines' and cal.nm(sp.s[int(rows[0]['position_px'])]) == pytest.approx(
        float(rows[0]['wavelength_nm']), abs=0.01)

    # lines named by hand, from the positions in the table
    def at(v):
        return min(rows, key=lambda r: abs(float(r['wavelength_nm']) - v))['position_px']
    assert run_spectrum_cli(['-d', str(src), '-o', str(tmp_path / 'm.fits'), '--line', f'H-alpha={at(656.28)}',
                             '--line', f'486.13={at(486.13)}']) == 0
    _, by_hand = load_result(str(tmp_path / 'm.fits'))
    assert by_hand.mode == 'manual' and by_hand.dispersion(0.0) == pytest.approx(cal.dispersion(0.0), rel=0.01)


def test_command_says_what_is_wrong(tmp_path, capsys):
    assert run_spectrum_cli(['-d', str(tmp_path / 'none'), '-o', str(tmp_path / 'x.fits')]) == 1
    _write(tmp_path / 'Light_0.fits', np.random.default_rng(0).normal(1000, 20, SHAPE))
    assert run_spectrum_cli(['-d', str(tmp_path), '-o', str(tmp_path / 'x.fits')]) == 1
    assert 'no spectrum found' in capsys.readouterr().out
    assert not (tmp_path / 'x.fits').exists()
