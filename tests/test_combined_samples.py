"""The combined sample cases: tools/stack_faults.py (each measure with and without its fault),
tools/make_combined_session.py and how tools/check_samples.py uses them. Offline."""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

import check_samples as cs  # noqa: E402
import make_combined_session as mc  # noqa: E402
import stack_faults as sf  # noqa: E402

H, W = 480, 640


def _dist(y, x):
    gy, gx = np.mgrid[:H, :W].astype(np.float32)
    return np.hypot(gy - y, gx - x)


def _noise(sigma, seed=0):
    return np.random.default_rng(seed).normal(0, sigma, (H, W, 3)).astype(np.float32)


# --- grey patches ---------------------------------------------------------------------------

def _nebula(patch):
    """A red nebula with a burnt-out white core; ``patch``: a grey collar at 60% around it."""
    d = _dist(240, 320)
    img = 4000 + np.exp(-(d / 110) ** 2)[..., None] * np.array([52000, 30000, 34000], np.float32)
    if patch:
        img[(d > 30) & (d < 60)] = 60000.0
    img[d <= 30] = 100000.0
    for y, x in ((60, 80), (90, 500), (400, 150)):          # clipped star cores are grey as well
        img[_dist(y, x) < 4] = 55000.0
    return img + _noise(60)


def test_grey_patch_beside_a_burnt_out_core():
    good, bad = sf.grey_patches(_nebula(False)), sf.grey_patches(_nebula(True))
    assert good['area'] == 0
    assert bad['area'] == pytest.approx(np.pi * (60 ** 2 - 30 ** 2), rel=0.1) and bad['level'] == 0.6
    assert sf.problems({'grey_patch': good}, ('grey_patch',)) == []
    assert '60% of white' in sf.problems({'grey_patch': bad}, ('grey_patch',))[0]


def test_burnt_out_stars_away_from_the_core_are_no_patch():
    """In the rim one night alone covers, stars burn out at that night's own, lower level."""
    img = _nebula(False)
    img[_dist(12, 500) < 13] = 41000.0
    assert sf.grey_patches(img)['area'] == 0
    img[_dist(240, 375) < 13] = 41000.0             # the same beside the core
    assert sf.grey_patches(img)['area'] > sf.LIMITS['grey_patch']


def test_a_nebula_that_passes_through_grey_is_no_patch():
    x = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]
    img = np.broadcast_to(40000 + 20000 * x * np.array([1.0, 0.0, -1.0], np.float32), (H, W, 3)).copy()
    img[..., 1] += 1500 * (x[..., 0] - 0.4)
    img[_dist(240, 100) < 20] = 100000.0
    assert sf.grey_patches(img + _noise(60))['area'] <= sf.LIMITS['grey_patch']


# --- dark rings -----------------------------------------------------------------------------

STARS = [(100.0, 100.0), (110.0, 320.0), (100.0, 540.0), (360.0, 110.0), (370.0, 330.0), (350.0, 530.0)]


def _star_field(hole, sky, star, sigma):
    img = np.full((H, W), sky, np.float32) + np.linspace(0, 0.5 * sky, W, dtype=np.float32)[None, :]
    for y, x in STARS:
        d = _dist(y, x)
        if hole:
            img[d < 30] = 0.0
        img += star * np.exp(-(d / 4) ** 2)
    return img + _noise(sigma)[..., 0]


def test_dark_ring_made_by_the_finishing():
    stack = _star_field(False, 5000.0, 40000.0, 50.0)
    good = sf.dark_rings(stack, _star_field(False, 10.0, 200.0, 0.3), STARS, 50.0)
    bad = sf.dark_rings(stack, _star_field(True, 10.0, 200.0, 0.3), STARS, 50.0)
    assert good['stars'] == bad['stars'] == 6
    assert good['share'] == 0.0 and good['after'] < 1.0
    assert bad['share'] == 1.0 and bad['after'] > 8.0 and bad['before'] < 1.0
    assert sf.problems({'dark_ring': good}, ('dark_ring',)) == []
    assert '100% of 6 bright stars' in sf.problems({'dark_ring': bad}, ('dark_ring',))[0]


def test_a_hole_the_stack_already_has_is_not_the_finishings():
    pic = _star_field(True, 10.0, 200.0, 0.3)
    r = sf.dark_rings(_star_field(True, 5000.0, 40000.0, 50.0), pic, STARS, 50.0)
    assert r['share'] == 0.0 and r['before'] > 3.0


def test_no_star_on_a_bright_enough_sky_is_reported_not_passed():
    black = np.zeros((H, W), np.float32)
    r = sf.dark_rings(_star_field(False, 5000.0, 40000.0, 50.0), black, STARS, 50.0)
    assert r['stars'] == 0
    assert 'not measured' in sf.problems({'dark_ring': r}, ('dark_ring',))[0]
    assert 'not measured' in sf.problems({}, ('dark_ring',))[0]


# --- corner tint ----------------------------------------------------------------------------

def _sky(glow, sigma=100.0):
    img = np.full((H, W, 3), 6000.0, np.float32)
    img += np.exp(-0.5 * (_dist(H, W) / 60) ** 2)[..., None] * np.array(glow, np.float32)
    img[_dist(20, 20) < 6] = 60000.0             # a bright star in another corner
    return img + _noise(sigma)


def test_corner_glow_has_a_colour():
    # grey light in the corner is a gradient, not a colour
    good, bad = sf.corner_tint(_sky((800, 800, 800)), 100.0), sf.corner_tint(_sky((800, 100, 800)), 100.0)
    assert good['tint'] < 0.3
    assert bad['corner'] == 'lower right' and bad['tint'] > 3.0
    r, g, b = bad['offsets']
    assert r > g + 3 and b > g + 3               # magenta
    assert sf.problems({'corner_stack': good, 'corner_picture': good}, ('corner',)) == []
    assert 'lower right corner in the linear stack' in sf.problems(
        {'corner_stack': bad, 'corner_picture': good}, ('corner',))[0]


def test_corner_glow_shows_over_a_black_sky():
    """In a finished picture most sky pixels are 0, and so was their median, glow or not."""
    pic = np.clip((_sky((800, 100, 800)) - 6200) / 40, 0, 255)
    assert np.median(pic) == 0
    assert sf.corner_tint(pic)['tint'] > sf.LIMITS['corner_picture']
    assert sf.corner_tint(np.clip((_sky((0, 0, 0)) - 6200) / 40, 0, 255))['tint'] < sf.LIMITS['corner_picture']


def test_measure_images_covers_every_check():
    rgb = _nebula(False)
    pic = np.clip(rgb / 400, 0, 255)
    m = sf.measure_images(rgb, pic)
    assert set(m) == {'grey_patch', 'corner_stack', 'dark_ring', 'corner_picture'}
    assert 'dark_ring' not in sf.measure_images(rgb, None)


# --- building the second night --------------------------------------------------------------

def _session(folder, lights=6, shape=(64, 96)):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(1)

    def put(name, data, **cards):
        hdr = fits.Header()
        for k, v in {'ISOSPEED': 200, 'EXPTIME': 30.0, 'DATE-OBS': '2025-12-11T19:50:26', **cards}.items():
            hdr[k] = v
        fits.PrimaryHDU(data.astype(np.uint16), hdr).writeto(folder / name)

    for i in range(lights):
        d = rng.normal(9000, 100, shape)
        d[10:14, 10:14], d[30:34, 30:34] = 65535, 45000        # burnt out in one exposure; in twice that
        put(f'Light{i + 1:04d}.fits', d, IMAGETYP='LIGHT', BAYERPAT='RGGB')
    put('bias0001.fits', np.full(shape, 5000), IMAGETYP='BIAS')
    put('bias0002.fits', np.full(shape, 5000), IMAGETYP='BIAS')
    put('dark0002.fits', np.full(shape, 5100), IMAGETYP='DARK')
    put('dark0001.fits', np.full(shape, 5100), IMAGETYP='DARK')
    put('flat.fits', np.full(shape, 35000), **{'DATE-OBS': '0-00-00T00:00:00'})
    (folder / 'info.json').write_text(json.dumps({'StackedInfo': {
        'captureParams': {'exposure': 30.0}, 'stackedDepth': lights, 'dateTime': '2025-12-11T19:50:25-0800'}}))
    (folder / 'dark0001.json').write_text(json.dumps({'exposureTimeMS': 30000.0}))
    return folder


@pytest.fixture
def demo_case(monkeypatch):
    case = mc.Case('90_demo', 1, 3, 2.0, (100.0, 200.0, 300.0), 0.0, (0.0, 0.0, 0.0), ('grey_patch',))
    monkeypatch.setattr(mc, 'CASES', {'c90_demo': case})
    return case


def test_build_two_nights(tmp_path, demo_case):
    src = _session(tmp_path / 's' / '90_demo')
    out = Path(mc.build('c90_demo', str(tmp_path / 's'), str(tmp_path / 'o')))
    n1, n2 = out / 'night1', out / 'night2'
    assert sorted(p.name for p in n1.glob('Light*')) == [f'Light{i:04d}.fits' for i in (1, 2, 3)]
    assert sorted(p.name for p in n2.glob('Light*')) == [f'Light{i:04d}.fits' for i in (4, 5, 6)]
    assert (n1 / 'Light0001.fits').read_bytes() == (src / 'Light0001.fits').read_bytes()
    a, b = fits.getdata(src / 'Light0004.fits').astype(float), fits.getdata(n2 / 'Light0004.fits').astype(float)
    assert (b[10:14, 10:14] == 65535).all() and (b[30:34, 30:34] == 65535).all()
    for (i, j), sky in {(0, 0): 100, (0, 1): 200, (1, 0): 200, (1, 1): 300}.items():      # RGGB
        assert np.median(b[i::2, j::2]) == pytest.approx(5000 + 2 * (np.median(a[i::2, j::2]) - 5000 + sky), abs=40)
    h = fits.getheader(n2 / 'Light0004.fits')
    assert h['EXPTIME'] == 60.0 and h['DATE-OBS'] == '2025-12-18T19:50:26' and h['BAYERPAT'] == 'RGGB'
    assert fits.getdata(n2 / 'dark0001.fits')[0, 0] == 5200 and fits.getheader(n2 / 'dark0001.fits')['EXPTIME'] == 60.0
    assert fits.getdata(n2 / 'dark0002.fits')[0, 0] == 5200 and (n2 / 'bias0002.fits').exists()
    assert json.loads((n2 / 'info.json').read_text())['StackedInfo']['captureParams']['exposure'] == 60.0
    assert json.loads((n2 / 'dark0001.json').read_text())['exposureTimeMS'] == 60000.0
    first = (n2 / 'Light0005.fits').read_bytes()
    mc.build('c90_demo', str(tmp_path / 's'), str(tmp_path / 'o'))
    assert (n2 / 'Light0005.fits').read_bytes() == first           # the same every time


def test_build_says_what_is_missing(tmp_path, demo_case):
    with pytest.raises(FileNotFoundError, match='--fetch --only c90_demo'):
        mc.build('c90_demo', str(tmp_path), str(tmp_path / 'o'))
    _session(tmp_path / '90_demo', lights=5)
    with pytest.raises(ValueError, match='needs 6'):
        mc.build('c90_demo', str(tmp_path), str(tmp_path / 'o'))


def test_added_sky_glow_sits_in_the_lower_right():
    sky = mc.added_sky((200, 300), mc.CASES['c01_whirlpool_bright_sky']._replace(slope=0.0, corner=(1500.0, 900.0, 1500.0)))
    red = sky[0::2, 0::2]
    assert red[-1, -1] > red[0, 0] + 1000 and abs(red[0, 0] - red[0, -1]) < 20 and abs(red[0, 0] - red[-1, 0]) < 20


def test_fetch_takes_only_the_cases_files(tmp_path, monkeypatch, demo_case):
    src = _session(tmp_path / '90_demo', lights=9)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for p in src.iterdir():
            z.write(p, f'90_demo/{p.name}')
    blob = buf.getvalue()

    def get(self, rng):
        a, b = rng.split('=')[1].split('-')
        return f'bytes {a}-{b}/{len(blob)}', blob[int(a):int(b) + 1]

    monkeypatch.setattr(mc._RangeFile, '_get', get)
    assert mc.fetch('c90_demo', str(tmp_path / 'dl')) > 0
    got = tmp_path / 'dl' / '_parts' / '90_demo'
    assert sorted(p.name for p in got.glob('Light*')) == [f'Light{i:04d}.fits' for i in (1, 2, 3, 7, 8, 9)]
    assert (got / 'flat.fits').read_bytes() == (src / 'flat.fits').read_bytes() and not list(got.glob('*.part'))
    assert mc.build('c90_demo', str(tmp_path / 'dl'), str(tmp_path / 'o'))
    assert mc.fetch('c90_demo', str(tmp_path)) == 0                 # the whole session is there


# --- in check_samples.py --------------------------------------------------------------------

def test_the_cases_use_published_sessions_and_known_checks():
    records = json.loads((Path(cs.ROOT) / 'tools' / 'data' / 'zenodo_records.json').read_text())
    for name, case in mc.CASES.items():
        assert name.startswith('c') and case.source.startswith(name[1:3])
        assert records.get(case.source, case.record) == case.record
        assert set(case.checks) <= {'grey_patch', 'dark_ring', 'corner', 'flux_scale'}
    assert mc.select_cases('c15') == ['c15_orion_two_exposures'] and mc.select_cases('01,11') == []


def test_flux_scale_against_the_built_one(monkeypatch):
    log = ('  Reference grid: night2_stack.fits (12 frames, 720 s)\n'
           '    flux scale vs current stack: R x2.304  G x2.422  B x2.214 (472173 px in fit)\n')
    r = dict(cs.parse_log(log), returncode=0)
    assert r['flux_scale'] == [2.304, 2.422, 2.214] and r['reference_night'] == 'night2'
    case = mc.Case('90_demo', 1, 3, 2.0, (0, 0, 0), 0.0, (0, 0, 0), ('flux_scale',))
    monkeypatch.setattr(mc, 'CASES', {'c90_demo': case})
    assert cs.fault_problems('c90_demo', r) == []
    assert 'x2.42, the case was built with x0.50' in cs.fault_problems('c90_demo', dict(r, reference_night='night1'))[0]
    assert cs.fault_problems('01_a', r) == []


def test_combined_log_counts_every_night():
    night = '  [OK] Accepted: {}/12 (100%)\n'
    cal = '  Colour calibration: R x0.743 G x1.000 B x1.057 (19 Gaia stars)\n'
    merged = '  Merged night1_stack.fits: 12 frames, shift=(+88.9, +60.0)px rot=-0.12deg, overlap 94%\n'
    text = night.format(12) + cal + night.format(10) + merged
    assert cs.combined_log(text + cal) == {'accepted': 22, 'total': 24, 'colour_calibrated': True}
    assert cs.combined_log(text)['colour_calibrated'] is False


def test_a_run_that_combined_nothing_does_not_pass(demo_case):
    fine = {'returncode': 0, 'faults': {'grey_patch': {'area': 0, 'level': 0.0}}}
    assert cs.fault_problems('c90_demo', fine) == []
    left = cs.combined_log('  WARNING: leaving out night1_stack.fits: aligned stack correlates only 0.05')
    assert cs.fault_problems('c90_demo', dict(fine, **left)) == ['a night was left out of the combined stack']
    raw = cs.combined_log('  Merged night1_stack.fits: 12 frames\n'
                          '  WARNING: post-processing the combined stack failed (x); the linear')
    assert 'not finished' in cs.fault_problems('c90_demo', dict(fine, **raw))[0]


def test_update_never_records_a_fault(tmp_path, monkeypatch, demo_case, capsys):
    _session(tmp_path / 's' / '_parts' / '90_demo')
    base = tmp_path / 'base.json'
    res = {'returncode': 0, 'accepted': 6, 'total': 6, 'faults': {'grey_patch': {'area': 5000, 'level': 0.6}}}
    monkeypatch.setattr(cs, 'run_session', lambda folder, out, name: dict(res))
    args = [str(tmp_path / 's'), '--update', '--baseline', str(base), '--out', str(tmp_path / 'out')]
    assert cs.main(args) == 1
    assert json.loads(base.read_text())['sessions'] == {} and 'not written' in capsys.readouterr().out
    res['faults'] = {'grey_patch': {'area': 0, 'level': 0.0}}
    assert cs.main(args) == 0
    assert set(json.loads(base.read_text())['sessions']) == {'c90_demo'}       # and '_parts' is no session
    assert cs.main([a for a in args if a != '--update']) == 0
    res['faults'] = {'grey_patch': {'area': 5000, 'level': 0.6}}
    assert cs.main([a for a in args if a != '--update']) == 1


def test_adopt_leaves_a_faulty_case_out(tmp_path, monkeypatch, demo_case, capsys):
    (tmp_path / 'c90_demo.log').write_text('  Merged night1_stack.fits: 3 frames\n', encoding='utf-8')
    (tmp_path / 'c90_demo.fits').write_bytes(b'')
    monkeypatch.setattr(cs, 'stack_metrics', lambda path: {})
    monkeypatch.setattr(sf, 'measure', lambda f, j: {'grey_patch': {'area': 5000, 'level': 0.6}})
    assert cs.adopt(str(tmp_path)) == {} and 'grey patches' in capsys.readouterr().out
