"""The image check-up: a known fault put into a clean picture must be found, named and placed, and
the clean picture must stay clean."""
import json

import numpy as np
import pytest

from src import checkup as ck
from src import checkup_measure as cm
from src import fits_file as fits

H, W = 700, 1000


def field(width=lambda x, y: (1.5, 1.5, 0.0), sky=(3000.0, 3000.0, 3000.0), noise=20.0, seed=1, n=260,
          bright=30000.0, slope=(0.0, 0.0), object_peak=0.0):
    """A linear star field. ``width(x, y)`` with x, y in -1..1 gives (sigma along, sigma across,
    angle in degrees up from the right); ``slope`` is the sky's rise from edge to edge in x, y."""
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lum = slope[0] * xx / W + slope[1] * yy / H
    if object_peak:
        lum = lum + object_peak * np.exp(-((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / (2 * 90.0 ** 2))
    k = 20
    for x, y, f in zip(r.uniform(25, W - 25, n), r.uniform(25, H - 25, n), 10 ** r.uniform(-1.6, 0, n)):
        a, b, ang = width(2 * x / W - 1, 2 * y / H - 1)
        i, j = int(y), int(x)
        s = np.s_[i - k:i + k + 1, j - k:j + k + 1]
        t = np.radians(ang)
        u = (xx[s] - x) * np.cos(t) - (yy[s] - y) * np.sin(t)
        v = (xx[s] - x) * np.sin(t) + (yy[s] - y) * np.cos(t)
        lum[s] += bright * f * np.exp(-u * u / (2 * a * a) - v * v / (2 * b * b))
    img = lum[..., None] + np.array(sky, np.float32)
    return (img + r.normal(0, noise, img.shape)).astype(np.float32)


def stretched(lin, sky_level=30.0, gain=0.02):
    """An arcsinh-stretched picture on 0..65535, 8-bit steps, with the sky at ``sky_level`` of 255."""
    x = np.arcsinh((lin - 3000.0) * gain) / np.arcsinh(30000 * gain) * (255 - sky_level) + sky_level
    return np.rint(np.clip(x, 0, 255)).astype(np.float32) * 257


def checks(linear=None, finished=None, **kw):
    kw.setdefault('telescope', 'other')
    return {r.key: r for r in ck.run_checks(ck.Picture(linear=linear, finished=finished, offline=True, **kw))}


def problems(res):
    return {k for k, r in res.items() if r.status == 'problem'}


def test_clean_pictures_have_nothing_to_fix():
    lin = field(object_peak=400)
    assert problems(checks(linear=lin)) == set()
    fin = checks(finished=stretched(field(object_peak=400, noise=10)))
    assert problems(fin) == set()
    assert fin['colour'].status == 'unknown'          # Gaia is not possible on a stretched picture


@pytest.mark.parametrize('dx,dy,words', [(1, 0, 'right'), (-1, 0, 'left'), (0, 1, 'bottom'), (-1, -1, 'top left')])
@pytest.mark.parametrize('finished', [False, True])
def test_tilt_is_found_on_the_right_side(dx, dy, words, finished):
    def width(x, y):
        s = 1.6 * (1 + 0.25 * (dx * x + dy * y) / max(abs(dx) + abs(dy), 1))
        return s, s, 0.0
    a = field(width)
    r = checks(finished=stretched(a))['edges'] if finished else checks(linear=a)['edges']
    assert r.status == 'problem' and f'toward the {words}:' in r.text and 'tilt' in r.fix


def test_sealed_telescope_is_not_told_to_adjust_anything():
    a = field(lambda x, y: (1.6 * (1 + 0.45 * x),) * 2 + (0.0,))
    r = checks(linear=a, telescope='origin')['edges']
    assert r.status == 'problem' and 'sealed' in r.fix and 'adapter' not in r.fix
    # what every Origin shows is reported as usual, neither as a fault nor as even
    b = field(lambda x, y: (1.6 * (1 + 0.2 * x),) * 2 + (0.0,))
    r = checks(linear=b, telescope='origin')['edges']
    assert r.status == 'good' and 'usual for a Celestron Origin' in r.text
    assert checks(linear=b)['edges'].status == 'problem'


def test_corner_stars_pointing_at_the_middle():
    def width(x, y):
        r2 = (x * x + y * y) / 2
        return 1.5 * (1 + 0.9 * r2), 1.5, np.degrees(np.arctan2(-y * H, x * W))
    r = checks(linear=field(width))
    assert r['edges'].status == 'problem' and 'toward the middle' in r['edges'].text
    assert r['round'].status == 'good'                # nothing shared by the whole field


@pytest.mark.parametrize('angle,words', [(0, 'from side to side'), (90, 'up and down'),
                                         (45, 'bottom left to top right'), (135, 'top left to bottom right')])
def test_trailed_stars_and_their_direction(angle, words):
    r = checks(linear=field(lambda x, y: (2.0, 1.5, angle)))
    assert r['round'].status == 'problem' and words in r['round'].text
    assert r['edges'].status == 'good'


@pytest.mark.parametrize('slope,words', [((400, 0), 'toward the right'), ((0, -400), 'toward the top')])
def test_gradient(slope, words):
    a = field(slope=slope, sky=(3200.0,) * 3)
    r = checks(linear=a)['gradient']
    assert r.status == 'problem' and words in r.text and 'normal for a stack' in r.text
    r = checks(finished=stretched(a, gain=0.005))['gradient']
    assert r.status == 'problem' and words in r.text


def test_a_galaxy_is_not_a_gradient():
    assert checks(linear=field(object_peak=3000))['gradient'].status == 'good'


def test_sky_tint_names_the_colour():
    base = stretched(field(noise=10))
    for shift, word in (((0, 14, 0), 'green'), ((-14, 0, 0), 'cyan'), ((14, 0, 0), 'red')):
        r = checks(finished=np.clip(base + np.array(shift, np.float32) * 257, 0, 65535))['tint']
        assert r.status == 'problem' and f'tinted {word}' in r.text


def test_crushed_blacks_hide_the_other_sky_checks():
    r = checks(finished=np.clip(stretched(field()) - 32 * 257, 0, None))
    assert r['black'].status == 'problem'
    assert r['tint'].status == r['noise'].status == 'unknown'


def test_burnt_core_is_found_where_it_is():
    a = stretched(field(noise=10))
    a[300:330, 700:730] = 65535
    r = checks(finished=a)['white']
    assert r.status == 'problem' and r.marks[0][1] == pytest.approx((715, 315), abs=2)


def test_grain_and_bloat():
    assert 'noise' in problems(checks(finished=stretched(field(noise=250), gain=0.004)))
    fat = field(lambda x, y: (1.3, 1.3, 0.0))
    yy, xx = np.mgrid[0:H, 0:W]
    for x, y in np.random.default_rng(3).uniform((60, 60), (W - 60, H - 60), (30, 2)):
        fat[(xx - x) ** 2 + (yy - y) ** 2 < 12 ** 2] = 60000
    assert 'bloat' in problems(checks(finished=stretched(fat)))


def test_too_few_stars_is_said_not_guessed():
    r = checks(linear=field(n=8))
    assert r['edges'].status == r['round'].status == 'unknown'


def _night(n=60, **over):
    t = np.arange(n, dtype=float)
    tab = {'t_min': t, 'dy': np.zeros(n), 'dx': np.zeros(n), 'fwhm': np.full(n, 3.0), 'background': np.full(n, 500.0), 'transparency': np.ones(n)}
    tab.update({k: v for k, v in over.items() if k in tab})
    p10 = float(np.percentile(tab['transparency'], 10))
    return {'table': tab, 'tracking': over.get('tracking', {}), 'trends': {'transparency_p10': p10}}


def test_night_findings():
    t = np.arange(60.0)
    jitter = np.random.default_rng(0).normal(0, 0.05, 60)

    def keys(rejected=None, **over):
        pic = ck.Picture(linear=np.zeros((2000, 3000, 3), np.float32), night=_night(**over), exposure=30.0,
                         rejected=rejected)
        return {r.key for r in ck.check_night(pic) if r.status == 'problem'}
    assert keys() == set()
    assert ck.check_night(ck.Picture()) == []
    assert keys(fwhm=3.0 + jitter) == set()
    assert keys(fwhm=3.0 + 0.02 * t + jitter) == {'focus'}
    assert keys(background=500 + 10 * t) == {'sky'}
    assert keys(transparency=np.where(t > 45, 0.5, 1.0)) == {'haze'}
    assert keys(rejected={'kept': 60, 'left out': 30}) == {'lost'}
    assert keys(rejected={'kept': 60, 'left out': 3}) == set()
    assert keys(tracking={'rotation_deg_per_min': 0.25}) == {'rotation'}
    assert keys(dy=5.0 * t) == {'drift'}
    assert keys(dy=np.where(t > 50, 400.0, 0.0) + np.where(t > 55, 200.0, 0.0)) == set()   # re-pointed twice
    assert keys(tracking={'rotation_deg_per_min': float('nan')}, dy=np.full(60, np.nan)) == set()


def test_drift_and_trails_are_one_finding():
    a = field(lambda x, y: (3.0, 1.5, 90))
    night = _night(dy=10.0 * np.arange(60))
    r = checks(linear=a, night=night, exposure=30.0)
    assert 'round' not in r and 'drifted 5.0 pixels' in r['drift'].text and 'up and down' in r['drift'].text
    assert r['drift'].marks
    assert 'drift' not in checks(linear=field(), night=_night(dy=20.0 * np.arange(60)), exposure=30.0)  # round stars


def test_detail_finding():
    def res(u):
        return {'bands': [{'band': '1-2 px', 'claimed_fraction': 0.1, 'reproduced_area': 1 - u,
                           'unreproduced_area': u}], 'regions': []}
    assert ck.check_detail(res(0.4)).status == 'problem'
    assert ck.check_detail(res(0.02)).status == 'good'
    assert ck.check_detail({'bands': [{'band': 'x', 'claimed_fraction': 0, 'reproduced_area': None,
                                       'unreproduced_area': None}]}).status == 'unknown'


def test_star_colours_need_a_position(monkeypatch):
    import src.color_calibrate as cc
    hdr = fits.Header()
    for k, v in {'CTYPE1': 'RA---TAN', 'CTYPE2': 'DEC--TAN', 'CRVAL1': 10.0, 'CRVAL2': 41.0, 'CRPIX1': 500.0,
                 'CRPIX2': 350.0, 'CDELT1': -4e-4, 'CDELT2': 4e-4}.items():
        hdr[k] = v
    a = field()
    a[..., 2] *= 1.01                                 # not mono
    seen = {}

    def fit(img, header, **kw):
        seen['first_row'] = img[0].copy()
        return (1.0, 1.0, 1.6), {'n': 80}
    monkeypatch.setattr(cc, 'fit_channel_scales_solar', fit)
    r = checks(linear=a, header=hdr, flipped=True)['colour']
    assert r.status == 'problem' and 'short of blue' in r.text
    assert np.array_equal(seen['first_row'], a[-1])   # the WCS counts the file's own rows
    assert checks(linear=a)['colour'].status == 'unknown'


# ---- files and the command ------------------------------------------------

def _save(path, img, **cards):
    hdr = fits.Header()
    for k, v in cards.items():
        hdr[k] = v
    from src.utils import write_fits
    write_fits(fits.PrimaryHDU(np.transpose(img, (2, 0, 1)).astype(np.float32), hdr), str(path))


def test_bottom_up_files_are_shown_the_way_siril_shows_them(tmp_path):
    a = field(lambda x, y: (1.6 * (1 + 0.3 * y),) * 2 + (0.0,))         # wide at the last rows
    _save(tmp_path / 'top.fits', a / 65535, TELESCOP='X', ROWORDER='TOP-DOWN')
    _save(tmp_path / 'siril.fits', a / 65535, TELESCOP='X', ROWORDER='BOTTOM-UP')
    for name, words in (('top.fits', 'toward the bottom'), ('siril.fits', 'toward the top')):
        pic, _ = ck.load_picture(str(tmp_path / name), offline=True)
        assert pic.linear is not None
        assert words in {r.key: r for r in ck.run_checks(pic)}['edges'].text


def test_command_writes_a_page_that_loads_nothing(tmp_path, capsys):
    Image = pytest.importorskip('PIL.Image')
    a = np.clip(stretched(field(lambda x, y: (1.6 * (1 + 0.3 * x),) * 2 + (0.0,))) - 32 * 257, 0, None)
    a[300:330, 700:730] = 65535
    p = tmp_path / 'M31 & co.png'
    Image.fromarray((a / 257).astype(np.uint8)).save(p)
    before = p.read_bytes()
    assert ck.run_checkup_cli([str(p), '--offline']) is None
    page = (tmp_path / 'M31 & co_checkup.html').read_text(encoding='utf-8')
    assert 'M31 &amp; co.png' in page and page.count('<li><h3>') == 3
    assert 'http' not in page and '<script' not in page
    assert page.count('data:image/jpeg') >= 4         # the picture and a crop per finding
    data = json.loads((tmp_path / 'M31 & co_checkup.json').read_text(encoding='utf-8'))
    assert data['kind'] == 'finished' and data['results'][0]['status'] == 'problem'
    assert p.read_bytes() == before
    assert 'Fix:' in capsys.readouterr().out


def test_folder_becomes_a_run_and_bad_files_say_why(tmp_path):
    assert ck.run_checkup_cli([str(tmp_path), '--offline']) == ['-d', str(tmp_path), '--checkup', '--offline']
    (tmp_path / 'a.txt').write_text('x')
    for name, why in (('a.txt', 'not a FITS'), ('missing.fits', 'no such file')):
        with pytest.raises(ValueError, match=why):
            ck.load_picture(str(tmp_path / name))


def test_checkup_flag_turns_on_what_it_reads():
    from src.cli import apply_post_parse_setup, build_parser
    args = build_parser().parse_args(['-d', 'x', '-o', 'y.fits', '--checkup'])
    apply_post_parse_setup(args)
    assert args.session_report and args.detail_check


def test_plain_border_is_left_out():
    a = np.zeros((H + 100, W + 80, 3), np.float32)
    a[50:-50, 40:-40] = stretched(field())
    assert cm.trim_border(a) == (50, H + 50, 40, W + 40)


@pytest.mark.parametrize('ratio', [1.0, 1.5, 3.6])
def test_trailed_stars_in_a_finished_picture(ratio):
    """Long trails are measured as trails, not as the pieces the star detector splits them into; the
    stretch flattens them somewhat. Texture (a galaxy, JPEG grain) offers it plenty of specks."""
    lin = field(lambda x, y: (2.2 * ratio, 2.2, 80.0), n=150)
    r = np.random.default_rng(3)
    H, W = lin.shape[:2]
    specks = np.zeros((H, W), np.float32)
    specks[r.integers(5, H - 5, 2500), r.integers(5, W - 5, 2500)] = r.uniform(3000, 12000, 2500)
    from scipy import ndimage
    lin = lin + ndimage.gaussian_filter(specks, 1.0)[..., None]
    q = checks(finished=stretched(lin))['round']
    if ratio == 1.0:
        assert q.status == 'good'
    else:
        got = 1 / q.numbers['short_to_long_axis']
        assert q.status == 'problem' and 0.7 * ratio < got < 1.1 * ratio, got


# ── languages ─────────────────────────────────────────────────────────────

@pytest.fixture
def language():
    from src import i18n
    yield i18n.set_language
    i18n.set_language('en')


def test_text_is_english_until_shown(language):
    from src.i18n import T_, join, shown
    side = ck.where(-1, -1)
    x = join(T_('Stars get wider {toward}: {percent}% wider there than on the opposite side, measured against '
                'the middle.', toward=side, percent='36'),
             T_('The brightest part is burnt to pure white over {pixels} pixels, so its detail is gone.',
                pixels='12,345.5'))
    english = str(x)
    assert english.startswith('Stars get wider toward the top left: 36%') and shown(x) == english
    language('de')
    assert x == english and 'nach links oben hin' in shown(x) and '12.345,5' in shown(x)
    language('ja')
    assert '左上' in shown(x) and '12,345.5' in shown(x) and '。最も' in shown(x)
    assert shown('M31.jpg') == 'M31.jpg'


@pytest.mark.parametrize('code', ['de', 'es', 'fr', 'it', 'nl', 'pt_BR', 'ja', 'zh_CN'])
def test_report_in_every_language(code, language, tmp_path):
    """Every sentence the check-up can put on the page has a translation, the page is in that
    language, and the .json stays English."""
    import json
    import sys
    from pathlib import Path

    from src import checkup_report as cr
    from src.i18n import Text as i18n_text
    from src.i18n import load_catalog, shown
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / 'tools'))
    from i18n_strings import _literal_calls
    keys = {k for f in ('checkup.py', 'checkup_report.py') for k in _literal_calls(root / 'src' / f)}
    assert len(keys) > 140 and keys <= set(load_catalog(code))
    pic = ck.Picture(linear=field(lambda x, y: (1.6 * (1 + 0.3 * x),) * 2 + (0.0,)), offline=True)
    results = ck.run_checks(pic)
    source = (root / 'src' / 'checkup.py').read_text(encoding='utf-8')
    assert source.count('notes.append(') == source.count('notes.append(T_(')
    assert all(isinstance(s, i18n_text) for r in results for s in (r.name, r.text, r.fix, r.guess) if s)
    language(code)
    with pytest.raises(ValueError) as e:
        ck.load_picture(__file__)
    assert 'not a FITS' in str(e.value) and 'not a FITS' not in ck.reason(e.value)
    cr.write_report(results, pic, 'M31.fits', str(tmp_path / 'r.html'), ['note'])
    page = (tmp_path / 'r.html').read_text(encoding='utf-8')
    assert f'<html lang="{code.replace("_", "-")}">' in page
    worst = results[0]
    assert shown(worst.text) != worst.text and cr.html.escape(shown(worst.text)) in page
    for english in ('Stars get', 'Fix:', 'Already good', 'Not checked', 'Show the measurements'):
        assert english not in page
    data = json.loads((tmp_path / 'r.json').read_text(encoding='utf-8'))
    assert data['results'][0]['text'] == str(worst.text)
