"""The finished corona picture (``src/eclipse_filters.py``) against coronas whose truth is known."""
import os
import sys

import numpy as np
import pytest
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import simulate_eclipse as sim  # noqa: E402

from src import eclipse as ec  # noqa: E402
from src import eclipse_filters as filters  # noqa: E402
from src import eclipse_frames as ef  # noqa: E402

RADIUS = 60.0                            # the Sun's, pixels
MOON = RADIUS * sim.MOON_RATIO
SIZE = 480
CENTRE = SIZE // 2
YY, XX = np.mgrid[:SIZE, :SIZE].astype(np.float32) - CENTRE
DIST = np.hypot(YY, XX) / MOON


def _smooth(x, y):
    """The simulator's corona without streamers, plumes, threads or prominences."""
    q = 1 / np.maximum(np.hypot(x, y), 0.9)
    return np.repeat((1e-6 * (2.565 * q ** 17 + 1.425 * q ** 7 + 0.0532 * q ** 2.5))[..., None], 3, axis=-1)


def _truth(corona):
    return corona(XX / RADIUS, YY / RADIUS) + 1.5e-9


def _result(corona, electrons=3e10, moon=(0.0, 0.0), matrix=None, seed=1):
    """A merged picture as ``eclipse.merge`` hands it over, with photon noise."""
    img = _truth(corona)
    sigma = np.sqrt(img / electrons)
    img = img + np.random.default_rng(seed).normal(0, 1, img.shape) * sigma
    from_moon = np.hypot(YY - moon[0], XX - moon[1])
    cover = np.clip(from_moon - MOON + 0.5, 0, 1)[..., None]
    img = img * cover + (1 - cover) * 2e-9
    unit = np.percentile(img[(DIST > 1.02) & (DIST < 1.3)], 99.5)
    noise = np.where(from_moon > 1.01 * MOON, sigma[..., 1] * np.sqrt(np.sum(filters.LUMA ** 2)) / unit, np.inf)
    return ec.EclipseResult(
        image=(img / unit).astype(np.float32), frames=[], poses=[], moons=np.zeros((0, 2)), moon_at=np.array(moon),
        sun_at=(CENTRE, CENTRE), radius=MOON, slide=None, slide_rms=None, noise=noise.astype(np.float32), matrix=matrix)


def _ring(img, r):
    """Green levels along a circle of ``r`` Moon radii round the Sun."""
    a = np.arange(1440) * 2 * np.pi / 1440
    at = [CENTRE + r * MOON * np.sin(a), CENTRE + r * MOON * np.cos(a)]
    return ndimage.map_coordinates(img.astype(np.float32), at, order=1)


def _structure(ring):
    """What differs from the surroundings within 40 degrees along the circle."""
    return ring - ndimage.uniform_filter1d(ring, 160, mode='wrap')


@pytest.mark.parametrize('preset', list(filters.PRESETS))
def test_streamers_of_the_truth_come_out(preset):
    res = _result(sim.corona)
    got, plain = filters.finished_rgb(res, preset, 100)[..., 1], filters.plain_rgb(res)[..., 1]
    truth = np.log(_truth(sim.corona)[..., 1])
    for r in (1.3, 1.8, 2.5, 3.3):
        want, new = _structure(_ring(truth, r)), _structure(_ring(got, r))
        assert np.corrcoef(want, new)[0, 1] > 0.9, r
        assert new.std() > (1.2 if preset == 'natural' else 2) * _structure(_ring(plain, r)).std(), r


@pytest.mark.parametrize('electrons', [3e10, 1e9])
@pytest.mark.parametrize('preset', list(filters.PRESETS))
def test_a_corona_without_structure_stays_smooth(preset, electrons):
    res = _result(_smooth, electrons)
    got, plain = filters.finished_rgb(res, preset, 100), filters.plain_rgb(res)
    grain = [(_structure(_ring(p[..., 1], r)).std()) for p in (got, plain) for r in (1.3, 1.8, 2.5, 3.3)]
    assert max(grain[:4]) < 1.0                          # of 255 levels
    if electrons < 1e10:
        assert grain[3] < 0.25 * grain[7]                # the plain view is grainy out there
    # and no ring: the tone falls steadily outwards
    tone = np.array([_ring(got[..., 1], r).mean() for r in np.arange(1.06, 3.8, 0.04)])
    assert np.diff(tone).max() < 0.4
    assert np.ptp(got.astype(int), axis=2)[DIST > 1.05].max() <= 6       # nor coloured noise


def test_strength_0_is_the_plain_logarithmic_picture():
    """Frozen copy of the preview every version up to 2.40 wrote."""
    res = _result(sim.corona)
    img = np.maximum(res.image, 0)
    lum = img @ np.array([0.25, 0.5, 0.25], np.float32)
    yy, xx = np.ogrid[:lum.shape[0], :lum.shape[1]]
    dist = np.hypot(yy - res.sun_at[0], xx - res.sun_at[1])
    seen = lum > 0
    far = seen & (dist > 0.9 * min(dist[seen].max(), max(lum.shape) / 2))
    floor = max(float(np.percentile(lum[far], 20)), 1e-6)
    out = np.log(np.maximum(lum, floor * 0.5) / (floor * 0.5)) / np.log(1 / (floor * 0.5))
    ratio = np.clip(img / np.maximum(lum, floor * 0.25)[..., None], 0, 3)
    old = np.clip(255 * np.clip(out, 0, 1)[..., None] * ratio, 0, 255).astype(np.uint8)
    for preset in filters.PRESETS:
        assert np.array_equal(filters.finished_rgb(res, preset, 0), old)
    # and the way there has no jump
    step = filters.finished_rgb(res, 'streamers', 1).astype(int) - old
    assert np.percentile(np.abs(step[DIST > 1.05]), 99) <= 3


def test_strength_grows_steadily_and_leaves_the_measurement_alone():
    res = _result(sim.corona)
    image, noise = res.image.copy(), res.noise.copy()
    contrast = [_structure(_ring(filters.finished_rgb(res, 'streamers', s)[..., 1], 1.8)).std() for s in (0, 30, 60, 100)]
    assert contrast == sorted(contrast) and contrast[-1] > 2 * contrast[0]
    assert np.array_equal(res.image, image) and np.array_equal(res.noise, noise)


def test_the_filters_go_by_the_suns_centre():
    """The Moon off to one side, as near the contacts, must not light one side of the corona."""
    res = _result(_smooth, moon=(0.0, 0.05 * MOON))
    ring = _ring(filters.finished_rgb(res, 'streamers', 100)[..., 1], 1.2)
    assert np.ptp(ndimage.uniform_filter1d(ring, 40, mode='wrap')) < 3


def test_burnt_out_corona_and_missing_corners_cast_no_halo():
    res, whole = _result(sim.corona), _result(sim.corona)
    burnt = (np.hypot(YY, XX - 1.1 * MOON) < 0.2 * MOON) & (DIST > 1)
    res.image[burnt] = 0.3                               # one flat value: a lower bound
    res.noise[burnt] = np.inf
    corner = YY + XX > 1.45 * CENTRE
    res.image[corner] = 0
    res.noise[corner] = np.nan
    got, want = (filters.finished_rgb(r, 'streamers', 100)[..., 1].astype(int) for r in (res, whole))
    want += int(np.median((got - want)[~corner & (DIST > 1.05)]))    # the black level follows the faint end
    far = np.minimum(ndimage.distance_transform_edt(~burnt), ndimage.distance_transform_edt(~corner))
    assert np.abs(got - want)[(far > 4) & (DIST > 1.05)].max() <= 14
    assert np.abs(got - want)[(far > 0.25 * MOON) & (DIST > 1.05)].mean() < 0.5
    # no hard edge where the photos end, and black well beyond
    edge = ndimage.binary_dilation(corner, iterations=2) & ~corner
    beyond = ndimage.distance_transform_edt(corner)
    outside = (beyond > 2) & (beyond < 5)
    assert abs(got[edge].mean() - got[outside].mean()) < 6
    assert got[-1, -1] == 0


def test_a_prominence_casts_no_shadow():
    def with_prominence(x, y):
        out = _smooth(x, y)
        out[..., 0] += 1.2e-5 * np.exp(-0.5 * ((x - 1.08) ** 2 + y ** 2) / 0.025 ** 2)
        return out
    got = filters.finished_rgb(_result(with_prominence), 'detail', 100).astype(int)
    clean = filters.finished_rgb(_result(_smooth), 'detail', 100).astype(int)
    away = (np.hypot(YY, XX - 1.08 * RADIUS) > 0.16 * RADIUS) & (DIST > 1.05)
    assert np.abs(got - clean)[away].max() <= 6
    y, x = CENTRE, CENTRE + int(1.1 * RADIUS)
    assert got[y, x, 0] > got[y, x, 1] + 60              # and is red


def test_camera_matrix_turns_camera_colour_into_screen_colour():
    xyz_to_camera = np.array([[0.8, -0.2, -0.1], [-0.4, 1.2, 0.2], [-0.1, 0.2, 0.6]])       # a common make
    m = ef.colour_matrix(xyz_to_camera)
    camera = xyz_to_camera @ ef._SRGB_TO_XYZ             # what this camera makes of sRGB light
    for light in ([1, 1, 1], [1, 0.2, 0.3], [0.1, 0.4, 0.9]):
        raw = camera @ np.array(light, float)
        assert m @ (raw / camera.sum(axis=1)) == pytest.approx(light)
    assert ef.colour_matrix(np.zeros((4, 3)), m) == pytest.approx(m)       # as a DNG brings it
    for nothing in (None, np.zeros((4, 3)), np.full((4, 3), np.nan)):
        assert ef.colour_matrix(nothing) is None and ef.colour_matrix(nothing, np.zeros((3, 4))) is None


def test_the_matrix_colours_the_finished_picture_only():
    def red_spot(x, y):
        out = _smooth(x, y)
        out *= 1 + (np.hypot(x - 1.5, y) < 0.1)[..., None] * np.array([1.0, 0.0, 0.2])
        return out
    m = np.array([[1.8, -0.7, -0.1], [-0.2, 1.5, -0.3], [0.0, -0.5, 1.5]])
    with_, without = (_result(red_spot, matrix=k) for k in (m, None))
    spot = (CENTRE, CENTRE + int(1.5 * RADIUS))

    def redness(img):
        return int(img[spot][0]) - int(img[spot][1])
    assert redness(filters.finished_rgb(with_, strength=60)) > redness(filters.finished_rgb(without, strength=60)) + 5
    assert np.array_equal(filters.finished_rgb(with_, strength=0), filters.finished_rgb(without, strength=0))


def test_the_corona_is_white_whatever_the_air_did_to_it():
    res = _result(_smooth)
    res.image *= np.array([1.3, 1.0, 0.75], np.float32)
    got = filters.finished_rgb(res, 'natural', 60)[(DIST > 1.1) & (DIST < 3)].astype(float).mean(axis=0)
    assert np.ptp(got) < 3


def test_a_raw_files_matrix_reaches_the_result(tmp_path):
    pytest.importorskip('rawpy')
    sim.write_session(str(tmp_path), 45.0, 'dng', workers=1, runs=1, shape=(450, 490), only=(2, 3))
    frame = ef.load_frame(str(tmp_path / 'IMG_0003.dng'))
    # this camera's channels are X, Y and Z of daylight
    want = np.linalg.inv(ef._SRGB_TO_XYZ / ef._SRGB_TO_XYZ.sum(axis=1)[:, None])
    assert frame.matrix == pytest.approx(want, abs=2e-3)


def test_presets_and_strength_on_the_command_line(tmp_path, monkeypatch, capsys):
    from PIL import Image

    import originstack
    sim.write_session(str(tmp_path / 'in'), 45.0, 'jpeg', workers=1, runs=1, shape=(450, 490), only=(2, 3, 4))

    def run(name, *extra):
        out = tmp_path / f'{name}.fits'
        monkeypatch.setattr(sys, 'argv', ['originstack.py', 'eclipse', str(tmp_path / 'in'), '-o', str(out),
                                          '--field', '2.5', *extra])
        originstack.main()
        return out.read_bytes(), np.asarray(Image.open(out.with_suffix('.jpg'))).astype(int)
    plain, usual, detail = run('a', '--strength', '0'), run('b'), run('c', '--preset', 'detail', '--strength', '100')
    assert plain[0] == usual[0] == detail[0]             # the linear picture knows nothing of the look
    assert np.abs(plain[1] - usual[1]).mean() > 2 and np.abs(usual[1] - detail[1]).mean() > 2
    for wrong in (('--strength', '101'), ('--strength', 'nan'), ('--preset', 'vivid')):
        with pytest.raises(SystemExit):
            run('d', *wrong)
    assert not (tmp_path / 'd.fits').exists()
