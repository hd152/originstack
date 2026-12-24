"""The eclipse mode (``src/eclipse.py``) against simulated brackets with a known corona."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import simulate_eclipse as sim  # noqa: E402

from src import eclipse as ec  # noqa: E402
from src import eclipse_frames as ef  # noqa: E402
from src import fits_file as fits  # noqa: E402

RADIUS = 45.0


def _session(tmp_path_factory, fmt, **kw):
    if fmt == 'dng':
        pytest.importorskip('rawpy')
    if fmt == 'tiff':
        pytest.importorskip('tifffile')
    pytest.importorskip('PIL')
    d = str(tmp_path_factory.mktemp('eclipse_' + fmt))
    return d, sim.write_session(d, RADIUS, fmt, workers=1, runs=2, shape=(450, 490), **kw)


@pytest.fixture(scope='module')
def dng_files(tmp_path_factory):
    return _session(tmp_path_factory, 'dng', contact=True)


@pytest.fixture(scope='module')
def dng(dng_files):
    return (*dng_files, ec.process([dng_files[0]]))


@pytest.fixture(scope='module')
def tiff_files(tmp_path_factory):
    return _session(tmp_path_factory, 'tiff', srgb_tiff=True, mount='tracker')


@pytest.fixture(scope='module')
def tiff(tiff_files):
    return (*tiff_files, ec.process([tiff_files[0]]))


def _shots(truth):
    return {s['name']: s for s in truth['shots']}


def _sun_errors(res, truth):
    shots = _shots(truth)
    return np.array([p.from_frame(np.array(shots[f.name.split('.')[0]]['sun']) - f.origin)
                     for f, p in zip(res.frames, res.poses)])


def _around_the_sun(res):
    grid = np.mgrid[:res.image.shape[0], :res.image.shape[1]].astype(np.float32)
    return grid - np.array(res.sun_at, np.float32)[:, None, None]


def _over_truth(res, truth):
    """Merged brightness over the true corona's, and the distance in Moon radii."""
    centre = _sun_errors(res, truth).mean(0)
    near = int(np.argmin([abs(p.angle) for p in res.poses]))
    turn = _shots(truth)[res.frames[near].name.split('.')[0]]['angle'] - res.poses[near].angle
    yy, xx = _around_the_sun(res)
    dy, dx = (yy - centre[0]) / RADIUS, (xx - centre[1]) / RADIUS
    c, s = np.cos(turn), np.sin(turn)
    ratio = res.image / (sim.corona(c * dx + s * dy, -s * dx + c * dy) + 1.5e-9)
    r = np.hypot(yy, xx) / res.radius
    return ratio / np.median(ratio[(r > 1.3) & (r < 1.8)][:, 1]), r


@pytest.mark.parametrize('which', ['dng', 'tiff'])
def test_corona_is_aligned_on_the_sun(which, request):
    _d, truth, res = request.getfixturevalue(which)
    err = _sun_errors(res, truth)
    assert len(res.frames) == 14
    assert np.abs(err - err.mean(0)).max() < 0.08
    # The Moon moved by more than that: frames lined up on it would smear the corona.
    assert np.ptp(res.moons, axis=0).max() > 10 * 0.08
    assert np.hypot(*res.slide) == pytest.approx(sim.MOON_SPEED * RADIUS, rel=0.1)


@pytest.mark.parametrize('which', ['dng', 'tiff'])
def test_merge_is_photometric_in_every_channel(which, request):
    """From beside the limb to the sky the brightness falls about 1000 times; no exposure's
    share of it may sit higher or lower than the others'."""
    _d, truth, res = request.getfixturevalue(which)
    ratio, r = _over_truth(res, truth)
    for lo, hi in ((1.08, 1.3), (1.3, 1.8), (1.8, 2.5), (2.5, 3.2), (3.2, 3.9)):
        mid = np.median(ratio[(r > lo) & (r < hi)], axis=0)
        assert mid == pytest.approx([1, 1, 1], abs=0.015), (lo, hi)


def test_earthshine_is_aligned_on_the_moon(dng):
    _d, _truth, res = dng
    yy, xx = _around_the_sun(res) / res.radius
    disk = np.hypot(yy, xx) < 0.9
    want = sim._moonlight(xx, yy)[disk]
    assert np.corrcoef(want, res.image[disk][:, 1])[0, 1] > 0.9


def test_sunlight_at_the_contact_is_left_out(dng):
    _d, truth, res = dng
    contact = [s['name'] for s in truth['shots'] if s['contact']]
    assert [n.split('.')[0] for n, _why in res.left_out] == contact


def test_display_curve_of_a_tiff_is_noticed(tiff):
    assert any('display curve' in n for n in tiff[2].notes)


def test_shot_data_from_each_format(dng_files, tiff_files, tmp_path_factory):
    jpeg_files = _session(tmp_path_factory, 'jpeg', mount='tracker', only=(2, 5))
    for (folder, t), ext in ((dng_files, 'dng'), (tiff_files, 'tif'), (jpeg_files, 'jpg')):
        a, b = (ef.load_frame(os.path.join(folder, f'IMG_{n:04d}.{ext}')) for n in (3, 6))
        assert a.exposure == pytest.approx(1 / 60) and b.exposure == pytest.approx(1.0)
        assert (a.iso, a.aperture) == (100, 8.0)
        gap = t['shots'][5]['time'] + 0.5 - t['shots'][2]['time'] - 1 / 120
        assert b.when - a.when == pytest.approx(gap, abs=0.02)      # fractions of a second kept


def test_faint_light_keeps_its_mean():
    """The outer corona of a short exposure lies below the noise of one pixel."""
    rng = np.random.default_rng(3)
    level = {'R': 5.0, 'G': 9.0, 'B': 3.0}
    mosaic = np.empty((600, 600))
    for (r, c), ch in zip(((0, 0), (0, 1), (1, 0), (1, 1)), 'RGGB'):
        mosaic[r::2, c::2] = level[ch]
    data = np.round(512 + mosaic + rng.normal(0, 20, mosaic.shape)).astype(np.uint16)
    f = ef.EclipseFrame('x', 1, 100, 8, 0, 'raw', data, (0, 0), 16383.0, np.full((2, 2), 512.0),
                        (300, 300), 50, 0, 0, pattern='RGGB')
    rgb, _clipped = ef.linear_rgb(f)
    got = rgb.mean(axis=(0, 1)) * (16383 - 512)
    assert got == pytest.approx([5, 9, 3], abs=0.35)


def test_partial_phase_is_refused():
    yy, xx = np.mgrid[:600, :800]
    sun = np.hypot(yy - 300, xx - 400) < 100
    moon = np.hypot(yy - 300, xx - 440) < 104
    img = ndimage_blur((sun & ~moon) * 30000.0) + 50
    with pytest.raises(ef.UnusableFrame):
        ef.find_moon(np.repeat(img[..., None], 3, 2).astype(np.uint16), np.zeros((2, 2)), 65535.0)


def ndimage_blur(a):
    from scipy import ndimage
    return ndimage.gaussian_filter(a, 1.0)


def test_damaged_and_unlabelled_files_are_named_not_fatal(dng_files, tmp_path):
    from PIL import Image
    src = os.path.join(dng_files[0], 'IMG_0003.dng')
    with open(src, 'rb') as fh:
        cut = fh.read()[:50000]
    (tmp_path / 'cut.dng').write_bytes(cut)
    with pytest.raises(ef.UnusableFrame, match='cannot be read'):
        ef.load_frame(str(tmp_path / 'cut.dng'))
    Image.new('RGB', (300, 300)).save(tmp_path / 'plain.jpg')
    with pytest.raises(ef.UnusableFrame, match='exposure time'):
        ef.load_frame(str(tmp_path / 'plain.jpg'))


def test_folder_prefers_raw_over_its_copies(tmp_path):
    for n in ('a.CR3', 'a.JPG', 'b.CR3', 'notes.txt'):
        (tmp_path / n).write_bytes(b'')
    got = [os.path.basename(p) for p in ef.expand_inputs([str(tmp_path), str(tmp_path / 'a.CR3')])]
    assert got == ['a.CR3', 'b.CR3']


def _load(files, numbers):
    return [ef.load_frame(os.path.join(files[0], f'IMG_{n:04d}.dng')) for n in numbers]


def test_brackets_are_grouped(dng_files):
    assert ef.group_brackets(_load(dng_files, range(1, 15))) == [list(range(7)), list(range(7, 14))]


def test_frames_of_another_scene_are_left_out(dng_files):
    """A burst of sunlight where the other photos show faint corona, and a photo three times
    darker than its exposure says (a filter still on)."""
    frames = _load(dng_files, range(1, 8))
    sunlit, filtered = frames[2], frames[4]
    y, x = (int(v) for v in sunlit.moon)
    sunlit.data[y - 8:y + 8, x + int(1.6 * sunlit.radius):][:, :16] = 15871
    filtered.exposure *= 3
    used, _poses, _radius, out = ec.align(frames)
    why = dict(out)
    assert 'sunlight' in why.pop(sunlit.name) and 'exposure says' in why.pop(filtered.name)
    assert not why and len(used) == 5


# From a real session (8 April 2024): 53 photos, three exposures, a frame barely larger than
# the corona, burnt out beside the limb in every photo.

def test_exposures_repeated_through_totality(dng_files):
    """Several photos share the exposure the alignment starts from, which need not be the first."""
    frames = _load(dng_files, (4, 5, 11, 12))
    for first in range(len(frames)):
        used, _poses, _radius, out = ec.align(frames[first:] + frames[:first])
        assert len(used) == 4 and not out


def test_corona_burnt_out_in_every_photo(dng_files):
    _d, truth = dng_files
    frames = _load(dng_files, (5, 6, 12, 13))
    used, poses, radius, _out = ec.align(frames)
    res = ec.merge(used, poses, radius, 4.0)
    assert any('clipped in every photo' in n for n in res.notes)
    lum, r = res.image[..., 1], np.hypot(*_around_the_sun(res)) / res.radius
    inner, outer = (np.median(lum[(r > a) & (r < b)]) for a, b in ((1.08, 1.15), (1.6, 1.7)))
    assert inner > outer                                    # a lower bound, never a dark ring
    ring = res.image[(r > 1.08) & (r < 1.15)]
    grey = np.median(ring / ring[:, 1:2], axis=0) / np.median(
        res.image[(r > 1.9) & (r < 2.2)] / lum[(r > 1.9) & (r < 2.2)][:, None], axis=0)
    assert grey == pytest.approx([1, 1, 1], abs=0.1)        # of the corona's own colour


def test_picture_ends_where_the_photos_do(dng_files):
    frames = _load(dng_files, (3, 4, 5))
    used, poses, radius, _out = ec.align(frames)
    res = ec.merge(used, poses, radius, 8.0)
    assert max(res.image.shape[:2]) < 2 * 8 * radius
    for edge in (res.image[0], res.image[-1], res.image[:, 0], res.image[:, -1]):
        assert (edge != 0).any()


def test_shaken_photo_is_left_out(dng_files):
    frames = _load(dng_files, range(1, 8))
    frames[3].limb_rms = 0.03 * frames[3].radius
    used, _poses, _radius, out = ec.align(frames)
    assert [n for n, w in out if 'smeared' in w] == [frames[3].name] and len(used) == 6


def test_photo_off_the_moons_path_is_left_out(dng_files):
    frames = [f for f in _load(dng_files, range(1, 15)) if 0.001 < f.exposure]
    odd = frames[-2]
    odd.moon = (odd.moon[0] + 0.05 * odd.radius, odd.moon[1])
    _used, _poses, _radius, out = ec.align(frames)
    assert [n for n, w in out if "Moon's path" in w] == [odd.name]


def test_many_photos_left_out_for_one_reason_make_one_line():
    partial = [(f'{n}.nef', f"not totality: only {n}% of the Moon's edge is lit") for n in range(30)]
    assert ec.left_out_summary(partial + [('x.nef', 'no eclipsed Sun found')]) == [
        ('30 photos', 'not totality'), ('x.nef', 'no eclipsed Sun found')]


def test_photos_without_a_capture_time(dng_files):
    frames = _load(dng_files, (3, 4, 5))
    for f in frames:
        f.when = None
    used, poses, radius, _out = ec.align(frames)
    res = ec.merge(used, poses, radius, 2.0)
    assert len(used) == 3 and np.isfinite(res.image).all()
    assert any('no capture time' in n for n in res.notes)


def test_command_line(tiff, tmp_path, monkeypatch, capsys):
    import originstack
    out = tmp_path / 'c.fits'
    monkeypatch.setattr(sys, 'argv', ['originstack.py', 'eclipse', tiff[0], '-o', str(out), '--field', '2.5'])
    originstack.main()
    assert '14 photos in 2 brackets' in capsys.readouterr().out
    with fits.open(str(out)) as hdul:
        hdr, data = hdul[0].header, np.asarray(hdul[0].data)
        assert data.shape[0] == 3 and np.isfinite(data).all()
        assert hdr['NFRAMES'] == 14 and 'RAWSTACK' not in hdr
    assert out.with_suffix('.jpg').stat().st_size > 1000
    empty = tmp_path / 'empty'
    empty.mkdir()
    monkeypatch.setattr(sys, 'argv', ['originstack.py', 'eclipse', str(empty)])
    with pytest.raises(SystemExit):
        originstack.main()
