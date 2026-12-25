"""The sky archive: measuring stacks from any program, and telling real changes from false ones."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pytest

from src import archive_cli, net_query
from src import archive_search as search
from src import fits_file as fits
from src import sky_archive as sa
from src.astro_math import Catalog

RA0, DEC0, SCALE = 150.0, 30.0, 2.0
H, W = 480, 640


def _wcs_cards():
    return {'CTYPE1': 'RA---TAN', 'CTYPE2': 'DEC--TAN', 'CRVAL1': RA0, 'CRVAL2': DEC0,
            'CRPIX1': (W + 1) / 2, 'CRPIX2': (H + 1) / 2, 'CD1_1': -SCALE / 3600, 'CD1_2': 0.0,
            'CD2_1': 0.0, 'CD2_2': SCALE / 3600, 'CUNIT1': 'deg', 'CUNIT2': 'deg'}


def _sky(seed=3, n=110, extra=None):
    """A star field (H, W, 3) in ADU and its catalogue; ``extra``: (x, y, mag) not in the catalogue."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(11), np.arange(10))
    xy = np.column_stack([45 + 55 * gx.ravel(), 40 + 44 * gy.ravel()])[:n] + rng.uniform(-8, 8, (n, 2))
    g = rng.uniform(10.5, 14.0, n)
    colour = rng.uniform(0.5, 1.5, n)
    mags = np.column_stack([g - 0.4 * colour, g, g + 0.6 * colour])
    img = rng.normal(800.0, 4.0, (H, W, 3))
    yy, xx = np.mgrid[:H, :W]
    s = 1.6
    stars = [(x, y, m) for (x, y), m in zip(xy, mags)]
    if extra:
        stars.append((extra[0], extra[1], np.full(3, extra[2])))
    for x, y, m in stars:
        x0, y0 = int(x), int(y)
        sl = np.s_[max(y0 - 12, 0):y0 + 13, max(x0 - 12, 0):x0 + 13]
        p = np.exp(-((xx[sl] - x) ** 2 + (yy[sl] - y) ** 2) / (2 * s * s)) / (2 * math.pi * s * s)
        img[sl] += p[..., None] * 10 ** (-0.4 * (m - 23.5))
    h = fits.Header()
    for k, v in _wcs_cards().items():
        h[k] = v
    from src.wcs import WCS
    ra, dec = WCS(h, naxis=2).all_pix2world(xy[:, 0], xy[:, 1], 0)
    cat = Catalog({'source_id': np.arange(1, n + 1) * 1e6, 'ra': ra, 'dec': dec, 'phot_g_mean_mag': g,
                   'phot_bp_mean_mag': mags[:, 2], 'phot_rp_mean_mag': mags[:, 0]})
    return img.astype(np.float32), cat


@pytest.fixture
def sky(monkeypatch):
    """The synthetic field, with the plate solver and the star catalogue answered from it."""
    img, cat = _sky(extra=(300.0, 262.0, 12.0))
    monkeypatch.setattr(sa, 'field_stars', lambda ra, dec, radius, rows: cat)
    monkeypatch.setattr(sa, '_solve', lambda lum, header, position: _wcs_cards())
    return img, cat


def _write(path, img, kind):
    when = '2026-03-01T04:00:00'
    if kind == 'siril':                                    # 0..1 float cube, STACKCNT
        hdu = fits.PrimaryHDU(np.moveaxis(img / 65535.0, -1, 0).astype(np.float32))
        hdu.header['DATE-OBS'], hdu.header['STACKCNT'], hdu.header['PROGRAM'] = when, 40, 'Siril 1.4.5'
        hdu.writeto(path)
    elif kind == 'adu':
        hdu = fits.PrimaryHDU(np.moveaxis(img, -1, 0))
        hdu.header['DATE-OBS'], hdu.header['NFRAMES'] = when, 40
        hdu.writeto(path)
    elif kind == 'xisf':                                   # PixInsight
        from src.xisf_writer import write_xisf
        write_xisf(img / 65535.0, path, {'DATE-OBS': when})
    else:
        tifffile = pytest.importorskip('tifffile')
        tifffile.imwrite(path, np.clip(np.round(img), 0, 65535).astype(np.uint16), photometric='rgb')


def test_same_sky_from_four_programs_measures_the_same(sky, tmp_path):
    img, cat = sky
    got = {}
    for kind, name in (('siril', 'r_result_stacked.fit'), ('adu', 'mine.fits'), ('xisf', 'masterLight.xisf'),
                       ('tiff', 'stack_2026-03-01_04-00-00.tif')):
        p = str(tmp_path / name)
        _write(p, img, kind)
        assert sa.looks_like_stack(p)
        found = sa.measure_stack(p)
        got[kind] = {r[0]: r[8:11] for r in found['stars']}
        assert len(got[kind]) > 80
        assert abs(found['image']['scale'] - SCALE) < 0.01
    for kind in ('siril', 'xisf', 'tiff'):
        both = sorted(set(got[kind]) & set(got['adu']))
        assert len(both) > 80
        diff = np.array([np.subtract(got[kind][i], got['adu'][i]) for i in both])
        assert np.abs(diff).max() < 0.02
    truth = dict(zip((int(v) for v in cat['source_id']), cat['phot_g_mean_mag']))
    err = np.array([m[1] - truth[i] for i, m in got['adu'].items()])
    assert np.median(np.abs(err)) < 0.02


def test_a_source_gaia_does_not_list_is_kept(sky, tmp_path):
    p = str(tmp_path / 'a_stacked.fits')
    _write(p, sky[0], 'adu')
    found = sa.measure_stack(p)
    mine = [e for e in found['extras'] if abs((e[2] + 0.5) * W - 300) < 1.5 and abs((e[3] + 0.5) * H - 262) < 1.5]
    assert len(mine) == 1 and mine[0][6] == sa.STARLIKE and abs(mine[0][4] - 12.0) < 0.2


def test_reasons_and_what_is_remembered(sky, tmp_path, monkeypatch):
    p = str(tmp_path / 'plain_stacked.tif')
    _write(p, sky[0], 'tiff')
    db = sa.open_archive(str(tmp_path / 'a.sqlite'))
    n = sa.add_all(db, [p], jobs=1)                        # no date anywhere: it can never be used
    assert n == {'known': 0, 'added': 0, 'left_out': 1}
    assert 'when it was taken' in sa.is_known(db, p)['problem']
    q = str(tmp_path / 'b_stacked.fits')
    _write(q, sky[0], 'adu')
    monkeypatch.setattr(sa, 'field_stars', lambda *a: None)
    assert sa.add_all(db, [q], jobs=1)['left_out'] == 1
    assert sa.is_known(db, q) is None                      # a server that is down is no verdict
    monkeypatch.setattr(sa, 'field_stars', lambda *a: sky[1])
    assert sa.add_all(db, [q], jobs=1)['added'] == 1
    assert sa.add_all(db, [q], jobs=1) == {'known': 1, 'added': 0, 'left_out': 0}
    os.utime(q, (1, 1))
    assert sa.is_known(db, q) is None                      # changed since
    db.close()


def test_raw_subs_side_files_and_calibration_are_no_stacks(tmp_path):
    def save(name, data, **cards):
        hdu = fits.PrimaryHDU(data)
        for k, v in cards.items():
            hdu.header[k] = v
        hdu.writeto(str(tmp_path / name))
        return str(tmp_path / name)
    raw, cube = np.zeros((8, 8), np.uint16), np.zeros((3, 8, 8), np.float32)
    assert not sa.looks_like_stack(save('sub_001.fits', raw, BAYERPAT='RGGB'))
    assert sa.looks_like_stack(save('mono_result.fits', raw, STACKCNT=20))
    assert sa.looks_like_stack(save('colour.fits', cube))
    assert not sa.looks_like_stack(save('x_starless.fits', cube))
    assert not sa.looks_like_stack(save('master_flat.fits', cube))
    assert not sa.looks_like_stack(save('ours.fits', cube, CREATOR='OriginStack 2.34'))
    assert sa.looks_like_stack(str(tmp_path / 'FinalStackedMaster.tiff'))
    assert not sa.looks_like_stack(str(tmp_path / 'picture.tif'))
    assert not sa.looks_like_stack(str(tmp_path / 'picture.jpg'))


# ---------------------------------------------------------------- the search, on made-up nights

N = 160


def _nights(db, n_nights=9, seed=5, width=None, change=None, start=2461000.7):
    """Nights of one field straight into the database. ``change(star, night) -> mag``."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(-0.42, 0.42, (2, N))
    g, colour = rng.uniform(11.5, 14.5, N), rng.uniform(0.4, 1.8, N)
    width = np.full(n_nights, 5.0) if width is None else width
    for k in range(n_nights):
        slope = rng.normal(0, 0.1, 4)
        night = slope[0] + slope[1] * x + slope[2] * y + slope[3] * (colour - 1)
        cur = db.execute(
            'INSERT INTO images(path, size, mtime, object, setup, start_jd, end_jd, ra, dec, scale, fwhm, width, height,'
            ' depth, n_stars, wcs) VALUES(?,0,0,?,?,?,?,?,?,?,?,?,?,?,?,?)',
            (f'/n{k}', 'Test', 't', start + 3 * k, start + 3 * k + 0.05, RA0, DEC0, SCALE, float(width[k]), W, H, 15.5, N,
             json.dumps(_wcs_cards())))
        rows = []
        for i in range(N):
            d = change(i, k) if change else 0.0
            m = g[i] + night[i] + d + rng.normal(0, 0.02, 3)
            rows.append((cur.lastrowid, i + 1, RA0 + x[i] * W * SCALE / 3600, DEC0 + y[i] * H * SCALE / 3600, g[i],
                         g[i] + 0.6 * colour[i], g[i] - 0.4 * colour[i], x[i], y[i], *(float(v) for v in m), 100.0, 0))
        db.executemany(f"INSERT INTO stars VALUES({','.join('?' * 14)})", rows)
    db.commit()


@pytest.fixture
def db(tmp_path):
    d = sa.open_archive(str(tmp_path / 't.sqlite'))
    yield d
    d.close()


def _found(db):
    groups = search.fields(db)
    assert len(groups) == 1
    fd = search.level(db, groups[0])
    return fd, search.changes(fd)


def test_constant_stars_raise_no_alarm_and_repeat(db):
    _nights(db)
    fd, found = _found(db)
    assert found == []
    assert np.nanstd(np.nanmean(fd.resid, axis=0)) < 0.02    # the made-up nights' slopes are gone


def test_a_variable_is_found_and_only_it(db):
    _nights(db, change=lambda i, k: 0.3 * math.sin(2.1 * k) if i == 40 else 0.0)
    _fd, found = _found(db)
    assert [c.kind for c in found] == ['changes']
    assert found[0].deviating >= 2 and 0.4 < found[0].amplitude < 0.75


def test_one_odd_night_is_said_to_be_one(db):
    _nights(db, change=lambda i, k: -0.5 if (i, k) == (40, 3) else 0.0)
    assert [c.kind for c in _found(db)[1]] == ['one night']


def test_a_blend_that_follows_the_star_width_is_no_variable(db):
    width = np.array([4.0, 8.0, 5.0, 7.0, 4.5, 9.0, 6.0, 5.5, 8.5])
    _nights(db, width=width, change=lambda i, k: 0.12 * (6.0 - width[k]) if i == 40 else 0.0)
    assert [c.kind for c in _found(db)[1]] == ['follows star width']


@pytest.mark.parametrize('sign, kind', [(1, 'follows star width'), (-1, 'changes')])
def test_four_nights_that_follow_the_width_perfectly_are_enough(db, sign, kind):
    # a blend gets brighter when the stars are wide; fainter then is no blend
    width = np.array([4.0, 9.0, 5.5, 7.5])
    _nights(db, n_nights=4, width=width, change=lambda i, k: sign * 0.12 * (6.0 - width[k]) if i == 40 else 0.0)
    assert [c.kind for c in _found(db)[1]] == [kind]


def test_a_change_in_one_colour_is_left_out(db):
    _nights(db)
    db.execute('UPDATE stars SET mag_r = mag_r + 0.6 WHERE gaia_id = 41 AND image_id IN (2, 4, 6)')
    assert _found(db)[1] == []


def test_two_stacks_of_the_same_exposures_count_once(db):
    _nights(db, n_nights=5)
    _nights_again = db.execute('SELECT * FROM images WHERE id = 2').fetchone()
    db.execute("INSERT INTO images(path, size, mtime, setup, start_jd, end_jd, ra, dec, scale, fwhm, width, height, depth, n_stars, wcs)"
               " SELECT '/siril', 0, 0, 'other name', start_jd + 0.01, end_jd, ra, dec, scale * 1.01, fwhm, width, height, depth, 10, wcs"
               " FROM images WHERE id = 2")
    group = search.fields(db)
    assert len(group) == 1 and len(group[0]) == 6            # another program's name for the telescope does not matter
    kept = search.epochs(group[0])
    assert len(kept) == 5 and _nights_again['id'] in [i['id'] for i in kept]


def test_a_new_source_needs_deep_nights_without_it(db):
    _nights(db, n_nights=5)
    spot = (RA0 + 0.01, DEC0 + 0.01, 0.0, 0.0)
    db.execute('INSERT INTO extras VALUES(3,?,?,?,?,13.0,40.0,?)', (*spot, sa.STARLIKE))
    found = search.new_sources(db)
    assert [(s.image['id'], len(s.absent), s.present) for s in found] == [(3, 4, 0)]
    db.execute('UPDATE images SET depth = 13.2 WHERE id != 3')     # too shallow to say it was missing
    assert search.new_sources(db) == []
    db.execute('UPDATE images SET depth = 15.5')
    for i in (1, 2, 4):                                            # there all along, if only as a smudge
        db.execute('INSERT INTO extras VALUES(?,?,?,?,?,13.0,4.0,?)', (i, *spot, sa.NEAR_STAR))
    assert search.new_sources(db) == []


def _stacks_of_the_spot(tmp_path, monkeypatch, own, others):
    """An archive of real files: ``own`` on 1 March, ``others`` on the nights after."""
    db = sa.open_archive(str(tmp_path / 'a.sqlite'))
    for n, img in enumerate([own, *others]):
        p = str(tmp_path / f'n{n}_stacked.fits')
        hdu = fits.PrimaryHDU(np.moveaxis(img, -1, 0))
        hdu.header['DATE-OBS'], hdu.header['NFRAMES'] = f'2026-03-{n + 1:02d}T04:00:00', 40
        hdu.writeto(p)
        sa.store(db, p, sa.measure_stack(p))
    return db


@pytest.fixture
def cat_and_solver(monkeypatch):
    _img, cat = _sky()
    monkeypatch.setattr(sa, 'field_stars', lambda ra, dec, radius, rows: cat)
    monkeypatch.setattr(sa, '_solve', lambda lum, header, position: _wcs_cards())


def test_the_pictures_confirm_a_new_source_and_unmask_a_missed_star(cat_and_solver, tmp_path, monkeypatch):
    spot = (300.0, 262.0, 12.0)
    db = _stacks_of_the_spot(tmp_path, monkeypatch, _sky(extra=spot)[0], [_sky()[0], _sky()[0], _sky(extra=spot)[0]])
    db.execute('DELETE FROM extras WHERE image_id = 4')            # there on the last night, but the detector missed it
    found = search.new_sources(db)
    assert [(s.image['id'], len(s.absent)) for s in found] == [(1, 3)]
    assert search.check_pictures(db, found) == ([], 0)
    db.execute('DELETE FROM images WHERE id = 4')
    left, unchecked = search.check_pictures(db, search.new_sources(db))
    assert [(s.image['id'], len(s.absent)) for s in left] == [(1, 2)] and unchecked == 0
    os.remove(tmp_path / 'n0_stacked.fits')                        # the drive is gone: said, not passed
    assert search.check_pictures(db, search.new_sources(db)) == ([], 1)


def test_a_flash_on_a_satellite_trail_is_no_new_source(cat_and_solver, tmp_path, monkeypatch):
    own = _sky(extra=(300.0, 262.0, 12.0))[0]
    x = np.arange(W)
    line = 262.0 + 0.1 * (x - 300.0)
    own += (60.0 * np.exp(-(np.arange(H)[:, None] - line) ** 2 / (2 * 1.6 ** 2)))[..., None].astype(np.float32)
    db = _stacks_of_the_spot(tmp_path, monkeypatch, own, [_sky()[0], _sky()[0]])
    found = search.new_sources(db)
    mine = [s for s in found if search._sep_deg(s.ra, s.dec, *_radec(300.0, 262.0)) * 3600 < 5]
    if not mine:                                                   # the detector already refused its shape
        mine = [search.NewSource(*_radec(300.0, 262.0), 12.0, 50.0, db.execute('SELECT * FROM images WHERE id = 1').fetchone(),
                                 db.execute('SELECT * FROM images WHERE id > 1').fetchall(), 0)]
    assert search.check_pictures(db, mine) == ([], 0)


def test_a_faint_trail_counts_as_a_pair():
    rng = np.random.default_rng(1)
    quiet = [rng.normal(0, 1, 17) for _ in range(4)]
    own = rng.normal(0, 1, 17)
    own[0] = 30.0
    assert not search.on_a_trail(own, quiet)
    own[2] = 12.0                                                  # one bright neighbour is no trail
    assert not search.on_a_trail(own, quiet)
    own[2], own[1], own[5] = 0.0, 5.0, 7.0
    assert search.on_a_trail(own, quiet)


def test_two_stacks_of_one_evening_are_one_night(db):
    _nights(db, n_nights=3)
    db.execute('INSERT INTO extras VALUES(3,?,?,0,0,13.0,40.0,?)', (RA0 + 0.01, DEC0 + 0.01, sa.STARLIKE))
    assert len(search.new_sources(db)) == 1
    a = db.execute('SELECT start_jd, end_jd FROM images WHERE id = 1').fetchone()
    db.execute('UPDATE images SET start_jd = ?, end_jd = ? WHERE id = 2', (a[1] + 0.02, a[1] + 0.05))
    assert search.new_sources(db) == []


def _radec(x, y):
    from src.wcs import WCS
    h = fits.Header()
    for k, v in _wcs_cards().items():
        h[k] = v
    return tuple(float(v) for v in WCS(h, naxis=2).all_pix2world(x, y, 0))


def test_asteroid_only_where_predicted_and_not_there_on_other_nights():
    det = np.array([[RA0, DEC0, 15.2, 3.0]])
    ob = {'number': 1658, 'name': 'Innes', 'ra': RA0, 'dec': DEC0 + 4 / 3600, 'v_mag': 15.3}
    none = np.zeros((0, 2))
    assert [a.name for a in search.match_asteroids([ob], None, det, none)] == ['1658 Innes']
    assert search.match_asteroids([ob], None, det, det[:, :2]) == []
    assert search.match_asteroids([dict(ob, v_mag=17.5)], None, det, none) == []
    assert search.match_asteroids([dict(ob, dec=DEC0 + 30 / 3600)], None, det, none) == []


# ---------------------------------------------------------------- outside

def test_mirror_answer_is_read(monkeypatch):
    text = ('#INFO x\n#\n#RESOURCE=yCat_1355\nSource\tRA_ICRS\tDE_ICRS\tGmag\tBPmag\tRPmag\n \tdeg\tdeg\tmag\tmag\tmag\n---\t---\t---\t---\t---\t---\n'
            '1552792791046420736\t202.25\t+47.8\t 6.97\t 7.16\t 6.63\n1552792791046420737\t202.26\t+47.9\t 9.0\t     \t 8.1\n')
    asked = []
    monkeypatch.setattr(net_query, '_http_get', lambda url, timeout: asked.append(url) or text.encode())
    t = net_query.gaia_mirror_cone(202.25, 47.8, 0.5, 100)
    assert len(t) == 1 and t['phot_g_mean_mag'][0] == 6.97   # the star without a BP magnitude is no use here
    assert asked[0].startswith('https://vizier.cfa.harvard.edu/')
    vsx = net_query.parse_asu_tsv('Name\tmax\n \tmag\n---\t---\nYZ Tau  \t13.3\n')
    assert vsx['Name'][0] == 'YZ Tau' and vsx['max'][0] == 13.3
    assert len(net_query.parse_asu_tsv('#nothing found\n')) == 0


@pytest.mark.parametrize('says', ['#RESOURCE=\n#Name:\n', "#INFO\tError=The database is not currently reachable.\n#INFO\tError= \na\nb\nc\n"])
def test_a_mirror_without_its_database_is_no_empty_catalogue(monkeypatch, says):
    monkeypatch.setattr(net_query, '_MIRROR_WAITS', (0.0, 0.0))
    answers = [says, says]
    monkeypatch.setattr(net_query, '_http_get', lambda url, timeout: answers.pop(0).encode())
    assert net_query.vizier_mirror_cone(10.0, 5.0, 0.1, 'B/vsx/vsx', ['Name']) is None
    empty = '#RESOURCE=yCat_102027\n#Name: B/vsx\n'
    answers = [says, empty]
    assert len(net_query.vizier_mirror_cone(10.0, 5.0, 0.1, 'B/vsx/vsx', ['Name'])) == 0       # asked again
    assert answers == []
    # and no star is called unknown because nobody could be asked
    c = search.Change(10.0, 5.0, 12.0, 0.3, 5, 2, 6.0, 'x', 'changes')
    answers = [says, says]
    assert not search.label_changes([c]) and c.label == ''


def test_command_line(db, tmp_path, capsys):
    _nights(db, change=lambda i, k: 0.3 * math.sin(2.1 * k) if i == 40 else 0.0)
    path = str(tmp_path / 't.sqlite')
    out = str(tmp_path / 'c.csv')
    was = net_query.is_offline()
    try:
        assert archive_cli.run_archive_cli(['changes', '--archive', path, '--offline', '--csv', out]) == 0
        assert '1 changed on two or more nights' in capsys.readouterr().out
        ra, dec = open(out, encoding='utf-8').read().splitlines()[1].split(',')[1:3]
        assert archive_cli.run_archive_cli(['star', f'{ra},{dec}', '--archive', path, '--offline']) == 0
        assert capsys.readouterr().out.count('+/-') == 9
        assert archive_cli.run_archive_cli(['list', '--archive', path, '--offline']) == 0
        assert '9 stack(s)' in capsys.readouterr().out
        assert archive_cli.run_archive_cli(['star', 'M31', '--archive', path, '--offline']) == 1
    finally:
        net_query.set_offline(was)
