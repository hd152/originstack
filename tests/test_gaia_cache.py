"""Local Gaia query cache (src/gaia_cache.py) against a fake TAP server.

The fake executes the ADQL ``gaia_cone_search`` builds (TOP n, CIRCLE, the
min-magnitude cut, ORDER BY G) on a synthetic catalogue, so every cached answer
can be compared with what the "server" would have returned.
"""
import math
import re

import numpy as np
import pytest

import src.gaia_cache as gc
import src.net_query as nq
from src.astro_math import Catalog

COLS = ["source_id", "ra", "dec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"]
NN = ["phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"]


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setenv('ORIGINSTACK_STAR_INDEX', str(tmp_path))
    monkeypatch.delenv('ORIGINSTACK_NO_GAIA_CACHE', raising=False)
    rng = np.random.default_rng(0)
    n = 20000
    cat = dict(source_id=np.arange(n, dtype=float),
               ra=100.0 + rng.uniform(-1.5, 1.5, n), dec=20.0 + rng.uniform(-1.5, 1.5, n),
               phot_g_mean_mag=np.round(rng.uniform(8, 18, n), 6).astype(np.float32).astype(float))
    cat['phot_bp_mean_mag'] = cat['phot_g_mean_mag'] + 0.4
    cat['phot_rp_mean_mag'] = cat['phot_g_mean_mag'] - 0.5
    calls = []

    def tap(url, adql, timeout=60.0):
        calls.append(adql)
        top = int(re.search(r'TOP (\d+)', adql).group(1))
        cols = [c.strip() for c in re.search(r'TOP \d+ (.*) FROM', adql).group(1).split(',')]
        ra0, dec0, r = map(float, re.search(r"CIRCLE\('ICRS',([^,]+),([^,]+),([^)]+)\)", adql).groups())
        d = np.degrees(np.arccos(np.clip(
            np.sin(np.radians(cat['dec'])) * math.sin(math.radians(dec0))
            + np.cos(np.radians(cat['dec'])) * math.cos(math.radians(dec0))
            * np.cos(np.radians(cat['ra'] - ra0)), -1, 1)))
        sel = d <= r
        m = re.search(r'phot_g_mean_mag > ([0-9.eE+-]+)', adql)
        if m:
            sel &= cat['phot_g_mean_mag'].astype(np.float32).astype(float) > float(m.group(1))
        idx = np.flatnonzero(sel)
        idx = idx[np.argsort(cat['phot_g_mean_mag'][idx], kind='stable')][:top]
        return Catalog({c: cat[c][idx] for c in cols})      # the type the real tap_query returns
    monkeypatch.setattr(nq, 'tap_query', tap)
    return calls


def _q(ra, dec, r, n, mm=None, cols=COLS):
    return nq.gaia_cone_search(ra, dec, r, cols, max_rows=n, require_not_null=NN, min_mag=mm)


def _uncached(monkeypatch, *a, **k):
    monkeypatch.setenv('ORIGINSTACK_NO_GAIA_CACHE', '1')
    try:
        return _q(*a, **k)
    finally:
        monkeypatch.delenv('ORIGINSTACK_NO_GAIA_CACHE')


def _same(a, b):
    return a.colnames == b.colnames and all(np.array_equal(a[c], b[c]) for c in a.colnames)


def test_repeat_shifted_and_subcone_queries_are_served_locally_and_exactly(server, monkeypatch):
    first = _q(100.0, 20.0, 0.9, 1200)
    assert len(server) == 1
    assert _same(first, _uncached(monkeypatch, 100.0, 20.0, 0.9, 1200))
    n = len(server)
    for args in ((100.0, 20.0, 0.9, 1200), (100.02, 19.99, 0.9, 1200), (100.1, 20.1, 0.5, 300)):
        got = _q(*args)
        assert _same(got, _uncached(monkeypatch, *args))
    assert len(server) == n + 3              # only the three uncached reference queries


def test_a_cone_the_entry_does_not_cover_goes_to_the_server(server, monkeypatch):
    _q(100.0, 20.0, 0.9, 1200)
    before = len(server)
    got = _q(100.5, 20.0, 0.9, 1200)        # outside the padded cone
    assert len(server) == before + 1
    assert _same(got, _uncached(monkeypatch, 100.5, 20.0, 0.9, 1200))


def test_more_rows_than_a_truncated_entry_holds_go_to_the_server(server, monkeypatch):
    _q(100.0, 20.0, 0.9, 1200)
    before = len(server)
    got = _q(100.0, 20.0, 0.5, 3000)
    assert len(server) > before
    assert _same(got, _uncached(monkeypatch, 100.0, 20.0, 0.5, 3000))


def test_fainter_slice_boundary_matches_the_server(server, monkeypatch):
    first = _q(100.0, 20.0, 0.9, 1200)
    mm = float(np.max(first['phot_g_mean_mag']))
    got = _q(100.0, 20.0, 0.9, 3000, mm)
    assert _same(got, _uncached(monkeypatch, 100.0, 20.0, 0.9, 3000, mm))
    again = len(server)
    assert _same(_q(100.0, 20.0, 0.9, 3000, mm), got) and len(server) == again


def test_column_subset_and_other_orderings_bypass_correctly(server, monkeypatch):
    _q(100.0, 20.0, 0.9, 1200)
    n = len(server)
    sub = _q(100.0, 20.0, 0.5, 200, cols=["ra", "dec", "phot_bp_mean_mag"])
    assert len(server) == n and sub.colnames == ["ra", "dec", "phot_bp_mean_mag"]
    nq.gaia_cone_search(100.0, 20.0, 0.5, COLS, max_rows=10, require_not_null=NN, order_by=None)
    assert len(server) == n + 1             # unordered queries are never cached


def _asked_exactly(ra, dec, r, n, cols=COLS):
    """The server's own answer to exactly this request."""
    return nq.tap_query(nq._GAIA_TAP, nq._gaia_adql(ra, dec, r, cols, n, NN, 'phot_g_mean_mag', None))


def test_exact_retry_is_used_when_the_padded_query_failed(server, monkeypatch):
    tap, failed = nq.tap_query, []

    def first_call_fails(*a, **k):
        if not failed:
            failed.append(a)
            return None
        return tap(*a, **k)
    monkeypatch.setattr(nq, 'tap_query', first_call_fails)
    cols = ["phot_bp_mean_mag", "ra"]           # fewer than the retry fetches, and in another order
    got = _q(100.0, 20.0, 0.5, 300, cols=cols)
    assert len(failed) == 1 and len(server) == 1
    assert got.colnames == cols and _same(got, _asked_exactly(100.0, 20.0, 0.5, 300, cols))


def test_exact_retry_is_used_when_the_padded_query_ran_out_of_rows(server):
    # a small crowded cone: the padding adds more sky than the 25% extra rows cover
    got = _q(100.0, 20.0, 0.1, 60)
    assert len(server) == 2
    assert len(got) == 60 and _same(got, _asked_exactly(100.0, 20.0, 0.1, 60))


def test_disabled_cache_writes_nothing(server, monkeypatch, tmp_path):
    monkeypatch.setenv('ORIGINSTACK_NO_GAIA_CACHE', '1')
    _q(100.0, 20.0, 0.9, 1200)
    assert not (tmp_path / 'gaia_cones').exists()


# ── the mirror, when the archive does not answer ──────────────────────

_TSV = ("#comment\nSource\tRA_ICRS\tDE_ICRS\tGmag\tBPmag\tRPmag\n\tdeg\tdeg\tmag\tmag\tmag\n---\t---\t---\t---\t---\t---\n"
        "11\t100.1\t20.1\t9.5\t9.9\t9.0\n12\t100.2\t20.2\t10.5\t\t\n13\t100.3\t20.3\t11.5\t11.9\t11.0\n")


def test_the_mirror_answers_for_a_silent_archive_and_is_not_cached(monkeypatch, tmp_path):
    monkeypatch.setenv('ORIGINSTACK_STAR_INDEX', str(tmp_path))
    monkeypatch.delenv('ORIGINSTACK_NO_GAIA_CACHE', raising=False)
    monkeypatch.setattr(nq, 'tap_query', lambda *a, **k: None)
    urls = []
    monkeypatch.setattr(nq, '_http_get', lambda url, timeout=0: urls.append(url) or ('#RESOURCE=yCat_1355\n' + _TSV).encode())
    t = _q(100.0, 20.0, 0.5, 50, mm=9.0)
    assert list(t['source_id']) == [11, 13] and t.colnames == COLS       # 12 has no colour
    assert 'Gmag=%3E9.0' in urls[0]
    assert not list(tmp_path.rglob('*.npz'))
    # a column the mirror query does not hold: no answer, not a wrong one
    assert _q(100.0, 20.0, 0.5, 50, cols=COLS + ['teff_gspphot']) is None and len(urls) == 1


def test_no_answer_anywhere_is_none(monkeypatch, tmp_path):
    monkeypatch.setenv('ORIGINSTACK_STAR_INDEX', str(tmp_path))
    monkeypatch.setattr(nq, 'tap_query', lambda *a, **k: None)

    def down(url, timeout=0):
        raise OSError('down')
    monkeypatch.setattr(nq, '_http_get', down)
    assert _q(100.0, 20.0, 0.5, 50) is None
