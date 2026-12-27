import os
import sys

# Ensure workspace package import works
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Never let a test reach for astropy's IERS tables over the network. Two tests
# touch IERS-dependent astropy (AltAz and sidereal_time in
# test_observing_geometry); on a CI runner whose bundled table has gone stale
# astropy tries to refresh it and the suite hangs on a socket timeout rather
# than failing fast.
try:
    from astropy.utils import iers
    iers.conf.auto_download = False
except ImportError:             # only the parity tests need astropy
    pass


import pytest  # noqa: E402


def _shard(text):
    """``'1/2'`` -> ``(1, 2)``."""
    import argparse
    k, _, n = text.partition('/')
    if not (k.isdigit() and n.isdigit() and 1 <= int(k) <= int(n)):
        raise argparse.ArgumentTypeError(f"--shard wants K/N with 1 <= K <= N, got {text!r}")
    return int(k), int(n)


def pytest_addoption(parser):
    parser.addoption('--shard', type=_shard, metavar='K/N',
                     help='run only part K of N of the test files (CI runs the parts side by side)')


def pytest_collection_modifyitems(config, items):
    """``--shard``: whole files, so that module fixtures and ``setUpClass`` runs are not repeated
    in each part. The part comes from the file's name alone: every file, a new one too, is in
    exactly one part without a list to keep up to date."""
    if not config.getoption('--shard'):
        return
    import zlib
    k, n = config.getoption('--shard')
    keep, drop = [], []
    for item in items:
        name = item.nodeid.split('::')[0]
        (keep if zlib.crc32(name.encode()) % n == k - 1 else drop).append(item)
    config.hook.pytest_deselected(items=drop)
    items[:] = keep


@pytest.fixture(autouse=True, scope='session')
def _no_network():
    """No test reaches a real server. Every pipeline test looked the target name
    up on SIMBAD; where the connection hangs that cost the TCP connect timeout
    (~21 s) per run, two-thirds of the whole suite's time. A request now fails at
    once with the error a dead network gives, which every caller already handles.
    Tests of the HTTP layer patch ``urllib.request.urlopen`` themselves, over this.
    Session-scoped, as is everything below that a run could reach the network or the
    user's own files through: unittest classes and module fixtures stack before any
    function-scoped fixture.

    A request is refused only after its TLS context was made (0.1-0.3 s each on Windows,
    a tenth of the suite's time): one context serves the whole session. The TCP handshake
    net_query tries before a server's first request is skipped too; tests of that check
    restore it from ``__wrapped__``."""
    import functools
    import urllib.error
    import urllib.request

    from src import net_query

    def _refuse(req, *a, **k):
        url = getattr(req, 'full_url', req)
        raise urllib.error.URLError(f'network disabled in tests (would have contacted {url})')
    mp = pytest.MonkeyPatch()
    mp.setattr(urllib.request, 'urlopen', _refuse)
    mp.setattr(net_query, '_ssl_context', functools.lru_cache(maxsize=1)(net_query._ssl_context))

    def _skip(url):
        return None
    _skip.__wrapped__ = net_query._require_reachable
    mp.setattr(net_query, '_require_reachable', _skip)
    yield
    mp.undo()


@pytest.fixture(autouse=True, scope='session')
def _not_the_users_files(tmp_path_factory):
    """The app's settings, the star index, the learned vignettes and the temp-folder sweep for
    fixtures that outlive one test: a module's shared window restored the user's real last
    folder and scanned it. The function-scoped fixtures below give each test its own."""
    import tempfile

    import src.i18n as i18n
    from src import cli
    root = tmp_path_factory.mktemp('user')
    mp = pytest.MonkeyPatch()
    mp.setattr(i18n, '_settings_path', lambda: root / '_app_settings.json')
    mp.setenv('ORIGINSTACK_STAR_INDEX', str(root / 'star_index'))
    mp.setenv('ORIGINSTACK_VIGNETTE_DIR', str(root / 'learned_vignette'))
    mp.setattr(cli, '_SWEPT', set(cli._SWEPT) | {tempfile.gettempdir()})
    yield
    mp.undo()


@pytest.fixture(autouse=True, scope='module')
def _back_online():
    """``--offline`` is a process-wide switch: a command-line run in one test file
    left it on and failed the mocked HTTP tests of the next one, depending on how
    xdist shares the files out. Module-scoped, so that it also undoes a run in a
    module-scoped fixture."""
    yield
    from src import net_query
    net_query.set_offline(False)


@pytest.fixture(autouse=True)
def _no_sweep_of_the_real_temp_folder(monkeypatch):
    """cli.apply_temp_dir removes OriginStack leftovers from the temp folder once
    per process. Tests must never do that to the real one: a test run on a
    machine with an app run going deleted that run's per-session stacks."""
    import tempfile

    from src import cli
    monkeypatch.setattr(cli, '_SWEPT', set(cli._SWEPT) | {tempfile.gettempdir()})


@pytest.fixture(autouse=True)
def _no_star_index_downloads(tmp_path_factory, monkeypatch):
    """The built-in plate solver (and the default WCS refine after Phase 3) fetch
    Gaia index tiles over the network and cache them in the user's profile.
    Tests get an empty private index and no fetches; tests of the index itself
    (tests/test_local_solve.py) build their own tiles under a tmp root."""
    from src import local_solve
    monkeypatch.setenv('ORIGINSTACK_STAR_INDEX', str(tmp_path_factory.mktemp('star_index')))
    def _no_fetch(*a, **k):
        return None
    _no_fetch.__wrapped__ = getattr(local_solve.fetch_tile, '__wrapped__', local_solve.fetch_tile)
    monkeypatch.setattr(local_solve, 'fetch_tile', _no_fetch)


@pytest.fixture(autouse=True)
def _no_colour_calibration_queries(monkeypatch):
    """Colour calibration is on by default and queries Gaia DR3 for the stack's
    field. Pipeline tests get no calibration (and no network); tests of it
    restore the real function from ``__wrapped__``."""
    from src import color_calibrate
    real = getattr(color_calibrate.calibrate_linear_stack, '__wrapped__',
                   color_calibrate.calibrate_linear_stack)

    def _none(*a, **k):
        return None
    _none.__wrapped__ = real
    monkeypatch.setattr(color_calibrate, 'calibrate_linear_stack', _none)


@pytest.fixture(autouse=True)
def _isolated_app_settings(tmp_path, monkeypatch):
    """The desktop app's settings file (language, last folders) is the user's real one.

    Tests that build the app read it: ``App()`` restores the last-used folder and scans it
    (``discover_frames`` over a real session library), which stalled
    ``test_no_check_started_when_disabled`` for good on a machine with a saved folder, and a
    test that saved a setting wrote into it. Every test gets an empty file of its own; the ones
    that need a particular file patch ``_settings_path`` again, over this."""
    import src.i18n as i18n
    monkeypatch.setattr(i18n, '_settings_path', lambda: tmp_path / '_app_settings.json')


@pytest.fixture(autouse=True)
def _private_learned_vignette_store(tmp_path_factory, monkeypatch):
    """The auto advisor turns on --learned-vignette, which keeps a per-camera store in the
    user's data folder. Pipeline tests would add their synthetic sessions to the real one and
    then correct the user's next stack with them: every test gets an empty store of its own."""
    monkeypatch.setenv('ORIGINSTACK_VIGNETTE_DIR', str(tmp_path_factory.mktemp('learned_vignette')))


@pytest.fixture
def ui():
    """The desktop app's event sink, attached and idle, as the window has it before a run."""
    from src.ui_events import get_ui_events
    u = get_ui_events()
    u.attach()
    u._state['run_status'] = 'idle'
    yield u
    u._remote = None
    u.detach()
