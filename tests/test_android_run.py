"""The Android app's Python side (src/android_run.py), run on the desktop."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from src import android_run as ar
from tests.test_browser_run import _write_lights

ROOT = Path(__file__).resolve().parent.parent


class TestWorkers:
    def test_half_the_cores_up_to_the_cap(self):
        assert ar.worker_count(3096, 2080, available_mb=16000, cores=8) == 4
        assert ar.worker_count(3096, 2080, available_mb=16000, cores=4) == 2
        assert ar.worker_count(3096, 2080, available_mb=64000, cores=32) == ar.MAX_WORKERS

    def test_little_memory_means_fewer_but_never_none(self):
        assert ar.worker_count(3096, 2080, available_mb=1500, cores=8) == 2
        assert ar.worker_count(3096, 2080, available_mb=100, cores=8) == 1


class TestCommandLine:
    def test_choices_become_flags(self):
        argv = ar.build_argv({'target_type': 'galaxy', 'quick': True, 'offline': True},
                             '/in', '/out/a.fits', 3)
        assert argv[argv.index('-j') + 1] == '3'
        assert argv[argv.index('--target-type') + 1] == 'galaxy'
        assert '--offline' in argv and argv[argv.index('--preset') + 1] == 'quick'

    def test_defaults_and_unknown_values(self):
        argv = ar.build_argv({'target_type': 'auto'}, '/in', '/out/a.fits', 1)
        assert '--target-type' not in argv and '--offline' not in argv and '--preset' not in argv

    def test_the_parser_takes_them(self):
        from src.cli import parse_args
        args = parse_args(ar.build_argv({'quick': True, 'target_type': 'galaxy'}, 'in', 'o.fits', 2))
        assert args.parallel == 2 and args.frame_store == 'disk'


def test_output_files_by_kind(tmp_path):
    for n in ('a.fits', 'a.jpg', 'a_share.jpg', 'a_coverage.fits', 'a_config.toml'):
        (tmp_path / n).write_bytes(b'x')
    assert {f['name']: f['kind'] for f in ar.output_files(str(tmp_path))} == {
        'a.fits': 'fits', 'a.jpg': 'jpeg', 'a_share.jpg': 'share'}


# A process of its own: setup() moves the temp folder and the caches of the whole process.
_WHOLE_RUN = textwrap.dedent('''
    import json, os, sys
    from src import android_run as ar
    lights, work = sys.argv[1:3]
    info = json.loads(ar.setup(os.path.join(work, 'w'), os.path.join(work, 'd')))
    import concurrent.futures.process as cfp
    def no_pool(*a, **k):
        raise AssertionError('a process pool was started')
    import src.frame_processor as fp
    fp.ProcessPoolExecutor = no_pool
    s = json.loads(ar.summarize(lights))
    out = os.path.join(work, 'out')
    r = json.loads(ar.run(json.dumps({'offline': True, 'name': 'M 51'}), lights, out))
    snap = json.loads(ar.snapshot())
    state = json.loads(ar.stretch_state())
    live = ar.live_stretch(json.dumps({'ghs_b': state['ghs_b'] + 1}))
    before = open(os.path.join(out, 'M 51.jpg'), 'rb').read()
    ar.save_stretch(json.dumps({'black_sigma': state['black_sigma'] + 1.5}))
    after = open(os.path.join(out, 'M 51.jpg'), 'rb').read()
    print('RESULT' + json.dumps({
        'info': info, 'summary': s, 'run': r, 'snap': snap, 'live': os.path.getsize(live),
        'changed': before != after, 'share': os.path.exists(ar.share_card()),
        'left': os.listdir(os.path.join(work, 'w', 'tmp'))}))
''')


@pytest.fixture(scope='module')
def whole_run(tmp_path_factory):
    d = tmp_path_factory.mktemp('android')
    _write_lights(d / 'lights')
    env = dict(os.environ, ORIGINSTACK_NO_PROCESSES='1', PYTHONIOENCODING='utf-8',
               PYTHONPATH=str(ROOT), LOCALAPPDATA=str(d), APPDATA=str(d))
    p = subprocess.run([sys.executable, '-c', _WHOLE_RUN, str(d / 'lights'), str(d)],
                       cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8',
                       timeout=300)
    assert 'RESULT' in p.stdout, p.stdout[-3000:] + p.stderr[-3000:]
    return json.loads(p.stdout.split('RESULT', 1)[1].splitlines()[0])


class TestWholeRun:
    def test_stacks_without_a_process_pool(self, whole_run):
        assert whole_run['summary']['lights'] == 6
        assert whole_run['run']['status'] == 'ok', whole_run['run']['error']
        assert {f['kind'] for f in whole_run['run']['files']} >= {'fits', 'jpeg'}

    def test_the_window_sees_the_end_and_a_picture(self, whole_run):
        snap = whole_run['snap']
        assert snap['status'] == 'ok' and snap['editable'] and snap['log']
        assert snap['preview'] and snap['preview_version'] > 0

    def test_the_picture_can_be_adjusted_and_captioned(self, whole_run):
        assert whole_run['live'] > 1000 and whole_run['changed'] and whole_run['share']

    def test_no_temporary_files_are_left(self, whole_run):
        assert whole_run['left'] == []
