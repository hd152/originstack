"""Opening a folder from someone else must never run code from it: the Phase 4 cache beside a
stack and the per-frame checkpoint arrays are plain arrays, and a pickle in their place is
refused, not loaded."""
import os
import pickle

import numpy as np
import pytest

from src import checkpoint as ck
from src import postprocess as pp
from src.models import FrameInfo
from src.pipeline import postprocess_from_stack
from src.utils import load_arrays, save_arrays
from tests.test_from_stack import _args, _linear_stack


class _RunsCode:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return os.mkdir, (self.marker,)


def _planted(kind, marker):
    """Bytes that create ``marker`` when unpickled."""
    import io
    if kind == 'pickle':
        return pickle.dumps(_RunsCode(marker))
    arr = np.empty(1, dtype=object)
    arr[0] = _RunsCode(marker)
    buf = io.BytesIO()
    if kind == 'npy':
        np.save(buf, arr, allow_pickle=True)
    else:
        np.savez(buf, key=arr, n=arr, stacked=arr, a0=arr)
    return buf.getvalue()


KINDS = ('pickle', 'npy', 'npz')


@pytest.mark.parametrize('kind', KINDS)
def test_the_planted_file_does_run_when_unpickled(tmp_path, kind):
    """The other tests prove nothing if the bait is dead."""
    import io
    marker = str(tmp_path / 'ran')
    raw = _planted(kind, marker)
    if kind == 'pickle':
        pickle.loads(raw)
    else:
        z = np.load(io.BytesIO(raw), allow_pickle=True)
        if kind == 'npz':
            z['key']
    assert os.path.isdir(marker)


@pytest.mark.parametrize('kind', KINDS)
def test_load_arrays_refuses_pickles(tmp_path, kind):
    path, marker = str(tmp_path / 'x.npz'), str(tmp_path / 'ran')
    with open(path, 'wb') as fh:
        fh.write(_planted(kind, marker))
    with pytest.raises(ValueError):
        load_arrays(path)
    assert not os.path.exists(marker)


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('name', ['m33_phase4cache.npz', 'm33_phase4cache.pkl'])
def test_from_stack_ignores_a_planted_cache(tmp_path, kind, name):
    src, marker = str(tmp_path / 'm33.fits'), str(tmp_path / 'ran')
    _linear_stack(src)
    with open(tmp_path / name, 'wb') as fh:
        fh.write(_planted(kind, marker))
    args = _args(['--from-stack', src])
    postprocess_from_stack(src, args.output, args)
    assert not os.path.exists(marker)


@pytest.mark.parametrize('kind', KINDS)
def test_checkpoint_ignores_planted_arrays(tmp_path, kind):
    out, marker = str(tmp_path / 'o.fits'), str(tmp_path / 'ran')
    d = ck._checkpoint_dir(out)
    os.makedirs(d)
    for stem in ('transforms', 'star_sources'):
        for ext in ('.npz', '.npy'):
            with open(os.path.join(d, stem + ext), 'wb') as fh:
                fh.write(_planted(kind, marker))
    assert ck.load_transforms(out, 1) == [None]
    assert ck.load_field_list(out, 'star_sources', 1) is None
    assert not os.path.exists(marker)


def test_save_arrays_round_trip_and_refuses_objects(tmp_path):
    path = str(tmp_path / 'a.npz')
    stars = np.zeros(3, dtype=[('x', 'f8'), ('n', 'i4')])
    stars['x'] = [1.5, 2.5, -1.0]
    save_arrays(path, key='abc', stars=stars, none=None)
    z = load_arrays(path)
    assert set(z) == {'key', 'stars'} and str(z['key']) == 'abc'
    assert z['stars'].dtype == stars.dtype
    np.testing.assert_array_equal(z['stars'], stars)
    with pytest.raises(TypeError):
        save_arrays(path, bad=np.array([None, 1], dtype=object))
    np.testing.assert_array_equal(load_arrays(path)['stars'], stars)     # the good file survives


def test_checkpoint_lists_keep_none_and_shapes(tmp_path):
    out = str(tmp_path / 'o.fits')
    d = ck._checkpoint_dir(out)
    os.makedirs(d)
    fields = [np.ones((2, 3, 4), np.float32), None, np.arange(5), None]
    ck._save_field_list(d, 'quality_maps', fields)
    got = ck.load_field_list(out, 'quality_maps', 4)
    assert [g is None for g in got] == [False, True, False, True]
    assert got[0].dtype == np.float32
    np.testing.assert_array_equal(got[0], fields[0])
    np.testing.assert_array_equal(got[2], fields[2])
    assert ck.load_field_list(out, 'quality_maps', 3) is None            # length mismatch

    ck._save_transforms(d, [None, np.eye(3) * 2, ck._RestoredTransform(np.eye(3))])
    t = ck.load_transforms(out, 3)
    assert t[0] is None
    np.testing.assert_array_equal(t[1].params, np.eye(3) * 2)
    np.testing.assert_array_equal(t[2].params, np.eye(3))


def test_a_checkpoint_of_the_old_format_starts_fresh(tmp_path, capsys):
    """Its transforms are pickled and no longer read; resuming without them would stack
    without the affine registration."""
    import json
    p = tmp_path / 'Light_000.fits'
    p.write_bytes(b'x')
    lights = [FrameInfo(path=str(p), type='light', header={})]
    out = str(tmp_path / 'o.fits')
    ck.save_checkpoint(out, phase=2, lights=lights, final=lights)
    assert ck.can_resume(out, lights)[0]
    path = ck._ckpt_json_path(ck._checkpoint_dir(out))
    with open(path) as fh:
        state = json.load(fh)
    del state['format']
    with open(path, 'w') as fh:
        json.dump(state, fh)
    assert ck.can_resume(out, lights) == (False, 0, None)
    assert 'another version' in capsys.readouterr().out


def test_early_cache_keeps_the_star_table(tmp_path):
    stars = np.zeros(2, dtype=[('xcentroid', 'f8'), ('flux', 'f8')])
    args = _args(['--from-stack', 'x.fits'])
    args._pp_early_cache = str(tmp_path / 'x_phase4cache.npz')
    img = np.random.default_rng(0).random((5, 6, 3)).astype(np.float32)
    pp._early_cache_save('k', img, None, stars, None, args, None)
    assert pp._early_cache_load('other', args, None) is None
    got = pp._early_cache_load('k', args, None)
    np.testing.assert_array_equal(got[0], img)
    assert got[1] is None and got[3] is None and got[2].dtype == stars.dtype
