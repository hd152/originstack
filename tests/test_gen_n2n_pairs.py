"""tools/gen_n2n_pairs.py: the stacker hook it relies on, and reading the default aligned stack."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from src.frame_store import HalfFloatStack

_spec = importlib.util.spec_from_file_location(
    'gen_n2n_pairs', Path(__file__).resolve().parents[1] / 'tools' / 'gen_n2n_pairs.py')
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)


def _frames(n=8, h=40, w=30, seed=0):
    rng = np.random.default_rng(seed)
    return (500.0 + rng.normal(0, 10, (n, h, w, 3))).astype(np.float32)


def _half(frames):
    st = HalfFloatStack(np.zeros(frames.shape, np.float16))
    for j in range(frames.shape[0]):
        st.write_frame(j, frames[j].copy())
    return st


def test_clipped_mean_reads_a_half_float_stack():
    """The default aligned stack refuses an index list; the band reads go frame by frame."""
    st = _half(_frames())
    decoded = np.stack([st[j] for j in range(st.shape[0])])     # the same values as a plain array
    idx = np.arange(0, 8, 2)
    a = g.clipped_mean(st, idx)
    assert a.shape == (40, 30, 3)
    np.testing.assert_array_equal(a, g.clipped_mean(decoded, idx))


def test_worker_hooks_the_call_that_still_receives_the_aligned_frames(tmp_path, monkeypatch):
    """stacking.run_stacking_phase hands the aligned frames to noise_validation.half_means (and
    only the finished halves to validate_noise): the worker must capture there."""
    import src.cli
    fr = _frames()

    def fake_main():
        from src.noise_validation import half_means  # as stacking.py imports it, at call time
        half_means(_half(fr))
    monkeypatch.setattr(src.cli, 'main', fake_main)
    out = tmp_path / 'pair'
    with pytest.raises(SystemExit) as e:
        g._worker('SESSION', str(out), mode='quarters')
    assert e.value.code == 0
    assert sorted(os.listdir(out)) == ['meta.json', 'q0.npy', 'q1.npy', 'q2.npy', 'q3.npy']
    assert np.load(out / 'q0.npy').shape == (40, 30, 3)
