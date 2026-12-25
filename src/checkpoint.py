"""Session checkpoint/resume: save and restore pipeline state between phases."""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from src.models import FrameInfo, ProcessingStats
from src.utils import atomic_path, load_arrays, safe_print, save_arrays

_log = logging.getLogger("originstack")

# 2: per-frame arrays in .npz files. Format 1 (no 'format' key) kept them as pickled object
# arrays, which are not read any more: loading a pickle runs the code in it, and a checkpoint
# folder can come with someone else's stack.
CHECKPOINT_FORMAT = 2

# Sentinel for _to_json — module-level so it's not re-created on every call.
_SKIP = object()

# What a checkpoint's saved state depends on, split by the phase that reads it.
# A checkpoint used to be matched on the set of light-frame paths alone, so
# re-running with a different --stack-method, rejection sigma, debayer method
# (or edited raw files) silently resumed from the old stack. The CLI groups
# are the source of truth for which flags feed which phase; the extra names
# are config-file/--auto-managed attributes with no flag of their own.
_P1_GROUPS = ('Frames & calibration (Phase 1)',)
_P23_GROUPS = ('Registration & stacking (Phases 2-3)', 'Comet mode')
_P1_EXTRA = ('cal_dir', '_auto_cal_dirs', 'vignette_map', 'learned_vignette', '_learned_vignette_digest', 'use_gpu', 'gpu_phase1', 'auto', 'preset',
             'advanced_metrics', 'banding_amount', 'banding_sigma', 'pre_gradient_removal',
             'max_ellipticity', 'session_dark_scale')
_P23_EXTRA = ('consensus_ref', 'drizzle_psf_wiener_k', 'esd_max_outliers', 'esd_significance',
              'ibp_relax', 'ivw_gain', 'linear_fit_iters', 'linear_fit_sigma_high',
              'linear_fit_sigma_low', 'masked_correlation', 'moving_objects_threshold',
              'no_alignment_centrality', 'no_shift_outlier_filter', 'patch_registration',
              'percentile_high', 'percentile_low', 'rejection_estimator',
              'skip_phase_correlation', 'wavelet_combine_levels', 'weight_fwhm',
              'weight_noise', 'weight_snr', 'weight_stars',
              # Science flags that change how Phase 3 keeps and reads the aligned frames.
              'moving_objects', 'moving_objects_stack', 'synthetic_tracking',
              'synthetic_tracking_snr', 'synthetic_tracking_max_speed',
              # Core flag, but --auto derives the stacking settings from it.
              'target_type')
# In the Phases 2-3 group but only read by Phase 4 / the preview.
_P23_IGNORE = ('error_aware_stretch', 'uncertainty_propagate', 'uncertainty_realizations')


def _group_dests(titles) -> List[str]:
    from src.cli import build_parser  # lazy: cli imports pipeline imports this module
    out: List[str] = []
    for g in build_parser()._action_groups:
        if g.title in titles:
            out.extend(a.dest for a in g._group_actions)
    return out


def _file_state(path: str) -> str:
    """``path|size|mtime`` of a file, for a hash that changes when the file does."""
    try:
        st = os.stat(path.split('::')[0])      # SER virtual frames share a file
        return f"{path}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        return f"{path}|missing"


def _calibration_print(args, frames: Iterable[FrameInfo]) -> str:
    """Hash of the dark, flat and bias files in ``frames`` and of the --vignette-map file;
    '' when there are none. The settings only name folders (``cal_dir``), or nothing at all
    for calibration that lies beside the lights: flats added after a run with
    --keep-checkpoint gave the old stack without them."""
    import hashlib

    lines = {f"{f.type}|{_file_state(f.path)}" for f in frames if f.type in ('dark', 'flat', 'bias')}
    vignette = getattr(args, 'vignette_map', None)
    if vignette:
        lines.add(f"vignette|{_file_state(str(vignette))}")
    if not lines:
        return ''
    return hashlib.sha256('\n'.join(sorted(lines)).encode('utf-8', 'surrogatepass')).hexdigest()


def stack_fingerprint(args, lights: List[FrameInfo],
                      calibration: Iterable[FrameInfo] = ()) -> Dict:
    """Settings and inputs a checkpoint is only valid for.

    ``inputs`` hashes each light's path, size and mtime, ``calibration`` the same of the
    dark, flat and bias frames among ``calibration`` (frames of other types are passed
    over); ``p1``/``p23`` hold the repr of every setting read by Phase 1 and by Phases 2-3.
    Computed before --auto mutates anything, so identical command lines give identical prints.
    """
    import hashlib

    h = hashlib.sha256()
    for f in sorted(lights, key=lambda x: x.path):
        h.update(f"{_file_state(f.path)}\n".encode())

    def _vals(names) -> Dict[str, str]:
        return {n: repr(getattr(args, n, None)) for n in sorted(set(names))}

    p1 = _vals(list(_group_dests(_P1_GROUPS)) + list(_P1_EXTRA))
    p23 = _vals([d for d in _group_dests(_P23_GROUPS) if d not in _P23_IGNORE]
                + list(_P23_EXTRA))
    return {'inputs': h.hexdigest(), 'calibration': _calibration_print(args, calibration),
            'p1': p1, 'p23': p23}


# Keys added to the fingerprint after checkpoints were already being written, with the
# values that mean "as before": a checkpoint without the key still matches them.
_ADDED_KEYS = {'_auto_cal_dirs': ('None', '[]'), 'learned_vignette': ('None', 'False'),
               '_learned_vignette_digest': ('None',)}


def _changed(saved: Dict[str, str], now: Dict[str, str]) -> List[str]:
    def _same(k):
        if k not in saved and k in _ADDED_KEYS and now.get(k) in _ADDED_KEYS[k]:
            return True
        return saved.get(k) == now.get(k)
    return sorted(k for k in set(saved) | set(now) if not _same(k))


def _checkpoint_dir(output_path: str) -> str:
    return os.path.splitext(output_path)[0] + '_checkpoint'


def _raw_stack_path(ckpt_dir: str) -> str:
    return os.path.join(ckpt_dir, 'raw_stack.npy')


def early_linear_path(output_path: str) -> str:
    """Where the linear stack waits while Phase 4 runs (``pipeline._save_linear_early``)."""
    return os.path.join(_checkpoint_dir(output_path), 'linear_stack.fits')


def _ckpt_json_path(ckpt_dir: str) -> str:
    return os.path.join(ckpt_dir, 'checkpoint.json')


def _phase1_json_path(ckpt_dir: str) -> str:
    """The state as it was after Phase 1, kept beside the later phases' checkpoint: those hold
    only the frames registration kept, and their star catalogues without the sensor's fixed
    pattern, so new registration settings cannot start from them."""
    return os.path.join(ckpt_dir, 'phase1.json')


def _transforms_path(ckpt_dir: str) -> str:
    return os.path.join(ckpt_dir, 'transforms.npz')


def _field_list_path(ckpt_dir: str, name: str) -> str:
    """Path for a per-frame ndarray-list checkpoint (displacement fields,
    patch quality maps) that cannot be JSON-serialised inside dither_info."""
    return os.path.join(ckpt_dir, f'{name}.npz')


def _save_npy(path: str, arr: np.ndarray) -> None:
    with atomic_path(path) as tmp, open(tmp, 'wb') as fh:       # np.save(name) appends .npy
        np.save(fh, arr)


def _save_array_list(path: str, arrays: List[Optional[np.ndarray]]) -> None:
    """A per-frame list of arrays of any shapes (None where a frame has none)."""
    save_arrays(path, n=np.int64(len(arrays)),
                **{f'a{i}': a for i, a in enumerate(arrays) if a is not None})


def _load_array_list(path: str) -> List[Optional[np.ndarray]]:
    z = load_arrays(path)
    return [z.get(f'a{i}') for i in range(int(z['n']))]


def save_raw_stack(output_path: str, stacked: np.ndarray) -> None:
    """Save the pre-post-processing stacked array to the checkpoint directory."""
    ckpt_dir = _checkpoint_dir(output_path)
    os.makedirs(ckpt_dir, exist_ok=True)
    arr32 = stacked.astype(np.float32)
    _save_npy(_raw_stack_path(ckpt_dir), arr32)
    size_mb = arr32.nbytes / (1024 ** 2)
    safe_print(f"  Raw stack saved to checkpoint ({size_mb:.0f} MB)")


def load_raw_stack(output_path: str) -> Optional[np.ndarray]:
    """Load the pre-post-processing stacked array from the checkpoint directory."""
    path = _raw_stack_path(_checkpoint_dir(output_path))
    if not os.path.exists(path):
        return None
    try:
        arr = np.load(path)
        safe_print(f"  Loaded raw stack from checkpoint "
                   f"({arr.shape[0]}x{arr.shape[1]}x{arr.shape[2]}, "
                   f"{arr.nbytes / (1024**2):.0f} MB)")
        return arr
    except Exception as e:
        safe_print(f"  WARNING: Could not load raw stack ({e})")
        return None


def save_checkpoint(output_path: str, phase: int,
                    lights: List[FrameInfo],
                    final: Optional[List[FrameInfo]] = None,
                    shifts: Optional[List] = None,
                    transforms: Optional[List] = None,
                    dither_info: Optional[Dict] = None,
                    stats: Optional[ProcessingStats] = None,
                    crop: Optional[List[int]] = None,
                    fingerprint: Optional[Dict] = None) -> None:
    """Save pipeline state after a completed phase."""
    ckpt_dir = _checkpoint_dir(output_path)
    os.makedirs(ckpt_dir, exist_ok=True)

    state = {
        'format': CHECKPOINT_FORMAT,
        'phase': phase,
        'timestamp': time.time(),
        'n_lights': len(lights),
    }
    if fingerprint is not None:
        state['fingerprint'] = fingerprint

    # Save frame info (paths, metrics, accepted status)
    frame_data = []
    for f in lights:
        fd = {
            'path': f.path,
            'type': f.type,
            'accepted': f.accepted,
            'shift': list(f.shift) if f.shift else [0.0, 0.0],
        }
        if f.metrics:
            fd['metrics'] = {k: v for k, v in f.metrics.items()
                             if k != '_star_sources' and isinstance(v, (int, float, str, bool))}
        frame_data.append(fd)
    state['frames'] = frame_data
    # The Phase 1 star catalogues (structured arrays, not JSON): registration matches on them
    # and finds the sensor's fixed pattern from them, so a resume without them registered
    # differently (DWARF 3 Rosette: 279 of 651 frames over the residual gate instead of 44).
    catalogues = 'star_sources_phase1' if phase == 1 else 'star_sources'
    state['star_catalogues'] = catalogues
    try:
        _save_field_list(ckpt_dir, catalogues,
                         [(f.metrics or {}).get('_star_sources') for f in lights])
    except Exception as _e:
        safe_print(f"  WARNING: could not checkpoint the star catalogues ({_e})")

    if final is not None:
        final_ids = {id(f) for f in final}
        state['final_indices'] = [i for i, f in enumerate(lights) if id(f) in final_ids]

    if shifts is not None:
        state['shifts'] = [list(s) if s else [0.0, 0.0] for s in shifts]

    # Affine transforms are numpy arrays (or None); save separately
    if transforms is not None:
        _save_transforms(ckpt_dir, transforms)
        state['has_transforms'] = True

    if dither_info is not None:
        # Persist the per-frame ndarray lists that JSON can't hold (elastic
        # displacement fields, patch quality maps) as .npz so a phase-2 resume
        # stacks with them, reproducing the uninterrupted result.
        for _field_name in ('displacement_fields', 'quality_maps'):
            _flds = dither_info.get(_field_name)
            if _flds is not None:
                try:
                    _save_field_list(ckpt_dir, _field_name, list(_flds))
                except Exception as _e:
                    safe_print(f"  WARNING: could not checkpoint {_field_name} ({_e})")

        def _to_json(v):
            """Recursively convert v to a JSON-safe Python value, or return _SKIP."""
            if v is None or isinstance(v, (bool, str)):
                return v
            if isinstance(v, np.ndarray):
                return _SKIP
            if isinstance(v, np.integer):
                return int(v)
            if isinstance(v, np.floating):
                return float(v)
            if isinstance(v, (int, float)):
                return v
            if isinstance(v, (list, tuple)):
                out = []
                for item in v:
                    converted = _to_json(item)
                    if converted is _SKIP:
                        return _SKIP
                    out.append(converted)
                return out
            return _SKIP

        safe_dither: dict = {}
        for k, v in dither_info.items():
            converted = _to_json(v)
            if converted is not _SKIP:
                safe_dither[k] = converted
        state['dither_info'] = safe_dither

    if crop is not None:
        state['crop'] = [int(v) for v in crop]

    if stats is not None:
        state['stats'] = {
            'quality_time': stats.quality_time,
            'registration_time': stats.registration_time,
            'total_frames': stats.total_frames,
            'accepted_frames': stats.accepted_frames,
            'rejected_frames': stats.rejected_frames,
        }

    paths = [_ckpt_json_path(ckpt_dir)]
    if phase == 1:
        paths.insert(0, _phase1_json_path(ckpt_dir))
    for path in paths:
        with atomic_path(path) as tmp, open(tmp, 'w') as f:
            json.dump(state, f, indent=2)
    safe_print(f"  Checkpoint saved: phase {phase} complete")


class _RestoredTransform:
    """Minimal shim wrapping a saved 3×3 matrix as a .params-bearing transform.

    All downstream consumers (calc_common_crop, apply_transform, stacking,
    quality-map patching) only access .params, so a full skimage object is
    not required here.
    """
    __slots__ = ('params',)

    def __init__(self, matrix: np.ndarray) -> None:
        self.params = np.asarray(matrix, dtype=np.float64)


def _save_transforms(ckpt_dir: str, transforms: List) -> None:
    """Serialize a list of affine transform matrices (or None) to transforms.npz."""
    _save_array_list(_transforms_path(ckpt_dir),
                     [None if t is None else np.array(getattr(t, 'params', t), dtype=np.float64)
                      for t in transforms])


def _save_field_list(ckpt_dir: str, name: str, fields: List) -> None:
    """Serialize a per-frame list of ndarrays (or None) to <name>.npz.

    Used for displacement fields (--elastic-registration) and patch quality
    maps (--patch-registration): both are lists of small ndarrays that live in
    dither_info but are dropped by the JSON serialiser, so without this a
    phase-2 resume would silently stack without them (a different result than
    an uninterrupted run)."""
    _save_array_list(_field_list_path(ckpt_dir, name), fields)


def load_field_list(output_path: str, name: str, n_frames: int) -> Optional[List]:
    """Load a per-frame ndarray-list checkpoint saved by ``_save_field_list``.

    Returns None when the file is absent (feature was off or not checkpointed)
    or on a length mismatch, so callers cleanly fall back to no fields."""
    path = _field_list_path(_checkpoint_dir(output_path), name)
    if not os.path.exists(path):
        return None
    try:
        arr = _load_array_list(path)
        if len(arr) != n_frames:
            safe_print(f"  WARNING: {name} checkpoint length mismatch "
                       f"({len(arr)} vs {n_frames}) — skipped")
            return None
        return arr
    except Exception as e:
        safe_print(f"  WARNING: Could not load {name} from checkpoint ({e}) — skipped")
        return None


def load_transforms(output_path: str, n_frames: int) -> List:
    """Load affine transforms from checkpoint.

    Returns a list of length *n_frames* where each entry is a
    _RestoredTransform (has .params) or None.  Falls back to all-None if the
    file is absent or unreadable.
    """
    path = _transforms_path(_checkpoint_dir(output_path))
    if not os.path.exists(path):
        return [None] * n_frames
    try:
        arr = _load_array_list(path)
        if len(arr) != n_frames:
            safe_print(f"  WARNING: transforms checkpoint length mismatch "
                       f"({len(arr)} vs {n_frames}) — affine skipped")
            return [None] * n_frames
        return [_RestoredTransform(t) if t is not None else None for t in arr]
    except Exception as e:
        safe_print(f"  WARNING: Could not load transforms from checkpoint ({e}) — affine skipped")
        return [None] * n_frames


def load_checkpoint(output_path: str) -> Optional[Dict]:
    """Load checkpoint if it exists. Returns None if no checkpoint found."""
    ckpt_dir = _checkpoint_dir(output_path)
    path = _ckpt_json_path(ckpt_dir)
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r') as f:
            state = json.load(f)
        return state
    except Exception as e:
        safe_print(f"  WARNING: Checkpoint file corrupt or unreadable ({e}) — starting fresh")
        return None


def _load_phase1_state(output_path: str, state: Dict) -> Optional[Dict]:
    """The Phase 1 state *state* (a later phase's) grew from, or None."""
    try:
        with open(_phase1_json_path(_checkpoint_dir(output_path)), 'r') as f:
            first = json.load(f)
    except Exception:
        _log.debug("no Phase 1 checkpoint state", exc_info=True)
        return None
    a, b = first.get('fingerprint') or {}, state.get('fingerprint') or {}
    same = all(a.get(k) == b.get(k) for k in ('inputs', 'calibration', 'p1'))
    return first if same else None


def can_resume(output_path: str, lights: List[FrameInfo],
               fingerprint: Optional[Dict] = None) -> Tuple[bool, int, Optional[Dict]]:
    """Check if we can resume from a checkpoint.

    Returns (can_resume, completed_phase, checkpoint_data).
    Validates that frame paths match the current input and, when both the
    checkpoint and the caller carry a ``stack_fingerprint``, that the light and
    calibration files and the settings each saved phase depends on are unchanged: a
    Phase 1 setting or an edited file starts fresh, a Phases 2-3 setting
    resumes after Phase 1 (its accepted-frame list is still valid).
    """
    state = load_checkpoint(output_path)
    if state is None:
        return False, 0, None

    saved_paths = {f['path'] for f in state.get('frames', [])}
    current_paths = {f.path for f in lights}

    if saved_paths != current_paths:
        safe_print("  Checkpoint found but frame set changed — starting fresh")
        return False, 0, None

    if state.get('format', 1) != CHECKPOINT_FORMAT:
        safe_print("  Checkpoint found but written by another version of OriginStack "
                   "— starting fresh")
        return False, 0, None

    phase = state.get('phase', 0)
    age_hours = (time.time() - state.get('timestamp', 0)) / 3600
    saved_fp = state.get('fingerprint')
    verified = False
    if saved_fp is not None and fingerprint is not None:
        if saved_fp.get('inputs') != fingerprint['inputs']:
            safe_print("  Checkpoint found but light files changed on disk — starting fresh")
            return False, 0, None
        # an earlier version's has no 'calibration': still good for a run without any
        if (saved_fp.get('calibration') or '') != (fingerprint.get('calibration') or ''):
            if 'calibration' in saved_fp:
                safe_print("  Checkpoint found but the calibration files (darks, flats, bias or "
                           "vignette map) changed — starting fresh")
            else:
                safe_print("  Checkpoint found but it does not record its calibration frames "
                           "(written by an earlier version) — starting fresh")
            return False, 0, None
        p1 = _changed(saved_fp.get('p1', {}), fingerprint['p1'])
        if p1:
            safe_print(f"  Checkpoint found but Phase 1 settings changed "
                       f"({', '.join(p1[:6])}{'...' if len(p1) > 6 else ''}) — starting fresh")
            return False, 0, None
        p23 = _changed(saved_fp.get('p23', {}), fingerprint['p23'])
        if p23 and phase >= 2:
            first = _load_phase1_state(output_path, state)
            _what = f"({', '.join(p23[:6])}{'...' if len(p23) > 6 else ''})"
            if first is None:          # written by an earlier version
                safe_print(f"  Checkpoint: registration/stacking settings changed {_what}, and it "
                           f"does not hold every frame Phase 1 accepted — starting fresh")
                return False, 0, None
            safe_print(f"  Checkpoint: registration/stacking settings changed {_what} — "
                       f"reusing Phase 1 only")
            state, phase = first, 1
        verified = True
    # A verified checkpoint is valid however old it is (--keep-checkpoint exists
    # to iterate on Phase 4 over days); an unverifiable legacy one expires.
    if age_hours > 72 and not verified:
        safe_print(f"  Checkpoint found but too old ({age_hours:.0f}h) — starting fresh")
        return False, 0, None

    # Phase 3 requires the raw stack array on disk — downgrade if missing
    if phase >= 3:
        if not os.path.exists(_raw_stack_path(_checkpoint_dir(output_path))):
            phase = 2
            safe_print(f"  Checkpoint found: phase 3 complete but no raw_stack.npy "
                       f"— resuming from phase 2 ({age_hours:.1f}h ago)")
        else:
            safe_print(f"  Checkpoint found: phase {phase} complete ({age_hours:.1f}h ago) "
                       f"— will skip phases 1-3 and re-run post-processing only")
    else:
        safe_print(f"  Checkpoint found: phase {phase} complete ({age_hours:.1f}h ago)")
    return True, phase, state


def restore_frame_state(lights: List[FrameInfo], state: Dict,
                        output_path: Optional[str] = None) -> List[FrameInfo]:
    """Restore frame metrics and accepted status from checkpoint; with *output_path*, also
    the Phase 1 star catalogues (``metrics['_star_sources']``) when they were saved."""
    frames = state.get('frames', [])
    frame_map = {fd['path']: fd for fd in frames}
    cats = (load_field_list(output_path, state.get('star_catalogues', 'star_sources'), len(frames))
            if output_path else None)
    cat_map = {fd['path']: c for fd, c in zip(frames, cats)} if cats is not None else {}

    for f in lights:
        fd = frame_map.get(f.path)
        if fd:
            f.accepted = fd.get('accepted', True)
            if fd.get('metrics'):
                f.metrics = dict(fd['metrics'])
            f.shift = tuple(fd.get('shift', [0.0, 0.0]))
            if cat_map.get(f.path) is not None:
                if f.metrics is None:
                    f.metrics = {}
                f.metrics['_star_sources'] = cat_map[f.path]

    final_indices = state.get('final_indices', [])
    return [lights[i] for i in final_indices if i < len(lights)]


def cleanup_checkpoint(output_path: str) -> None:
    """Remove checkpoint files after successful completion."""
    ckpt_dir = _checkpoint_dir(output_path)
    if os.path.exists(ckpt_dir):
        try:
            import shutil
            shutil.rmtree(ckpt_dir)
        except Exception:
            _log.debug("cleanup_checkpoint: ignored error", exc_info=True)
