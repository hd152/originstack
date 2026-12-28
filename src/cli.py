"""Command-line interface: process_directory, parse_args, main."""
from __future__ import annotations

import argparse
import copy
import logging
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import tomllib
from typing import List, Optional, Sequence, Tuple

import numpy as np

from src import fits_file as fits
from src.background import _gaussian_blur
from src.cleanup import deregister as _cleanup_deregister
from src.cleanup import keep_session_stacks
from src.cleanup import register as _cleanup_register
from src.debayer import build_hot_pixel_map
from src.frame_discovery import (
    _combined_count,
    differing_settings,
    discover_frames,
    drop_raw_darks_of_another_setting,
    group_lights_by_filter,
    is_os_metadata,
    select_by_setting,
    select_matching_bias,
    select_matching_darks,
    select_matching_flats,
    session_name,
    unique_frames,
)
from src.frame_processor import apply_frame_exclusions
from src.gpu_context import get_gpu, reset_gpu
from src.health_check import run_health_check
from src.io_fits import make_master, mono_reason
from src.models import Config, FrameInfo, ProcessingStats, check_cancel
from src.pipeline import save_final_preview, stack_target
from src.utils import (
    CAMERA_SETTING_KEYS,
    TZ_OFFSET_RE,
    format_time,
    header_get_first,
    print_header,
    read_version,
    safe_print,
    setup_logging,
    should_check_for_update,
    write_fits,
)

_log = logging.getLogger("originstack")


_LEGACY_BASIC_STRING = re.compile(r'^(\s*[A-Za-z0-9_.-]+\s*=\s*)"([^"\']*\\[^"\']*)"(\s*(?:#.*)?)$')


def _repair_legacy_toml(text: str) -> str:
    """Turn ``key = "C:\\path"`` lines (a backslash in a basic string, written unescaped
    by old versions) into TOML literal strings ``key = 'C:\\path'``, where backslashes
    need no escaping. Other lines are unchanged."""
    return '\n'.join(_LEGACY_BASIC_STRING.sub(r"\1'\2'\3", line) for line in text.split('\n'))


def _toml_value(text: str):
    """A ``--config KEY=VALUE`` value as TOML reads it (0.5, true, "a", [1, 2]); anything
    TOML cannot parse is kept as the plain string."""
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except Exception:
        return text


class _ConfigAction(argparse.Action):
    """``--config`` collects every occurrence (a file and/or KEY=VALUE overrides), like
    ``append``. Its own class so the desktop form keeps one file field for it: the form
    turns ``_AppendAction`` options into comma-separated lists."""

    def __call__(self, parser, namespace, values, option_string=None):
        items = list(getattr(namespace, self.dest, None) or [])
        items.append(values)
        setattr(namespace, self.dest, items)


def split_config_args(values) -> Tuple[Optional[str], dict]:
    """``(config file path, {key: value})`` from the ``--config`` arguments. An argument
    with ``=`` that is not an existing file is a ``KEY=VALUE`` override; the documented
    ``--config nn_deconv_blend=0.5`` used to be taken as a missing file's name, which set
    nothing and, with ``--from-stack``, also kept the earlier run's settings from loading.
    The last of several file paths wins."""
    if values is None:
        return None, {}
    if isinstance(values, str):
        values = [values]
    path, overrides = None, {}
    for v in values:
        if '=' in v and not os.path.isfile(v):
            key, _, val = v.partition('=')
            overrides[key.strip().replace('-', '_')] = _toml_value(val.strip())
        else:
            path = v
    return path, overrides


def _mark_user_set(args: argparse.Namespace, key: str) -> None:
    """Record that ``key`` came from a ``--preset`` or a ``--config`` file. --auto leaves these alone
    as it does flags typed on the command line (``auto_settings.user_set_dests``): it used to
    overwrite them, so ``--preset narrowband`` lost its stretch and denoiser, and a saved
    ``_config.toml`` replayed with ``--config`` did not repeat the run it came from."""
    dests = getattr(args, '_preset_config_dests', None)
    if not isinstance(dests, set):
        dests = set()
        args._preset_config_dests = dests
    dests.add(key)


def apply_config_overrides(args: argparse.Namespace) -> list:
    """Apply ``--config KEY=VALUE`` overrides (after any config file); unknown keys warn."""
    changes = []
    for key, value in (getattr(args, '_config_overrides', None) or {}).items():
        if not hasattr(args, key):
            safe_print(f"  WARNING: --config {key}=...: no such setting; ignored")
            continue
        setattr(args, key, value)
        changes.append(f"{key}={value}")
    return changes


def load_config_file(config_path: str, args: argparse.Namespace) -> list:
    """Load configuration from a TOML file, applying values that aren't set on CLI."""
    changes = []
    try:
        with open(config_path, 'rb') as f:
            raw = f.read().decode('utf-8')
        try:
            config = tomllib.loads(raw)
        except tomllib.TOMLDecodeError:
            # Configs saved before 2026-09-19 wrote Windows paths unescaped
            # (astrollm_dir = "C:\source\astrollm"), which is invalid TOML: the
            # whole file was ignored and the run fell back to defaults (35 of 89
            # real configs). Read them with those strings as literal strings.
            config = tomllib.loads(_repair_legacy_toml(raw))
            safe_print(f"  Config {os.path.basename(config_path)}: read with Windows paths "
                       f"repaired (saved by a version before 2.1)")

        # Flatten nested sections: [stacking] sigma=3.0 -> rejection_sigma=3.0
        flat = {}
        section_maps = {
            'stacking': {
                'method': 'stack_method',
                'sigma': 'rejection_sigma',
                'iters': 'rejection_iters',
                'estimator': 'rejection_estimator',
            },
            'denoise': {
                'wavelet': 'denoise_curvelet',
                'curvelet': 'denoise_curvelet',
                'bilateral': 'denoise_bilateral',
                'acdnr': 'denoise_acdnr',
            },
            'stretch': {
                'method': 'stretch',
                'ghs_b': 'ghs_b',
                'ghs_sp': 'ghs_sp',
                'ghs_hp': 'ghs_hp',
            },
        }

        for key, value in config.items():
            if isinstance(value, dict):
                mapping = section_maps.get(key, {})
                for sub_key, sub_value in value.items():
                    mapped = mapping.get(sub_key, f"{key}_{sub_key}".replace('-', '_'))
                    flat[mapped] = sub_value
            else:
                flat[key.replace('-', '_')] = value

        _protected = {'directory', 'output', 'config', 'health_check', 'dry_run',
                      'verbose', 'debug_registration', 'keep_intermediates',
                      'preset', 'diagnostic', 'diagnostic_dir'}
        _explicit = getattr(args, '_explicit_cli_dests', set())
        for key, value in flat.items():
            if key in _protected or key in _explicit:
                continue
            if hasattr(args, key):
                setattr(args, key, value)
                changes.append(f"{key}={value}")
                # --auto leaves a setting the file gives alone (auto_settings.user_set_dests)
                _mark_user_set(args, key)

        if flat.get('bg_method') == 'physical' and getattr(args, 'bg_method', None) == 'physical':
            # Saved before the physical sky model was removed (after 2.32).
            args.bg_method = 'dbe'
            changes.append("bg_method=dbe (the physical sky model was removed after 2.32)")

        # Configs saved before 2.11.9 have no skip_step key (list settings were dropped),
        # so they lose the sky_residual skip --auto adds for extended targets, and a
        # --from-stack re-run fits a galaxy away as sky (a real Fireworks stack: the
        # galaxy's contrast 118 -> -3 in that one step). The same --auto rule left
        # galaxy_mode / dbe_diffuse_threshold_sigma 0.25 behind: restore the skip.
        if ('skip_step' not in flat and 'skip_step' not in _explicit
                and (flat.get('galaxy_mode') is True
                     or float(flat.get('dbe_diffuse_threshold_sigma', 1.0)) <= 0.25)):
            skip = list(getattr(args, 'skip_step', None) or [])
            if 'sky_residual' not in skip:
                args.skip_step = skip + ['sky_residual']
                changes.append("skip_step+=sky_residual (extended target, config from before 2.11.9)")

    except FileNotFoundError:
        safe_print(f"  WARNING: Config file not found: {config_path}")
    except Exception as e:
        safe_print(f"  WARNING: could not read config {config_path} ({e}) -- NONE of its "
                   f"settings are applied; the run uses defaults")

    return changes


def apply_preset(args: argparse.Namespace) -> list:
    """Apply a preset configuration, returning list of changes made.

    Only sets values that the user hasn't explicitly provided on the command line.
    """
    if not args.preset:
        return []

    changes = []

    # Track which args were explicitly set by the user
    # (argparse doesn't track this natively, so we check against defaults)
    presets = {
        'quick': {
            'stack_method': 'mean',
            'denoise_curvelet': True,
            'denoise_bilateral': False,
            'denoise_acdnr': False,
            'deconvolve': False,
            'background_extraction': True,
            'dbe': False,  # Use faster legacy mesh
            'star_reduce': False,
            'local_contrast': False,
            'chroma_nr': True,
            'quality_threshold': 10.0,  # Keep more frames
        },
        'quality': {
            'stack_method': 'sigma_clip',
            'rejection_sigma': 2.5,
            'rejection_iters': 5,
            'denoise_curvelet': True,
            'denoise_acdnr': True,
            'deconvolve': True,
            'background_extraction': True,
            'dbe': True,
            'star_reduce': True,
            'local_contrast': True,
            'chroma_nr': True,
            'ca_correction': True,
            'cosmic_ray_rejection': True,
        },
        'narrowband': {
            'stack_method': 'sigma_clip',
            'rejection_sigma': 2.0,
            'denoise_curvelet': True,
            'denoise_acdnr': True,
            'denoise_acdnr_k': 2.0,
            'deconvolve': False,
            'background_extraction': True,
            'bg_method': 'dbe',
            'chroma_nr': False,
            'star_reduce': True,
            'star_reduce_factor': 0.6,
            'local_contrast': True,
            'local_contrast_strength': 0.9,
            'stretch': 'ghs',
            'ghs_b': 12.0,
            'ghs_sp': 0.10,
        },
        'galaxy': {
            'stack_method': 'sigma_clip',
            'denoise_curvelet': True,
            'denoise_bilateral': True,
            'deconvolve': True,
            'background_extraction': True,
            'bg_method': 'dbe',
            'star_reduce': True,
            'star_reduce_factor': 0.5,
            'local_contrast': True,
            'local_contrast_strength': 0.8,
            'stretch': 'ghs',
            'ghs_b': 10.0,
            'ghs_sp': 0.12,
            'ghs_hp': 0.95,
            'chroma_nr': True,
        },
        'starfield': {
            'stack_method': 'sigma_clip',
            'denoise_curvelet': True,
            'deconvolve': False,
            'background_extraction': True,
            'bg_method': 'dbe',
            'star_reduce': False,
            'local_contrast': False,
            'stretch': 'ghs',
            'ghs_b': 5.0,
            'ghs_sp': 0.20,
            'chroma_nr': True,
        },
        'nebula': {
            'stack_method': 'sigma_clip',
            'rejection_sigma': 2.5,
            'denoise_curvelet': True,
            'denoise_acdnr': True,
            'deconvolve': False,
            'background_extraction': True,
            'bg_method': 'dbe',
            'star_reduce': True,
            'local_contrast': True,
            'chroma_nr': True,
            'stretch': 'ghs',
            'ghs_b': 12.0,
            'ghs_sp': 0.10,
            'ghs_hp': 0.98,
        },
        'planetary': {
            'stack_method': 'mean',
            'denoise_curvelet': True,
            'deconvolve': True,
            'background_extraction': False,
            'star_reduce': False,
            'local_contrast': True,
            'chroma_nr': True,
            'stretch': 'ghs',
            'ghs_b': 3.0,
            'ghs_sp': 0.30,
            'ghs_hp': 0.85,
        },
        'lunar': {
            'stack_method': 'mean',
            'denoise_curvelet': True,
            'background_extraction': False,
            'star_reduce': False,
            'local_contrast': True,
            'chroma_nr': False,
            'stretch': 'linear',
        },
    }

    explicit = getattr(args, '_explicit_cli_dests', set())
    preset_values = presets.get(args.preset, {})
    for key, value in preset_values.items():
        if key in explicit:
            continue  # user explicitly passed this flag on the command line
        setattr(args, key, value)
        changes.append(f"{key}={value}")
        _mark_user_set(args, key)   # the preset's choice wins over --auto's

    return changes



def _toml_str(value: str) -> str:
    """A TOML basic string. Backslashes and quotes must be escaped: a Windows
    log path written raw makes the file unparseable ("Invalid hex value" at
    the backslash-U of C:/Users), and the saved config then silently failed to
    load -- the run fell back to defaults with only a warning."""
    out = []
    for ch in value:
        if ch == '\\':
            out.append('\\\\')
        elif ch == '"':
            out.append('\\"')
        elif ch == '\n':
            out.append('\\n')
        elif ch == '\r':
            out.append('\\r')
        elif ch == '\t':
            out.append('\\t')
        elif ord(ch) < 0x20 or ord(ch) == 0x7f:
            out.append('\\u%04x' % ord(ch))
        else:
            out.append(ch)
    return '"' + ''.join(out) + '"'


def save_effective_config(args: argparse.Namespace, output_path: str) -> None:
    """Save the effective parameter set as a TOML file next to the output."""
    config_path = os.path.splitext(output_path)[0] + '_config.toml'
    lines = ['# OriginStack effective configuration\n',
             '# Generated automatically -- can be reused with --config\n\n']

    # merge: the previous stacks are an input, like directory, not a setting
    skip_keys = {'directory', 'output', 'config', 'health_check', 'dry_run',
                 'verbose', 'debug_registration', 'keep_intermediates',
                 'preset', 'diagnostic', 'diagnostic_dir', 'merge', 'gas_with',
                 # a --config re-run of a desktop live run stacks the folder, it does not watch
                 'live', 'live_interval', 'live_duration',
                 # --from-stack reads this file to run the Phase 4 that run left out
                 'linear_only'}

    def _toml_value(value):
        if isinstance(value, bool):
            return 'true' if value else 'false'
        if isinstance(value, (int, float)):
            return str(value)
        if isinstance(value, str):
            return _toml_str(value)
        return None

    for key, value in sorted(vars(args).items()):
        if key.startswith('_') or key in skip_keys:
            continue
        if isinstance(value, (list, tuple)):
            # e.g. --auto's skip_step additions: dropped, a --from-stack or
            # --config re-run ran the steps the original run had skipped
            items = [_toml_value(v) for v in value]
            if all(i is not None for i in items):
                lines.append(f'{key} = [{", ".join(items)}]\n')
            continue
        item = _toml_value(value)
        if item is not None:
            lines.append(f'{key} = {item}\n')

    try:
        with open(config_path, 'w', encoding='utf-8') as f:
            f.writelines(lines)
    except Exception as e:
        safe_print(f"  WARNING: Could not save config file ({e})")


def _note_dark_scaling(frames: dict, dark_exptime: Optional[float]) -> None:
    """One note for the run when lights' exposures differ from the dark's: Phase 1 scales the
    dark by light / dark exposure. The workers used to print it, each once per exposure it
    met (each process has its own dedup set): 18 identical lines on a 20 / 25 / 30 s session
    with a 10 s dark and six workers."""
    from collections import Counter

    from src.frame_discovery import _frame_exptime

    if not dark_exptime or dark_exptime <= 0:
        return
    counts = Counter()
    for f in frames.get('light') or []:
        try:                         # only a note: a frame without a readable header is skipped
            e = _frame_exptime(f)
        except Exception:
            continue
        if e:
            counts[round(e, 1)] += 1
    scaled = sorted(e for e in counts if abs(e / dark_exptime - 1.0) > 0.05)
    if not scaled:
        return
    parts = ", ".join(f"{e:g} s ({e / dark_exptime:.2f}x, {counts[e]} "
                      f"frame{'s' if counts[e] != 1 else ''})" for e in scaled)
    safe_print(f"  NOTE: the {dark_exptime:g} s dark is scaled to the lights' exposure: {parts}. "
               f"Darks of the same exposure as the lights give the best results.")


def _reconcile_dark_pedestal(masters: dict) -> None:
    """Make the master dark carry the bias pedestal, as the calibration expects.

    Calibration is ``light - bias - scale * (dark - bias)``, written as
    ``light - bias - scale * dark + scale * bias``: it takes the dark to contain the bias, so
    ``dark - bias`` is the dark current. A dark whose pedestal was already removed (median 16 ADU
    against a bias of 4,989 on one session's 1 s dark) made the ``+ scale * bias`` term add
    ``scale x 4,989`` ADU to every pixel: +100,000 at scale 20, ten times the sky, which white
    balance then turned into a red cast and the flat into coloured mottling. Such a dark gets
    the bias added, so only its own signal is subtracted."""
    bias, dark = masters.get('bias'), masters.get('dark')
    if bias is None or dark is None or bias.shape != dark.shape:
        return
    bias_med, dark_med = float(np.median(bias)), float(np.median(dark))
    if bias_med > 100.0 and dark_med < 0.5 * bias_med:
        masters['dark'] = (dark + bias).astype(np.float32)
        masters['dark_pedestal_added'] = True
        safe_print(f"  NOTE: the master dark has no bias pedestal (median {dark_med:.0f} ADU, "
                   f"bias {bias_med:.0f} ADU): treated as already bias-subtracted")


def _guard_dark_calibration(masters: dict, lights) -> None:
    """Drop a dark that would remove more than a typical light holds, with a warning.

    The scaled dark (``scale x (dark - bias)``) is compared with the signal of a middle light
    (its median above the bias). A dark that removes nearly all of it (a wrong exposure scale, a
    temperature model gone wild) leaves frames that are mostly zeros; the checks above stop the
    known causes, this one stops the next."""
    dark = masters.get('dark')
    if dark is None or not lights:
        return
    try:
        from src.frame_discovery import _frame_exptime
        from src.io_fits import load_frame
        middle = len(lights) // 2
        for i in sorted(range(len(lights)), key=lambda j: abs(j - middle)):
            mid = lights[i]
            try:
                data, _hdr = load_frame(mid.path, replicate_mono=False)
                break
            except Exception:               # a damaged light: the next one will do
                _log.debug("dark check: %s not read", mid.path, exc_info=True)
        else:
            return
        raw_med = float(np.median(data))
        light_exp = _frame_exptime(mid)
    except Exception:
        return                              # only a safety net: never stop a run for it
    bias = masters.get('bias')
    have_bias = bias is not None and bias.shape == dark.shape
    bias_med = float(np.median(bias)) if have_bias else 0.0
    dark_exp = masters.get('dark_exptime')
    scale = light_exp / dark_exp if (light_exp and dark_exp and dark_exp > 0) else 1.0
    removed = scale * (float(np.median(dark)) - bias_med)
    signal = max(raw_med - bias_med, 1.0)
    limit = max(500.0, (0.9 if have_bias else 1.5) * signal)
    if abs(removed) > limit:
        safe_print(f"  WARNING: the master dark would change a typical light by {removed:+.0f} ADU "
                   f"(median {raw_med:.0f}, bias {bias_med:.0f}): it does not match these lights. "
                   "Calibrating without a dark.")
        masters['dark'] = None
        masters['dark_exptime'] = None
        masters['dark_dropped'] = True


def _warn_dark_iso_mismatch(frames: dict) -> None:
    """Say when the dark was taken at another ISO than the lights. The Origin pairs ISO
    500 sessions with an ISO 200 dark (3 of 33 local sessions); the dark is scaled by
    exposure only. Scaling it by the ISO gain ratio as well (x2.58) was measured on all
    three and is not a reliable gain: edge glow fell in R/G but overshot in B, and on one
    (Pinwheel 2026-01-18, whose dark sits 1600 ADU above its bias) R residual structure
    rose 60%: the ratio multiplies the dark/bias offset error too. Leaving the dark out
    was worse still on two of three. So the ratio is applied only where the session's own
    lights confirm it (``dark_scale.decide_iso_dark_scale``); elsewhere the dark is used as before."""
    from collections import Counter

    from src.frame_discovery import _frame_iso

    def isos(fs):
        out = Counter()
        for f in fs:
            try:                     # only a note: a frame without a readable header is skipped
                v = _frame_iso(f)
            except Exception:
                continue
            if v is not None:
                out[str(v)] += 1
        return out
    lights, darks = frames.get('light') or [], frames.get('dark') or []
    if not lights or not darks:
        return
    l_iso, d_iso = isos(lights), isos(darks)
    if not l_iso or not d_iso:
        return
    li, di = l_iso.most_common(1)[0][0], d_iso.most_common(1)[0][0]
    if li != di:
        safe_print(f"  NOTE: the dark was taken at ISO {di} but the lights at ISO {li}; scaled "
                   f"by exposure only, it leaves part of its thermal pattern, unless the lights "
                   f"allow a glow scale to be measured (a dark at ISO {li} matches better)")


def _postprocess_combined(combined, eff_args, output_path):
    """Run Phase 4 on a hierarchically combined linear stack.

    The per-session stacks skip Phase 4 (``args._defer_phase4``): the combine reads
    their linear FITS, so this is the one place the chain runs -- on the deepest
    image, once. ``--merge`` does the same on its merged result; this does
    the same for the hierarchical path, with the settings the reference
    target's own run ended up with (including --auto's choices). The frame
    list is empty, so measured-FWHM lookups fall back to their defaults.
    Returns the post-processed image, or None if it failed (the linear stack
    on disk is unaffected either way). With ``--linear-only`` nothing runs and the
    linear stack comes back with a neutral sky, for the preview.
    """
    if getattr(eff_args, 'linear_only', False):
        from src.pipeline import _sky_neutral_preview
        safe_print("\n  Post-processing (Phase 4) left out (--linear-only): the linear stack is "
                   "the result; --from-stack post-processes it later")
        return _sky_neutral_preview(combined)
    from src.postprocess import postprocess_stack
    eff = argparse.Namespace(**vars(eff_args))
    eff.output = output_path
    eff._defer_phase4 = False
    eff._diagnostic_dir = None
    print_header("PHASE 4: POST-PROCESSING THE COMBINED STACK", "-")
    out = postprocess_stack(combined.copy(), eff, [], ProcessingStats())
    # What Phase 4 found out for the preview: save_final_preview reads eff_args, not this copy.
    # Without the noise scale a combined picture's white point came out several times too low.
    for name in ('_preview_noise_scale', '_preview_sky_ref'):
        setattr(eff_args, name, getattr(eff, name, None))
    # --remove-stars: the starless picture goes to the caller's preview (save_final_preview
    # reads eff_args), and the starless FITS takes the combined stack's header cards
    eff_args._starless_final = getattr(eff, '_starless_final', None)
    sl_path = getattr(eff, '_starless_linear_path', None)
    if sl_path and os.path.isfile(output_path):
        from src import fits_file as fits
        from src.postprocess import complete_starless_header
        complete_starless_header(sl_path, fits.getheader(output_path))
    return out


def _unit_interval(text: str) -> float:
    """argparse type: a float in [0, 1]."""
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number")
    if not 0.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError(f"{v:g} is outside 0-1")
    return v


def _look_file(text: str) -> str:
    """argparse type: a look file that can be read, so a wrong one does not cost a run. Its full
    path: the run's saved settings hold it, and ``--from-stack`` may read them in another folder."""
    from src.stretch_editor import read_look
    try:
        read_look(text)
    except OSError as e:
        raise argparse.ArgumentTypeError(f"{text}: {e.strerror or e}")
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"{text}: {e}")
    return os.path.abspath(text)


# Per-run cache of frame discovery (process_directory sets it): the session scan, the
# rotation prediction, the pooling and each target used to read every folder's headers
# again, and the calibration library was re-read once per target.
_DISCOVERY_CACHE: Optional[dict] = None


def _discover(d: str) -> dict:
    """``discover_frames(d)``, once per folder per run; a fresh copy of the lists each
    call (callers extend and filter them)."""
    if _DISCOVERY_CACHE is None:
        return discover_frames(d)
    key = os.path.normcase(os.path.abspath(d))
    if key not in _DISCOVERY_CACHE:
        _DISCOVERY_CACHE[key] = discover_frames(d)
    return {k: list(v) for k, v in _DISCOVERY_CACHE[key].items()}


def _load_calibration_dir(args: argparse.Namespace, explicit: bool = True,
                          auto: bool = True) -> dict:
    """Discover calibration frames from --cal-dir (``explicit``) and from the calibration
    folders ``process_directory`` found beside the sessions (``auto``,
    ``args._auto_cal_dirs``), each with its type subfolders (``bias/``, ``dark/``, ``flat/``).

    Returns a dict with keys 'dark', 'flat', 'bias' containing FrameInfo lists.
    """
    from src.frame_discovery import discover_calibration_tree, unique_frames
    extra: dict = {'dark': [], 'flat': [], 'bias': []}
    dirs = []
    cal_dir = getattr(args, 'cal_dir', None) if explicit else None
    if cal_dir:
        if os.path.isdir(cal_dir):
            dirs.append(cal_dir)
        else:
            safe_print(f'  WARNING: --cal-dir path does not exist: {cal_dir}')
    if auto:
        dirs += [d for d in (getattr(args, '_auto_cal_dirs', None) or []) if d not in dirs]
    key = ('calibration',) + tuple(os.path.normcase(os.path.abspath(d)) for d in dirs)
    if _DISCOVERY_CACHE is not None and key in _DISCOVERY_CACHE:
        return {k: list(v) for k, v in _DISCOVERY_CACHE[key].items()}
    for d in dirs:
        discovered = discover_calibration_tree(d)
        for ftype in ('dark', 'flat', 'bias'):
            found = discovered.get(ftype, [])
            extra[ftype].extend(found)
            if found:
                safe_print(f"  Calibration library: {len(found)} {ftype} frames from {d}")
    extra = {k: unique_frames(v) for k, v in extra.items()}
    if _DISCOVERY_CACHE is not None:
        _DISCOVERY_CACHE[key] = extra
        return {k: list(v) for k, v in extra.items()}
    return extra


def _effective_count(frames) -> int:
    """Frames a set of calibration files stands for: a pre-averaged library master
    (DWARF ``..._stack_20``, any ``NCOMBINE``) counts as its NCOMBINE frames."""
    return sum(max(1, _combined_count(getattr(f, 'header', None) or {})) for f in frames)


def _add_calibration(frames: dict, args: argparse.Namespace) -> None:
    """Add --cal-dir's frames to ``frames`` (a supplement, as its help says), and a
    calibration library found beside the sessions only for a type the session has none
    of: a night's own flats are not averaged with another night's."""
    explicit = _load_calibration_dir(args, auto=False)
    library = _load_calibration_dir(args, explicit=False)
    for ftype in ('dark', 'flat', 'bias'):
        own = frames.get(ftype, []) + explicit[ftype]
        if own and library[ftype]:
            safe_print(f"  Calibration library: its {len(library[ftype])} {ftype} frame(s) not "
                       f"used -- this session has its own")
        frames[ftype] = unique_frames(own or library[ftype])


def _flat_smooth_sigma(n_flat: int) -> float:
    """Per-Bayer-plane Gaussian sigma applied to the master flat.

    Averaging n frames already cuts the pixel noise by sqrt(n), so the blur shrinks with n.
    A single file is the exception: it is normally a pre-averaged library master (Origin ships
    one), not one noisy frame, and the n == 1 value of the rule (15 px) wipes out its real
    pixel-response pattern -- ``Config.FLAT_SINGLE_MASTER_SIGMA`` keeps it.
    """
    if n_flat <= 1:
        return Config.FLAT_SINGLE_MASTER_SIGMA
    return max(1, 15 // max(1, int(np.sqrt(n_flat))))


def _fill_hot_pixels_in_dark(dark: np.ndarray, hot_map: np.ndarray, frames: dict) -> np.ndarray:
    """The master dark with its hot pixels filled from their neighbours, before it is
    blurred (``_build_masters``). The lights' hot pixels are replaced through the same map,
    so the dark's value there is never subtracted; blurred in place, though, each one spread
    into its neighbours. On a Canon EOS 40D (about 1,000 hot pixels near 14,700 ADU, a
    sigma-5 blur for 18 darks) that subtracted a disc of up to ~90 ADU around every hot
    pixel of every light, and the discs walked into dark curved streaks across the stack."""
    from src.debayer import apply_hot_pixel_map_bayer, apply_hot_pixel_map_mono
    from src.io_fits import mono_reason
    if dark.ndim != 2 or hot_map.shape != dark.shape:
        return dark
    lights = frames.get('light') or []
    mono = bool(lights) and bool(mono_reason(lights[0].header))
    filled = (apply_hot_pixel_map_mono(dark, hot_map) if mono
              else apply_hot_pixel_map_bayer(dark, hot_map))
    return np.asarray(filled, dtype=np.float32)


_LINE_STRUCTURE_SIGMAS = 5.0


def _line_structure(master: np.ndarray, sigma: float) -> np.ndarray:
    """The sharp row and column offsets of a 2-D master: rows (columns) whose median stands
    more than ``_LINE_STRUCTURE_SIGMAS`` robust sigmas off a running median of its
    neighbours, as offsets broadcast to the master's shape (zero elsewhere).

    A row median averages thousands of pixels, so these offsets need no smoothing, and
    smoothed with the rest they spread: a Canon EOS 40D's last sensor rows read ~15,000 and
    ~1,500 ADU in every frame, and the sigma-5 dark blur carried them ~20 rows up the master
    dark, which then took up to 2,000 ADU too much out of the bottom of every light."""
    from scipy.ndimage import median_filter
    out = np.zeros(master.shape, dtype=np.float32)
    size = 2 * int(math.ceil(2 * sigma)) + 1
    px_sigma = 1.4826 * float(np.median(np.abs(master - np.median(master))))
    for axis in (1, 0):                       # row profile, then column profile
        prof = np.median(master, axis=axis).astype(np.float64)
        # 'reflect', not 'nearest': padding with copies of a bright edge row would make the
        # edge its own neighbourhood
        dev = prof - median_filter(prof, size=size, mode='reflect')
        absdev = np.abs(dev - np.median(dev))
        mad = 1.4826 * float(np.median(absdev))
        if mad <= 0:      # integer data: most rows' medians equal their neighbours' exactly
            mad = 1.2533 * float(np.mean(np.sort(absdev)[: max(1, int(0.9 * absdev.size))]))
        # a median of n pixels has ~1.25 sigma / sqrt(n) noise
        mad = max(mad, 1.25 * px_sigma / math.sqrt(master.shape[axis]))
        if not np.isfinite(mad):
            continue
        if mad <= 0:      # a perfectly flat profile: any offset is a line
            mad = 1e-6 * max(1.0, float(np.max(np.abs(prof))))
        keep = np.where(np.abs(dev) > _LINE_STRUCTURE_SIGMAS * mad, dev, 0.0).astype(np.float32)
        out += keep[:, None] if axis == 1 else keep[None, :]
    return out


def _report_bayer_pattern(frames: dict) -> str:
    """The Bayer pattern the calibration report names the flat's channels by: the first
    light's (else flat's) ``BAYERPAT``, RGGB when neither says."""
    for kind in ('light', 'flat'):
        for f in (frames.get(kind) or [])[:1]:
            try:
                p = str(f.header.get('BAYERPAT') or f.header.get('COLORTYP') or '').strip().upper()
            except Exception:
                _log.debug("_report_bayer_pattern: no header", exc_info=True)
                continue
            if len(p) == 4 and set(p) <= set('RGB') and p.count('G') == 2:
                return p
    return 'RGGB'


def _flat_channel_ratios(flat: np.ndarray, flat_med: float, pattern: str) -> list:
    """``[(label, ratio)]`` in R, G1, G2, B order: each colour plane's median over the
    flat's. *pattern* (RGGB, GBRG, GRBG, BGGR) says which 2x2 position holds which colour;
    the report used to read every flat as RGGB, so a Mark II (GBRG) flat's blue plane was
    printed as G1."""
    pattern = pattern if len(pattern) == 4 else 'RGGB'
    offsets = [(0, 0), (0, 1), (1, 0), (1, 1)]
    by_label = {}
    g = 0
    for (r_off, c_off), colour in zip(offsets, pattern):
        if colour == 'G':
            g += 1
            label = f'G{g}'
        else:
            label = colour
        ch_med = float(np.median(flat[r_off::2, c_off::2][::2, ::2]))
        by_label[label] = ch_med / flat_med
    return [(lbl, by_label[lbl]) for lbl in ('R', 'G1', 'G2', 'B') if lbl in by_label]


def _smooth_master(master: np.ndarray, sigma: float, hot_map: "np.ndarray | None" = None,
                   frames: "dict | None" = None) -> np.ndarray:
    """A master bias or dark Gaussian-blurred by *sigma* to lower its noise, without
    spreading what is sharp in it: its row and column offsets (``_line_structure``) are put
    back unblurred, and the pixels of *hot_map* are filled from their neighbours first
    (``_fill_hot_pixels_in_dark``)."""
    master = master.astype(np.float32)
    if master.ndim != 2:
        return _gaussian_blur(master, sigma)
    lines = _line_structure(master, sigma)
    rest = master - lines
    if hot_map is not None:
        rest = _fill_hot_pixels_in_dark(rest, hot_map, frames or {})
    return (_gaussian_blur(rest, sigma) + lines).astype(np.float32)


def _build_masters(frames: dict, stats: "ProcessingStats | None" = None,
                   args: "argparse.Namespace | None" = None) -> dict:
    """Build, filter, and smooth master bias/dark/flat from the frame lists in *frames*.

    Mutates ``frames['dark']`` and ``frames['flat']`` in-place via
    ``select_matching_darks`` / ``select_matching_flats`` so the caller sees
    the filtered counts.  Returns a fully populated ``masters`` dict.

    Also loads ``masters['vignette']`` from ``args.vignette_map`` when given
    (single spot so single-folder, pooled-session, and --live all pick it up).
    """
    lights = frames.get('light', [])
    cal_needed = frames.get('dark') or frames.get('flat') or frames.get('bias')
    # Timed unconditionally (not just when cal_needed): --flat-from-lights
    # builds a synthetic flat from *light* frames when no real flat/dark/bias
    # exist at all, so cal_needed is False on exactly that path -- gating the
    # timer on it meant the slowest thing this function can do (a robust_pca
    # decomposition of sampled lights) was invisible to stats.calibration_time
    # and fell into the caller's opaque "Other" bucket instead.
    _build_start = time.time()
    if cal_needed:
        safe_print("\nCreating master calibration frames...")

    # master_method defaults to 'median' and is opt-in only for 'robust_pca' at
    # real scale -- an early benchmark on a synthetic 2000x3000x3 (RGB-shaped,
    # P=18M) array at N=20 gave 2910s pre-optimization, 1264s/~21min after
    # src/robust_pca.py's Gram-matrix-trick SVD; that shape is larger than any
    # real calibration frame here (this camera's raw mono FITS are
    # 2048x3056, P=6.26M, no x3), so it overstated the real cost. Direct
    # measurement on real mono frames is what actually sets
    # ROBUST_PCA_AUTO_MAX_FRAMES now -- see that constant's comment in
    # src/models.py for the current real numbers by N. Below the threshold,
    # cost is judged a reasonable --auto default -- gated per calibration
    # type (bias/dark/flat counts often differ) below, not globally, so one
    # small type doesn't drag a large one into robust_pca too.
    master_method = getattr(args, 'master_method', 'median') or 'median'
    _auto_master = (getattr(args, 'auto', False)
                    and master_method == 'median'
                    and 'master_method' not in getattr(args, '_explicit_cli_dests', set()))

    def _method_for(n_frames: int) -> str:
        if (_auto_master and Config.ROBUST_PCA_MIN_FRAMES <= n_frames
                <= Config.ROBUST_PCA_AUTO_MAX_FRAMES):
            return 'robust_pca'
        return master_method

    masters: dict = {}

    def _method_tag(method: str) -> str:
        # Auto-upgrade to robust_pca is a silent behavior change (slower,
        # heavier on memory) unless the run output actually says it happened.
        return f" ({method})" if method != 'median' else ""

    def _master(kind: str, method: str) -> Optional[np.ndarray]:
        # Without the files make_master left out: the frame count sets the smoothing, and
        # the first dark's header the exposure
        left_out: List[FrameInfo] = []
        master = make_master(frames[kind], method=method, left_out=left_out)
        if left_out:
            bad = {id(f) for f in left_out}
            frames[kind] = [f for f in frames[kind] if id(f) not in bad]
        return master

    if frames.get('bias'):
        frames['bias'] = select_matching_bias(lights, frames['bias'])
    if frames.get('bias'):
        _bias_method = _method_for(len(frames['bias']))
        masters['bias'] = _master('bias', _bias_method)
        if masters['bias'] is not None:
            safe_print(f"  ✓ Master bias:  {len(frames['bias'])} frames -> "
                       f"{masters['bias'].shape[0]}×{masters['bias'].shape[1]}"
                       f"{_method_tag(_bias_method)}")
    else:
        masters['bias'] = None

    _dark_from_model = False
    _dark_model_exposure = None
    if frames.get('dark'):
        # the temperature model groups darks by exposure only, and select_matching_darks
        # (the setting check) runs only without it: a library with darks at several gains
        # (DWARF) was fitted across them
        # (prefer_common: with the lights' setting absent, still one setting, not all)
        frames['dark'] = select_by_setting(lights, frames['dark'], prefer_common=True)
        frames['dark'] = drop_raw_darks_of_another_setting(lights, frames['dark'])
        _use_dark_model = getattr(args, 'dark_temp_model', False)
        if not _use_dark_model and getattr(args, 'auto', False) and \
                'dark_temp_model' not in getattr(args, '_explicit_cli_dests', set()):
            # Only attempt (and print about) this when the library already
            # has enough temperature spread to plausibly work -- a cheap
            # header-only peek, so the common single-session/single-
            # temperature dark library doesn't get a noisy "unavailable,
            # falling back" message on every --auto run.
            from src.dark_temp_model import _frame_temp as _peek_temp
            _n_distinct = len(set(round(t, 1) for t in
                                  (_peek_temp(f) for f in frames['dark']) if t is not None))
            _use_dark_model = _n_distinct >= 3
        if _use_dark_model:
            from src.dark_temp_model import (
                _frame_temp,
                build_dark_temperature_model,
                model_unusable_reason,
                sample_dark_at_temperature,
                sample_unusable_reason,
            )
            from src.frame_discovery import _frame_exptime
            light_temps = [t for t in (_frame_temp(f) for f in lights) if t is not None]
            target_temp = sum(light_temps) / len(light_temps) if light_temps else None
            _light_exps = []
            for _lf in lights:
                try:
                    _le = _frame_exptime(_lf)
                except Exception:
                    _le = None
                if _le:
                    _light_exps.append(_le)
            _light_exp = float(np.median(_light_exps)) if _light_exps else None
            model = (build_dark_temperature_model(frames['dark'], light_exposure=_light_exp)
                     if target_temp is not None else None)
            _model_dark = None
            if model is not None:
                _why = model_unusable_reason(model, target_temp)
                if _why is None:
                    _model_dark = sample_dark_at_temperature(model, target_temp)
                    _why = sample_unusable_reason(model, _model_dark)
                if _why is not None:
                    safe_print(f"  Dark temperature model not used: {_why} -- falling back to "
                               "nearest-match selection")
                    model = None
            if model is not None:
                masters['dark'] = _model_dark
                _dark_model_exposure = model.get('exposure')
                _dark_from_model = True
                safe_print(f"  ✓ Master dark:  temperature model from {model['n_frames']} "
                           f"frames ({model['n_temps']} distinct temps, degree="
                           f"{model['degree']}) evaluated at {target_temp:.1f}°C -> "
                           f"{masters['dark'].shape[0]}×{masters['dark'].shape[1]}")
            else:
                safe_print("  Dark temperature model unavailable (too few distinct "
                           "temperatures/frames) -- falling back to nearest-match selection")
        if not _dark_from_model:
            frames['dark'] = select_matching_darks(lights, frames['dark'])
            _dark_method = _method_for(len(frames['dark']))
            masters['dark'] = _master('dark', _dark_method)
            if masters['dark'] is not None:
                safe_print(f"  ✓ Master dark:  {len(frames['dark'])} frames -> "
                           f"{masters['dark'].shape[0]}×{masters['dark'].shape[1]}"
                           f"{_method_tag(_dark_method)}")
    else:
        masters['dark'] = None

    if frames.get('flat'):
        frames['flat'] = select_matching_flats(lights, frames['flat'])
        _flat_method = _method_for(len(frames['flat']))
        masters['flat'] = _master('flat', _flat_method)
        if masters['flat'] is not None:
            safe_print(f"  ✓ Master flat:  {len(frames['flat'])} frames -> "
                       f"{masters['flat'].shape[0]}×{masters['flat'].shape[1]}"
                       f"{_method_tag(_flat_method)}")
        _flat_rots = []
        for _ff in frames['flat']:
            for _rkey in ('ROTATANG', 'ROTANGLE', 'POSANGLE', 'PA', 'ANGLE', 'ROTATOR'):
                _rval = _ff.header.get(_rkey)
                if _rval is not None:
                    try:
                        _flat_rots.append(float(_rval))
                        break
                    except (TypeError, ValueError):
                        pass
        if _flat_rots:
            masters['flat_rotation'] = float(np.median(_flat_rots))
    else:
        masters['flat'] = None
        # Opt-in only. --auto used to turn it on whenever a session had no flats
        # (every Seestar session): the target leaks into the low-rank "flat" unless it
        # moves well across the sensor, and dividing by it removed ~95% of M31's disk
        # (S50 Pro, EQ mode) and 64-90% of M101's outer light (S50, 13 deg of field
        # rotation) for a 0.2 ADU flatter sky that DBE gets anyway.
        if getattr(args, 'flat_from_lights', False) and len(lights) >= Config.ROBUST_PCA_MIN_FRAMES:
            # Cap the sample: cost is O(N^2 x pixels), and more frames past a
            # modest count buys little extra low-rank/sparse separation quality.
            sample = lights[:: max(1, len(lights) // Config.ROBUST_PCA_AUTO_MAX_FRAMES)]
            sample = sample[:Config.ROBUST_PCA_AUTO_MAX_FRAMES]
            safe_print(f"  No flat frames found -- deriving a synthetic flat from "
                       f"{len(sample)} light frames (--flat-from-lights)...")
            synthetic_flat = make_master(sample, method='robust_pca',
                                         downsample=Config.FLAT_FROM_LIGHTS_DOWNSAMPLE)
            if synthetic_flat is not None:
                masters['flat'] = synthetic_flat
                safe_print(f"  ✓ Master flat:  {len(sample)} light frames (synthetic) -> "
                           f"{synthetic_flat.shape[0]}×{synthetic_flat.shape[1]} (robust_pca, "
                           f"{Config.FLAT_FROM_LIGHTS_DOWNSAMPLE}x downsampled decomposition)")
            else:
                safe_print("  Synthetic flat-from-lights failed (too few usable frames) "
                           "-- proceeding without a flat")

    masters['hot_pixel_map'] = None
    if masters.get('dark') is not None:
        hot_map = build_hot_pixel_map(masters['dark'])
        n_hot = int(np.sum(hot_map))
        if n_hot > 0:
            masters['hot_pixel_map'] = hot_map
            safe_print(f"  ✓ Hot pixel map: {n_hot} pixels from dark frame")

    if masters.get('bias') is not None:
        # the calibration report's pedestal and noise: of the master as stacked, since the
        # smoothing below takes its pixel noise away (a 9-frame Origin Mark II master with
        # 28 ADU of noise read 1.0 ADU after it)
        _b3 = np.asarray(masters['bias'])[::3, ::3].astype(np.float32)
        masters['bias_report'] = (float(np.median(_b3)), float(np.std(_b3)))
        n_bias = _effective_count(frames['bias'])
        sigma_b = max(1, 30 // max(1, int(np.sqrt(n_bias))))
        masters['bias'] = _smooth_master(masters['bias'], sigma_b)
    if masters.get('dark') is not None:
        n_dark = _effective_count(frames['dark'])
        sigma_d = max(1, 20 // max(1, int(np.sqrt(n_dark))))
        masters['dark'] = _smooth_master(masters['dark'], sigma_d,
                                         masters['hot_pixel_map'], frames)
    if masters.get('flat') is not None:
        # a single file keeps the pre-averaged-master rule; several count their NCOMBINE
        n_flat = len(frames['flat'])
        sigma_f = _flat_smooth_sigma(n_flat if n_flat <= 1 else _effective_count(frames['flat']))
        flat_raw = masters['flat'].astype(np.float32)
        _hdrs = [f.header for k in ('light', 'flat') for f in (frames.get(k) or [])[:1]]
        if flat_raw.ndim == 2 and any(mono_reason(h) for h in _hdrs):
            # a monochrome flat has no colour planes to smooth separately
            flat_raw = _gaussian_blur(flat_raw, sigma_f)
        else:
            for r_off, c_off in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                ch = flat_raw[r_off::2, c_off::2]
                flat_raw[r_off::2, c_off::2] = _gaussian_blur(ch, sigma_f)
        masters['flat'] = flat_raw

    masters['dark_exptime'] = None
    if frames.get('dark'):
        if _dark_from_model and _dark_model_exposure:
            # the model was fitted to darks of one exposure; frames['dark'][0] may be another
            masters['dark_exptime'] = float(_dark_model_exposure)
        else:
            try:
                masters['dark_exptime'] = float(
                    frames['dark'][0].header.get('EXPTIME', 0) or 0) or None
            except Exception as e:
                safe_print(f"  WARNING: Could not read dark EXPTIME ({e}) — dark scaling disabled")
        _note_dark_scaling(frames, masters['dark_exptime'])
        _warn_dark_iso_mismatch(frames)
        _reconcile_dark_pedestal(masters)
        _guard_dark_calibration(masters, lights)

    # Photon-transfer gain / read-noise from raw bias+flat pairs, for the
    # Poisson term in --photometry. Only when photometry is requested and no
    # gain was given explicitly.
    _want_phot = args is not None and (getattr(args, 'photometry', False)
                                       or getattr(args, 'photometry_timeseries', False))
    _bias_list = frames.get('bias') or []
    _flat_list = frames.get('flat') or []
    if (_want_phot and getattr(args, 'photometry_gain', None) is None
            and len(_bias_list) >= 2 and len(_flat_list) >= 2):
        try:
            from src.gain_ptc import estimate_gain_ptc
            _bp = [f.path for f in _bias_list[:2]]
            _fp = [f.path for f in _flat_list[:2]]
            _g, _rn = estimate_gain_ptc(_bp, _fp)
            if _g:
                args._ptc_gain_e_per_adu = _g
                safe_print(f"  ✓ PTC gain: {_g:.3f} e-/ADU, "
                           f"read noise {_rn:.2f} e- (from bias+flat pairs)")
            else:
                safe_print("  PTC gain: estimate failed (frames not suitable) "
                           "-- photometry Poisson term will use the header gain if any")
        except Exception as _e:
            safe_print(f"  PTC gain: skipped ({_e})")

    masters['vignette'] = None
    vignette_path = getattr(args, 'vignette_map', None) if args is not None else None
    if vignette_path:
        from src.vignette_calib import load_vignette_map
        vmap = load_vignette_map(vignette_path)
        if vmap is not None:
            masters['vignette'] = vmap
            safe_print(f"  ✓ Vignette map: {os.path.basename(vignette_path)} "
                       f"({vmap.shape[1]}×{vmap.shape[0]})")

    masters['vignette_frac'] = None
    # --learned-vignette: on when asked, and with the auto advisor unless --no-learned-vignette
    _lv = getattr(args, 'learned_vignette', None) if args is not None else None
    _lv_auto = _lv is None and args is not None and getattr(args, 'auto', False)
    if _lv or _lv_auto:
        try:
            from src.vignette_learn import prepare as _learned_vignette
            _learned_vignette(frames, masters, args, quiet=_lv_auto)
        except Exception as _e:
            masters['vignette_frac'] = None
            safe_print(f"  Learned vignette: skipped ({_e})")

    if stats is not None:
        stats.calibration_time = time.time() - _build_start

    _drop_mismatched_masters(masters, frames)
    masters['dark_from_temp_model'] = _dark_from_model
    from src.dark_scale import apply_session_dark_scale, dark_gain_ratio
    masters['dark_gain_ratio'] = dark_gain_ratio(lights, frames.get('dark') or [])
    apply_session_dark_scale(masters, lights, args)
    return masters


_MASTER_CROP_MAX_DIFF = 128   # px per axis: beyond this a centred guess is not "small"


def _origin_of(hdr) -> tuple:
    """``(x, y)`` sensor origin from XORGSUBF/YORGSUBF, or None when absent/invalid."""
    try:
        x, y = hdr.get('XORGSUBF'), hdr.get('YORGSUBF')
        if x is None or y is None:
            return None
        return int(round(float(x))), int(round(float(y)))
    except (TypeError, ValueError):
        return None


def _bin_of(hdr):
    try:
        x, y = hdr.get('XBINNING'), hdr.get('YBINNING')
        if x is None and y is None:
            return None
        return int(x or y), int(y or x)
    except (TypeError, ValueError):
        return None


def _plan_master_crop(cal_shape, light_hw, light_hdr, cal_hdr):
    """Decide how to fit a larger master to the lights.

    Returns ``(y0, x0, how)`` for a safe crop, or ``(None, None, reason)`` when the
    master cannot be used (``reason`` completes "... because ..."). Conservative:
    same binning, the lights strictly inside the master, and an even offset (keeps
    the Bayer phase) that is either given by XORGSUBF/YORGSUBF or a small,
    symmetric centred difference.
    """
    mh, mw = cal_shape[0], cal_shape[1]
    lh, lw = light_hw
    lb, cb = _bin_of(light_hdr), _bin_of(cal_hdr) if cal_hdr is not None else None
    if lb and cb and lb != cb:
        return None, None, (f"binning differs (master {cb[0]}x{cb[1]}, "
                            f"lights {lb[0]}x{lb[1]})")
    if mh % lh == 0 and mw % lw == 0 and mh // lh == mw // lw and mh > lh:
        return None, None, (f"the master is exactly {mh // lh}x the lights' size, which "
                            f"looks like a binning mismatch, not a crop")
    if lh % mh == 0 and lw % mw == 0 and lh // mh == lw // mw and lh > mh:
        return None, None, (f"the lights are exactly {lh // mh}x the master's size, which "
                            f"looks like a binning mismatch")
    if mh < lh or mw < lw:
        return None, None, "the master is smaller than the lights"
    lo = _origin_of(light_hdr)
    if lo is not None:
        co = _origin_of(cal_hdr) if cal_hdr is not None else None
        co = co or (0, 0)
        x0, y0 = lo[0] - co[0], lo[1] - co[1]
        how = f"header offset ({x0}, {y0})"
    else:
        dh, dw = mh - lh, mw - lw
        if dh % 2 or dw % 2 or dh > _MASTER_CROP_MAX_DIFF or dw > _MASTER_CROP_MAX_DIFF:
            return None, None, ("the size difference is not small and symmetric and "
                                "the lights carry no XORGSUBF/YORGSUBF offset")
        x0, y0 = dw // 2, dh // 2
        how = f"centred ({x0}, {y0})"
    if x0 < 0 or y0 < 0 or y0 + lh > mh or x0 + lw > mw:
        return None, None, "the lights' offset falls outside the master"
    if x0 % 2 or y0 % 2:
        return None, None, "the crop offset is odd, which would shift the Bayer phase"
    return y0, x0, how


def _drop_mismatched_masters(masters: dict, frames: dict) -> list:
    """Fit or disable bias/dark/flat masters whose shape differs from the lights.

    A larger master that the lights sit inside is cropped when that is safe (see
    ``_plan_master_crop``); anything else (binning mismatch, smaller master,
    unknown offset) is disabled (set to None) with the reason. Phase 1 skips a
    mismatched master per frame without a word, so this is the one place it is
    reported: once per master kind per call, in the parent process (never in pool
    workers). The first light's ``NAXIS1``/``NAXIS2`` give the light shape.
    Returns the names of the masters that were disabled.
    """
    lights = frames.get('light') or []
    if not lights:
        return []
    hdr = lights[0].header
    light_h, light_w = hdr.get('NAXIS2'), hdr.get('NAXIS1')
    if not (light_h and light_w):
        return []
    dropped = []
    for cal_name in ('bias', 'dark', 'flat'):
        cal = masters.get(cal_name)
        if cal is None:
            continue
        if cal.shape[0] != light_h or cal.shape[1] != light_w:
            cal_frames = frames.get(cal_name) or []
            cal_hdr = cal_frames[0].header if cal_frames else None
            y0, x0, how = _plan_master_crop(cal.shape, (light_h, light_w), hdr, cal_hdr)
            if y0 is not None:
                masters[cal_name] = np.ascontiguousarray(
                    cal[y0:y0 + light_h, x0:x0 + light_w])
                safe_print(f"  {cal_name} master {cal.shape[1]}×{cal.shape[0]} cropped to the "
                           f"lights' {light_w}×{light_h} ({how})")
                continue
            safe_print(f"  ⚠ WARNING: {cal_name} master ignored: its dimensions "
                       f"{cal.shape[1]}×{cal.shape[0]} don't match the lights "
                       f"{light_w}×{light_h} ({how}) — disabling {cal_name} calibration")
            masters[cal_name] = None
            dropped.append(cal_name)
    return dropped


def _run_combined_sessions(subdirs: list, output: str, args: argparse.Namespace) -> None:
    """Pool all light frames from multiple session subfolders into one unified stack.

    Each subfolder's calibration frames are aggregated together to build
    stronger master frames. All lights are passed to a single stack_target
    call so registration, sigma-clip rejection, and post-processing operate
    across the full multi-night dataset at once.
    """
    overall_start = time.time()
    stats = ProcessingStats()

    combined: dict = {'light': [], 'dark': [], 'flat': [], 'bias': [], 'skip': []}
    _session_bayers: dict = {}  # subfolder -> bayer pattern used by its lights
    for d in sorted(subdirs):
        sub = _discover(d)
        for ftype in combined:
            combined[ftype].extend(sub.get(ftype, []))
        # Determine bayer pattern for this subfolder's lights
        lights_here = sub.get('light', [])
        if lights_here:
            from src.session_info import _INFO_FILENAMES, load_session_info
            si = load_session_info(d)
            session_bayer = si.bayer if si else None
            patterns = set()
            for f in lights_here:
                p = f.header.get('BAYERPAT') or f.header.get('COLORTYP') or session_bayer
                if p:
                    patterns.add(p.upper())
            if patterns:
                _session_bayers[session_name(d)] = patterns

    # Warn if different sessions use different bayer patterns
    all_patterns = set(p for ps in _session_bayers.values() for p in ps)
    if len(all_patterns) > 1:
        safe_print(
            "\n  ⚠ WARNING: Bayer pattern mismatch across sessions — "
            "frames will be debayered with their individual BAYERPAT header if present, "
            "but sessions without a BAYERPAT header will use the first session's pattern."
        )
        for name, patterns in sorted(_session_bayers.items()):
            safe_print(f"    {name}: {', '.join(sorted(patterns))}")
        safe_print(
            "  ⚠ Mixing cameras with different Bayer patterns in a combined stack "
            "will produce incorrect colours in frames that lack a BAYERPAT header."
        )

    _add_calibration(combined, args)

    n_lights = len(combined['light'])
    n_sessions = len(subdirs)
    _mixed = differing_settings(combined['light'])
    if _mixed:
        safe_print(f"  ⚠ WARNING: pooled lights differ in {', '.join(_mixed)} -- they cannot "
                   f"be stacked together; use --hierarchical to stack each session "
                   f"separately")
    safe_print(f"  Pooled {n_lights} lights from {n_sessions} sessions "
              f"({len(combined['dark'])} darks, {len(combined['flat'])} flats, "
              f"{len(combined['bias'])} bias)")

    if not n_lights:
        safe_print('  ERROR: No light frames found across sessions')
        raise SystemExit('No light frames found')

    if getattr(args, 'dry_run', False):
        safe_print("\n  --- DRY RUN ---")
        safe_print(f"  Light frames: {n_lights} pooled from {n_sessions} sessions")
        safe_print(f"  Stack method: {args.stack_method}")
        return

    # Sessions shot through different filters (a mono camera's Ha/, OIII/ and SII/
    # folders, or one filter per night) must not be pooled into one average: each
    # filter is stacked from every session's lights of that filter
    filter_groups = group_lights_by_filter(combined['light'])
    if len(filter_groups) > 1 and not getattr(args, 'health_check', False):
        safe_print(f"  Mode: Split by filter ({len(filter_groups)} filters: "
                   f"{', '.join(sorted(filter_groups))}) -- pooling each filter's lights "
                   f"from every session")
        from src.session_info import _INFO_FILENAMES
        _in = next((d for d in sorted(subdirs)
                    if any(os.path.isfile(os.path.join(d, f)) for f in _INFO_FILENAMES)),
                   sorted(subdirs)[0])
        if not _stack_filter_groups(combined, filter_groups, _in, output, args):
            _no_stack_made([session_name(d) for d in sorted(subdirs)])
        safe_print(f"\n  Total elapsed: {format_time(time.time() - overall_start)}")
        return

    masters = _build_masters(combined, stats, args)

    if getattr(args, 'health_check', False):
        print_header("HEALTH CHECK", "=")
        run_health_check(combined, masters)
        return

    # Use the first subfolder that has an info.json so pipeline can populate
    # the FITS header with session metadata (bayer pattern, WCS, target name).
    from src.session_info import _INFO_FILENAMES
    args._input_directory = next(
        (d for d in sorted(subdirs)
         if any(os.path.isfile(os.path.join(d, f)) for f in _INFO_FILENAMES)),
        sorted(subdirs)[0],  # fall back to first subfolder even if no info.json
    )

    all_frames = [f for ftype in combined.values() for f in (ftype if isinstance(ftype, list) else [])]
    if not stack_target(all_frames, output, args, masters, stats):
        _no_stack_made([session_name(d) for d in sorted(subdirs)])
    save_effective_config(args, output)
    safe_print(f"\n  Total elapsed: {format_time(time.time() - overall_start)}")


# Field rotation above this much between sessions makes pooling their frames
# into one stack expensive. The common crop keeps only what every frame
# covers, so a rotation of `r` degrees costs roughly radians(r) *
# half-diagonal pixels off each edge -- about 94 px at 3 degrees on a typical
# sensor, and it grows linearly. Below this, pooling is simpler and gives the
# rejection statistics one deep stack provides; above it, stacking each
# session separately and merging with rotation awareness keeps far more field.
_ROTATION_SPLIT_THRESHOLD_DEG = 3.0




def _measured_rotation_spread(subdirs: List[str]) -> Optional[float]:
    """Avoidable field rotation from the frames' own plate-solved orientation
    (``CROTA2`` on the first and last light of each session), or None unless
    every session has it.

    Preferred over the parallactic-angle model below, which on every Origin
    session on the development machine (28 of them) predicted far more
    rotation than the frames show: two Whirlpool nights predicted 27 deg
    apart were 0.7-1.2 deg apart by star matching and by ``CROTA2`` (5.87 vs
    6.57-7.02), and a 2 h session turned 0.45 deg. The default path then split
    sessions that pool with almost no crop loss. A real rotation shows up in
    ``CROTA2`` too, so this stays right where the model is right.
    """
    angles: List[float] = []
    per_session: List[float] = []
    ref: Optional[float] = None
    for d in subdirs:
        try:
            lights = sorted(_discover(d).get('light', []), key=lambda f: f.path)
        except Exception:
            return None
        if not lights:
            return None
        session: List[float] = []
        for fi in (lights[0], lights[-1]):
            try:
                a = float((fi.header or {}).get('CROTA2'))
            except (TypeError, ValueError):
                return None
            if not math.isfinite(a):
                return None
            if ref is None:
                ref = a
            # unwrap onto the first angle's branch (359.6 and 6.0 are 6.4 apart)
            session.append(ref + ((a - ref + 180.0) % 360.0 - 180.0))
        angles.extend(session)
        per_session.append(max(session) - min(session))
    if not angles:
        return None
    total = max(angles) - min(angles)
    return max(0.0, total - max(per_session))


def _predict_rotation_spread(subdirs: List[str]) -> Optional[float]:
    """Field rotation spanned by a set of sessions, in degrees, or None.

    Reads metadata only -- each session's info.json for the target and site,
    and the first/last light header for the times -- so it can run before any
    stacking decision is made. Not free, though: ``discover_frames`` opens
    and classifies every header in each subfolder. The light headers it
    returns are reused below rather than re-opened.

    On an alt-az mount the field rotates as the target tracks, by the change
    in parallactic angle. Pooling frames from sessions at different hour
    angles therefore throws away the corners: measured at 26.8 degrees across
    five real Lagoon sessions, about 860 px of corner displacement and 42% of
    the frame. When every session's lights carry a plate-solved ``CROTA2``,
    that measurement is used instead (``_measured_rotation_spread``: the
    model over-predicted by an order of magnitude on real Origin data).
    Returns None when the metadata needed isn't there, which is
    the caller's cue to keep the previous behaviour rather than guess; the
    specific reason goes to the debug log, and the caller says that the
    prediction could not be made.
    """
    from src.observing_geometry import parallactic_angle_deg
    from src.session_info import load_session_info

    def _give_up(d, why):
        _log.debug("rotation prediction unavailable for %s: %s", d, why)
        return None

    measured = _measured_rotation_spread(subdirs)
    if measured is not None:
        return measured

    angles: List[float] = []
    per_session: List[float] = []
    for d in subdirs:
        si = load_session_info(d)
        if si is None or not si.has_wcs or not si.has_gps:
            return _give_up(d, "no info.json with both a WCS solve and GPS")
        # Use the pipeline's own classifier, not a glob: a session directory
        # holds bias/dark/flat beside the lights, and a flat carries
        # DATE-OBS = '0-00-00T00:00:00', which would poison the time span.
        try:
            found = _discover(d)
        except Exception as exc:
            return _give_up(d, f"frame discovery failed ({exc})")
        lights = sorted(found.get('light', []), key=lambda f: f.path)
        if not lights:
            return _give_up(d, "no light frames")
        # discover_frames already read these headers (sidecar JSON merged in,
        # and for RAW/TIFF/XISF too, which fits.getheader could not open).
        h0, h1 = lights[0].header or {}, lights[-1].header or {}

        offset = str(h0.get('TIMEZONE', '') or '').strip()
        if offset and not TZ_OFFSET_RE.fullmatch(offset):
            return _give_up(d, f"TIMEZONE {offset!r} is not a +/-HHMM offset")

        ra, dec = math.degrees(si.ra_rad), math.degrees(si.dec_rad)
        session_angles: List[float] = []
        for hdr in (h0, h1):
            when = hdr.get('DATE-OBS')
            if not when:
                return _give_up(d, "a light frame has no DATE-OBS")
            pa = parallactic_angle_deg(ra, dec, si.latitude, si.longitude,
                                       str(when) + offset)
            if pa is None:
                return _give_up(d, f"could not evaluate DATE-OBS {when!r}{offset}")
            session_angles.append(pa)
        angles.extend(session_angles)
        per_session.append(max(session_angles) - min(session_angles))

    if not angles:
        return None
    total = max(angles) - min(angles)
    return max(0.0, total - max(per_session))


def _want_combine_sessions(args: argparse.Namespace,
                           subdirs: Optional[List[str]] = None) -> bool:
    """Pool every subfolder's lights into one stack, or stack them separately?

    Explicit flags always win: --mosaic needs per-subfolder panels, and
    --combine-sessions / --hierarchical mean what they say.

    Absent those, the choice is made from the data rather than from a guess
    about what users usually want. Pooling used to be the unconditional
    default on the reasoning that a multi-night directory is the common case
    -- but that is exactly the case where pooling is most expensive. On an
    alt-az mount the field rotates as the target tracks, so sessions at
    different hour angles are rotated relative to each other, and one common
    crop across all of them throws away the corners. Measured across five
    real Lagoon sessions: 26.8 degrees of rotation, 42% of the frame lost.
    Stacking each session separately and merging with rotation-aware
    registration keeps that area.

    So: predict the rotation from metadata alone (free), and split when it
    is large enough to matter. When the metadata is missing the previous
    behaviour stands -- an unreadable session should not silently change how
    the stack is built.
    """
    if getattr(args, 'mosaic', False):
        return False
    # Read the value, not just membership in _explicit_cli_dests. That set is
    # built from argv alone, so a --config file saying combine_sessions = true
    # was silently overridden by the heuristic below on replay. Both flags are
    # store_true with a False default and nothing else in src/ writes them, so
    # True can only mean the user asked -- on the command line or in a saved
    # config. (A saved config also records the *default* False; treating that
    # as a choice would pin every replayed run to split, so only True counts.)
    if getattr(args, 'combine_sessions', False):
        return True
    if getattr(args, 'hierarchical', False):
        return False

    if subdirs and len(subdirs) > 1:
        # Panels of a mosaic (the Origin's Mosaic Mode stacks each tile as a session)
        # cannot be pooled: their frames point at different sky.
        from src.mosaic import predict_mosaic
        _mz = predict_mosaic(subdirs)
        if _mz is not None:
            safe_print(f"  Sessions look like mosaic panels ({_mz['reason']}): stacking "
                       f"each and stitching. Pass --combine-sessions or --hierarchical "
                       f"to combine them as one field instead.")
            args.mosaic = True
            return False
        spread = _predict_rotation_spread(subdirs)
        if spread is None:
            # Without this line a session missing its info.json GPS/WCS gets
            # the old pooled behaviour with no sign the rotation check ran --
            # indistinguishable from the check being broken.
            from src.session_info import load_session_info
            if any(load_session_info(d) is not None for d in subdirs):
                safe_print("  Could not predict field rotation from session metadata "
                           "(needs info.json GPS + WCS and light DATE-OBS): pooling "
                           "into one stack. Pass --hierarchical to stack each "
                           "session separately.")
            else:
                # Seestar, DWARF and most capture apps write no info.json and no solved
                # angle: nothing is missing, there is just no prediction to make. The
                # pooled frames are aligned together, field rotation included.
                safe_print(f"  {len(subdirs)} sessions: pooling their frames into one stack "
                           f"(registration aligns them, field rotation included). Pass "
                           f"--hierarchical to stack each session separately and merge.")
        elif spread > _ROTATION_SPLIT_THRESHOLD_DEG:
            safe_print(f"  Sessions differ by {spread:.1f} deg of field rotation "
                       f"beyond what any one session spans "
                       f"(> {_ROTATION_SPLIT_THRESHOLD_DEG:g} deg): stacking each "
                       f"separately and merging, to avoid cropping the corners")
            return False
        else:
            safe_print(f"  Sessions differ by only {spread:.1f} deg of field "
                       f"rotation: pooling into one stack")
    return True


def _copy_arg_value(value):
    """Copy a mutable container; pass anything else through.

    The single home for the copy rule both halves of the per-target reset
    depend on. Aliasing instead of copying fails silently in two different
    ways, one per half: alias on snapshot and the first target's appends
    pollute the baseline itself, so every later restore replays the leak;
    alias on restore and each target appends to the one list the baseline
    holds.
    """
    return copy.copy(value) if isinstance(value, (list, dict, set)) else value


def _snapshot_args(args: argparse.Namespace) -> dict:
    """Capture the user's baseline settings before any target runs.

    Every target in a multi-target run shares one ``args``, and --auto mutates
    it in place. Settings the advisor *recomputes* per target self-correct;
    *accumulating* ones do not. ``skip_step`` is appended to under a "not
    already present" guard, so a nebula session that adds 'sky_residual'
    silently made a globular-cluster session in the same directory skip its
    sky-residual correction too -- and the target that would have logged the
    append never ran it, so nothing said so.
    """
    return {k: _copy_arg_value(v) for k, v in vars(args).items()}


def _restore_args(args: argparse.Namespace, baseline: dict) -> None:
    """Put ``args`` back to ``baseline`` before the next target.

    Deleting attributes the previous target *created* matters as much as
    restoring the ones it changed. Several are set conditionally and read
    later, so a stale one leaks exactly like the skip_step bug above, one
    layer further out: ``_ptc_gain_e_per_adu`` (set only when that target had
    bias + flat pairs) would hand a calibration-less target the previous
    target's measured gain for --photometry's Poisson term.
    """
    for key in set(vars(args)) - set(baseline):
        delattr(args, key)
    for key, value in baseline.items():
        setattr(args, key, _copy_arg_value(value))


_ONLINE_FEATURES = ('plate_solve', 'annotate', 'photometry', 'photometry_timeseries', 'aavso_report',
                    'color_calibrate', 'field_check')
# --plate-solve stays on offline with the built-in solver (cached index tiles only) and ASTAP
_OFFLINE_OK = {'plate_solve': lambda a: getattr(a, 'plate_solver', 'auto') in ('auto', 'local', 'astap')}


def apply_network_policy(args: argparse.Namespace, announce: bool = False) -> bool:
    """Install ``--offline`` for this run (``net_query`` is a process-wide switch, so
    it is set on every run, including back to False for the next one in the same
    process, e.g. the desktop app) and turn off the features that need the network.
    Returns whether the run is offline."""
    from src import net_query
    offline = bool(getattr(args, 'offline', False))
    net_query.set_offline(offline)
    if offline and announce:
        dropped = [f for f in _ONLINE_FEATURES if getattr(args, f, False)
                   and not (f in _OFFLINE_OK and _OFFLINE_OK[f](args))]
        for f in dropped:
            setattr(args, f, False)
        safe_print("  Offline mode: no network requests will be made"
                   + (f" (skipping --{', --'.join(d.replace('_', '-') for d in dropped)})" if dropped else ""))
    return offline


def _root_has_input_fits(directory: str) -> bool:
    """True when the folder itself holds FITS frames to stack.

    This pipeline's own outputs do not count: a multi-session run writes its
    combined stack into the folder that holds the sessions, and the next run on
    that folder then saw "FITS in the root", stacked that one file as a light
    and ignored every session subfolder."""
    from src.frame_discovery import classify_frame
    from src.io_fits import _read_fits_header
    for f in sorted(os.listdir(directory)):
        if not f.lower().endswith(('.fit', '.fits', '.fits.fz', '.fit.fz')) or is_os_metadata(f):
            continue
        path = os.path.join(directory, f)
        if not os.path.isfile(path):
            continue
        try:
            if classify_frame(path, _read_fits_header(path)) not in ('skip', 'darkflat'):
                return True
        except Exception:
            return True       # unreadable: let discovery report it, as before
    return False


def _root_has_other_images(directory: str) -> bool:
    """True when the folder itself holds camera RAW, TIFF or XISF files. Asked only when
    it has no FITS lights and no session subfolders, so a TIFF or XISF export beside a
    multi-session run's sessions is never taken for a light. Counted whether or not the
    reader is installed, so discovery can say what is missing."""
    from src.io_raw import RAW_EXTENSIONS
    from src.io_tiff import TIFF_EXTENSIONS
    from src.io_xisf import XISF_EXTENSIONS
    exts = tuple(RAW_EXTENSIONS) + tuple(TIFF_EXTENSIONS) + tuple(XISF_EXTENSIONS)
    for f in os.listdir(directory):
        if (f.lower().endswith(exts) and not is_os_metadata(f)
                and os.path.isfile(os.path.join(directory, f))):
            return True
    return False


def _route_root_video(directory: str) -> Optional[str]:
    """For a folder with no FITS lights and no session subfolders: 'planetary' when its
    first video shows a planet, 'surface' when it is an AVI, MP4 or MOV of the Moon or the Sun
    filling the frame, 'lights' when it holds SER files of anything else (each
    frame is a light), 'video' when it holds only other video without a planet, 'no-decoder'
    when that video needs PyAV and it is not installed, None with no video."""
    from src.planetary import looks_planetary, looks_surface, video_files_in
    videos = [v for v in video_files_in(directory) if not is_os_metadata(os.path.basename(v))]
    if not videos:
        return None
    if looks_planetary(videos[0]):
        return 'planetary'
    if not videos[0].lower().endswith('.ser') and looks_surface(videos[0]):
        # not SER: a SER of a bright nebula could look the same, and SER of anything
        # but a planet is stacked as lights (give --planetary-align for a lunar SER)
        return 'surface'
    if any(v.lower().endswith('.ser') for v in videos):
        return 'lights'
    from src import io_video
    if not io_video.available() and io_video.is_compressed(videos[0]):
        return 'no-decoder'
    return 'video'


def _split_off_calibration_dirs(subdirs, args, root_has_lights: bool):
    """Session subfolders only (``frame_discovery.scan_session_tree``): a calibration
    library beside the sessions (``calibration/{bias,dark,flat}``, the DWARF layout)
    goes to every target through ``_load_calibration_dir`` (``args._auto_cal_dirs``);
    a subfolder with nothing to stack is left out. Cancellable per subfolder."""
    from src.frame_discovery import scan_session_tree
    from src.ui_events import get_ui_events
    ui = get_ui_events()

    def _progress(done, total):
        if ui.active and total > 1:
            ui.progress('Discovering frames', done, total)

    sessions, cal, skipped = scan_session_tree(
        subdirs, root_has_lights, discover=_discover,
        cancel_event=getattr(args, '_cancel_event', None), progress=_progress)
    args._auto_cal_dirs = cal
    if cal:
        # relative to the input folder: a session laid out in subfolders brings its own
        # calibration/ (night1/calibration, night2/calibration)
        root = os.path.dirname(os.path.normpath(subdirs[0])) if subdirs else ''

        def _name(d):
            try:
                return os.path.relpath(d, root) if root else os.path.basename(d)
            except ValueError:          # another drive on Windows
                return os.path.basename(d)
        safe_print(f"  Calibration folder(s): {', '.join(_name(d) for d in cal)} "
                   f"-- used for every target")
    if skipped:
        safe_print(f"  Not a session (no light frames): {', '.join(os.path.basename(d) for d in skipped)}")
    return sessions


def process_directory(directory: str, output: str, args: argparse.Namespace):
    global _DISCOVERY_CACHE
    _DISCOVERY_CACHE = {}
    from src.filter_sets import forced_mono
    try:
        with forced_mono(bool(getattr(args, 'mono', False))):
            return _process_directory(directory, output, args)
    finally:
        _DISCOVERY_CACHE = None


def _process_directory(directory: str, output: str, args: argparse.Namespace):
    apply_network_policy(args, announce=True)
    # Print banner
    print_header("Astrophotography FITS Stacker", "=")
    safe_print(f"Input:  {directory}")
    safe_print(f"Output: {output}")
    if getattr(args, 'preset', None):
        safe_print(f"  Preset: {args.preset}")
    get_gpu().print_status()
    from src.utils import native_status
    safe_print(native_status())

    # Detect hierarchical mode
    if not os.path.isdir(directory):
        safe_print(f'\n  ERROR: Input directory {directory} does not exist')
        raise SystemExit(1)

    _check_merge_inputs(args)

    if getattr(args, 'planetary_align', 'off') != 'off':
        # planetary SER video: its own lucky-imaging stacker, outside Phases 1-4
        from src.planetary import run_planetary_directory
        run_planetary_directory(directory, output, args)
        return

    overall_start = time.time()
    gas = False      # --gas-layers: every session stacked on its own, told apart by its stars
    subdirs = [os.path.join(directory, d) for d in os.listdir(directory)
               if os.path.isdir(os.path.join(directory, d)) and not is_os_metadata(d)]
    targets = []
    tmp_stacks = []
    # Several sessions stacked separately then combined: Phase 4 belongs on the
    # combined stack, not on each input to it (see stack_target).
    defer_phase4 = False

    safe_print("\nDiscovering frames...")
    root_has_lights = _root_has_input_fits(directory)
    if root_has_lights:
        from src.frame_discovery import lights_subfolder
        _ld = lights_subfolder(directory, _discover)
        if _ld is not None:
            safe_print(f"  Light frames from '{os.path.basename(_ld)}/'; the FITS files in the folder "
                       f"itself are left out (another program's results)")
            root_has_lights = False
    n_subdirs = len(subdirs)
    subdirs = _split_off_calibration_dirs(subdirs, args, root_has_lights=root_has_lights)
    if not root_has_lights and not subdirs and _root_has_other_images(directory):
        # a folder of DSLR RAW, TIFF or XISF lights, with no FITS beside them
        root_has_lights = True
    if not root_has_lights and not subdirs:
        # a folder of video only: a planet goes to the planetary stacker, SER of
        # anything else is stacked frame by frame like any other lights
        route = _route_root_video(directory)
        if route == 'planetary':
            from src.planetary import run_planetary_directory
            args.planetary_align = 'multipoint'
            safe_print("  Mode: Planetary video (a planet disk in the video; "
                       "--planetary-align multipoint)")
            run_planetary_directory(directory, output, args)
            return
        if route == 'surface':
            from src.planetary import run_planetary_directory
            args.planetary_align = 'multipoint'
            safe_print("  Mode: Moon or Sun video (a bright surface filling the frame; "
                       "--planetary-align multipoint)")
            run_planetary_directory(directory, output, args)
            return
        if route == 'lights':
            root_has_lights = True
        elif route == 'no-decoder':
            safe_print("  ERROR: The video here is compressed (MP4, MOV or AVI), and reading it "
                       "needs PyAV: pip install av. Or save the capture as SER or uncompressed AVI.")
            raise SystemExit('Reading this video needs PyAV (pip install av)')
        elif route == 'video':
            safe_print("  ERROR: The video here shows no planet disk and no Moon or Sun. "
                       "OriginStack stacks AVI, MP4 and MOV only with --planetary-align; save "
                       "other captures as SER or FITS.")
            raise SystemExit('No planet in the video')
    gas = _gas_layers_apply(args, [directory] if root_has_lights else subdirs, output)
    if gas:
        from src.cleanup import session_stack_dir
        _stack_dir = session_stack_dir(directory)
        for d in [directory] if root_has_lights else sorted(subdirs):
            outp = os.path.join(_stack_dir, f'{session_name(d)}_stack.fits')
            targets.append((d, outp))
            tmp_stacks.append(outp)
            for _side in _stack_side_files(outp):
                _cleanup_register(_side)
        defer_phase4 = True
        safe_print(f"  Mode: Gas layers ({len(targets)} session(s), each stacked on its own)")
    elif root_has_lights:
        # single folder
        targets = [(directory, output)]
        safe_print("  Mode: Single folder")
    elif len(subdirs) == 1 and n_subdirs > 1:
        # one session beside a calibration library or a capture app's own folders
        targets = [(subdirs[0], output)]
        safe_print(f"  Mode: Single folder ({session_name(subdirs[0])})")
    elif subdirs and _want_combine_sessions(args, subdirs):
        # Combined-sessions mode: pool all lights from all subfolders into one stack
        safe_print(f"  Mode: Combined sessions ({len(subdirs)} subfolders -> single unified stack)")
        _run_combined_sessions(subdirs, output, args)
        return
    elif len(subdirs) == 1:
        # --hierarchical over one session: nothing to combine, so its stack is the output
        targets = [(subdirs[0], output)]
        safe_print(f"  Mode: Single folder ({session_name(subdirs[0])})")
    elif subdirs:
        # hierarchical: produce per-subfolder stacks then combine
        from src.cleanup import session_stack_dir
        # never straight into the temp folder: --temp-dir may hold a <name>_stack.fits of the user's
        _stack_dir = session_stack_dir(directory)
        for d in sorted(subdirs):
            name = session_name(d)
            outp = os.path.join(_stack_dir, f'{name}_stack.fits')
            targets.append((d, outp))
            tmp_stacks.append(outp)
            # the per-session stack's preview and saved settings land beside it
            for _side in _stack_side_files(outp):
                _cleanup_register(_side)
        safe_print(f"  Mode: Hierarchical ({len(targets)} subfolders)")
        defer_phase4 = True
        # final combined output will be combined from tmp_stacks
    else:
        safe_print('  ERROR: No FITS files found')
        raise SystemExit('No FITS files found')

    # Mosaic mode requires hierarchical layout (one subfolder per panel)
    if getattr(args, 'mosaic', False):
        if len(targets) < 2:
            safe_print('  ERROR: --mosaic requires subfolders (one per panel); '
                      'only a single target was found')
            raise SystemExit('--mosaic requires subfolders')
        if not getattr(args, 'plate_solve', False):
            safe_print("  NOTE: --mosaic implies --plate-solve — enabling automatically")
            args.plate_solve = True

    # Process each target. Every target shares this one `args`, and --auto
    # mutates it in place -- see _snapshot_args for why that needs a reset.
    _baseline = _snapshot_args(args) if len(targets) > 1 or gas else None

    produced = []
    _effective_args: dict = {}   # produced stack path -> the args it was made with
    empty: list = []             # targets that were stacked but gave no stack
    n_made = 0                   # targets that gave one
    for target_idx, (d, outp) in enumerate(targets, 1):
        _cancel_event = getattr(args, '_cancel_event', None)
        if _cancel_event is not None and _cancel_event.is_set():
            from src.models import RunCancelled
            raise RunCancelled(f"cancelled before target {target_idx}/{len(targets)}")
        if _baseline is not None:
            _restore_args(args, _baseline)

        if len(targets) > 1:
            safe_print(f'\n{"=" * 70}')
            safe_print(f'TARGET {target_idx}/{len(targets)}: {session_name(d)}')
            safe_print(f'{"=" * 70}')
        else:
            safe_print('')

        # Create stats object for this target
        stats = ProcessingStats()

        frames = _discover(d)
        frames['light'] = apply_frame_exclusions(frames['light'], getattr(args, 'exclude_frames', ''))
        _add_calibration(frames, args)
        nfiles = sum(len(v) for v in frames.values())
        safe_print(f'  Found {nfiles} FITS files: {len(frames["light"])} lights, {len(frames["dark"])} darks, {len(frames["flat"])} flats, {len(frames["bias"])} bias')

        # Lights shot through different filters (per-frame FITS FILTER header,
        # not directory-based -- a session directory can mix filters, e.g. a
        # 'Clear' sub next to a 'Nebula'-filtered one) must not be averaged
        # together: each gets its own masters (flat matching already keys off
        # FILTER) and its own output file.
        filter_groups = group_lights_by_filter(frames['light'])
        _mixed = differing_settings(frames['light'])
        if _mixed:
            safe_print(f"  ⚠ Lights differ in {', '.join(_mixed)} -- they cannot be "
                       f"stacked together, so each combination is stacked separately")
        if len(filter_groups) > 1:
            safe_print(f"  Mode: Split by filter ({len(filter_groups)} filters: "
                       f"{', '.join(sorted(filter_groups))}) -- stacking each separately")
            if getattr(args, 'health_check', False) or getattr(args, 'dry_run', False):
                for filt_tag, group_lights in sorted(filter_groups.items()):
                    safe_print(f"    {filt_tag}: {len(group_lights)} lights (skipped -- "
                               f"health-check/dry-run not supported per filter group yet)")
                continue
            _parts = _stack_filter_groups(frames, filter_groups, d, outp, args,
                                          defer_phase4=defer_phase4, effective=_effective_args)
            if defer_phase4:
                # a session of mono LRGB/SHO subs: each filter's stack joins the
                # hierarchical combine, which combines each filter across sessions
                # by its FILTER header and then makes the colour picture
                produced.extend(_parts.values())
                tmp_stacks.extend(_parts.values())
            if _parts:
                n_made += 1
            else:
                empty.append(session_name(d))
            continue

        if getattr(args, 'health_check', False):
            print_header("HEALTH CHECK", "=")
            safe_print(f"  Directory: {os.path.abspath(d)}")

        # Create master calibration frames
        masters = _build_masters(frames, stats, args)

        # (master dimensions are validated against the lights inside _build_masters)

        # --- Calibration frame analysis ---
        if frames['dark'] or frames['flat'] or frames['bias']:
            try:
                if masters.get('bias') is not None:
                    # every 3rd pixel each way (an odd stride visits all four Bayer
                    # positions): this is an
                    # informational report, and full-frame statistics of three 6 MP
                    # masters cost ~1 s on every run
                    if masters.get('bias_report'):
                        b_med, b_std = masters['bias_report']
                    else:
                        b = masters['bias'][::3, ::3]
                        b_med = float(np.median(b))
                        b_std = float(np.std(b))
                    if b_std < 20:
                        b_quality = "Good (low read noise)"
                    elif b_std < 60:
                        b_quality = "OK"
                    else:
                        b_quality = "Poor (noisy — stack more bias frames)"
                    safe_print(f"    Bias:  pedestal={b_med:.1f} ADU  "
                               f"noise={b_std:.1f} ADU  -> {b_quality}")
                if masters.get('dark') is not None:
                    # not `d`: that is the enclosing loop's target directory,
                    # read again below for args._input_directory
                    dk = masters['dark']
                    dark_med = float(np.median(dk[::3, ::3]))
                    dark_peak = float(dk.max())
                    dark_et = masters.get('dark_exptime')
                    dark_hdr = frames['dark'][0].header if frames.get('dark') else {}
                    dark_temp_c = dark_hdr.get('CCD-TEMP')
                    dark_iso = header_get_first(dark_hdr, CAMERA_SETTING_KEYS)
                    # thermal signal is the dark's level above the bias pedestal; the raw
                    # median / exposure called every Origin dark "Poor" (4725 ADU / 30 s)
                    _bias_ped = None
                    if masters.get('bias_report'):
                        _bias_ped = masters['bias_report'][0]
                    elif masters.get('bias') is not None:
                        _bias_ped = float(np.median(masters['bias'][::3, ::3]))
                    if dark_et and dark_et > 0 and _bias_ped is not None and dark_med <= _bias_ped:
                        # Origin library darks sit 100-400 ADU below their bias
                        # (dev-notes/camera-profile.md): no thermal signal to rate
                        rate_str = f"  ({_bias_ped - dark_med:.0f} ADU below the bias)"
                        d_quality = "OK (no thermal signal above the bias)"
                    elif dark_et and dark_et > 0:
                        rate = (dark_med - (_bias_ped or 0.0)) / dark_et
                        if rate < 0.02:
                            d_quality = "Good (low thermal current)"
                        elif rate < 0.1:
                            d_quality = "OK (moderate thermal current)"
                        else:
                            d_quality = "Poor (warm sensor — cool camera or use shorter darks)"
                        above = " above bias" if _bias_ped is not None else ""
                        rate_str = f"  ({rate:.4f} ADU/s{above})"
                    else:
                        rate_str = ''
                        d_quality = "OK" if dark_med < 500 else "High dark current"
                    temp_str = ''
                    if dark_temp_c is not None:
                        temp_f = dark_temp_c * 9.0 / 5.0 + 32.0
                        temp_str = f"  temp={dark_temp_c:.1f}°C/{temp_f:.1f}°F"
                    exp_str = f"  exp={dark_et:.1f}s" if dark_et else ''
                    iso_str = f"  ISO={dark_iso}" if dark_iso is not None else ''
                    safe_print(f"    Dark:  median={dark_med:.1f} ADU{rate_str}"
                               f"{temp_str}{exp_str}{iso_str}  peak={dark_peak:.0f} ADU  -> {d_quality}")
                    # Warn if dark ISO doesn't match the majority of light frames
                    if dark_iso is not None and frames.get('light'):
                        light_isos = []
                        for lf in frames['light']:
                            liso = header_get_first(lf.header, CAMERA_SETTING_KEYS)
                            if liso is not None:
                                light_isos.append(liso)
                        if light_isos:
                            majority_iso = max(set(light_isos), key=light_isos.count)
                            if str(dark_iso) != str(majority_iso):
                                safe_print(f"    ⚠ ISO mismatch: dark ISO={dark_iso}, "
                                           f"lights ISO={majority_iso} — dark may not cancel sensor noise correctly")
                if masters.get('flat') is not None:
                    flat = masters['flat']
                    flat_med = float(np.median(flat[::3, ::3]))
                    if flat_med > 0:
                        ratio_str = '/'.join(
                            f'{lbl}={r:.3f}'
                            for lbl, r in _flat_channel_ratios(flat, flat_med,
                                                               _report_bayer_pattern(frames)))
                        H_f, W_f = flat.shape
                        qh, qw = H_f // 8, W_f // 8
                        center_med = float(np.median(
                            flat[H_f // 2 - qh:H_f // 2 + qh,
                                 W_f // 2 - qw:W_f // 2 + qw]))
                        cs = max(10, min(100, H_f // 12, W_f // 12))
                        corner_med = float(np.median(np.concatenate([
                            flat[:cs, :cs].ravel(), flat[:cs, -cs:].ravel(),
                            flat[-cs:, :cs].ravel(), flat[-cs:, -cs:].ravel()])))
                        vign = (1.0 - corner_med / center_med) * 100.0 if center_med > 0 else 0.0
                        if vign < 20:
                            f_quality = "Good (low vignetting)"
                        elif vign < 40:
                            f_quality = "OK (moderate vignetting)"
                        elif vign < 60:
                            f_quality = "Heavy vignetting — flat correction important"
                        else:
                            f_quality = "Severe vignetting — check flat exposure/optics"
                        safe_print(f"    Flat:  {ratio_str}  vignetting={vign:.1f}%  -> {f_quality}")
            except Exception:
                _log.debug("process_directory: ignored error", exc_info=True)

        if getattr(args, 'health_check', False):
            run_health_check(frames, masters)
            continue  # skip stacking

        if getattr(args, 'dry_run', False):
            if frames['light']:
                first_hdr = frames['light'][0].header
                h = first_hdr.get('NAXIS2', 0)
                w = first_hdr.get('NAXIS1', 0)
                n_lights = len(frames['light'])
                bytes_per_frame = h * w * 3 * 4  # float32 RGB
                memmap_size_mb = (n_lights * bytes_per_frame * 2) / (1024**2)
                safe_print("\n  --- DRY RUN ---")
                safe_print(f"  Light frames: {n_lights} x {w}x{h}")
                safe_print(f"  Estimated temp storage: {memmap_size_mb:.0f} MB")
                safe_print(f"  Stack method: {args.stack_method}")
                safe_print(f"  Background extraction: {'DBE' if getattr(args, 'dbe', True) else 'mesh'}")
                safe_print(f"  Denoising: curvelet={getattr(args, 'denoise_curvelet', False)}, "
                           f"bilateral={getattr(args, 'denoise_bilateral', False)}, "
                           f"aniso={getattr(args, 'denoise_aniso', False)}, "
                           f"nn={getattr(args, 'denoise_nn', False)}, "
                           f"ACDNR={getattr(args, 'denoise_acdnr', False)}")
                safe_print(f"  Deconvolution: "
                           f"{('survey' if getattr(args, 'deconvolve_survey', False) else 'nn') if getattr(args, 'deconvolve_nn', False) else getattr(args, 'deconvolve', False)}")
                safe_print(f"  Star reduction: {getattr(args, 'star_reduce', False)}")
                safe_print(f"  Local contrast: {getattr(args, 'local_contrast', False)}")
                safe_print(f"  Stretch: {getattr(args, 'stretch', 'linear')}")
                if getattr(args, 'preset', None):
                    safe_print(f"  Preset: {args.preset}")
            continue  # skip stacking

        # Validation warnings
        if len(frames['light']) < Config.MIN_RECOMMENDED_FRAMES:
            warning = f"Only {len(frames['light'])} light frames found (recommended: {Config.MIN_RECOMMENDED_FRAMES}+)"
            stats.add_warning(warning)
            safe_print(f"\n  ⚠ WARNING: {warning}")

        args._input_directory = d  # per-target input dir for session info and target inference
        args._defer_phase4 = defer_phase4
        try:
            res = stack_target([f for t in frames.values() for f in t], outp, args, masters, stats)
        finally:
            args._defer_phase4 = False   # before the snapshot below: it is not part of the target's settings
        if not res:
            empty.append(session_name(d))
        else:
            n_made += 1
            produced.append(res)
            save_effective_config(args, outp)
            # Kept for the hierarchical combine: --auto's per-target settings live
            # only on this shared args object and are reset before the next
            # target, so the combined stack's Phase 4 would otherwise have none.
            _effective_args[res] = argparse.Namespace(**_snapshot_args(args))
    if empty and not n_made:
        _no_stack_made(empty)
    # If hierarchical combine. A lone survivor (the other nights were clouded out) goes the
    # same way: its stack is a linear temp file that still needs Phase 4 and the output's name.
    gas_done = False
    if gas and produced:
        _restore_args(args, _baseline)
        gas_done = _make_gas_picture(produced, output, args, _effective_args)
    if (len(targets) > 1 or gas) and produced and not gas_done:
        print_header("HIERARCHICAL COMBINING", "=")
        if empty:
            safe_print(f"  ⚠ WARNING: {len(empty)} of {len(targets)} sessions gave no stack and "
                       f"are left out: {', '.join(empty)}")
        # --merge: the earlier stacks join this combine, once (stack_target leaves them out of
        # the per-session stacks)
        earlier = list(getattr(args, 'merge', None) or [])
        if earlier:
            safe_print(f"  Combining {len(produced)} target stack(s) and {len(earlier)} earlier "
                       f"stack(s) (--merge) into final output...")
        elif len(produced) > 1:
            safe_print(f"  Combining {len(produced)} target stacks into final output...")
        else:
            safe_print("  Only one stack to finish: nothing to combine it with")

        # --- Mosaic path (WCS reprojection) ---
        mosaic_done = False
        if getattr(args, 'mosaic', False) and len(produced) > 1:
            from src.mosaic import stitch_mosaic_panels
            # an earlier stack is one more panel, placed by its own WCS
            _placed = [p for p in earlier if _stack_has_wcs(p)]
            for p in earlier:
                if p not in _placed:
                    safe_print(f"  WARNING: --merge {os.path.basename(p)} is left out of the "
                               f"mosaic: its header holds no plate solution to place it by")
            mosaic_done = stitch_mosaic_panels(produced + _placed, output, args)
            if not mosaic_done and _placed:
                safe_print("  WARNING: the --merge stacks do not fit into this mosaic; "
                           "stitching the panels without them")
                mosaic_done = stitch_mosaic_panels(produced, output, args)
            if mosaic_done:
                _finish_mosaic(output, produced, args, _effective_args)
            else:
                safe_print("  Falling back to the ordinary combine...")

        if not mosaic_done:
            # Stacks shot through different filters (e.g. the Origin's Clear and Nebula)
            # have different spectral responses -- a Nebula-filtered sky is ~10x darker
            # with almost no red continuum -- so per-channel flux matching cannot
            # reconcile them and their average shows each footprint. Combine each
            # filter separately, as a mixed-filter session folder is split.
            groups = _group_stacks_by_filter(produced)
            if len(groups) > 1:
                safe_print(f"  Sessions were shot through {len(groups)} filters "
                           f"({', '.join(sorted(groups))}) -- combining each separately")
                _base, _ext = os.path.splitext(output)
                _by_filter = {}
                _earlier = _earlier_stacks_by_filter(earlier, {t: t for t in groups})
                for _tag, _paths in sorted(groups.items()):
                    _add = _earlier.get(_tag, [])
                    safe_print(f"  FILTER {_tag}: {len(_paths) + len(_add)} stack(s)")
                    _out = f"{_base}_{_tag}{_ext}"
                    _combine_stacks(_paths, _out, args, _effective_args, earlier=_add)
                    if os.path.exists(_out):
                        _by_filter[_tag] = _out
                _combine_filter_set(_by_filter, output, args)
            else:
                _combine_stacks(produced, output, args, _effective_args, earlier=earlier)

    if gas_done or ((len(targets) > 1 or gas) and produced):
        # Remove per-target temp stacks now that the combined output is written
        for p in tmp_stacks:
            try:
                os.remove(p)
            except Exception:
                _log.debug("process_directory: ignored error", exc_info=True)
            _cleanup_deregister(p)

    # Overall summary
    total_time = time.time() - overall_start
    print_header("OVERALL SUMMARY", "=")
    if len(targets) > 1 and n_made:
        safe_print(f"  Targets processed: {n_made}"
                   + (f" of {len(targets)} (no stack from {', '.join(empty)})" if empty else ''))
    safe_print(f"  Total time: {format_time(total_time)}")
    safe_print("\n  ✓ All processing complete!")
    safe_print(f"{'=' * 70}\n")



def _no_stack_made(names: list) -> None:
    """End a run in which every target failed to give a stack (all frames rejected, or none
    found) as the failure it is: it used to print "All processing complete" and exit 0."""
    msg = f"No stack was made: no usable light frames in {', '.join(names)}. The log says why."
    safe_print(f"\n  ERROR: {msg}")
    raise SystemExit(msg)


def _stack_filter_groups(frames: dict, filter_groups: dict, input_dir: str, outp: str,
                         args: argparse.Namespace, defer_phase4: bool = False,
                         effective: Optional[dict] = None) -> dict:
    """Stack each filter group of one target on its own (``<stem>_<filter>.fits``), each
    with its own masters and its own --auto settings, then make the colour pictures the
    set allows (``_combine_filter_set``). Returns ``{filter tag: stack path}``.

    ``defer_phase4``: one session of a hierarchical run. The stacks are temporary and
    linear (Phase 4 waits for the combine across sessions), each one's settings go into
    ``effective`` as the per-session stacks' do, and the colour pictures wait for that
    combine too."""
    base, ext = os.path.splitext(outp)
    _orig_output = getattr(args, 'output', None)
    # each group starts from the user's settings: --auto tunes args in place, and an
    # Ha group's choices are not the OIII group's
    _baseline = _snapshot_args(args)
    # --merge: each earlier stack goes into the one group shot through its filter
    earlier = getattr(args, 'merge', None)
    if earlier and not defer_phase4:
        deepest_first = sorted(filter_groups, key=lambda t: -_exposure_seconds(filter_groups[t]))
        earlier = _earlier_stacks_by_filter(earlier, {
            t: _filter_tag(filter_groups[t][0].header.get('FILTER')) for t in deepest_first})
    produced: dict = {}
    for i, (filt_tag, group_lights) in enumerate(sorted(filter_groups.items())):
        if i:
            _restore_args(args, _baseline)
        if earlier is not None and not defer_phase4:
            args.merge = (earlier or {}).get(filt_tag)
        safe_print(f'\n{"=" * 70}')
        safe_print(f'FILTER GROUP: {filt_tag} ({len(group_lights)} lights)')
        safe_print(f'{"=" * 70}')
        group_frames = {k: v for k, v in frames.items() if k in ('light', 'dark', 'flat', 'bias')}
        group_frames['light'] = group_lights
        # Fresh copies -- _build_masters mutates frames['dark']/['flat']
        # in place (select_matching_darks/select_matching_flats), and
        # each filter group must match against the full calibration
        # pool independently, not whatever a previous group narrowed it to.
        group_frames['dark'] = list(frames.get('dark') or [])
        group_frames['flat'] = list(frames.get('flat') or [])
        group_frames['bias'] = list(frames.get('bias') or [])
        group_stats = ProcessingStats()
        group_outp = f"{base}_{filt_tag}{ext}"
        group_masters = _build_masters(group_frames, group_stats, args)
        args._input_directory = input_dir
        # postprocess_stack's sidecar writers (e.g. star removal's
        # <output>_starless.fits) key off args.output, not the
        # output_path argument -- without this, every group would
        # collide on the same sidecar filename and overwrite each
        # other's.
        args.output = group_outp
        if defer_phase4:
            for _side in _stack_side_files(group_outp):
                _cleanup_register(_side)
        args._defer_phase4 = defer_phase4
        try:
            gres = stack_target([f for t in group_frames.values() for f in t],
                                group_outp, args, group_masters, group_stats)
        finally:
            args._defer_phase4 = False
        if gres:
            save_effective_config(args, group_outp)
            produced[filt_tag] = gres
            if effective is not None:
                effective[gres] = argparse.Namespace(**_snapshot_args(args))
    _restore_args(args, _baseline)
    args.output = _orig_output
    if not defer_phase4:
        _combine_filter_set(produced, outp, args)
    return produced


def _combine_filter_set(stacks: dict, outp: str, args: argparse.Namespace) -> list:
    """The colour pictures a mono filter set's stacks make (``filter_sets.plan_combines``:
    LRGB or RGB from L, R, G, B; SHO or HOO from Ha, OIII, SII), written as
    ``<stem>_<lrgb|rgb|sho|hoo>.fits`` and ``.jpg`` beside them by the ``combine`` step
    (each channel registered to the first). Off with --no-filter-combine. Returns the
    paths written; a combine that fails is reported and the stacks are kept."""
    from src.filter_sets import missing_for_colour, plan_combines
    if not stacks or not getattr(args, 'filter_combine', True):
        return []
    # each stack's own FILTER: a group's tag has a settings suffix when the lights differ
    # in binning, size or gain (L at 1x1, RGB at 2x2 -> 'l_bin1x1', 'r_bin2x2')
    filters = {}
    for tag, path in stacks.items():
        try:
            filters[tag] = str(fits.getheader(path).get('FILTER') or '').strip() or None
        except (OSError, ValueError):
            _log.debug("_combine_filter_set: no FILTER from %s", path, exc_info=True)
    plans = plan_combines(stacks, filters)
    if not plans:
        note = missing_for_colour(stacks, filters)
        if note:
            safe_print(f"  [i] No colour picture made: {note}")
        return []
    from src.channel_combine import run_combine_cli
    base, _ext = os.path.splitext(outp)
    written = []
    for name, mode, channels in plans:
        out = f"{base}_{name}.fits"
        print_header(f"COLOUR COMBINE: {name.upper()}", "=")
        argv = ['--mode', mode, '-o', out]
        for ch, path in channels.items():
            argv += [f'--{ch}', path]
        try:
            run_combine_cli(argv)
            written.append(out)
        except (Exception, SystemExit) as exc:
            safe_print(f"  WARNING: the {name.upper()} combine failed ({exc}); the "
                       f"per-filter stacks are kept. Combine them with: originstack.py "
                       f"combine {' '.join(argv)}")
    return written


def _stack_side_files(stack: str) -> tuple:
    """A per-session stack and what is written beside it."""
    stem = stack[:-5]
    return stack, stem + '.jpg', stem + '_config.toml', stem + '_coverage.fits'


def _gas_layers_apply(args, sessions: list, output: str) -> bool:
    """--gas-layers with something to compare: several sessions, lights through several
    filters in one, or finished stacks given with --gas-with. Says so when there is not."""
    if not (getattr(args, 'gas_layers', False) or getattr(args, 'gas_with', None)):
        return False
    if getattr(args, 'mosaic', False):
        safe_print("  Note: --gas-layers is left out with --mosaic")
        return False
    given = getattr(args, 'gas_with', None) or []
    for path in given:                         # before the hours of stacking, not after
        if not os.path.isfile(path):
            raise SystemExit(f'--gas-with: {path} does not exist')
        if os.path.abspath(path) == os.path.abspath(output):
            raise SystemExit('--gas-with: the output must differ from the given stacks (they are never overwritten)')
    if (given and sessions) or len(sessions) + len(given) > 1:
        return True
    if sessions and len(group_lights_by_filter(_discover(sessions[0])['light'])) > 1:
        return True
    safe_print("  Note: --gas-layers needs a second session of this target, taken through a "
               "dual-band filter; stacking this one as usual")
    return False


# kind of stack (gas_layers.stack_kind) -> how the log names its filter, and its file name
_GAS_KINDS = {'none': ('no filter, or UV/IR only', 'regular'),
              'broadband': ('a broadband filter', 'broadband'),
              'narrowband': ('a dual-band filter', 'dualband'),
              'hydrogen': ('a filter for hydrogen only', 'hydrogen_line'),
              'oxygen': ('a filter for oxygen only', 'oxygen_line')}
# header cards a merged stack takes from its reference: the merge puts every session on its scale
_REFERENCE_CARDS = ('OBJECT', 'OBJTYPE', 'FILTER', 'TELESCOP', 'INSTRUME', 'EXPTIME', 'ISO', 'ISOVALUS',
                    'GAIN', 'DATE-OBS', 'TIMEZONE', 'COLCAL', 'COLCAL_R', 'COLCAL_G', 'COLCAL_B')


def _make_gas_picture(paths: list, output: str, args, effective_args: dict) -> bool:
    """--gas-layers: from linear stacks of one target, some through a dual-band filter,
    ``output`` (the regular ones combined, linear and unaltered), the hydrogen and oxygen
    maps beside it (``src/gas_layers.py``) and the picture finished with their light added.

    The Origin labels every filter 'Clear', so each stack's own stars say which it is.
    Returns False when the stacks do not hold both kinds: the caller combines them as usual."""
    from src import gas_layers
    from src.merge import read_merge_meta
    from src.pipeline import postprocess_from_stack
    print_header("GAS LAYERS", "=")

    def check():
        check_cancel(getattr(args, '_cancel_event', None), "cancelled during the gas layers")

    kinds: dict = {}
    # finished stacks (--gas-with, --merge) join the session stacks of their own kind; one
    # given with both flags counts once
    given = {os.path.normcase(os.path.abspath(p)): p
             for name in ('gas_with', 'merge') for p in (getattr(args, name, None) or [])}
    for path in list(paths) + list(given.values()):
        check()
        try:
            kind, spread = gas_layers.stack_kind(path)
        except (OSError, ValueError) as exc:
            safe_print(f"  ⚠ WARNING: no gas layers: {exc}")
            return False
        safe_print(f"  {os.path.basename(path)}: {_GAS_KINDS[kind][0]}")
        _log.debug("gas layers: %s: %s, star colours differ by %.3f mag", path, kind, spread)
        kinds.setdefault(kind, []).append(path)

    def depth(group):
        metas = [read_merge_meta(p) for p in group]
        return sum(m['intgtime'] or m['nframes'] for m in metas)

    # the picture is built on the stack without a filter, whose stars have their natural colours, unless
    # the one through a light-pollution filter is much deeper
    regular = [k for k in ('none', 'broadband') if k in kinds]
    if len(regular) == 2 and depth(kinds['broadband']) > 4 * depth(kinds['none']):
        regular.reverse()
    gas_kinds = [k for k in ('narrowband', 'hydrogen', 'oxygen') if k in kinds]
    if not regular or not gas_kinds:
        missing = ("taken without a narrowband filter (the stars' own colours come from it)" if gas_kinds
                   else "taken through a dual-band filter")
        safe_print(f"  ⚠ No gas layers: they need a session {missing}, and there is none here")
        return False

    stem = os.path.splitext(output)[0]
    if os.path.isfile(stem + '_coverage.fits'):       # of the output this run replaces
        os.remove(stem + '_coverage.fits')
    order, stacks, refs = regular + gas_kinds, [], {}
    for kind in order:
        check()
        out = output if kind == order[0] else f"{stem}_{_GAS_KINDS[kind][1]}.fits"
        _img, refs[kind], info = _merge_stacks(kinds[kind], out, args)
        header = fits.getheader(out)
        if info is not None:
            source = fits.getheader(refs[kind])
            for card in _REFERENCE_CARDS:
                if card in source:
                    header[card] = source[card]
        if kind != order[0]:
            header['GASPART'] = (_GAS_KINDS[kind][1], 'the other half of a gas layers picture')
        fits.rewrite_header(out, header)
        stacks.append(out)
        del _img

    galaxy = 'galaxy' in (getattr(args, 'target_type', None),
                          str(fits.getheader(output).get('OBJTYPE') or '').strip())
    try:
        gas_layers.save_layers(output, gas_layers.make_layers(stacks, galaxy, check))
        header = fits.getheader(output)
        header['GASLAYER'] = (True, 'hydrogen and oxygen maps beside this stack')
        fits.rewrite_header(output, header)
    except ValueError as exc:
        safe_print(f"  ⚠ WARNING: no gas layers: {exc}. Finishing the regular stack without them")

    # Phase 4 with the settings of the stack that holds the gas: they were chosen for it
    # (its --auto), or are the ones saved beside a finished stack
    done = argparse.Namespace(**_snapshot_args(args))
    done.output = output
    for kind in gas_kinds + regular:
        ref = refs[kind]
        saved = os.path.splitext(ref)[0] + '_config.toml'
        if ref in effective_args:
            save_effective_config(effective_args[ref], output)
        elif os.path.isfile(saved):
            shutil.copyfile(saved, stem + '_config.toml')
        else:
            continue
        done.config = stem + '_config.toml'
        load_config_file(done.config, done)
        break
    # this run's own choices, not the ones a finished stack was made with
    for name in ('gas_layers', 'gas_strength', 'log_file', 'output_png', 'output_png16', 'output_tiff', 'output_xisf'):
        if hasattr(args, name):
            setattr(done, name, getattr(args, name))
    # as for a dual-band session on its own (auto_settings._apply_nebula_filter): removing green takes
    # oxygen, and the gray locus expects a neutral scene on a zero sky
    if not galaxy:
        for name in ('scnr', 'photometric_calibration'):
            if name not in getattr(args, '_explicit_cli_dests', ()):
                setattr(done, name, False)
    save_effective_config(done, output)
    if getattr(args, 'linear_only', False):
        safe_print("  Post-processing (Phase 4) left out (--linear-only)")
    else:
        postprocess_from_stack(output, output, done, own_output=True)
    safe_print(f"  ✓ Regular stack (linear, without the gas added): {os.path.basename(output)}")
    return True


def _filter_tag(name) -> str:
    """A FILTER header value as the tag ``group_lights_by_filter`` uses, 'unfiltered' for none."""
    from src.frame_discovery import _sanitize_filter_tag
    raw = str(name or '').strip()
    return _sanitize_filter_tag(raw) if raw else 'unfiltered'


def _stack_filter_tag(path: str) -> str:
    try:
        return _filter_tag(fits.getheader(path).get('FILTER'))
    except Exception:
        _log.debug("no FILTER from %s", path, exc_info=True)
        return 'unfiltered'


def _group_stacks_by_filter(paths: list) -> dict:
    """``{filter_tag: [stack paths]}`` from each stack's FILTER header (the tag
    ``group_lights_by_filter`` uses); stacks without one share 'unfiltered'."""
    groups: dict = {}
    for path in paths:
        groups.setdefault(_stack_filter_tag(path), []).append(path)
    return groups


def _exposure_seconds(lights: list) -> float:
    """Total exposure of ``lights``; a frame that does not say counts as one second."""
    total = 0.0
    for f in lights:
        try:
            total += float(f.header.get('EXPTIME') or f.header.get('EXPOSURE') or 1.0)
        except (TypeError, ValueError):
            total += 1.0
    return total


def _earlier_stacks_by_filter(earlier: list, groups: dict) -> dict:
    """Which of a run's per-filter stacks each ``--merge`` stack belongs to:
    ``{group: [paths]}``, by the earlier stack's FILTER header. ``groups`` maps a group to
    its filter tag (``_filter_tag``); of two groups with one filter (two gains) the first
    gets the stack, since light counted in both would be counted twice. A stack shot through
    none of these filters is left out with a warning: averaged into another filter's stack
    it would spoil it."""
    out: dict = {}
    for path in earlier:
        tag = _stack_filter_tag(path)
        group = next((g for g, flt in groups.items() if flt == tag), None)
        if group is None:
            what = ("names no FILTER in its header" if tag == 'unfiltered'
                    else f"was shot through the filter '{tag}'")
            safe_print(f"  WARNING: --merge {os.path.basename(path)} {what}, and this run makes "
                       f"stacks for {', '.join(sorted(set(groups.values())))}: left out")
            continue
        safe_print(f"  --merge {os.path.basename(path)}: joins the {group} stack")
        out.setdefault(group, []).append(path)
    return out


def _check_merge_inputs(args) -> None:
    """Stop before the stacking, not hours later, when a ``--merge`` file is missing or is not
    a linear stack."""
    if getattr(args, 'merge', None) and float(getattr(args, 'drizzle_scale', 1.0) or 1.0) > 1.0:
        raise SystemExit('--merge is not supported with --drizzle-scale > 1 '
                         '(pixel grids differ between runs)')
    for path in getattr(args, 'merge', None) or []:
        if not os.path.isfile(path):
            raise SystemExit(f'--merge: {path} does not exist')
        try:
            linear = bool(fits.getheader(path).get('RAWSTACK', False))
        except (OSError, ValueError, KeyError) as exc:
            raise SystemExit(f'--merge: {path} cannot be read ({exc})') from exc
        if not linear:
            raise SystemExit(f'--merge: {path} is not a linear stack (its header has no RAWSTACK). '
                             f'Give the main output FITS of an earlier run, not the _processed one')


def _stack_has_wcs(path: str) -> bool:
    from src.mosaic import _has_wcs
    return _has_wcs(fits.getheader(path))


def _finish_mosaic(output: str, panels: list, args, effective_args: dict) -> None:
    """Phase 4 once on the stitched linear mosaic, with the deepest panel's settings
    (as a hierarchical combine uses its reference session's), then the preview."""
    from src.merge import load_merge_stack, read_merge_meta
    depth = []
    for p in panels:
        try:
            meta = read_merge_meta(p)
            depth.append(float(meta.get('intgtime') or meta.get('nframes') or 0.0))
        except Exception:
            depth.append(0.0)
    ref = panels[int(np.argmax(depth))] if depth else panels[0]
    from src.mosaic import fill_uncovered
    mosaic, _meta = load_merge_stack(output)
    preview_path = os.path.splitext(output)[0] + '.jpg'
    _eff = effective_args.get(ref)
    _processed = None
    if _eff is not None:
        try:
            # --auto's 0.25 keeps a nebula that fills one frame; a mosaic has sky around it, and
            # there the low threshold kept a colour gradient as nebula (M45 4x4: a red wedge)
            if getattr(_eff, 'dbe_diffuse_threshold_sigma', 1.0) == 0.25:
                _eff.dbe_diffuse_threshold_sigma = 1.0
            # Phase 4 sees sky where no panel reached, and that area goes back to 0 after
            _filled, _covered = fill_uncovered(mosaic)
            _processed = _postprocess_combined(_filled, _eff, output)
            if _processed is not None and _processed.shape[:2] == _covered.shape:
                _processed[~_covered] = 0.0
        except Exception as exc:
            safe_print(f"  WARNING: post-processing the mosaic failed ({exc}); the linear "
                       f"mosaic is saved and its preview is unprocessed")
    save_final_preview(_processed if _processed is not None else mosaic, preview_path,
                       _eff if _processed is not None else args)
    save_effective_config(_eff if _processed is not None else args, output)
    safe_print(f"  ✓ Preview: {os.path.basename(preview_path)}")


def _merge_stacks(paths: list, output: str, args, earlier: Sequence[str] = ()) -> tuple:
    """Register and combine per-session linear stacks into the linear FITS ``output``
    (rotation-aware, the same path --merge uses); a single stack is copied with its header.
    ``earlier``: the ``--merge`` stacks that go in too. Never the reference (Phase 4 takes
    this run's settings, from the reference's session), and one that does not fit is an error,
    as in a single-session run, not left out like a bad session.
    Returns ``(image, path of the reference stack, merge info or None)``."""
    # --- Rotation-aware combine, via the same path --merge uses ---
    #
    # This used to register the per-subfolder stacks with
    # calculate_shift, which returns a pure (dy, dx) translation and
    # cannot represent rotation at all. On an alt-az mount the field
    # rotates while it tracks, so separate sessions differ by an
    # arbitrary angle -- measured at 26.8 degrees across five real
    # Lagoon sessions, about 860 px of corner displacement. Correcting
    # that with a shift leaves stars smeared toward the corners, which
    # is worse than not combining at all.
    #
    # merge_previous_stacks does the right thing: blind
    # rotation-agnostic star-pattern matching (src/blind_match.py),
    # then a per-pixel NFRAMES-weighted mean inside each warped
    # footprint, so a deep session is not diluted by a shallow one.
    from src.merge import (
        apply_merge_header,
        copy_celestial_wcs,
        copy_colour_calibration,
        load_merge_stack,
        merge_previous_stacks,
        read_merge_meta,
        seed_reference_header,
    )

    # Reference grid = the deepest stack: most signal for the star
    # match, and the least resampling of the data that matters most.
    # "Deepest" is integration time when every stack records it, not
    # frame count: sessions of 10 s and 30 s subs make 100 frames worth
    # very different amounts of light.
    frames_n, seconds = [], []
    for path in paths:
        try:
            # Header only: this used to load and float32-copy every
            # stack's pixels just to read NFRAMES.
            meta = read_merge_meta(path)
            frames_n.append(int(meta.get('nframes') or 0))
            seconds.append(float(meta.get('intgtime') or 0.0))
        except Exception:
            frames_n.append(0)
            seconds.append(0.0)
    use_seconds = all(t > 0 for t in seconds)
    depths = seconds if use_seconds else frames_n
    ref_idx = int(np.argmax(depths)) if any(depths) else 0
    ref_path = paths[ref_idx]
    others = [p for i, p in enumerate(paths) if i != ref_idx] + list(earlier)

    safe_print(f"  Reference grid: {os.path.basename(ref_path)} "
               f"({frames_n[ref_idx]} frames, {seconds[ref_idx]:.0f} s)")
    try:
        ref_stack, ref_meta = load_merge_stack(ref_path)
        if others:
            combined, merge_info = merge_previous_stacks(
                ref_stack, int(ref_meta.get('nframes') or 1), others,
                skip_unusable=True, required=earlier,
                consistency=getattr(args, 'merge_consistency', False),
                proper=getattr(args, 'merge_proper', True))
        else:   # a filter group of one session: finish it on its own
            combined, merge_info = ref_stack, None
    except Exception as exc:
        safe_print(f"  ERROR: rotation-aware combine failed: {exc}")
        # Keep them for real: they are registered as temp files, and the
        # end-of-run cleanup would otherwise delete them.
        kept = []
        for _p in paths:
            for _side in _stack_side_files(_p):
                _cleanup_deregister(_side)
            if os.path.exists(_p):
                kept.append(_p)
                keep_session_stacks(_p)
        if kept:
            safe_print("  The per-target stacks are kept; combine them with "
                       "--merge manually:")
            for _p in kept:
                safe_print(f"    {_p}")
        raise

    from src.merge import crop_to_coverage, shift_crpix
    combined, _cut = crop_to_coverage(combined, merge_info)
    out_hdu = fits.PrimaryHDU()
    out_hdu.data = np.transpose(combined, (2, 0, 1))
    if merge_info is None:
        # the pixels are this stack's own, so all it records about itself holds (NFRAMES,
        # FILTER, camera, COLCAL); seeding alone left NFRAMES out and --merge refused the result
        out_hdu = fits.PrimaryHDU(out_hdu.data, header=fits.getheader(ref_path))
    out_hdu.header['NTARGETS'] = len(paths)
    try:
        seed_reference_header(out_hdu.header, ref_meta)
        if merge_info is not None:
            apply_merge_header(out_hdu.header, merge_info)
            # which filter's stack this is: a later --merge puts it in that filter's group
            ref_header = fits.getheader(ref_path)
            flt = ref_header.get('FILTER')
            if flt:
                out_hdu.header['FILTER'] = flt
            copy_colour_calibration(out_hdu.header, ref_header)
        if not copy_celestial_wcs(out_hdu.header, fits.getheader(ref_path)):
            safe_print("  [i] The reference stack has no WCS; the combined stack has none either")
        elif _cut is not None:
            shift_crpix(out_hdu.header, *_cut)
    except Exception as exc:
        # The pixels are already merged and correct, so do not fail the
        # run over metadata -- but do say so. Silently dropping these
        # left a combined stack that looked fine and could not chain.
        safe_print(f"  WARNING: could not record merge totals in the header "
                   f"({exc}); the combined stack will not chain into --merge")
    # the per-session stacks went to the temp folder, so nothing has made this one yet
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    write_fits(out_hdu, output)
    _cov = os.path.splitext(ref_path)[0] + '_coverage.fits'
    if merge_info is None and os.path.isfile(_cov):
        shutil.copyfile(_cov, os.path.splitext(output)[0] + '_coverage.fits')   # --from-stack reads it
    return combined, ref_path, merge_info


def _combine_stacks(paths: list, output: str, args, effective_args: dict,
                    earlier: Sequence[str] = ()) -> None:
    """Combine per-session linear stacks, and the ``earlier`` ones given with ``--merge``,
    into ``output`` (``_merge_stacks``), then post-process the combined stack once with the
    reference session's settings. A single stack is finished on its own."""
    combined, ref_path, _info = _merge_stacks(paths, output, args, earlier)
    Hf, Wf = combined.shape[:2]
    preview_path = os.path.splitext(output)[0] + '.jpg'
    _eff = effective_args.get(ref_path)
    _processed = None
    if _eff is not None:
        try:
            _processed = _postprocess_combined(combined, _eff, output)
        except Exception as exc:
            safe_print(f"  WARNING: post-processing the combined stack failed "
                       f"({exc}); the linear combined stack is saved and its "
                       f"preview is unprocessed")
    if _processed is not None:
        _pstarless = None
        if getattr(_eff, 'layered_stretch', False) and getattr(_eff, 'stretch', '') == 'ghs':
            from src.star_removal import starless_from_image
            _pstarless = starless_from_image(_processed)
        save_final_preview(_processed, preview_path, _eff, starless=_pstarless)
    else:
        save_final_preview(combined, preview_path, args)
    # The settings Phase 4 ran with (the reference session's, with --auto's
    # choices): without them --from-stack on the combined stack fell back to
    # the command line and rendered another image (Ring Nebula).
    save_effective_config(_eff if _processed is not None else args, output)

    safe_print(f"  ✓ Combined output: {os.path.basename(output)} ({Hf}×{Wf}×3)")
    safe_print(f"  ✓ Preview: {os.path.basename(preview_path)}")


def _non_negative_float(text: str) -> float:
    """argparse type: a finite number, 0 or more."""
    try:
        v = float(text)
    except ValueError:
        v = -1.0
    if not 0 <= v < float('inf'):
        raise argparse.ArgumentTypeError(f"must be 0 or more, got {text!r}")
    return v


def _positive_float(text: str) -> float:
    """argparse type: a strictly positive float.

    A detection threshold of 0 (or negative) admits every pixel, and the run
    reports its 500 noisiest as detections.
    """
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be greater than 0, got {value:g}")
    return value


def _realization_count(text: str) -> int:
    """argparse type: at least 2 noise realizations.

    One realization has no spread to measure. ``propagate_uncertainty`` used to
    clamp anything lower to 2 without saying so, so ``--uncertainty-realizations
    0`` quietly ran two passes.
    """
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 2:
        raise argparse.ArgumentTypeError(
            f"need at least 2 realizations to measure a spread, got {value}")
    return value



class _RemovedFlag(argparse.Action):
    """A flag whose feature was removed: accepted (and any value consumed) so
    old command lines keep parsing, recorded on ``args._removed_flags`` for a
    single notice, otherwise ignored."""

    def __call__(self, parser, namespace, values, option_string=None):
        flags = set(getattr(namespace, '_removed_flags', None) or ())
        flags.add(option_string)
        namespace._removed_flags = flags

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Streaming FITS stacker')
    g_core = p.add_argument_group('Core')
    g_frames = p.add_argument_group('Frames & calibration (Phase 1)')
    g_stack = p.add_argument_group('Registration & stacking (Phases 2-3)')
    g_post = p.add_argument_group('Post-processing (Phase 4)')
    g_out = p.add_argument_group('Output, preview & plate solving')
    # What to measure (the desktop app's Science mode shows this group, Stacking hides it).
    # --moving-objects* are read in Phase 3: see checkpoint._P23_EXTRA.
    g_science = p.add_argument_group('Science')
    g_sessions = p.add_argument_group('Multi-session, merge & checkpoint')
    g_comet = p.add_argument_group('Comet mode')
    g_debug = p.add_argument_group('Diagnostics & debugging')
    g_core.add_argument('-d', '--directory', default=None,
                   help='Session folder of light frames (required unless --from-stack).')
    g_core.add_argument('-o', '--output', default=None,
                   help='Output FITS path, or a folder (then <session>_stacked.fits and its .jpg '
                        'are generated inside it, never overwriting an existing pair). '
                        'Default: <directory>_stacked.fits')
    g_core.add_argument('--cal-dir', default=None, metavar='PATH',
                   help='Directory containing calibration frames (darks, flats, bias). '
                        'Frames are classified automatically and the best-matching subset '
                        'is selected per type (by ISO, CCD temperature, exposure, filter, '
                        'and sensor dimensions). Supplements any calibration frames already '
                        'present in --directory.')
    g_core.add_argument('--vignette-map', default=None, metavar='PATH',
                   help='Per-instrument vignetting/background calibration map (FITS, '
                        'H x W x 3) built offline by tools/build_vignette_map.py from '
                        'many past sessions of this same telescope+camera. Subtracted '
                        'per-frame right after debayer, before registration -- reduces '
                        'the gradient DBE/--bg-method wavelet has to guess at from one '
                        'session\'s sparse sky samples alone.')
    g_core.add_argument('--learned-vignette', dest='learned_vignette', action='store_true',
                   help='Learn this camera\'s fixed background shape from every session stacked '
                        'with this option, and subtract it per frame once 5 earlier sessions of '
                        'the same camera are stored -- --vignette-map without building one by hand. '
                        'Pairs with --bg-method plane. On by default with the auto advisor.')
    g_core.add_argument('--no-learned-vignette', dest='learned_vignette', action='store_false',
                   help='Neither learn nor apply the learned vignette map, even with the auto advisor on.')
    g_core.set_defaults(learned_vignette=None)
    g_core.add_argument('--health-check', action='store_true',
                   help='Analyse input frames and calibration quality without stacking')
    g_core.add_argument('--quality-sweep', action='store_true',
                   help='Walk the folder tree under -d, score every light frame with '
                        'the same quality gate stacking uses (hard failures, '
                        'statistical outliers, score below --quality-threshold%% of '
                        'each folder\'s reference), and report poor frames. Dry run '
                        'by default; add --apply to rename flagged files to '
                        '*.fits.rejected (invisible to stacking, reversible with '
                        '--sweep-undo).')
    g_core.add_argument('--apply', action='store_true',
                   help='With --quality-sweep: actually rename flagged files '
                        '(default is a dry-run report)')
    g_core.add_argument('--sweep-undo', action='store_true',
                   help='Recursively strip the .rejected suffix applied by '
                        '--quality-sweep --apply, restoring all flagged files')
    g_core.add_argument('--sweep-no-cache', action='store_true',
                   help='With --quality-sweep: ignore and do not write the '
                        '.sweepcache.json score cache (by default unchanged '
                        'frames are served from it, making re-sweeps fast)')
    g_core.add_argument('--live', action='store_true',
                   help='Real-time (live) stacking: watch the directory and fold each new '
                        'sub into a running stack as it lands, pushing the growing result '
                        'and a running SNR to whatever UI is attached (console-only on a '
                        'plain CLI run). Runs until Ctrl-C. On by default in the desktop app, '
                        'for a folder still being written to: Stop and finish there stacks '
                        'every frame with the full pipeline.')
    g_core.add_argument('--live-interval', type=float, default=4.0, metavar='SEC',
                   help='Live stacking directory poll interval in seconds (default: 4).')
    g_core.add_argument('--live-duration', type=float, default=None, metavar='MIN',
                   help='Optional live stacking time limit in minutes (default: until Ctrl-C).')
    g_core.add_argument('--stream', action='store_true',
                   help="Two-pass streaming stack of an ALREADY-COMPLETE directory: "
                        "O(1) full-resolution memory via an online (single-pass) "
                        "sigma-clip Welford accumulator, instead of materializing the "
                        "whole (N,H,W,C) aligned stack --stack-method needs. v1 "
                        "limitations vs the default pipeline: reference frame is picked "
                        "by quality score alone (no shift-centrality blend), hard-limit "
                        "quality gating only (no statistical/percentile stages), no "
                        "--elastic-registration, no drizzle, no patch-weighted combine, "
                        "no --merge. Incompatible with --live (one watches a growing "
                        "directory forever, the other expects a closed one).")
    g_core.add_argument('--stream-burnin', type=int, default=10, metavar='N',
                   help='--stream: number of frames MAD-rejected as a batch to seed the '
                        'running sigma-clip state before streaming begins (default: 10).')
    g_core.add_argument('--stream-sigma', type=float, default=None, metavar='SIGMA',
                   help='--stream: sigma-clip rejection threshold (default: '
                        '--rejection-sigma).')
    g_core.add_argument('--ui-frame-every', type=int, default=1, metavar='N',
                   help='Publish a per-frame thumbnail to the desktop app every '
                        'Nth processed light in Phase 1 (default: 1; 0 = off). '
                        'The first frame is always shown. No effect on a plain '
                        'CLI run (nothing is attached to receive it).')
    g_core.add_argument('--config', default=None, action=_ConfigAction, metavar='PATH|KEY=VALUE',
                   help='Load parameters from a TOML configuration file, or set one as KEY=VALUE. '
                        'Repeatable, e.g. --config nn_deconv_blend=0.5. CLI arguments override '
                        'config file values; KEY=VALUE overrides the file. --auto leaves every '
                        'setting the file or KEY=VALUE gives as it is, so a saved _config.toml '
                        'repeats its run. Fine-grained tuning parameters removed from the CLI can '
                        'still be set this way.')
    g_core.add_argument('--preset',
                   choices=['quick', 'quality', 'narrowband', 'galaxy', 'starfield',
                            'nebula', 'planetary', 'lunar'],
                   default=None,
                   help='Processing preset. Individual flags still override preset values. '
                        'quick: fast (mean stack, minimal denoise, no deconvolution). '
                        'quality: maximum quality (sigma_clip, all denoisers, deconvolution). '
                        'narrowband: tuned for Ha/OIII/SII data. '
                        'galaxy: galaxy imaging (GHS stretch, star reduction, bilateral denoise). '
                        'starfield: star fields (no star reduction, minimal processing). '
                        'nebula: emission/reflection nebula (GHS stretch, curvelet+ACDNR denoise). '
                        'planetary: planetary targets (no background extraction, deconvolution). '
                        'lunar: lunar surface (linear stretch, no star reduction).')
    g_core.add_argument('--dry-run', action='store_true',
                   help='Discover and classify frames, show calibration info, print effective '
                        'parameters, and estimate resource usage — without processing anything')
    g_post.add_argument('--denoiser',
                   choices=['auto', 'wavelet', 'curvelet', 'acdnr', 'bilateral', 'aniso',
                            'nn', 'none'],
                   default='auto',
                   help='Primary luma denoiser (default: auto — wavelet unless a '
                        'preset/--auto selects otherwise). '
                        'wavelet: adaptive BayesShrink DWT whose per-subband threshold is '
                        'locally reduced wherever a structure-tensor coherence map detects '
                        'elongated structure (filaments, galaxy arms) -- '
                        'curvelet/shearlet-*inspired*, not an actual ridgelet/shearlet '
                        'transform. How much that protection reduces the threshold is '
                        '--wavelet-protect (0 = plain BayesShrink). '
                        'curvelet: an alias for wavelet, kept for old command lines. '
                        'acdnr: contrast-gated sky smoothing. '
                        'bilateral / aniso: edge-preserving filters. '
                        'nn: a small neural network trained on real Origin sessions '
                        '(Noise2Noise on odd/even sub-stacks); denoises colour too, so '
                        'chroma noise reduction is skipped. '
                        'none: disable luma denoising. Chroma noise reduction is '
                        'separate (--no-chroma-nr). Fine tuning via --config.')
    g_post.add_argument('--wavelet-protect', dest='directional_protect_strength',
                   type=_unit_interval, metavar='0-1',
                   help='Structure protection for the wavelet denoiser: how strongly the '
                        'threshold is lowered where elongated structure (filaments, galaxy '
                        'arms) is detected. 0 = plain BayesShrink with no protection; '
                        'default 0.6 (or the --auto preset\'s value). Only applies with '
                        '--denoiser wavelet/curvelet.')
    g_post.add_argument('--deconvolve', choices=['off', 'rl', 'tv', 'rl-sv', 'sparse', 'nn', 'survey'],
                   default='off', dest='deconvolve_mode',
                   help='Deconvolution: off (default), rl (Richardson-Lucy), '
                        'tv (Total-Variation regularised; sharper edges, slower), '
                        'rl-sv (spatially-variant RL: a separate PSF per field tile, '
                        'corrects off-axis aberration/tilt the corners suffer), or '
                        'sparse (FISTA, L1-regularised in this project\'s own wavelet '
                        'basis rather than TV\'s spatial-gradient basis -- a different '
                        'sparsity prior, tune via --config deconvolve_sparse_lambda, '
                        'default 0.01). '
                        'nn: a network trained on Origin sessions that narrows stars by 8-18%% '
                        'and removes noise; it replaces the denoiser and chroma noise reduction. '
                        'survey: nn, then fused with the field\'s own Pan-STARRS image (downloaded, '
                        'north of Dec -30): much sharper, but part of the detail comes from the '
                        'survey, not your data; the outputs say so in their headers. Falls back to '
                        'nn where it cannot run. '
                        'PSF options (blind PSF, iterations, model) via --config.')
    g_post.add_argument('--nn-deconv-blend', type=_unit_interval, default=None, metavar='FRAC',
                   dest='nn_deconv_blend',
                   help='With --deconvolve nn: the share (0-1) of the deconvolver output kept; '
                        'the rest is the neural denoiser output. Lower values leave less sky noise '
                        'and keep faint galaxy contrast, higher values sharpen more. '
                        'Default: automatic (0.75; with --auto galaxies 0.35).')
    g_post.add_argument('--nn-uncertainty', action='store_true', dest='nn_uncertainty',
                   help='With --deconvolve nn: also write <output>_nn_uncertainty.fits, a calibrated '
                        'per-pixel half-width of the sharpened fine detail (90%% of pixels within it '
                        'on 90%% of images like the calibration set of Origin stacks, checked against '
                        'SDSS / Legacy Surveys images). Large values mark detail the network made '
                        'up or changed most; saturated star cores are left blank.')
    g_post.add_argument('--nn-local-optics', action='store_true',
                   dest='nn_tilt_equalise',
                   help='With --deconvolve nn: apply a conservative local optical correction '
                        'that measures star width across the field and selectively sharpens '
                        'softer regions toward the sharpest region. Off by default.')
    g_out.add_argument('--share-card', action='store_true', default=False,
                   help='Also write <output>_share.jpg: the finished picture with a caption '
                        'strip under it (target, date, exposure, telescope, focal length, '
                        'ISO or gain, filter and "Processed with OriginStack"), ready to '
                        'post. The plain preview JPEG is unchanged.')
    g_out.add_argument('--share-text', default=None, metavar='TEXT',
                   help='With --share-card: a line of your own in the caption strip, such as '
                        'your name or the sky conditions.')
    g_out.add_argument('--look', type=_look_file, default=None, metavar='FILE',
                   help='Make the picture with a saved look: its stretch, detail, curves and '
                        'colour. FILE is the <output>_look.json that Apply and save in the desktop '
                        'app writes beside the picture. It replaces --stretch, --stretch-color, the '
                        'GHS settings and the preview black point, including what --auto picks '
                        '(planetary video takes only the finishing). Only the pictures change, '
                        'never the FITS.')
    g_out.add_argument('--export', default=None, metavar='FMT[,FMT]',
                   help='Extra output formats alongside FITS: tiff (32-bit float), '
                        'xisf (PixInsight), png (the preview JPEG\'s image, lossless 8-bit), '
                        'png16 (the preview as a 16-bit PNG, for further editing without '
                        'banding). E.g. --export tiff,png16')
    g_debug.add_argument('--debug', default=None, metavar='KIND[,KIND]',
                   help='Debug artefacts, comma-separated: '
                        'registration (per-frame diagnostics, implies -v), '
                        'diagnostic (FITS snapshot before each post-processing step; '
                        'directory via --config diagnostic_dir), '
                        'intermediates (keep aligned per-frame FITS), '
                        'masks (save the star mask FITS).')
    g_post.add_argument('--linear-only', action='store_true', default=False,
                   help='Stop at the linear stack: leave out all post-processing (Phase 4), '
                        'which never changes the output FITS. For finishing the stack in Siril, '
                        'PixInsight or similar. The preview JPEG is then a plain stretch of the '
                        'linear stack, and anything built on post-processing (--remove-stars, '
                        '--detail-check, --uncertainty-propagate, --hdr-combine, the comparison '
                        "with the Origin's own stack) is left out too. Run --from-stack on the "
                        'FITS later to post-process it without stacking again.')
    g_post.add_argument('--gas-strength', type=_non_negative_float, default=5.0, metavar='K',
                   help='With --gas-layers: how much of the hydrogen and oxygen light is added to the '
                        'picture, times its own brightness (default 5; 0 = none). Can be changed '
                        'later with --from-stack.')
    g_post.add_argument('--skip-step', action='append', default=[], metavar='STEP',
                   help='Skip a named post-processing step. Can be specified multiple times. '
                        'Steps: hot_pixel, background, chroma_nr, sky_floor, '
                        'sky_residual, sky_pedestal, bilateral, '
                        'acdnr, wavelet (alias: curvelet), nn, deconvolve, star_reduce, local_contrast, '
                        'sky_neutralize, edge_bands, remove_stars, starless_process')
    g_stack.add_argument('--no-proper-coadd', dest='proper_coadd', action='store_false',
                   help='Turn off proper image coaddition (Zackay & Ofek 2017), on by default: '
                        'after the normal stack is built, the same frames are recombined '
                        "weighting each spatial frequency by each frame's own measured PSF, "
                        'transparency and noise, so the sharpest frames carry the fine detail '
                        '(outliers are first replaced against the normal stack). Measured vs '
                        'the plain stack on three real sessions: stars 1.3-2.7%% narrower, '
                        'noise equal or lower; costs ~15-40 s. Falls back to the normal stack '
                        'when no PSF can be measured.')
    g_stack.add_argument('--gpu-coadd', dest='gpu_coadd', action='store_true',
                   help='Run the combine pass of the proper coadd on the GPU (Vulkan, DX12 or '
                        'Metal through wgpu; any vendor). Opt-in: needs astro_native '
                        '0.66 or later (see dev-notes/gpu-coadd.md), a GPU with about 1 GB free, and frames of at most '
                        '4064 px with 3 channels. On a 206-frame session the pass took 9 s '
                        'instead of 17 s and the stack differed from the CPU stack by about '
                        '1e-5 of its noise (float32 on the GPU: close, not bit-identical). '
                        'Falls back to the CPU pass, with a note, when the GPU is missing, '
                        'integrated (slower than the CPU on a real session) or fails. On a '
                        'laptop use a high-performance power plan (Windows "Balanced" held an '
                        'RTX 3050 at a 210 MHz compute clock, 2.5x slower than the CPU); a GPU '
                        'that proves slower than the CPU during the pass is dropped.')
    g_stack.add_argument('--outlier-masks', dest='outlier_masks', action='store_true',
                   default=False,
                   help='Before the combine, mask whole outlier regions in each frame '
                        '(satellite and plane trails, meteors) instead of single pixels: '
                        'pixels far from the median of all frames are flagged, the flagged '
                        'regions are grown by one pixel, filled and cleaned of isolated '
                        'pixels, and every pixel under the mask is replaced by that median '
                        '(after Gnuastro\'s madclip-maskfilled). Catches the faint wings of a '
                        'trail that per-pixel rejection keeps. Opt-in; needs 5 or more frames '
                        'and costs one extra read of the aligned stack.')
    g_stack.add_argument('--outlier-mask-sigma', dest='outlier_mask_sigma', type=float,
                         default=4.0, metavar='K',
                   help='With --outlier-masks, flag a pixel when it is more than K MAD-sigma '
                        'from the median of all frames (default 4).')
    g_stack.add_argument('--full-field', dest='full_field', type=float, nargs='?',
                         const=0.5, default=0.5, metavar='FRAC',
                   help='Keep the field outside the common crop (on by default; '
                        '--full-field 0 or --no-full-field turns it off). The common crop '
                        'is the rectangle EVERY frame covers, which dithering, drift and '
                        'field rotation shrink; this extends it to the largest rectangle in '
                        'which every pixel is covered by at least FRAC of the frames '
                        '(default 0.5), combining each outer pixel from the frames that '
                        'cover it. Depth is not uniform: edges are noisier '
                        '(<output>_coverage.fits records the per-pixel frame count). Skipped '
                        'with --drizzle-scale > 1, --cfa-drizzle, --elastic-registration, '
                        '--comet-mode or --uncertainty-map.')
    g_stack.add_argument('--no-full-field', dest='full_field', action='store_const', const=0.0,
                         help=argparse.SUPPRESS)
    g_stack.add_argument('--cfa-drizzle', dest='cfa_drizzle', action='store_true',
                   help='Bayer-aware drizzle: after stacking, recombine each frame\'s '
                        'MEASURED colour samples (never the interpolated ones) onto the '
                        'output grid, so R/B/G are not built from debayer guesses. Needs '
                        'OSC data, --debayer-method malvar and a dithered/rotating '
                        'session (more frames = better; the field rotation of an alt-az '
                        'mount is the dither). Sharper stars and less colour error, but '
                        'higher per-pixel noise than a normal stack (no interpolation '
                        'smoothing). MEASURED on a real, well-sampled stack (FWHM 4.9 px, 148 '
                        'frames): luma noise -13%% but chroma noise 2.1x, no sharpness '
                        'gain (26 s with the native kernel) -- so it is for undersampled data (FWHM under '
                        '~2.5 px), not a general quality upgrade. Uses --drizzle-scale and '
                        '--drizzle-pixfrac. Not supported with --elastic-registration. '
                        'Off by default.')
    g_stack.add_argument('--banding-removal', dest='banding_removal', action='store_true',
                   help='Remove per-row / per-column offsets (CMOS banding) from each '
                        'calibrated frame before debayering: measured per Bayer colour '
                        'plane against its own trend, highlight-protected, and only where '
                        'the offset exceeds its own standard error, so a clean frame is '
                        'left untouched. Tune via --config banding_amount (0-1, default '
                        '1.0) and banding_sigma (highlight cut, default 3.0). Off by '
                        'default.')
    g_stack.add_argument('--transparency-min', dest='transparency_min', type=_unit_interval,
                   metavar='0-1',
                   help='Drop frames whose transparency -- the median flux of a fixed '
                        'star ensemble relative to the session median (1.0 = typical) -- '
                        'falls below this. Catches thin cloud and haze that dim the stars '
                        'without changing FWHM or SNR much. 0 (default) only reports it; '
                        '0.8 is a sensible starting point.')
    g_science.add_argument('--lightcurve-analysis', dest='lightcurve_analysis',
                   action='store_true',
                   help='After --photometry-timeseries, search the target and the most '
                        'variable stars for periods (Lomb-Scargle, with a false-alarm '
                        'probability) and dips (box-least-squares search + a trapezoid '
                        'transit fit with errors and a BIC test); writes '
                        '<output>_lightcurve_analysis.csv. Needs --photometry-timeseries.')
    g_post.add_argument('--checkup', dest='checkup', action='store_true',
                   help='Afterwards, write <output>_checkup.html: the three things most worth '
                        'fixing in this picture, each with a marked crop and one fix, from '
                        'measurements of the stack, the finished picture and the session. '
                        'Turns on --session-report and --detail-check (two more post-processing '
                        'passes). To check a picture you already have, from any program: '
                        '"originstack.py checkup FILE".')
    g_post.add_argument('--session-report', dest='session_report', action='store_true',
                   help='Write <output>_session.png (FWHM, transparency, SNR, background, '
                        'drift, field rotation, ellipticity, residual and temperature '
                        'against time) and <output>_session.csv, and print the drift rate, '
                        'any periodic tracking error, the field-rotation rate and any '
                        'FWHM-vs-temperature focus drift.')
    g_stack.add_argument('--noise-validate', dest='noise_validate', action='store_true',
                   help='Stack the odd and even frames separately and use their difference '
                        'as an empirical noise measurement: writes <output>_noise.fits (the '
                        'full stack\'s per-pixel noise sigma, per channel) and '
                        '<output>_consistency.fits (local correlation between the halves: '
                        'where structure is repeatable vs noise), and prints the measured '
                        'noise against per-frame noise / sqrt(N). Needs a non-drizzle '
                        'stack method with an aligned-frame array.')
    g_science.add_argument('--moving-objects', dest='moving_objects', action='store_true',
                   help='Search the aligned frames for asteroids and other slow movers: '
                        'per-frame residuals against the stack are linked into straight '
                        'tracks by voting in velocity space (a mover must appear in >= '
                        '25%% of frames and move more than ~2 FWHM over the session). '
                        'Writes <output>_moving_objects.csv. Needs a non-drizzle stack '
                        'method with an aligned-frame array.')
    g_science.add_argument('--moving-objects-stack', dest='moving_objects_stack',
                   action='store_true',
                   help='Implies --moving-objects; also writes <output>_moving_N.fits, a '
                        'median stack of a small window following each of the first '
                        'three tracks, so a mover too faint for any one frame comes up '
                        'out of the noise.')
    g_science.add_argument('--synthetic-tracking', dest='synthetic_tracking', action='store_true',
                   help='Implies --moving-objects; also searches for movers too faint for any '
                        'single frame: the star-subtracted frames are shifted and added along '
                        'every trial velocity up to --synthetic-tracking-max-speed and each '
                        'sum is searched (synthetic tracking, Zhai et al. 2024). A mover must '
                        'reach --synthetic-tracking-snr in the sum, show in each half of the '
                        'session and be brighter moving than standing still. Tracks the '
                        'per-frame search did not find are added, marked "synthetic". Takes '
                        'about a minute on an 80-frame session. Experimental.')
    g_science.add_argument('--synthetic-tracking-snr', dest='synthetic_tracking_snr', type=float,
                   default=7.0, metavar='SNR',
                   help='Detection threshold in the shifted sum, in sigma (default 7).')
    g_science.add_argument('--synthetic-tracking-max-speed', dest='synthetic_tracking_max_speed',
                   type=float, default=1.5, metavar='PX_PER_MIN',
                   help='Fastest trial motion, in aligned pixels per minute (default 1.5, '
                        'about 2.2"/min at the Origin\'s scale: the main belt and slow '
                        'near-Earth asteroids). The time grows with its square.')
    g_stack.add_argument('--distortion-model', dest='distortion_model', action='store_true',
                         default=True, help=argparse.SUPPRESS)
    g_stack.add_argument('--no-distortion-model', dest='distortion_model', action='store_false',
                   default=True,
                   help='Turn off the session distortion model, on by default. '
                        'Fit one radial optical distortion for the whole session (two '
                        "coefficients, from every frame's star matches) and apply it as a "
                        'per-frame correction in the single resample pass. Reduces the '
                        'registration residual a rigid fit leaves on rotated/shifted frames '
                        'and gives every frame the same correction, even those with few '
                        'stars. Only applied when it clearly helps on frames the fit did '
                        'not see. Not run while --elastic-registration fits its own field '
                        'per frame (turn that off with --no-elastic-registration to use '
                        'this one).')
    g_stack.add_argument('--no-registration', action='store_true')
    g_stack.add_argument('--no-affine', action='store_true',
                   help='Disable affine (rotation+translation) registration; use translation-only')
    g_stack.add_argument('--no-reg-residual-reject', dest='reg_residual_reject',
                   action='store_false', default=True,
                   help='Disable dropping frames whose post-registration star-position '
                        'RMS residual exceeds an adaptive threshold (%.1f-%.1fpx, scaled to '
                        'the reference frame\'s measured FWHM/SNR; on by default: this '
                        'catches frames a bad affine/FFT registration passed through '
                        'undetected -- an actual measured alignment error, not a '
                        'heuristic). Rejected frames still count in the summary; '
                        'reg_residual_px is recorded in each frame\'s metrics either way.'
                        % (Config.REG_RESIDUAL_MAX_PX, Config.REG_RESIDUAL_MAX_PX_CAP))
    g_stack.add_argument('--no-reg-residual-check', action='store_true',
                   help='Skip the post-registration residual check entirely (no '
                        'diagnostic, no rejection) -- faster but no safety net')
    g_stack.add_argument('--elastic-registration', dest='elastic_registration',
                         action='store_true', default=None, help=argparse.SUPPRESS)
    g_stack.add_argument('--no-elastic-registration', dest='elastic_registration',
                   action='store_false', default=True,
                   help='Turn off elastic registration. By default it is used where the '
                        'residual check shows it helps: the stars of the sampled frames sit '
                        'at least 15 percent (and 0.1 px) closer after a local field, scored on '
                        'stars the field was not fit to (--elastic-registration: on every '
                        'session). Fit a smooth per-frame local (non-rigid) displacement field '
                        'from matched-star residuals after global affine registration, '
                        'correcting spatially-varying distortion (differential '
                        'atmospheric refraction, field rotation across the frame, tube '
                        'flexure) that a single affine transform per frame cannot fix. '
                        'Composed into the same single resampling pass as the affine '
                        'warp (no extra blur pass), and honoured by both plain and '
                        '--drizzle-scale stacking. Requires >= %d matched stars per '
                        'frame (falls back to affine-only otherwise) and clamps the '
                        'fitted displacement to %.1fpx. Where it fits a field, the stack '
                        'keeps the common crop (no --full-field), and every frame gets '
                        'the residual check.'
                        % (Config.LOCAL_WARP_MIN_STARS, Config.LOCAL_WARP_MAX_DISPLACEMENT_PX))
    g_frames.add_argument('--exclude-frames', default='', metavar='NAMES',
                   help='Light frames to leave out of the stack, by file name (comma separated, '
                        'e.g. light_003.fits,light_017.fits). The desktop app fills this in from '
                        'its frame-quality graph. Named frames that are not found are ignored.')
    g_frames.add_argument('--master-method', choices=['median', 'mean', 'robust_pca'],
                   default='median',
                   help='Master bias/dark/flat combine method (default: median). '
                        'robust_pca: Principal Component Pursuit low-rank + sparse '
                        'decomposition -- separates the true shared pattern (flat-field '
                        'vignetting, fixed dark current) from sparse outliers (dust motes '
                        'that shifted between sessions, transient hot pixels) more '
                        'explicitly than median\'s per-pixel order statistic. Needs >= %d '
                        'frames per calibration type (falls back to median otherwise); '
                        'loads the full stack into memory and is slower than median/mean.'
                        % Config.ROBUST_PCA_MIN_FRAMES)
    g_frames.add_argument('--dark-temp-model', action='store_true',
                   help='Fit a per-pixel polynomial of dark signal vs. sensor temperature '
                        'across the whole dark library, then evaluate it at the lights\' '
                        'own temperature -- instead of select_matching_darks\' nearest-'
                        'temperature selection. Lets a smaller dark library cover a wider '
                        'range of session temperatures via interpolation rather than '
                        'requiring a near-exact match. Assumes the dark library is already '
                        'homogeneous in ISO/gain and exposure time (does not also model '
                        'those). Needs >= 3 distinct temperatures across the dark library; '
                        'falls back to select_matching_darks otherwise.')
    g_frames.add_argument('--flat-from-lights', action='store_true',
                   help='When no flat frames are available, derive a synthetic flat/'
                        'vignetting map from the light frames themselves via robust-PCA '
                        'low-rank/sparse decomposition (same decomposition --master-method '
                        'robust_pca uses for real calibration frames): the low-rank '
                        'component of the raw light stack is the shared sensor pattern '
                        '(vignetting, dust), while stars and nebula structure -- sparse '
                        'and slightly shifted frame-to-frame by dithering -- are separated '
                        'out as the sparse component. Approximate (a static, undithered '
                        'target can partially leak into the low-rank component) -- opt-in, '
                        'not a substitute for real flats when they exist. Needs >= %d '
                        'light frames; ignored when dedicated flat frames were discovered.'
                        % Config.ROBUST_PCA_MIN_FRAMES)
    g_frames.add_argument('--no-session-cfa-eq', action='store_false', dest='session_cfa_eq',
                   default=True,
                   help='Re-measure the G1/G2 gain and 2x2 green offsets on every frame '
                        '(6 sigma-clipped medians each) instead of measuring them once per '
                        'session (>= %d light frames, Malvar debayer). The per-session values '
                        'are a property of the sensor and are less noisy than a per-frame '
                        'estimate; Debayer runs ~2.4x faster.' % Config.SESSION_CFA_MIN_FRAMES)
    g_frames.add_argument('--mono', action='store_true',
                        help='The frames are from a monochrome camera: read every single-channel '
                        'frame as greyscale, never as a colour mosaic, whatever its headers say. '
                        'Not needed when the frames say so themselves: no BAYERPAT and a FILTER '
                        'header, a filter-named folder (L, R, G, B, Ha, OIII, SII), or a mono '
                        'camera name (ZWO ...MM, QHY ...M)')
    g_frames.add_argument('--no-quality-filter', action='store_false', dest='quality_filter',
                   default=True,
                   help='Disable automatic rejection of the lowest-quality frames')
    g_frames.add_argument('--quality-threshold', type=float, default=50.0,
                   help='Reject frames whose score falls more than this percent below the '
                        'reference score (90th-percentile of the session, default: 50). '
                        'E.g. 50 keeps every frame with score >= 50%% of the reference. '
                        'Use --no-quality-filter to disable entirely.')
    g_core.add_argument('-v', '--verbose', action='store_true')
    g_stack.add_argument('--stack-method',
                   choices=['mean', 'median', 'sigma_clip', 'winsorized',
                            'percentile', 'esd', 'linear_fit',
                            'ivw', 'wavelet', 'auto'],
                   default='auto',
                   help='Stacking/rejection method. '
                        'sigma_clip: MAD-based iterative rejection (default for dithered data). '
                        'winsorized: like sigma_clip but clips to boundary instead of rejecting. '
                        'percentile: reject outside [low,high] percentile (good for <8 frames; '
                        'subsumes the removed trimmed_mean method -- same reject-tails-then-'
                        'average operation, just parameterized by percentile bounds instead of '
                        'a trim fraction). '
                        'esd: Grubbs/ESD test (best for <15 frames, needs scipy). '
                        'linear_fit: PixInsight-style Linear Fit Clipping -- sorts each pixel\'s '
                        'per-frame stack ascending and fits a line to value-vs-rank, rejecting '
                        'samples whose residual from that fit exceeds sigma_low/sigma_high; '
                        'more robust to non-Gaussian tails than sigma-clip\'s mean/std test '
                        '(tune via --config: linear_fit_sigma_low/_sigma_high/_iters). '
                        'ivw: inverse-noise-variance-weighted mean (the Gauss-Markov-optimal '
                        'linear combiner) -- weights each frame by 1/noise^2 from its own '
                        'measured Phase 1 background sigma; no rejection, pair with '
                        '--cosmic-ray-rejection/--trail-reject (tune gain via --config '
                        'ivw_gain for an added per-pixel shot-noise term). '
                        'wavelet: decompose every frame and sigma-clip-combine each wavelet '
                        'subband across frames (reuses --rejection-sigma/-iters/-estimator), '
                        'then reconstruct -- preserves faint fine-scale structure a pixel-domain '
                        'outlier test can shave off, at the cost of N wavelet transforms per '
                        'channel (slower than the pixel-domain methods). Not compatible with '
                        '--drizzle-scale > 1 (v1 limitation); tune depth via --config '
                        'wavelet_combine_levels (default 4). '
                        'auto: choose based on frame count (<8->percentile, else sigma_clip). '
                        'mean/median: no rejection.')
    g_stack.add_argument('--uncertainty-map', action='store_true',
                   help='With --stack-method ivw, also write a per-pixel uncertainty '
                        '(standard error) map to <output>_sigma.fits -- the Gauss-Markov '
                        'estimator\'s own 1/sqrt(sum of inverse-variance weights), exposing '
                        'bookkeeping the combine already computes rather than adding new '
                        'analysis. One confidence map (channel weights averaged), not '
                        'per-channel. No effect with other stack methods (only ivw computes '
                        'an exact analytic per-pixel variance).')
    g_stack.add_argument('--uncertainty-propagate', action='store_true',
                   help='Carry the Phase 3 uncertainty map through the Phase 4 '
                        'post-processing chain and write the result to '
                        '<output>_sigma_final.fits, plus a confidence (signal-to-noise) '
                        'map to <output>_snr.fits. Works by pushing '
                        '--uncertainty-realizations noise realizations through the real '
                        'post-processing chain and measuring the per-pixel spread, which '
                        'handles the nonlinear denoise/deconvolve steps that have no analytic '
                        'variance propagation, at the cost of that many extra Phase 4 '
                        'passes. Steps that estimate their parameters from the data '
                        '(BayesShrink, sky sigma) see slightly more noise in each '
                        'realization than in the real image, so the result is biased a few '
                        'percent low for this pipeline\'s own denoisers; the log warns if '
                        'the chain adapts strongly enough for that to matter. Memory: holds '
                        'a copy of the linear stack plus two float64 accumulators (~1.1 GB '
                        'at 24 MP). Best paired with --stack-method ivw (a real analytic '
                        'per-pixel input sigma); with any other combine the input sigma '
                        'falls back to a spatially flat sky-noise estimate and the log says so.')
    g_stack.add_argument('--uncertainty-realizations', type=_realization_count, default=8, metavar='K',
                   help='Noise realizations for --uncertainty-propagate (default: 8). '
                        'Relative error on the propagated sigma is roughly 1/sqrt(2K) '
                        '(~25%% at 8, ~18%% at 16). Runtime is K extra post-processing passes.')
    g_stack.add_argument('--error-aware-stretch', type=float, default=None, metavar='SIGMA',
                   help='Set the preview JPEG black point at the SIGMA-confidence contour '
                        'from --uncertainty-propagate, so anything the propagated error bars '
                        'cannot separate from sky is clipped to black instead of being '
                        'stretched into apparent structure. Typical: 3. Requires '
                        '--uncertainty-propagate.')
    g_stack.add_argument('--rejection-sigma', type=float, default=3.0,
                   help='Sigma threshold for pixel rejection in sigma_clip/winsorized stacking (default: 3.0)')
    g_stack.add_argument('--rejection-iters', type=int, default=3,
                   help='Number of clipping iterations for sigma_clip stacking (default: 3)')
    g_stack.add_argument('--planetary-align', choices=['off', 'frame', 'multipoint'],
                   default='off',
                   help='Opt-in lucky-imaging stacker for planetary video (Jupiter, '
                        'Saturn, Mars...) in SER, AVI, MP4 or MOV. Prefer SER or uncompressed '
                        'AVI (Y800, 8/24-bit RGB, Y16): compressed video has already lost '
                        'fine detail and is not linear; reading it needs PyAV (pip install '
                        'av) and temporary disk space, about 6 GB per minute of full-HD '
                        'video. Each video file in the input folder is stacked '
                        'on its own: frames are ranked by sharpness and the best '
                        '--planetary-keep fraction is aligned and averaged. frame: one '
                        'shift per frame. multipoint: a grid of alignment points over the '
                        'disk, each with its own shift and its own best frames, so local '
                        'atmospheric distortion is corrected (on simulated video 15-25%% '
                        'less blur than frame). Output is a linear, unsharpened FITS plus '
                        'a sharpened preview JPEG; the deep-sky pipeline does not run. '
                        'off (default): SER frames go through the normal pipeline, except '
                        'that a folder holding only video of a planet uses multipoint.')
    g_stack.add_argument('--planetary-keep', type=float, default=0.25, metavar='FRACTION',
                   help='Fraction of frames stacked by --planetary-align (per alignment '
                        'point in multipoint mode), 0-1 (default: 0.25)')
    g_stack.add_argument('--planetary-ap-size', type=int, default=0, metavar='PX',
                   help='Alignment point box size in pixels for --planetary-align '
                        'multipoint (default: 0 = about a quarter of the planet\'s '
                        'diameter, 24-112 px)')
    g_stack.add_argument('--planetary-surface', choices=['auto', 'on', 'off'], default='auto',
                   help='Planetary video of the Moon or the Sun filling the frame: stack the '
                        'whole frame, with alignment points over everything lit, instead of '
                        'looking for a disk on a dark sky. auto (default): when the target is '
                        'cut by the frame edge or nearly fills it.')
    g_stack.add_argument('--video-bayer', choices=['auto', 'none', 'RGGB', 'BGGR', 'GRBG', 'GBRG'],
                   default='auto',
                   help='Colour layout of an 8- or 16-bit AVI, which cannot record one (the '
                        'ZWO Seestar\'s RAW video saves its colour mosaic this way). auto '
                        '(default): read from the frames; red and blue are assumed as on the '
                        'usual sensor (GRBG, the Seestar S50\'s, or RGGB). none: mono.')
    g_stack.add_argument('--planetary-derotate', default=None, metavar='PLANET|HOURS',
                   help='With --planetary-align: derotate every frame on the sphere to the '
                        'middle of the capture before aligning and stacking, so a long capture '
                        'is not smeared by the planet\'s spin (jupiter, saturn, mars, or a '
                        'rotation period in hours). Needs per-frame times: a SER file with timestamps, an MP4 or a MOV. '
                        'The spin axis and direction are measured from the video unless '
                        '--planetary-pole-angle is given. Off by default.')
    g_stack.add_argument('--planetary-pole-angle', type=float, default=None, metavar='DEG',
                   help='With --planetary-derotate: the north pole\'s direction on the image, '
                        'in degrees counter-clockwise from up (default: measured).')
    g_stack.add_argument('--planetary-pole-tilt', type=float, default=0.0, metavar='DEG',
                   help='With --planetary-derotate: the planet-centred latitude of the centre '
                        'of the disk as seen from Earth, in degrees, positive toward the pole '
                        'of --planetary-pole-angle (Jupiter stays within 3.5; Saturn up to 27). '
                        'Default 0.')
    g_frames.add_argument('--debayer-method', choices=['rcd', 'malvar', 'menon2007'], default='rcd',
                   help='Debayering method (all native Rust kernels, no external '
                        'dependency). rcd (default; Ratio Corrected Demosaicing, also '
                        'Siril\'s default): on a real 158-frame session its stack had '
                        '5/15/12%% less R/G/B noise than malvar at 1.6%% wider stars '
                        'and lower interpolation error on stars; ~1.1 s/frame vs '
                        'malvar\'s 0.2. malvar (Malvar-He-Cutler, the default before '
                        '2026-10): fastest, and the only one with session-constant '
                        'CFA equalisation. menon2007 (DDFAPD directional filtering): '
                        'higher fidelity on fine periodic detail, slower.')
    g_frames.add_argument('--white-balance', choices=['none', 'grayworld', 'whitepatch'], default='grayworld')
    g_frames.add_argument('--no-bayer-autodetect', dest='bayer_autodetect', action='store_false',
                   default=True,
                   help='Disable Bayer row-orientation autodetection (see autodetect_bayer_orientation '
                        'in src/debayer.py): some capture software writes a BAYERPAT header that '
                        'does not match the actual row orientation of the pixel data, and by default '
                        'the session\'s reference frame is checked once and corrected if the G1/G2 '
                        'green sub-pixel imbalance exceeds the sensor-noise range. Disable if this '
                        'heuristic misfires on a legitimately imbalanced sensor/target.')
    g_stack.add_argument('--drizzle-scale', type=float, default=1.0,
                   help='Drizzle scale factor (e.g. 2.0 for 2x super-resolution, 1.0 = disabled)')
    g_stack.add_argument('--super-res-iters', type=int, default=0, metavar='N',
                   help='Iterative back-projection (IBP, Irani & Peleg 1991) super-resolution '
                        'refinement passes after drizzle (default: 0 = off; only meaningful '
                        'with --drizzle-scale > 1). Each iteration forward-simulates what '
                        'every original frame should look like given the current estimate '
                        '(inverse-warp + PSF blur), compares to what was actually observed, '
                        'and back-projects the residual correction. Genuine resolution gain '
                        'beyond drizzle\'s one-shot linear resample -- but like any inverse-'
                        'problem iteration, more isn\'t always better: it converges then '
                        'starts amplifying noise past a scene-dependent point (measured on '
                        'synthetic data: RMSE bottoms out around 5 iterations, then rises '
                        'again by ~10). 5 is a reasonable starting point; watch the output '
                        'rather than maximising N. '
                        'Needs a PSF estimate (same estimator as --drizzle-kernel psf/'
                        '--deconvolve rl) -- skipped with a warning if that fails. Not yet '
                        'compatible with --elastic-registration (tune step size via --config '
                        'ibp_relax, default %.1f).' % Config.IBP_RELAX)
    g_stack.add_argument('--imagemm', type=int, default=0, metavar='N',
                   help='Joint multi-frame restoration (ImageMM, Sukurdeep et al. 2025), off by '
                        'default: after the proper coadd, restore the aligned frames together '
                        'into one sharper image with up to N iterations (30 to 100 is typical; '
                        'it stops early once the image stops changing). Frames of similar '
                        'seeing are merged into up to 8 groups, each fitted with its own PSF, '
                        'so it gains most when the seeing changed during the session (on '
                        'simulated frames, 7-31%% closer to the truth than deconvolving the '
                        'proper coadd). It is a deconvolution, so noise rises with N: the result '
                        'is written beside the stack as <output>_imagemm.fits (one '
                        '<output>_<session>_imagemm.fits per session when sessions are stacked '
                        'separately) and never replaces '
                        'it or feeds photometry (--from-stack processes it). Needs the proper '
                        'coadd (not with --no-proper-coadd). Measured on a 6-megapixel colour '
                        'stack with 4 CPU cores: about 7 s per iteration and 3 GB of memory.')
    g_stack.add_argument('--imagemm-scale', type=int, choices=[1, 2], default=1, metavar='S',
                   help='With --imagemm: restore onto a pixel grid S times finer (default 1; 2 = '
                        'twice the resolution, four times the pixels). The finer grid is fitted '
                        'through each seeing group\'s PSF, so it is a deconvolution onto smaller '
                        'pixels, not drizzle: it gains most on small, undersampled stars (FWHM '
                        'under ~3 px). On simulated frames it ended 4-17%% closer to the truth than '
                        'the S = 1 result scaled up, with the same star flux and sky noise. Pixel '
                        'values keep the stack\'s scale (as drizzle\'s do). Costs about 5x '
                        '--imagemm alone: on a 6-megapixel colour stack with 4 CPU cores, about '
                        '35 s per iteration and 5 GB of memory.')
    g_stack.add_argument('--drizzle-kernel', choices=['lanczos3', 'psf', 'magic'], default='lanczos3',
                   help='Drizzle resample kernel (default: lanczos3; only matters when '
                        '--drizzle-scale > 1). psf: build the resample kernel from the '
                        'session\'s own estimated PSF (Moffat fit to reference-frame stars, '
                        'same estimator as --deconvolve rl) via a windowed Wiener inverse '
                        'filter -- mild built-in sharpening during resample (tune '
                        'aggressiveness via --config drizzle_psf_wiener_k, default %.3f; '
                        'lower = sharper but more prone to ringing/noise gain). NOT simply '
                        'the raw PSF shape as the kernel -- that measurably broadens stars '
                        '(convolving an already-blurred profile with itself again), which '
                        'was verified and corrected during development. Cropped to a small '
                        '%dx%d tap radius (a resample kernel, not a full deconvolution pass '
                        '-- pair with --deconvolve for a bigger correction). Falls back to '
                        'lanczos3 if PSF estimation fails (too few reference stars) or with '
                        '--elastic-registration (the elastic warp path doesn\'t use this '
                        'kernel). magic: Costella\'s base Magic Kernel (quadratic B-spline, '
                        'provably non-negative -- ringing-free unlike Lanczos-3\'s negative '
                        'sidelobes, at the cost of being softer by construction). This is '
                        'the base kernel only, not the sharpened "Magic Kernel Sharp" '
                        'variant.' % (Config.DRIZZLE_PSF_WIENER_K, Config.DRIZZLE_PSF_KERNEL_SIZE,
                                      Config.DRIZZLE_PSF_KERNEL_SIZE))
    g_core.add_argument('--use-gpu', action='store_true',
                   help='Use CuPy for available operations')
    g_stack.add_argument('--aligned-stack', choices=['half', 'full'], default='half',
                   help='How the aligned frames are held between alignment and the combine. '
                        'half (default): 16-bit floats relative to each frame\'s sky level -- '
                        'half the memory, and half the disk traffic on a session that does not '
                        'fit in RAM; each sample is rounded by at most 1/4096 of its distance '
                        'from the sky level, thousands of times below the noise. Used with the '
                        'default combine (sigma-clip with patch weighting, proper coadd); other '
                        'stack methods, --local-normalize, --moving-objects and --gpu-coadd '
                        'keep 32-bit floats. full: 32-bit floats always, as in earlier releases.')
    g_core.add_argument('--frame-store', choices=['auto', 'ram', 'disk'], default='auto',
                   help='Where the per-session frame arrays live (tens of GB on long '
                        'sessions). auto (default): the aligned stack in RAM when it fits '
                        '(20%% of total memory plus room for the workers stays free), the '
                        'Phase 1 arrays in temp files unless the temp disk would be left '
                        'short. ram: everything in RAM, no temp files. disk: everything '
                        'in temp files.')
    g_core.add_argument('--no-compress-phase1', dest='compress_phase1', action='store_false',
                   help='Disable automatic/forced lossless compression of Phase 1 frames.')
    g_core.add_argument('--compress-phase1', dest='compress_phase1', action='store_true',
                   help='Force lossless Rust LZ4 compression of Phase 1 RGB/luminance frames, '
                        'even when the memory estimate says it is not needed.')
    g_core.set_defaults(compress_phase1=None)
    g_core.add_argument('--temp-dir', default=None, metavar='DIR',
                   help='Folder for temporary files (default: the system temp folder). A '
                        'long session needs a lot of room there -- about 100 MB per light '
                        'frame plus 70 MB per frame for alignment, so ~145 GB for 850 '
                        'lights -- so point this at a drive with space. Leftover files from '
                        'a run that crashed are removed at the next start.')
    g_core.add_argument('--gpu-phase1', choices=['auto', 'on', 'off'], default='auto',
                   help='With --use-gpu: where Phase 1 frame processing runs. '
                        '"auto" (default) keeps it on the CPU process pool unless the '
                        'card fits at least one GPU worker per CPU core -- only '
                        'calibration runs on the GPU, and a VRAM-capped worker count '
                        'measured no faster than all CPU cores. '
                        'The GPU is still used for later phases (e.g. RL deconvolution).')
    g_out.add_argument('--plate-solve', action='store_true',
                   help='Plate-solve the stack and write a WCS (see --plate-solver; the default '
                        'solves locally against a Gaia index, no API key needed)')
    g_out.add_argument('--annotate', action='store_true',
                   help='Circle and label bright stars and named deep-sky objects '
                        '(galaxies, nebulae, clusters) on a copy of the preview, via live '
                        'SIMBAD queries. Needs a WCS solution (--plate-solve, or a session '
                        'info.json that already has one) -- skipped with a message '
                        'otherwise. Writes <output>_annotated.jpg; the main FITS/TIFF/JPG '
                        'are untouched.')
    g_out.add_argument('--annotate-mag-limit', type=float, default=9.0, metavar='MAG',
                   help='--annotate: only label stars brighter than this V magnitude '
                        '(default: 9.0; lower = fewer, brighter-only stars)')
    g_post.add_argument('--no-background-extraction', dest='background_extraction',
                   action='store_false',
                   help='Disable background extraction')
    g_post.add_argument('--bg-method', choices=['mesh', 'dbe', 'wavelet', 'plane'],
                   default='dbe',
                   help='Background extraction method (default: dbe). '
                        'mesh: legacy polynomial grid (fastest). '
                        'dbe: Dynamic Background Extraction, robust local regression '
                        '(native/Rust accelerated). '
                        'wavelet: starlet (a-trous) low-pass fit on the same sky-patch '
                        'samples as dbe -- a hard pixel-scale cutoff instead of a blur '
                        'radius, better at leaving faint extended nebulosity alone while '
                        'still flattening the sky (see --bg-wavelet-scales). '
                        'plane: one robust plane per channel on the same samples -- keeps '
                        'far more of a nebula that fills the frame, but leaves any curved '
                        'gradient; use it with --vignette-map (opt-in).')
    g_science.add_argument('--transient-detect', metavar='REF.fits', default=None,
                   help='Compare this stack against an earlier epoch of the same field '
                        'and report what changed -- novae, dwarf-nova outbursts, '
                        'supernovae, asteroids crossing the field, variable stars. Uses '
                        'ZOGY proper image subtraction (Zackay, Ofek & Gal-Yam 2016), '
                        'which cross-convolves each epoch with the other\'s PSF so '
                        'stellar residuals cancel even when the two nights had different '
                        'seeing -- a plain subtraction leaves a bright dipole at every '
                        'star and buries any real transient. The reference is registered '
                        'onto this stack with the same blind rotation-agnostic star match '
                        '--merge uses. Writes <output>_difference.fits, '
                        '<output>_scorr.fits (significance in sigma) and '
                        '<output>_transients.csv. Diagnostic only -- never alters the '
                        'stack.')
    g_post.add_argument('--no-origin-compare', dest='origin_compare', action='store_false',
                   help="Do not compare the result with the Celestron Origin's own stack. By "
                        "default, when the session folder holds the telescope's "
                        "FinalStackedMaster.tiff, it is matched to this stack and compared: star "
                        "width on the same stars and noise at star scale are printed, "
                        "<output>_vs_origin.jpg shows the two side by side, and in the desktop "
                        "app Compare can show the Origin's stack auto-stretched, or both stacks "
                        "given one identical stretch. Takes about half a minute; never alters "
                        "the stack.")
    g_post.add_argument('--animate', action='store_true',
                   help='Write <output>_animation.webp and .gif: what moved during the session -- a comet '
                        '(with --comet-mode) or an asteroid the moving-object search finds -- '
                        'against the fixed stars, about 30 frames each averaging several subs, '
                        'with the UTC time on each. Skipped with a note when nothing moves. '
                        'Keeps a few hundred MB while the stack is made; never alters the stack.')
    g_post.add_argument('--detail-check', dest='detail_check', action='store_true',
                   help='Find detail in the finished picture that your data does not confirm. '
                        'The odd and the even frames are also stacked on their own and each '
                        'half goes through the same post-processing; where the finished picture '
                        'shows detail the two processed halves disagree on, the processing '
                        'probably shaped it out of noise (or it is too faint to confirm). Those '
                        'areas are outlined in orange in <output>_detail_check.jpg and, in the '
                        'desktop app, over the picture when "Real detail" is ticked ("Confirmed '
                        'too" adds blue outlines for confirmed detail). Prints the confirmed '
                        'share at 1-2, 2-4 and 4-8 px and writes <output>_detail_check.fits/.json. '
                        'Costs two extra post-processing passes. Detail the processing makes '
                        'the same way from any data (ringing, halos) counts as confirmed.')
    g_science.add_argument('--field-check', dest='field_check', action='store_true',
                   help='Look for anything that changed in the field, with no reference image: '
                        'stars brighter or fainter than Gaia says (named from VSX when known), '
                        'sources that are new or far brighter than a Pan-STARRS image of the field '
                        'shows, on a galaxy too (a supernova; south of Dec -30, sources no catalogue '
                        'lists), after dropping artifacts that are not in both odd/even '
                        'half-stacks, and moving objects matched to known asteroids (SkyBoT), '
                        'with a draft MPC ADES report of their positions. Writes '
                        '<output>_field_check.html/.json/.jpg; in the desktop app, tick '
                        '"Findings" above the picture to mark them on it. Needs a WCS and the network. '
                        'Candidates are where to look, not confirmed discoveries.')
    g_science.add_argument('--mpc-code', dest='mpc_code', default=None, metavar='CODE',
                   help='Your MPC observatory code for the --field-check ADES report '
                        '(default: the XXX placeholder).')
    g_science.add_argument('--mpc-observer', dest='mpc_observer', default=None, metavar='NAME',
                   help='Your name as the MPC wants it (initials + surname, e.g. "J. Smith") for the '
                        '--field-check ADES report; without it no report is written.')
    g_science.add_argument('--mpc-measurer', dest='mpc_measurer', default=None, metavar='NAME',
                   help='Who measured the positions, if not the observer (initials + surname).')
    g_science.add_argument('--transient-threshold', type=_positive_float, default=5.0, metavar='SIGMA',
                   help='Detection threshold for --transient-detect, in sigma of the '
                        'corrected score image (default: 5.0). The score is calibrated '
                        '(source + astrometric noise are propagated), so this is a real '
                        'significance, not an arbitrary cut.')
    g_science.add_argument('--transient-triage', action='store_true',
                   help='Score each --transient-detect candidate with a small CNN for a '
                        'real_probability (real transient vs. cosmic ray / registration-slip '
                        'dipole / hot pixel) -- the same role ZTF\'s BTSbot / Rubin\'s DIA '
                        'triage play downstream of classical image differencing. Advisory '
                        'only: never drops a candidate, just adds a column to '
                        '<output>_transients.csv. Runs in numpy (or the native kernel in a '
                        '"triage"-feature build); no extra dependency. The bundled model is '
                        'trained on synthetic pairs plus real two-night pairs with injected '
                        'sources (no labelled real transients exist yet). '
                        'Requires --transient-detect.')
    g_science.add_argument('--transient-triage-model', default=None, metavar='PATH',
                   help='Override the bundled transient-triage model '
                        '(src/data/transient_triage.onnx). Requires --transient-triage.')
    g_post.add_argument('--bg-wavelet-scales', type=int, default=6, metavar='N',
                   help='wavelet bg-method only: starlet scale count -- background is '
                        'the coarsest approximation after N dyadic scales, i.e. structure '
                        'smaller than roughly 2**N sample-grid cells is treated as sky and '
                        'removed, anything larger is left alone (default: 6). Lower = '
                        'more aggressive/smaller-scale gradient removal, risks eating '
                        'broad nebulosity; higher = leaves more large-scale gradient in.')
    g_post.add_argument('--variance-stabilize', action='store_true',
                   help='Apply a generalized Anscombe transform to the luma plane before '
                        'wavelet denoising (--denoiser curvelet/wavelet), inverting it after. Shot noise on bright '
                        'pixels is Poisson, not Gaussian; BayesShrink\'s single per-subband '
                        'threshold (from the finest detail subband\'s MAD) implicitly '
                        'assumes uniform Gaussian noise, which the transform makes closer '
                        'to true everywhere in the frame rather than just near the sky '
                        'background level it was effectively tuned at. Gain/read-noise are '
                        'estimated from the image\'s own local mean-variance relationship, '
                        'not sensor specs. Chroma channels are untouched (not a photon-count '
                        'quantity). No effect with other --denoiser choices.')
    g_post.add_argument('--no-chroma-nr', dest='chroma_nr', action='store_false',
                   help='Disable chroma noise reduction')
    from src.stretch_editor import COLOURS, STRETCHES
    g_out.add_argument('--stretch', choices=list(STRETCHES), default='ghs',
                   help='Preview JPEG stretch method (default: ghs). masked blends a stronger '
                        'faint-signal stretch through a smooth luminance mask; multiscale uses '
                        'separate diffuse and filament masks; seti applies SETI Astro statistical '
                        'stretch (target median 0.20); noisefloor picks the curve strength from '
                        'the sky noise (ignores the preset GHS strength and --preview-black-sigma); '
                        'oklab applies the GHS curve to perceptual lightness and keeps hue and '
                        'saturation; clahe adds contrast-limited local equalisation to the GHS '
                        'preview where there is extended signal; object takes the white point '
                        'and the curve\N{RIGHT SINGLE QUOTATION MARK}s focus from the target itself '
                        '(found where the telescope pointed), so a small galaxy is not stretched '
                        'for the empty field around it; plain ghs when the target fills the frame.')
    g_out.add_argument('--stretch-color', choices=list(COLOURS), default='preserve',
                   help='How the ghs/arcsinh stretch treats colour (default: preserve). '
                        'preserve: the curve is applied to luminance and each pixel keeps '
                        'its RGB ratios, so stars and bright cores keep their colour. '
                        'channel: the curve is applied to each channel separately (the '
                        'behaviour before 2.5), which renders bright objects whiter.')
    g_out.add_argument('--preview-sky-level', type=float, default=round(Config.PREVIEW_SKY_LEVEL, 4),
                   metavar='LEVEL',
                   help='Lowest brightness the empty sky is shown at in the picture, from 0 '
                        '(black) to 1 (white); default 10/255, a near-black grey. The black point is '
                        'lowered as far as it takes, never raised. 0 keeps the black point where '
                        'the target type sets it, as before. Not used with --preview-black-sigma '
                        'or --look, which set the black point themselves.')
    g_out.add_argument('--preview-black-sigma', type=float, default=-0.0868,
                   help='Preview black point, in sky-sigma above the sky median '
                        '(default: -0.0868). Higher (e.g. 2.0) clips background noise '
                        'to black for a small target on empty sky; negative keeps '
                        'faint frame-filling nebulosity visible. Set per target by --auto.')
    g_post.add_argument('--repair-stars', action='store_true',
                   help='Rebuild saturated (flat-top) star cores from their unsaturated '
                        'wings via a per-channel Moffat fit — restores a natural peak and '
                        'star colour instead of a clipped white disk.')
    g_post.add_argument('--no-star-reduce', dest='star_reduce', action='store_false',
                   help='Disable star reduction')
    g_post.add_argument('--no-local-contrast', dest='local_contrast', action='store_false',
                   help='Disable multiscale local contrast enhancement')
    g_core.add_argument('-j', '--parallel', type=int, default=0,
                   help='Parallel workers for frame processing (default: 0=auto, 1=sequential)')
    g_sessions.add_argument('--no-filter-combine', action='store_false', dest='filter_combine',
                            help='Lights shot through a mono filter set are stacked per filter, '
                            'then combined into a colour picture (<stem>_lrgb, _rgb, _sho or '
                            '_hoo .fits and .jpg). This flag keeps only the per-filter stacks')
    g_sessions.add_argument('--merge', nargs='+', default=None, metavar='STACK.fits',
                   help='Incremental stacking: merge previously saved linear stacks '
                        '(the main output FITS of earlier runs, RAWSTACK=True) into '
                        'this run. Each is registered onto the current session\'s '
                        'grid (star-match affine, translation fallback) and combined '
                        'as a per-pixel mean weighted by its NFRAMES header inside '
                        'its warped footprint. Post-processing runs once on the '
                        'merged result, and the output is itself a mergeable linear '
                        'stack. No cross-session outlier rejection (each session '
                        'already rejected internally). Not supported with '
                        '--drizzle-scale > 1.')
    g_sessions.add_argument('--gas-layers', action='store_true',
                   help='Combine a regular session of a nebula or galaxy with one taken through a '
                        'dual-band filter (SV240, L-eNhance, the built-in one of a Seestar or '
                        'DWARF) into one picture: the stars keep the colours of the regular '
                        'session, and glowing hydrogen and oxygen stand out. Put both sessions in '
                        'the input folder, one subfolder each; the nights, exposures and '
                        'orientation may differ. The stars tell which session had which filter. '
                        'Also saves maps of the hydrogen and the oxygen. Without a dual-band '
                        'session the sessions are combined as usual.')
    g_sessions.add_argument('--gas-with', nargs='+', default=None, metavar='STACK.fits',
                   help='--gas-layers with linear stacks that are already finished (the main output '
                        'FITS of earlier runs), alone or together with the sessions in the input '
                        'folder. Example: --gas-with regular.fits dualband.fits -o both.fits')
    g_sessions.add_argument('--merge-consistency', action='store_true',
                   help='With --merge or a multi-session combine: reject what only one '
                        'night shows. Per wavelet scale, a night is left out where it '
                        'has a significant feature the other nights, combined, show '
                        'nothing of (a satellite glint, an unrejected hot-pixel cluster, '
                        'a transient, a reflection); structure all nights show keeps the '
                        'plain weighted mean.')
    g_sessions.add_argument('--no-merge-proper', dest='merge_proper', action='store_false',
                   help='With --merge or a multi-session combine: weight each night by its '
                        'noise only (the plain weighted mean). By default each night is '
                        'weighted per spatial frequency by its own star sharpness (proper '
                        'coaddition), so a sharp night carries the fine detail instead of '
                        'being diluted by longer, softer ones, at the same noise.')
    # the default since it was added; kept so commands written for the opt-in still run
    g_sessions.add_argument('--merge-proper', dest='merge_proper', action='store_true', default=True,
                   help=argparse.SUPPRESS)
    g_frames.add_argument('--no-ca-correction', dest='ca_correction', action='store_false',
                   help='Disable chromatic aberration correction')
    g_frames.add_argument('--trail-reject', action='store_true',
                   help='Detect and erase satellite/aircraft trails per frame before '
                        'stacking (Hough line detection + local-background inpaint). '
                        'Robust even at low frame counts where sigma-clip cannot reject '
                        'a trail seen in only one or two subs.')
    g_stack.add_argument('--local-normalize', dest='local_normalize', action='store_true',
                         default=None, help=argparse.SUPPRESS)
    g_stack.add_argument('--no-local-normalize', dest='local_normalize', action='store_false',
                   default=True,
                   help='Turn off local normalization. By default it is used where the '
                        'background gradients of the frames differ by at least a quarter of '
                        'the sky noise of a frame; otherwise only their sky levels are matched '
                        '(--local-normalize: on every session). '
                        'Additively match every frame background to the per-frame median '
                        'before the rejection combine (removes per-frame gradients from '
                        'moonlight / light-pollution drift / thin cloud, and sharpens '
                        'sigma-clip). Applies to rejection stack methods (not plain mean '
                        'or drizzle).')
    g_frames.add_argument('--spike-reject', action='store_true',
                   help='Replace sharp 1-2 pixel spikes (cosmic rays, residual hot pixels) '
                        'on the calibrated mosaic before debayering, using noise measured '
                        'from each frame. Much cheaper than --cosmic-ray-rejection and '
                        'leaves ordinary sky/star pixels untouched.')
    g_frames.add_argument('--no-cosmic-ray-rejection', dest='cosmic_ray_rejection',
                   action='store_false',
                   help='Disable per-frame cosmic ray rejection (L.A.Cosmic)')
    g_frames.add_argument('--cosmic-ray-rejection', dest='cosmic_ray_rejection',
                   action='store_true',
                   help='Force per-frame cosmic ray rejection even on deep stacks '
                        '(default: automatic — skipped when >=20 frames are stacked '
                        'with a rejection method, which removes cosmic rays per-pixel)')
    g_debug.add_argument('--log-level',
                   choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], default='WARNING',
                   help='Minimum log severity printed to stderr (default: WARNING). '
                        'Use DEBUG for verbose diagnostic output from all modules.')
    g_debug.add_argument('--log-file', default=None, metavar='PATH',
                   help='Write a full DEBUG-level log to this file in addition to console output.')
    g_debug.add_argument('--quality-report', default=None, metavar='PATH',
                   help='Write per-frame quality metrics CSV after Phase 1 '
                        '(columns: filename, snr, fwhm, star_count, quality_score, '
                        'accepted, rejection_reason)')
    g_debug.add_argument('--frame-report', action='store_true',
                   help='Write <output>_frames.csv and <output>_frames.json after '
                        'registration: for every light, kept or rejected, which gate '
                        'decided it and why (e.g. "score 12.0 < 30.0"), notes for kept '
                        'frames far off the session median (FWHM, stars, background, '
                        'ellipticity), and the key metrics. Changes no result. With -v '
                        'also prints the count per reason.')
    g_debug.add_argument('--export-frames-dir', default=None, metavar='PATH',
                   help='Directory to write a stretched JPEG for every accepted frame after Phase 1')
    # originvision (the bundled defect/quality/category classifier) was removed
    # in 2.6. Its flags stay accepted, hidden, so old command lines and saved
    # _config.toml files keep working; apply_post_parse_setup prints one notice.
    p.add_argument('--originvision', '--no-originvision', dest='originvision',
                   action=_RemovedFlag, nargs=0, default=False, help=argparse.SUPPRESS)
    p.add_argument('--originvision-score-all', dest='originvision_score_all',
                   action=_RemovedFlag, nargs=0, default=False, help=argparse.SUPPRESS)
    for _flag in ('--originvision-model', '--originvision-workers', '--originvision-dir',
                  '--originvision-checkpoint'):
        p.add_argument(_flag, action=_RemovedFlag, nargs=1, default=None,
                       help=argparse.SUPPRESS)
    # The comet + stars composite is built from layers since 2.13 (stacking.
    # blend_comet_star_stacks); there is no blend radius any more.
    p.add_argument('--comet-blend-sigma', action=_RemovedFlag, nargs=1, default=None,
                   help=argparse.SUPPRESS)
    # Removed after 2.32: the physical sky model (--bg-method physical; it declined on
    # every ~1 deg field and fell back to dbe) and the post-stack atmospheric
    # dispersion correction (Phase 1's CA correction already removes the mean
    # dispersion, so it corrected it twice).
    p.add_argument('--fix-atmospheric-dispersion', action=_RemovedFlag, nargs=0,
                   default=False, help=argparse.SUPPRESS)
    for _flag in ('--plate-scale', '--zenith-angle', '--parallactic-angle',
                  '--light-pollution-azimuth'):
        p.add_argument(_flag, action=_RemovedFlag, nargs=1, default=None,
                       help=argparse.SUPPRESS)
    g_out.add_argument('--plate-solver', choices=['auto', 'local', 'astap', 'astrometry'],
                   default='auto',
                   help='Plate solver backend. auto (default): the built-in solver against a '
                        'local Gaia star index, then astrometry.net if that fails and an API key '
                        'is set. local: built-in only -- needs a position hint (session '
                        'info.json/header WCS or RA/DEC keywords); index tiles it lacks are '
                        'downloaded once and cached, or prebuilt with tools/build_star_index.py '
                        'for fully offline use. astap: the ASTAP binary with its star '
                        'database, then the built-in solver; nothing is uploaded. astrometry: '
                        'nova.astrometry.net (requires ASTROMETRY_API_KEY).')
    g_out.add_argument('--no-wcs-refine', dest='wcs_refine', action='store_false',
                   help='Do not refine the session info.json WCS against the local Gaia '
                        'index after stacking (by default it is mapped onto the stack and '
                        'refined; missing index tiles are fetched once unless --offline).')
    g_out.add_argument('--astap-path', default=None, metavar='PATH',
                   help='Explicit path to the ASTAP binary (auto-detected if omitted)')
    g_comet.add_argument('--comet-mode', action='store_true',
                   help='Enable comet nucleus tracking. Produces a second stack aligned '
                        'on the comet nucleus saved as <stem>_comet.fits.')
    g_comet.add_argument('--no-comet-mode', dest='comet_mode', action='store_false',
                         help=argparse.SUPPRESS)
    g_comet.add_argument('--comet-xy', default=None, metavar='X,Y',
                   help='Approximate comet nucleus position in the reference frame '
                        '(pixels, comma-separated, e.g. "1024,768"). X=column, Y=row.')
    g_comet.add_argument('--comet-search-radius', type=float, default=50.0, metavar='PX',
                   help='Search radius (pixels) around predicted nucleus position for '
                        'frame-to-frame tracking (default: 50).')
    g_comet.add_argument('--comet-affine', action='store_true',
                   help='Apply rotation+scale correction (affine) on top of nucleus '
                        'translation shift in comet registration (default: translation only).')
    g_comet.add_argument('--coma-mask-radius', type=int, default=150, metavar='PX',
                   help='Circular exclusion radius (pixels) around the comet nucleus '
                        'used to prevent background extraction from sampling the coma '
                        '(default: 150). Only active when --comet-mode is set.')
    g_comet.add_argument('--comet-radial-renorm', action='store_true',
                   help='Apply radial renormalization filter to flatten the coma gradient '
                        'and reveal jets/structure. Saves result as <stem>_comet_renorm.fits.')
    g_comet.add_argument('--comet-larson-sekanina', action='store_true',
                   help='Apply Larson-Sekanina rotational difference filter to enhance '
                        'comet jet structure. Saves result as <stem>_comet_ls.fits.')
    g_comet.add_argument('--comet-ls-rotation', type=float, default=15.0, metavar='DEG',
                   help='Rotation angle (degrees) for the Larson-Sekanina filter '
                        '(default: 15).')
    g_comet.add_argument('--comet-designation', default=None, metavar='DESIG',
                   help='JPL Horizons designation for ephemeris-aided nucleus tracking '
                        '(e.g. "C/2023 A3").')
    g_comet.add_argument('--observer-site', default=None, metavar='SITE',
                   help='Observer location for ephemeris queries: MPC code (e.g. "G37") '
                        'or "lon,lat,elev" in decimal degrees/metres (e.g. "-2.5,51.4,50").')
    g_post.add_argument('--hdr-combine', default=None, metavar='SHORT_STACK.fits',
                   help='Blend a short-exposure stack into saturated regions of the main '
                        'stack for HDR targets (e.g. Orion Nebula core, globular clusters).')
    g_post.add_argument('--hdr-blend-mode', choices=['threshold', 'fusion'], default='threshold',
                   help='Blend algorithm for --hdr-combine (default: threshold). threshold: '
                        'a smooth sigmoid mask centred on the long stack\'s 98th-percentile '
                        'value (original behaviour). fusion: Mertens multiresolution exposure '
                        'fusion (src/exposure_fusion.py) -- blends through a Laplacian pyramid '
                        'weighted by local contrast/saturation/well-exposedness instead of a '
                        'single spatial mask, avoiding the seam a threshold blend can leave at '
                        'the transition band; costs more (several pyramid levels of '
                        'Gaussian-filter passes).')
    g_out.add_argument('--no-color-calibrate', dest='color_calibrate', action='store_false',
                   help='Do not colour-calibrate the stack against Gaia DR3. By default, '
                        'when the stack has a WCS (the session solve, refined against '
                        'Gaia) and the run is online, star colours are measured on the '
                        'linear stack before post-processing and the channels scaled so '
                        'a solar-colour star renders white.')
    # Old command lines: calibration is on by default now (hidden, no-op).
    g_out.add_argument('--color-calibrate', dest='color_calibrate', action='store_true',
                   help=argparse.SUPPRESS)
    g_out.add_argument('--color-calibrate-method', choices=['solar', 'colorindex', 'spcc'],
                   default='solar',
                   help='Colour calibration algorithm (default: solar). solar: fit each '
                        "star's measured B/R and G/R against Gaia BP-RP and scale so a "
                        'G2V star (BP-RP 0.82) is white. colorindex: fixed Gaia BP-RP -> '
                        'B-V colour-index formula. spcc: spectrophotometric-style -- integrates a '
                        'blackbody spectrum at each star\'s Gaia teff_gspphot against '
                        'per-channel response curves (falls back to colorindex per-star '
                        'when a star has no Teff estimate). Uses generic Gaussian R/G/B '
                        'response curves, not a measured curve for your specific camera '
                        '+ filters -- more physically grounded than colorindex, not a '
                        'claim of matching a specific sensor\'s real QE curve.')
    g_science.add_argument('--photometry', action='store_true',
                   help='Aperture-photometer the linear stack against Gaia DR3 and '
                        'write a calibrated stellar catalogue (<output>_photometry.csv) '
                        'plus MAGZP_R/G/B zero-point header keywords. Needs a WCS '
                        '(--plate-solve or a session info.json solve). Uses the site '
                        'GPS + observation time from info.json for an airmass term; '
                        'falls back to folding extinction into the zero point when '
                        'those are absent. OSC channels are mapped coarsely to Gaia '
                        'RP/G/BP -- absolute accuracy ~0.05 mag, differential better.')
    g_science.add_argument('--photometry-extinction-k', type=float, default=None,
                   metavar='MAG/AIRMASS',
                   help='Override the per-band atmospheric extinction coefficient used '
                        'by --photometry (applied to all of R/G/B). Default: nominal '
                        'R=0.09 G=0.15 B=0.23. Only matters when an airmass could be '
                        'derived.')
    g_science.add_argument('--photometry-color-terms', action='store_true',
                   help='--photometry: also fit a per-channel colour term (slope of '
                        'the zero-point residual vs Gaia BP-RP) instead of a plain '
                        'robust median. Written as MAGCT_R/G/B and applied to the '
                        'catalogue magnitudes. Improves the OSC->passband match for '
                        'stars far from the reference colour.')
    g_science.add_argument('--photometry-gain', type=float, default=None, metavar='E/ADU',
                   help='Sensor gain (electrons per ADU) for the Poisson term in the '
                        'per-star photometric errors. Overrides both the '
                        'photon-transfer estimate (auto, from raw bias+flat pairs when '
                        'present) and the FITS GAIN/EGAIN header.')
    g_science.add_argument('--photometry-timeseries', action='store_true',
                   help='Per-frame differential photometry: aperture-photometer a '
                        'fixed Gaia star list on every registered sub and '
                        'ensemble-calibrate, writing <output>_lightcurves.csv (one '
                        'row per frame x star) and <output>_lightcurve_stats.csv '
                        '(per-star mean/rms/reduced-chi2 + a variability flag). Needs '
                        'a WCS on the stack: the session info.json solve (Celestron '
                        'Origin), or the first sub solved from its header pointing '
                        '(Seestar, DWARF, other cameras); --plate-solve runs too late '
                        'for this. Differential only -- no absolute zero point.')
    g_science.add_argument('--photometry-target', default=None, metavar='RA,DEC',
                   help='--photometry-timeseries: mark one star as the target. '
                        '"RA,DEC" in degrees, or "px:X,Y" in stacked-image pixels. '
                        'Its light-curve stats are printed and flagged in the CSVs.')
    g_science.add_argument('--photometry-bayer', dest='photometry_bayer', action='store_true',
                   default=False,
                   help='With --photometry-timeseries: also measure every star on the raw '
                        'Bayer samples of each unregistered sub, one plane per Bayer position '
                        '(R, G1, G2, B, the two greens kept apart), with no interpolation and '
                        'no warp, as AutoWISP does for colour-camera time series. Writes '
                        '<output>_lightcurves_bayer.csv. Needs a colour camera session with '
                        '--debayer-method rcd or malvar.')
    g_science.add_argument('--lightcurve-detrend', dest='lightcurve_detrend', action='store_true',
                   default=False,
                   help='With --photometry-timeseries: detrend every light curve after the '
                        'ensemble calibration, first against airmass, seeing, sky level and the '
                        'star\'s position on the sensor (External Parameter Decorrelation), then '
                        'against the light curves of quiet comparison stars (Trend Filtering '
                        'Algorithm). Adds mag_<channel>_tfa columns next to the original '
                        'magnitudes, never in their place: a fit can also flatten a real slow '
                        'change that spans the whole session.')
    g_science.add_argument('--double-star', dest='double_star', default=None, metavar='auto|all|RA,DEC',
                   help='Measure one double star on every registered sub: fit both stars '
                        'together, then report the position angle (degrees east of north), the '
                        'separation (arcsec) and the magnitude difference, as a clipped mean '
                        'with its standard error, plus the epoch. "auto" takes the brightest '
                        'star with a neighbour; "RA,DEC" (degrees, or "05:35:17 -05:23:28") '
                        'names the primary. Writes <output>_double_star.csv. "all" measures '
                        'every pair of the Washington Double Star Catalog in the field that the '
                        'picture can split, with errors checked on ordinary neighbouring stars '
                        'against Gaia, and writes <output>_double_stars.csv (needs the network; '
                        'the 20 MB catalogue is downloaded once). Needs a WCS on '
                        'the stack (session pointing or the local Gaia solver).')
    g_science.add_argument('--double-star-max-sep', dest='double_star_max_sep', type=float,
                   default=None, metavar='ARCSEC',
                   help='--double-star: largest separation of a pair (default: 30 arcsec for one '
                        'pair, 120 with "all").')
    g_science.add_argument('--comet-measure', dest='comet_measure', action='store_true', default=False,
                   help='Measure a comet on the registered frames: its brightness in several '
                        'apertures against Gaia, its colour against sunlight, how the coma fades '
                        'outwards, its position, and all of it again in up to 12 steps through the '
                        'session. With the comet\'s name (from the folder, the headers or '
                        '--comet-designation) JPL Horizons adds its distances, the '
                        'distance-corrected magnitude and the dust measure A(theta)f-rho. Writes '
                        '<output>_comet_photometry.csv, _comet_profile.csv and _comet_measure.json, '
                        'and with --mpc-observer an MPC report of the positions. Needs a WCS on '
                        'the stack.')
    g_science.add_argument('--aavso-report', action='store_true',
                   help='With --photometry-timeseries: write <output>_aavso.txt: the light curve of the target '
                        'in the AAVSO Extended Format, for WebObs upload. Comparison '
                        'stars come from the AAVSO VSP chart (network), ensemble-calibrated per '
                        'frame on the green channel (TG band), with a check star. Target: '
                        '--aavso-star NAME or --photometry-target RA,DEC.')
    g_science.add_argument('--aavso-star', default=None, metavar='NAME',
                   help='--aavso-report: AAVSO name of the variable star (e.g. "SS Cyg"); its '
                        'chart and position come from AAVSO VSP.')
    g_science.add_argument('--aavso-obscode', default=None, metavar='CODE',
                   help='--aavso-report: your AAVSO observer code (written as CHANGEME if not given).')
    g_science.add_argument('--aavso-bin', type=float, default=0.0, metavar='MINUTES',
                   help='--aavso-report: average the frames in time bins of this many minutes '
                        '(0 = one point per frame).')
    g_science.add_argument('--aavso-fov', type=float, default=60.0, metavar='ARCMIN',
                   help='--aavso-report: VSP chart field of view for the comparison stars.')
    g_science.add_argument('--aavso-maglimit', type=float, default=15.0, metavar='MAG',
                   help='--aavso-report: faintest VSP comparison star.')
    g_out.add_argument('--matched-filter', action='store_true',
                       help='Write <stem>_matched_filter.fits: the stacked image correlated '
                            'with its own estimated PSF -- the matched filter theorem\'s '
                            'provably SNR-optimal linear filter for detecting a known-shape '
                            '(point) source in white noise. A per-pixel SNR map when a '
                            'background noise estimate is available. Complementary to, not a '
                            'replacement for, --stack-method ivw (that\'s an optimal '
                            'per-frame combine weight; this is a post-stack detection '
                            'filter). Diagnostic/utility output, no effect on the main stack.')
    g_out.add_argument('--nmf-separate', action='store_true',
                       help='Non-negative matrix factorization: split the stacked image '
                            'into a stellar component and a nebular component (2 sources, '
                            'each with its own per-channel spectral signature and a '
                            'spatially-varying activation map), written as '
                            '<stem>_star_component.fits / <stem>_nebula_component.fits. '
                            'An alternative to --remove-stars\'s inpainting for use cases '
                            'that want the star signal separated out, not discarded. '
                            'Non-convex optimisation with no convergence guarantee -- '
                            'inspect the output before trusting the split, especially if '
                            'the log notes it as ambiguous.')
    g_out.add_argument('--dither-report', action='store_true',
                   help='Analyse how uniformly the session\'s sub-pixel dither offsets '
                        'sample the output grid, and warn if coverage is significantly '
                        'non-uniform (drizzle output quality is bounded by this, and '
                        'nothing else in the pipeline measures it). Writes '
                        '<stem>_dither.png. Diagnostic only -- no effect on the stack.')
    g_out.add_argument('--aberration-report', action='store_true',
                   help='Analyse star FWHM/elongation across the field and diagnose '
                        'sensor tilt, field curvature, and backfocus (spacing) errors. '
                        'Writes <stem>_aberration.png and FITS header keywords.')
    g_sessions.add_argument('--keep-checkpoint', action='store_true',
                   help='Keep the raw pre-post-processing stack after a successful run. '
                        'Re-running skips phases 1–3 so you can iterate on post-processing '
                        'settings quickly.')
    g_sessions.add_argument('--from-stack', default=None, metavar='STACK.fits',
                   help='Run only Phase 4 (post-processing) on a stacked image -- no light '
                        'frames needed. The linear main FITS of an earlier OriginStack run '
                        '(settings from its <stem>_config.toml, so --auto choices carry over), '
                        'or a linear stack from elsewhere: FITS, 16/32-bit TIFF or XISF from '
                        'Siril, DeepSkyStacker, a Seestar, StackingWizard, or the Celestron '
                        'Origin\'s own FinalStackedMaster.tiff. A foreign stack is plate solved '
                        'from its pointing (or the Origin session\'s info.json) and --auto tunes '
                        'from the image itself. 8-bit pictures (JPEG/PNG) are refused: they are '
                        'already stretched. Flags given here override. Writes the preview (and '
                        '--export files) for -o, default <stem>_reprocessed; the input is not '
                        'modified.')
    g_sessions.add_argument('--no-resume', action='store_true',
                   help='Ignore any existing checkpoint and start from scratch.')
    g_sessions.add_argument('--combine-sessions', action='store_true',
                   help='Always pool all light frames from every subfolder into a single '
                        'unified stack. Without this flag (or --hierarchical) the choice is '
                        'made from the data: sessions are pooled unless their field rotation '
                        'differs by more than 3 deg -- predicted from each info.json and the '
                        'light-frame times -- in which case each is stacked separately and '
                        'merged, since pooling rotated sessions crops away the corners. '
                        'Overrides --hierarchical.')
    g_sessions.add_argument('--hierarchical', action='store_true',
                   help='Always stack each subfolder separately, then combine the '
                        'per-subfolder stacks with rotation-aware registration (or '
                        '--mosaic, if given). Without this flag (or --combine-sessions) the '
                        'choice is made from the predicted field rotation between sessions. '
                        'Has no effect unless the input directory contains subfolders.')
    g_sessions.add_argument('--mosaic', action='store_true',
                   help='Stitch per-subfolder stacks into one mosaic: each panel is stacked, '
                        'the panels are matched to each other in their overlaps (gain and '
                        'gradient) and blended, then the mosaic is finished once. Needs a WCS '
                        'per panel (the Origin session solve, or a plate solve: enables '
                        '--plate-solve). Turned on automatically when the subfolders point '
                        'at overlapping but different parts of the sky.')
    g_core.add_argument('--offline', action='store_true',
                   help='Make no network requests at all. By default a run may look up a target '
                        'name it does not recognise on SIMBAD (only the name is sent), and '
                        'plate solving, catalogue colour calibration, photometry, annotation and '
                        'comet ephemerides go online when you enable them. With --offline none '
                        'of those run.')
    g_core.add_argument('--no-auto', dest='auto', action='store_false', default=True,
                   help='Disable the auto advisor: classify the target after Phase 1 and '
                        'apply optimised settings automatically (on by default, no API key '
                        'required). Explicit CLI flags you pass still override whatever '
                        'the advisor would have picked.')
    g_core.add_argument('--target-type', default=None,
                   choices=['galaxy', 'emission_nebula', 'reflection_nebula',
                            'planetary_nebula', 'globular_cluster', 'star_field',
                            'wide_field'],
                   help='What you imaged. --auto uses it in place of the type it would infer '
                        'from the session, FITS header, folder name or SIMBAD (it still tunes '
                        'from the measured frames). No effect with --no-auto.')
    g_post.add_argument('--scnr', action='store_true',
                   help='Apply Subtractive Chromatic Noise Reduction to suppress green '
                        'cast artefacts common in OSC/DSLR images under light pollution.')
    g_post.add_argument('--photometric-calibration', action='store_true',
                   help='Apply gray-locus photometric colour calibration. '
                        'No external dependencies required.')

    # New feature flags (improvements 1-9)
    g_stack.add_argument('--drizzle-method', choices=['resample', 'splat'], default='resample',
                   help='How drizzle builds the output (default: resample; only matters '
                        'when --drizzle-scale > 1). resample: each output pixel is a '
                        'Lanczos-3 gather from the input, weighted afterwards by '
                        '--drizzle-pixfrac. splat: the original drizzle algorithm -- every '
                        'input pixel is a square drop of side pixfrac*scale output pixels '
                        'deposited by exact area overlap. About 3x faster, no Lanczos '
                        'ringing, slightly softer; with pixfrac 1.0 pixels a frame never '
                        'covers are left empty, so use it with several dithered frames. '
                        'Uses the Lanczos-3 kernel only: skipped (with a message) for '
                        '--drizzle-kernel psf/magic and --elastic-registration.')
    g_stack.add_argument('--drizzle-pixfrac', type=float, default=1.0, metavar='P',
                   help='Drizzle pixel fraction (tent-kernel weight; < 1.0 = sharper '
                        'at cost of noise; default: 1.0).')
    g_post.add_argument('--halo-removal', action='store_true',
                   help='Fit and subtract Gaussian PSF halos from bright stars in the '
                        'stacked image (post-processing step).')
    g_post.add_argument('--galaxy-mode', action='store_true',
                   help='Exclude a generous ellipse around the detected galaxy/extended '
                        'source from background extraction sampling, so its broad, '
                        'low-contrast halo is not fit and subtracted as a background '
                        'gradient (a smooth-surface model cannot otherwise tell a '
                        'tapering galaxy halo apart from real gradient at its edge). The '
                        'ellipse is fit to the object\'s own second-moment shape, so it '
                        'tracks real elongation instead of assuming a circle. '
                        'Auto-enabled by --auto for galaxy-leaning targets; pass this '
                        'explicitly under --no-auto.')
    g_post.add_argument('--galaxy-mask-radius', type=float, default=None, metavar='PX',
                   help='Overrides the fitted ellipse\'s semi-major axis length (pixels); '
                        'the semi-minor axis and orientation still come from the fit. '
                        'Default: sized automatically from the detected object. Only '
                        'active with --galaxy-mode. Ignored if --galaxy-center is set.')
    g_post.add_argument('--galaxy-center', type=str, default=None, metavar='X,Y',
                   help='Skip automatic extended-source detection entirely and center the '
                        '--galaxy-mode exclusion on this pixel coordinate instead (comma-'
                        'separated, e.g. "1420,930" -- X is the column, Y is the row, same '
                        'orientation as image-viewer pixel coordinates on the stacked '
                        'output). A circle of radius --galaxy-mask-radius (default 200px) '
                        'is used, since there is no fitted shape to take the aspect ratio '
                        'from. For fields where auto-detection keeps finding the wrong '
                        'object (a brighter star, a vignetting corner, etc. -- confirmed on '
                        'a real dense-star-field target) -- open the stacked preview, read '
                        'off the galaxy\'s pixel position, and pin it directly.')
    g_post.add_argument('--remove-stars', dest='remove_stars', action='store_true',
                   help='Also write a starless sidecar (<output>_starless.fits, <output>_starless.jpg). '
                        'Off by default. Detected stars are inpainted with local '
                        'background (normalised-convolution fill, per-star radius '
                        'scaled to brightness); the main output is untouched. The '
                        'sidecar is for downstream nebula/background work '
                        '(aggressive stretch, external star recombination). '
                        'Computed last, on the fully post-processed image. Not '
                        'turned on by --auto.')
    g_post.add_argument('--remove-stars-method', dest='remove_stars_method',
                   choices=['inpaint', 'nn'], default='inpaint',
                   help='How --remove-stars removes the stars. inpaint (default): fill '
                        'each star with smooth local background, on the post-processed '
                        'image. nn: a network trained by Noisier2Noise on '
                        'Origin sessions removes the stars and keeps the sky noise and the '
                        'nebula structure under them; saturated stars have their halo '
                        'subtracted and their core filled. With nn the sidecar is the '
                        'starless version of the linear stack (like the main FITS), for '
                        'your own processing. It also sets how --starless-process takes '
                        'the stars out before the denoisers.')
    g_post.add_argument('--starless-process', dest='starless_process', action='store_true',
                   help='Run the denoisers and local contrast on a starless copy '
                        'of the image, then add the stars back untouched. With no '
                        'stars in the layer there is nothing to protect (no star '
                        'mask, no halo leaking into background estimates, no '
                        'collar around bright stars), so faint galaxy/nebula '
                        'structure gets cleaner treatment. The layers sum back to '
                        'the input exactly, so no star flux is lost. Off by default.')
    g_post.add_argument('--layered-stretch', dest='layered_stretch', action='store_true',
                   help='Preview JPEG: take the stretch black/white points from a '
                        'starless copy of the image, so faint galaxy/nebula structure '
                        'owns the tonal range instead of being squeezed under the '
                        'stars\' white point. Only affects the preview JPEG, not the '
                        'FITS/TIFF. Needs --stretch ghs. Off by default.')
    g_post.add_argument('--no-remove-stars', dest='remove_stars', action='store_false',
                   help=argparse.SUPPRESS)  # back-compat no-op (star removal is opt-in now)

    # Defaults for parameters that are tunable via config file but not exposed on the CLI.
    # Set these in a TOML config with --config to override them.
    p.set_defaults(
        # Features that are on by default (disabled via --no-* flags)
        background_extraction=True,
        # DBE's diffuse-emission mask normally protects signal above 1 sky
        # sigma. --auto lowers this for extended-source targets; this setting
        # is saved in the effective config so --from-stack reuses it.
        dbe_diffuse_threshold_sigma=1.0,
        # DBE's colour (H-alpha excess) emission mask; --auto turns it on for
        # emission nebulae (background._halpha_excess_mask).
        dbe_halpha_mask=False,
        # A survey H-alpha map (Finkbeiner 2003) tells the background fit where the nebula is, so one
        # that fills the frame is not taken away as gradient (halpha_reference.py). Only a quadratic
        # is then taken for sky, which leaves a more complicated gradient in: off by default.
        # Downloads a 12.6 MB map once. `--config dbe_halpha_reference=true`.
        dbe_halpha_reference=False,
        # The same with the IRIS 100 um dust map, for reflection nebulae and cirrus; with both on,
        # the two maps are fitted together. Downloads a 50 MB map once.
        dbe_dust_reference=False,
        # The same with the Northern Sky Narrowband Survey (H-alpha, [O III] and star-free continuum at
        # 10 arcsec instead of 6 arcmin; 65% of the sky). Off: it downloads some 3-12 MB per field, and
        # the survey is CC BY-NC-SA (non-commercial). `--config dbe_narrowband_reference=true`.
        dbe_narrowband_reference=False,
        # Background sampling masks bright stars out to where their wing sinks below
        # Config.WING_MASK_K pixel sigmas (background.wing_aware_star_mask), not just the
        # 4 px core. Off: on Pleiades, Orion and Omega it changed the preview by ~0.1/255
        # (the emission mask already covers 62-74% of those frames); strong synthetic halos
        # roughly halve DBE's dark moat. `--config bg_wing_mask=true` turns it on.
        bg_wing_mask=False,
        # --denoiser wavelet averages over this many grid shifts (cycle spinning, 1-8) for that
        # many times the step's time. Off (1): 4 shifts cut sky noise 4-7% on synthetic scenes but
        # only 0.3% on a real Pleiades crop (31.15 -> 31.05 ADU). `--config wavelet_cycle_spins=4`.
        wavelet_cycle_spins=1,
        # The wavelet and NN denoisers assume one noise sigma; --full-field's shallow rims are
        # noisier. They flatten the noise by the coverage map first (denoising.noise_flatten).
        noise_map_denoise=True,
        # --deconvolve (Richardson-Lucy): deconvolve to a PSF this fraction of the measured width
        # instead of to a point (psf_deconvolution.relative_kernel), e.g. 0.8; None = the plain kernel.
        deconvolve_target_ratio=None,
        # Phase 1 fits the dark's glow scale on a few lights (dark_scale.py) and applies it on top
        # of the exposure ratio when the session was shot at another sensor temperature than the
        # dark. `--config session_dark_scale=false` keeps the plain exposure ratio.
        session_dark_scale=True,
        # Primary luma denoiser when --denoiser is left at 'auto' and no
        # preset/--auto overrides it: directional (curvelet-inspired)
        # adaptive wavelet. At protect_strength=0.6 it's a strict superset
        # of plain BayesShrink's protection -- isotropic/noise-only regions
        # get the same threshold either way, coherent/elongated structure
        # (galaxy arms, nebula filaments) gets a reduced one. Plain
        # BayesShrink erasing real galaxy detail (dust lanes, spiral
        # structure) on a run with no --auto/preset was reported and
        # reproduced. `--denoiser wavelet` gives protection-off explicitly.
        denoise_curvelet=True,
        chroma_nr=True,
        star_reduce=True,
        local_contrast=True,
        ca_correction=True,
        cosmic_ray_rejection=None,  # tri-state: None = auto (see pipeline.py)
        # Denoiser tuning
        denoise_chroma_boost=2.0,
        chroma_nr_sigma=2.0,
        chroma_nr_large_sigma=0.0,
        chroma_nr_large_strength=0.7,
        denoise_bilateral_sigma_color=None,
        denoise_bilateral_sigma_space=3.0,
        denoise_acdnr_sigma=1.5,
        denoise_acdnr_k=3.0,
        aniso_iterations=20,
        aniso_kappa_sigma=Config.ANISO_KAPPA_SIGMA,
        aniso_gamma=0.1,
        aniso_option=1,
        # Deconvolution tuning
        deconvolve_iterations=Config.RL_DEFAULT_ITERATIONS,
        deconvolve_fwhm=None,
        deconvolve_psf_model='moffat',
        tv_lambda=None,
        tv_iterations=None,
        # Background tuning
        bg_mesh_size=64,
        bg_filter_size=3,
        bg_clip_sigma=3.0,
        dbe_patch_size=47,
        entropy_bg=False,
        # Registration internals
        # skimage phase cross-correlation before the FFT branch is permanently
        # skipped: on real astro frames it almost always fails its error<0.1
        # acceptance test, wasting an upsampled correlation per frame. Config-
        # file override (skip_phase_correlation=false) remains for experiments.
        skip_phase_correlation=True,
        no_alignment_centrality=False,
        no_shift_outlier_filter=False,
        # no_reg_residual_check / reg_residual_reject are real CLI flags now
        # (--no-reg-residual-check / --no-reg-residual-reject above).
        patch_registration=False,
        # Stacking internals
        percentile_low=20.0,
        percentile_high=80.0,
        esd_max_outliers=0,
        esd_significance=0.05,
        linear_fit_sigma_low=4.0,
        linear_fit_sigma_high=2.0,
        linear_fit_iters=5,
        ivw_gain=None,  # electrons/ADU; None = per-frame-constant noise weight (no shot-noise term)
        drizzle_psf_wiener_k=Config.DRIZZLE_PSF_WIENER_K,  # used only with --drizzle-kernel psf
        wavelet_combine_levels=4,  # used only with --stack-method wavelet
        directional_protect_strength=0.6,  # used only with --denoiser curvelet
        deconvolve_sparse_lambda=0.01,  # used only with --deconvolve sparse
        ibp_relax=Config.IBP_RELAX,  # used only with --super-res-iters
        # Quality
        # (advanced_metrics has no CLI flag -- set via --config only)
        # Per-feature tuning
        star_reduce_factor=0.4,
        star_reduce_sigma=1.5,
        local_contrast_strength=0.7,
        scnr_amount=1.0,
        scnr_target='green',
        comet_xy=None,
        comet_search_radius=50.0,
        comet_affine=False,
        coma_mask_radius=150,
        comet_radial_renorm=False,
        comet_larson_sekanina=False,
        comet_ls_rotation=15.0,
        comet_designation=None,
        observer_site=None,
        weight_snr=1.0,
        weight_fwhm=1.0,
        weight_stars=1.0,
        weight_noise=False,
        # Consolidated under --denoiser / --deconvolve / --export / --debug;
        # individually overridable via --config.
        denoise_bilateral=False,
        denoise_acdnr=False,
        denoise_aniso=False,
        denoise_nn=False,
        nn_denoise_strength=1.0,
        nn_chroma_nr=False,
        # --deconvolve nn: a second network pass per strip along the star-width gradient (tilted PSF),
        # stronger where the stars are wider (psf_field.equalise_tilt). `--config nn_tilt_equalise=true`.
        nn_tilt_equalise=False,
        nn_restore_sigma=4.0,
        # keep the nn restore only where it stands out of the noise (nn_denoise.restore_gate): the
        # plain restore puts the sky's 8-16 px noise back as blotches on short stacks
        nn_restore_gate=True,
        nn_sky_smooth=True,      # damp the 4-32 px sky blotches the networks leave (src/sky_mottle.py)
        deconvolve_nn=False,     # --deconvolve nn (src/data/nn_deconv.npz at the nn step)
        deconvolve_survey=False,  # --deconvolve survey: nn + the Pan-STARRS fusion (src/survey_fusion.py)
        nn_deconv_restore_sigma=4.0,
        # galaxies under --auto: the deconvolver's share on the galaxy's own light away from stars
        # (None = nn_deconv_blend everywhere), and that light's colour smoothed (src/galaxy_arms.py)
        nn_deconv_object_blend=None,
        # set by --preview-sky-level with the black point it lowers (io_fits.apply_preview_sky_level):
        # whether the target asked for a dark sky, which the lowered black point no longer shows
        preview_dark_sky=None,
        nn_object_chroma_nr=False,
        nn_deconv_star_restore_frac=0.4,  # restore blur near stars, x star FWHM (0 = the plain 4 px restore everywhere)
        nn_scale_normalise=True,  # --deconvolve nn: resample stars outside its trained FWHM range (other pixel scales)
        deconvolve=False,
        deconvolve_tv=False,
        deconvolve_svpsf=False,
        deconvolve_sv_tiles=3,
        deconvolve_blind_psf=False,
        output_tiff=False,
        output_xisf=False,
        keep_intermediates=False,
        diagnostic=False,
        diagnostic_dir=None,
        debug_registration=False,
        export_masks=False,
        ghs_b=5.5613,
        ghs_sp=0.1125,
        ghs_hp=0.92,
        rejection_estimator='mad',
        advanced_metrics=False,
        # Improvements 1-9
        max_ellipticity=0.5,
        consensus_ref=False,
        masked_correlation=False,
        pre_gradient_removal=False,
        drizzle_pixfrac=1.0,
        halo_removal=False,
        # --halo-removal: 'gaussian' (one Gaussian per bright star) or 'psf' (Gaia-anchored
        # extended PSF, src/halo_model.py; needs the stack WCS and a Gaia query, which the local
        # cache answers). `--config halo_removal_method=psf`; falls back to gaussian with a note.
        halo_removal_method='gaussian',
        remove_stars=False,   # opt-in: --remove-stars writes the starless sidecar
        starless_process=False,
        layered_stretch=False,
        cfa_drizzle=False,
        proper_coadd=True,
        gpu_coadd=False,
        transparency_min=0.0,
        lightcurve_analysis=False,
        session_report=False,
        noise_validate=False,
        moving_objects_threshold=5.0,
        distortion_model=True,
        banding_amount=1.0,
        banding_sigma=3.0,
        galaxy_mode=False,
    )
    return p


def _typed_dests(argv) -> set:
    """The dests that *argv*, already accepted by ``build_parser``, sets. Parsed again without
    defaults, so argparse itself says what each argument was: comparing the strings missed the
    spellings it also takes (``--stack-meth median``, ``-oout.fits``), and ``--auto`` then
    replaced what the user had chosen."""
    p = build_parser()
    p._defaults.clear()
    for a in p._actions:
        a.default = argparse.SUPPRESS
    return {k for k in vars(p.parse_args(argv)) if not k.startswith('_')}


def parse_args(argv=None):
    """Parse *argv* (default: ``sys.argv[1:]``) into an args Namespace.

    Accepting an explicit *argv* (rather than always reading ``sys.argv``)
    lets a caller other than the CLI entry point -- e.g. the desktop app's
    ``POST /api/start`` handler, building a synthetic argv from a submitted
    form -- construct a real, fully-validated Namespace by going through the
    same parser/preset/config/derived-flags logic every CLI invocation uses,
    instead of re-implementing it.
    """
    p = build_parser()
    _argv = sys.argv[1:] if argv is None else argv
    args = p.parse_args(_argv)
    # Which dests the user actually typed a flag for: apply_preset, load_config_file and
    # --auto need this to honour "explicit CLI flags win" (the parsed value alone cannot
    # tell, since a user might pass the same value as the default).
    _explicit_dests = _typed_dests(_argv)
    args.config, args._config_overrides = split_config_args(args.config)
    # KEY=VALUE overrides count as explicit settings: --auto and presets leave them alone
    _explicit_dests |= set(args._config_overrides)
    args._explicit_cli_dests = _explicit_dests
    if not args.directory and not getattr(args, 'from_stack', None) and not args.gas_with:
        p.error("the following arguments are required: -d/--directory "
                "(or --from-stack STACK.fits)")
    if args.linear_only and getattr(args, 'from_stack', None):
        p.error("--linear-only leaves out post-processing, which is all --from-stack does")

    # ── Map the consolidated CLI surface onto the internal per-feature flags
    # (presets, --config, and the auto-advisor all operate on the internal
    # attributes, so everything downstream is unchanged). ──
    if args.denoiser != 'auto':
        d = args.denoiser
        # 'curvelet' is an alias for 'wavelet'. (Before the two were merged,
        # 'wavelet' meant the same function with protection forced to 0; that is
        # now spelled --denoiser wavelet --wavelet-protect 0.)
        args.denoise_curvelet = d in ('curvelet', 'wavelet')
        if d == 'curvelet':
            args.denoiser = 'wavelet'
        args.denoise_acdnr = (d == 'acdnr')
        args.denoise_bilateral = (d == 'bilateral')
        args.denoise_aniso = (d == 'aniso')
        args.denoise_nn = (d == 'nn')
    args.deconvolve = args.deconvolve_mode in ('rl', 'tv', 'rl-sv', 'sparse')
    args.deconvolve_tv = (args.deconvolve_mode == 'tv')
    args.deconvolve_svpsf = (args.deconvolve_mode == 'rl-sv')
    args.deconvolve_sparse = (args.deconvolve_mode == 'sparse')
    # --deconvolve nn: the network denoises as it sharpens (its target is the clean sharp
    # sky), so no other denoiser runs before or after it.
    args.deconvolve_nn = (args.deconvolve_mode in ('nn', 'survey'))
    # --deconvolve survey: nn, then the survey fusion over its output (src/survey_fusion.py)
    args.deconvolve_survey = (args.deconvolve_mode == 'survey')
    if args.deconvolve_nn:
        args.denoise_curvelet = args.denoise_acdnr = args.denoise_bilateral = False
        args.denoise_aniso = args.denoise_nn = False

    # The consolidated flags above (--denoiser, --deconvolve) are user-facing
    # aliases whose dests (denoiser, deconvolve_mode) differ from the internal
    # per-feature attributes that presets / --config / the auto-advisor read.
    # Propagate "explicit" status onto those derived attrs so an explicit
    # --denoiser / --deconvolve wins over preset & auto just like a direct flag.
    if 'denoiser' in _explicit_dests:
        _explicit_dests.update({
            'denoise_acdnr', 'denoise_bilateral', 'denoise_aniso', 'denoise_curvelet',
            'denoise_nn'})
    if 'deconvolve_mode' in _explicit_dests:
        _explicit_dests.update({'deconvolve', 'deconvolve_tv', 'deconvolve_sparse', 'deconvolve_nn',
                                'deconvolve_survey'})
        if args.deconvolve_nn:   # keep presets and --auto from turning a denoiser back on
            _explicit_dests.update({'denoise_acdnr', 'denoise_bilateral', 'denoise_aniso',
                                    'denoise_curvelet', 'denoise_nn'})

    # --export sets output_tiff / output_xisf / output_png / output_png16; mark them explicit
    # too, or a saved _config.toml (--from-stack loads the earlier run's) overrides the
    # formats asked for here (its output_xisf = false dropped --export xisf).
    if 'export' in _explicit_dests:
        _explicit_dests.update({'output_tiff', 'output_xisf', 'output_png', 'output_png16'})

    _exp = [e.strip() for e in (args.export or '').split(',') if e.strip()]
    for e in _exp:
        if e not in ('tiff', 'xisf', 'png', 'png16'):
            p.error(f"--export: unknown format '{e}' (choose from: tiff, xisf, png, png16)")
    args.output_tiff = 'tiff' in _exp
    args.output_xisf = 'xisf' in _exp
    args.output_png = 'png' in _exp
    args.output_png16 = 'png16' in _exp

    _dbg = [d.strip() for d in (args.debug or '').split(',') if d.strip()]
    for d in _dbg:
        if d not in ('registration', 'diagnostic', 'intermediates', 'masks'):
            p.error(f"--debug: unknown kind '{d}' (choose from: registration, "
                    f"diagnostic, intermediates, masks)")
    args.debug_registration = 'registration' in _dbg
    args.diagnostic = 'diagnostic' in _dbg
    args.keep_intermediates = 'intermediates' in _dbg
    args.export_masks = 'masks' in _dbg

    if getattr(args, '_removed_flags', None):
        _disp = ("the atmospheric dispersion correction was removed after 2.32 (the default "
                 "CA correction already removes the mean dispersion)")
        _why = {'--comet-blend-sigma': "the comet + stars composite has no blend radius "
                                       "since 2.13",
                '--fix-atmospheric-dispersion': _disp, '--plate-scale': _disp,
                '--zenith-angle': _disp, '--parallactic-angle': _disp,
                '--light-pollution-azimuth': "the physical sky model was removed after 2.32"}
        for _f in sorted(args._removed_flags):
            safe_print(f"  NOTE: ignoring {_f}: "
                       + _why.get(_f, "originvision scoring was removed in 2.6") + ".")

    if getattr(args, 'target_type', None) and not getattr(args, 'auto', True):
        safe_print("  WARNING: --target-type has no effect with --no-auto")
    if getattr(args, 'transient_triage', False) and not getattr(args, 'transient_detect', None):
        safe_print("  WARNING: --transient-triage has no effect without --transient-detect")
    if getattr(args, 'transient_triage_model', None) and not getattr(args, 'transient_triage', False):
        safe_print("  WARNING: --transient-triage-model has no effect without --transient-triage")

    return args


def _output_is_folder(output: str) -> bool:
    """True when ``-o`` names a folder rather than a file: an existing
    directory, a path ending in a separator, or one with no file extension."""
    if os.path.isdir(output) or output.endswith(('/', '\\')):
        return True
    return not os.path.splitext(output)[1]


def _name_output_in_folder(folder: str, directory: str) -> str:
    """Generate ``<session>_stacked.fits`` inside ``folder`` (created if missing).
    An existing file is never overwritten: ``_2``, ``_3``... is appended until the
    FITS and its JPG preview are both free."""
    os.makedirs(folder, exist_ok=True)
    base = os.path.basename(os.path.abspath(directory)) or 'stack'
    n = 1
    while True:
        stem = f"{base}_stacked" + ('' if n == 1 else f"_{n}")
        fits_path = os.path.join(folder, stem + '.fits')
        if not (os.path.exists(fits_path) or os.path.exists(os.path.join(folder, stem + '.jpg'))):
            return fits_path
        n += 1


_SYSTEM_TEMP = None
_SWEPT: set = set()


def apply_temp_dir(temp_dir) -> str:
    """Point this process's temporary files at ``temp_dir`` (``--temp-dir``), or back
    at the system temp folder when it is empty -- the desktop app runs many jobs in
    one process, so each run sets it again. The environment variables are set too,
    so Phase 1's worker processes agree. Removes OriginStack files left there by a
    crashed run (once per folder per process). Returns the folder in use."""
    global _SYSTEM_TEMP
    if _SYSTEM_TEMP is None:
        _SYSTEM_TEMP = {k: os.environ.get(k) for k in ('TMP', 'TEMP', 'TMPDIR')}
    if temp_dir:
        folder = os.path.abspath(os.path.expanduser(str(temp_dir)))
        os.makedirs(folder, exist_ok=True)
        tempfile.tempdir = folder
        for k in ('TMP', 'TEMP', 'TMPDIR'):
            os.environ[k] = folder
    else:
        for k, v in _SYSTEM_TEMP.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        tempfile.tempdir = None
    folder = tempfile.gettempdir()
    if folder not in _SWEPT:
        _SWEPT.add(folder)
        try:
            from src.cleanup import sweep_orphans
            n, freed = sweep_orphans([folder])
            if n:
                safe_print(f"  Removed {n} leftover temp file(s) of an earlier run "
                           f"({freed / 1e9:.1f} GB) from {folder}")
        except Exception:
            _log.debug("apply_temp_dir: ignored error", exc_info=True)
    return folder


def apply_post_parse_setup(args: argparse.Namespace) -> None:
    """Everything ``main()`` does between ``parse_args()`` and calling
    ``process_directory()``: default the output path, load ``--config``,
    apply ``--preset``, initialise logging, and (re)initialise the GPU
    context. Shared by ``main()`` (the CLI entry point) and
    ``src.desktop_control.RunManager._run`` (the desktop app's GUI-triggered
    runs), which calls ``process_directory()`` directly and therefore needs
    this same setup without going through ``main()`` itself. Kept as one
    function specifically so the two callers can't drift apart the way they
    already had (the desktop app was silently missing the "no output path
    specified" notice before this was extracted)."""
    if getattr(args, 'checkup', False):          # the check-up reads what these two measure
        args.session_report = args.detail_check = True
    apply_temp_dir(getattr(args, 'temp_dir', None))
    _from_stack = getattr(args, 'from_stack', None)
    if _from_stack:
        _stem = os.path.splitext(_from_stack)[0]
        if not args.output:
            args.output = _stem + '_reprocessed.fits'
            safe_print(f"  --from-stack: writing to {os.path.basename(args.output)}")
        # The earlier run's effective settings (incl. --auto's derived choices),
        # so Phase 4 starts where that run ended; explicit flags still win.
        if not getattr(args, 'config', None) and os.path.isfile(_stem + '_config.toml'):
            args.config = _stem + '_config.toml'
    elif not args.directory and getattr(args, 'gas_with', None):
        if not args.output:
            args.output = os.path.splitext(args.gas_with[0])[0] + '_gas_layers.fits'
            safe_print(f"  --gas-with: writing to {os.path.basename(args.output)}")
    elif not args.health_check and not getattr(args, 'dry_run', False):
        if not args.output:
            dir_name = os.path.basename(os.path.abspath(args.directory))
            args.output = f"{dir_name}_stacked.fits"
            safe_print(f"  No output path specified — writing to {args.output}")
        elif _output_is_folder(args.output):
            named = _name_output_in_folder(args.output, args.directory)
            safe_print(f"  Output folder given — writing to {named} (and a matching .jpg)")
            args.output = named
    # Load config file (before preset, so preset can override config)
    if getattr(args, 'config', None):
        config_changes = load_config_file(args.config, args)
        if config_changes:
            safe_print(f"  Config loaded: {len(config_changes)} settings from {args.config}")
    _overrides = apply_config_overrides(args)
    if _overrides:
        safe_print(f"  Config overrides: {', '.join(_overrides)}")
    # Apply preset (before any other processing)
    apply_preset(args)
    # debug_registration implies verbose
    if args.debug_registration:
        args.verbose = True
    # Initialise structured logging before anything else
    setup_logging(level=getattr(args, 'log_level', 'WARNING'),
                  log_file=getattr(args, 'log_file', None))
    # Initialise/reset the GPU context (module-level singleton). reset_gpu
    # frees the outgoing context's cupy pool first -- a no-op for main()'s
    # one-shot process, but load-bearing for a long-lived caller (the
    # desktop app) that can run this more than once per process.
    reset_gpu(use_gpu=args.use_gpu)


def main():
    # Dispatch to the 'combine' subcommand without touching the main parser
    if len(sys.argv) > 1 and sys.argv[1] == 'combine':
        from src.channel_combine import run_combine_cli
        run_combine_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == 'eclipse':
        from src.eclipse import run_eclipse_cli
        run_eclipse_cli(sys.argv[2:])
        return
    if len(sys.argv) > 1 and sys.argv[1] == 'spectrum':
        from src.spectrum_cli import run_spectrum_cli
        sys.exit(run_spectrum_cli(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == 'archive':
        from src.archive_cli import run_archive_cli
        sys.exit(run_archive_cli(sys.argv[2:]))
    # 'checkup FILE' does its work here; 'checkup FOLDER' becomes a normal run with --checkup
    if len(sys.argv) > 1 and sys.argv[1] == 'checkup':
        from src.checkup import run_checkup_cli
        try:
            run_args = run_checkup_cli(sys.argv[2:])
        except (OSError, ValueError) as e:
            safe_print(f"  ERROR: {e}")
            raise SystemExit(1)
        if run_args is None:
            return
        sys.argv[1:] = run_args

    args = parse_args()
    apply_network_policy(args)

    # Collection maintenance modes: no output path, no stacking.
    if getattr(args, 'sweep_undo', False):
        from src.quality_sweep import undo_quality_sweep
        sys.exit(undo_quality_sweep(args.directory))
    if getattr(args, 'quality_sweep', False):
        from src.quality_sweep import run_quality_sweep
        sys.exit(run_quality_sweep(args.directory, args))

    apply_post_parse_setup(args)
    # Again: a --config file may have set `offline`, and the update check below is the first
    # thing that could go online.
    apply_network_policy(args)

    # Self-update check: runs in the background for the whole duration of the real
    # work below, so by the time _print_update_notice looks at it (right after a
    # successful run), the answer is already there for free on any run that takes
    # longer than the request itself -- essentially all of them. Never blocks
    # startup, never delays the pipeline, and is silent on any failure.
    _update_result: dict = {}
    if should_check_for_update():
        def _bg_check():
            from src.net_query import check_for_update
            r = check_for_update(read_version())
            if r:
                _update_result['info'] = r
        threading.Thread(target=_bg_check, daemon=True).start()

    if getattr(args, 'live', False) and getattr(args, 'stream', False):
        safe_print("  ERROR: --live and --stream are mutually exclusive "
                   "(--live watches a growing directory forever; --stream "
                   "expects an already-complete one)")
        raise SystemExit(1)

    if getattr(args, 'stream', False) and getattr(args, 'merge', None):
        safe_print("  ERROR: --stream does not support --merge "
                   "(the streaming two-pass stacker has no cross-session combine "
                   "step yet; run a normal stack with --merge instead)")
        raise SystemExit(1)

    # Real-time (live) stacking: watch the directory and stack subs as they land.
    if getattr(args, 'live', False):
        from src.live_stack import run_live_stack
        raise SystemExit(run_live_stack(args))

    # Phase 4 only, on an earlier run's linear stack.
    if getattr(args, 'from_stack', None):
        from src.pipeline import postprocess_from_stack
        try:
            postprocess_from_stack(args.from_stack, args.output, args)
            save_effective_config(args, args.output)
        except (OSError, ValueError) as e:
            safe_print(f"  ERROR: {e}")
            raise SystemExit(1)
        raise SystemExit(0)

    # --gas-with alone: finished stacks, nothing to stack.
    if not args.directory:
        try:
            made = _gas_layers_apply(args, [], args.output) and _make_gas_picture([], args.output, args, {})
        except (OSError, ValueError) as e:
            safe_print(f"  ERROR: {e}")
            raise SystemExit(1)
        raise SystemExit(0 if made else 1)

    # Two-pass streaming stack of an already-complete directory.
    if getattr(args, 'stream', False):
        from src.stream_stack import run_stream_stack
        raise SystemExit(run_stream_stack(args))

    try:
        process_directory(args.directory, args.output, args)
    except KeyboardInterrupt:
        safe_print("\n  Interrupted (Ctrl-C).")
        if not getattr(args, 'no_resume', False):
            safe_print("  Progress through the last completed phase was checkpointed "
                      "— rerun the same command to resume.")
        raise SystemExit(130)  # 128 + SIGINT, standard convention
    except Exception as e:
        print(f'ERROR: {str(e)}', file=sys.stderr)
        import traceback
        traceback.print_exc()
        raise SystemExit(1)

    info = _update_result.get('info')
    if info:
        safe_print(f"\n  A newer OriginStack is available: v{info['version']} "
                   f"(you have v{read_version()}) -- {info['url']}")
